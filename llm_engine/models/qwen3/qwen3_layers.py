
import torch
import torch.nn as nn
from llm_engine.layers.attentions import GroupedQueryAttention, TPGroupedQueryAttention
from llm_engine.layers.norms import RMSNorm
from llm_engine.layers.linears import FeedForward, MoEFeedForward, ColumnParallelLinear, RowParallelLinear

class Qwen3TPFeedForward(nn.Module):
    """
    Tensor-parallel feed-forward:
      - fc1, fc2: column-parallel
      - fc3: row-parallel
    """

    def __init__(self, cfg):
        super().__init__()
        emb_dim = cfg["emb_dim"]
        hidden_dim = cfg["hidden_dim"]
        dtype = cfg["dtype"]

        self.fc1 = ColumnParallelLinear(
            emb_dim,
            hidden_dim,
            bias=False,
            gather_output=False,
            dtype=dtype,
            process_group=cfg.get("tp_group", None),
        )
        self.fc2 = ColumnParallelLinear(
            emb_dim,
            hidden_dim,
            bias=False,
            gather_output=False,
            dtype=dtype,
            process_group=cfg.get("tp_group", None),
        )
        self.fc3 = RowParallelLinear(
            hidden_dim,
            emb_dim,
            bias=False,
            dtype=dtype,
            process_group=cfg.get("tp_group", None),
        )

    def forward(self, x):
        # Visualization of Tensor Parallelism (TP=2):
        # Input x: [B, S, H] (replicated on all ranks)
        #
        # fc1 (ColumnParallel): W1 split as [W1_a | W1_b]
        #   Rank 0 computes x @ W1_a -> [B, S, H_ff/2]
        #   Rank 1 computes x @ W1_b -> [B, S, H_ff/2]
        #
        # fc2 (ColumnParallel): W2 split as [W2_a | W2_b]
        #   Rank 0 computes x @ W2_a -> [B, S, H_ff/2]
        #   Rank 1 computes x @ W2_b -> [B, S, H_ff/2]
        #
        # Element-wise operations (SiLU, Mul) happen locally:
        #   Rank 0: y_a = SiLU(x @ W1_a) * (x @ W2_a) -> [B, S, H_ff/2]
        #   Rank 1: y_b = SiLU(x @ W1_b) * (x @ W2_b) -> [B, S, H_ff/2]
        #
        # fc3 (RowParallel): W3 split as [W3_a]
        #                                [W3_b]
        #   Rank 0 computes y_a @ W3_a -> [B, S, H] (partial sum)
        #   Rank 1 computes y_b @ W3_b -> [B, S, H] (partial sum)
        #
        # AllReduce (Sum):
        #   Output = (y_a @ W3_a) + (y_b @ W3_b) -> [B, S, H] (replicated on all ranks)

        x_fc1 = self.fc1(x)
        x_fc2 = self.fc2(x)
        x = torch.nn.functional.silu(x_fc1) * x_fc2
        return self.fc3(x)


class Qwen3TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = GroupedQueryAttention(
            d_in=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            head_dim=cfg["head_dim"],
            num_kv_groups=cfg["n_kv_groups"],
            qk_norm=cfg["qk_norm"],
            dtype=cfg["dtype"]
        )
        if "num_experts" in cfg and cfg["num_experts"] > 0:
            self.ff = MoEFeedForward(cfg)
        else:
            self.ff = FeedForward(cfg)
        self.norm1 = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.norm2 = RMSNorm(cfg["emb_dim"], eps=1e-6)

    def forward(
        self,
        x,
        mask,
        cos,
        sin,
        past_key_value=None,
        offsets=None,
    ):
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)

        # x : [batch_size, num_tokens, emb_size]
        # past_key_value: Tuple[keys, values] 
        # where each is [batch_size, num_kv_groups, token_len, seq_len]
        x, present_kv = self.att(
            x,
            mask,
            cos,
            sin,
            past_key_value=past_key_value,
            position_offsets=offsets,
        )  
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = x + shortcut  # Add the original input back

        return x, present_kv


class Qwen3TransformerBlockTP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        use_tp_attention = cfg.get("tp_attention", True)
        use_tp_ffn = cfg.get("tp_ffn", True)

        if use_tp_attention:
            self.att = TPGroupedQueryAttention(
                d_in=cfg["emb_dim"],
                num_heads=cfg["n_heads"],
                head_dim=cfg["head_dim"],
                num_kv_groups=cfg["n_kv_groups"],
                qk_norm=cfg["qk_norm"],
                dtype=cfg["dtype"],
                process_group=cfg.get("tp_group", None),
            )
        else:
            self.att = GroupedQueryAttention(
                d_in=cfg["emb_dim"],
                num_heads=cfg["n_heads"],
                head_dim=cfg["head_dim"],
                num_kv_groups=cfg["n_kv_groups"],
                qk_norm=cfg["qk_norm"],
                dtype=cfg["dtype"],
            )

        if "num_experts" in cfg and cfg["num_experts"] > 0:
            # For simplicity, keep MoE non-parallel in this minimal variant.
            self.ff = MoEFeedForward(cfg)
        else:
            if use_tp_ffn:
                self.ff = Qwen3TPFeedForward(cfg)
            else:
                self.ff = FeedForward(cfg)

        self.norm1 = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.norm2 = RMSNorm(cfg["emb_dim"], eps=1e-6)

    def forward(
        self,
        x,
        mask,
        cos,
        sin,
        past_key_value=None,
        offsets= None,
    ):
        shortcut = x
        x = self.norm1(x)

        x, present_kv = self.att(
            x,
            mask,
            cos,
            sin,
            past_key_value=past_key_value,
            position_offsets=offsets,
        )
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = x + shortcut

        return x, present_kv
