import torch
import torch.nn as nn
import torch.distributed as dist

from llm_engine.models.model import BaseModel
from llm_engine.utils.rope import compute_rope_params
from llm_engine.layers.norms import RMSNorm
from llm_engine.utils.hf_helper import read_weights_file
from llm_engine.models.qwen3.qwen3_config import default_qwen3_config, Qwen3Tokenizer, load_qwen3, create_mask
from llm_engine.models.qwen3.qwen3_layers import Qwen3TransformerBlockTP
from llm_engine.layers.linears import ColumnParallelLinear


class Qwen3TPModel(BaseModel):
    """
    Tensor-parallel variant of Qwen3Model.

    Tensor parallelism is applied to:
      - Attention projections (Q, K, V, output)
      - Feed-forward layers (hidden_dim)
      - Output projection (vocab)

    Embeddings remain replicated.
    """

    def __init__(self, cfg):
        super().__init__(cfg)

        self.tp_group = cfg.get("tp_group", None)
        use_tp_output = cfg.get("tp_output", True)

        self.tok_emb = nn.Embedding(
            cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"]
        )

        self.trf_blocks = nn.ModuleList(
            [Qwen3TransformerBlockTP(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = RMSNorm(cfg["emb_dim"])

        # Output head: optionally vocab-parallel (column-parallel)
        if use_tp_output:
            self.out_head = ColumnParallelLinear(
                cfg["emb_dim"],
                cfg["vocab_size"],
                bias=False,
                gather_output=True,
                process_group=self.tp_group,
                dtype=cfg["dtype"],
            )
        else:
            self.out_head = nn.Linear(
                cfg["emb_dim"],
                cfg["vocab_size"],
                bias=False,
                dtype=cfg["dtype"],
            )

        # RoPE buffers
        if cfg["head_dim"] is None:
            head_dim = cfg["emb_dim"] // cfg["n_heads"]
        else:
            head_dim = cfg["head_dim"]
        cos, sin = compute_rope_params(
            head_dim=head_dim,
            theta_base=cfg["rope_base"],
            context_length=cfg["context_length"],
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, in_idx, 
                pad_mask=None, seq_lens=None,
                past_key_values=None):

        if in_idx.dim() == 1:
            in_idx = in_idx.unsqueeze(0)

        tok_embeds = self.tok_emb(in_idx)
        x = tok_embeds

        num_tokens = x.shape[1]

        if past_key_values is not None and len(past_key_values) > 0:
            if len(past_key_values[0]) != len(self.trf_blocks):
                raise ValueError(
                    f"Expected past_key_values for {len(self.trf_blocks)} layers, "
                    f"but got {len(past_key_values)}."
                )

        # create causal mask based on pad_mask if provided
        mask = create_mask(num_tokens, pad_mask, past_key_values, x.device)

        present_key_values = []
        for layer_idx, block in enumerate(self.trf_blocks):
            past_layer_kvs = None
            offsets = None
            if past_key_values is not None:
                past_layer_kvs = past_key_values[:, layer_idx, :, :, :, :]  # (batch_size, 2, num_kv_groups, seq_len, head_dim)
                offsets = seq_lens - num_tokens if seq_lens is not None else None

            out = block(
                x,
                mask,
                self.cos,
                self.sin,
                past_key_value=past_layer_kvs,
                offsets=offsets,
            )
            # layer_pkv: tuple(keys, values) -> [batch_size, num_kv_groups, token_len, head_dim]
            x, layer_pkv = out
            present_key_values.append(torch.stack(layer_pkv, dim=1))  # (batch_size, 2, num_kv_groups, token_len, head_dim)

        x = self.final_norm(x)

        tensor_present_key_values = torch.stack(present_key_values, dim=1)  # (batch, layers, keys/values, num_kv_groups, token_len, head_dim)

        return x, tensor_present_key_values

    def compute_logits(self, hidden):
        if hidden.dim() == 2:
            hidden = hidden.unsqueeze(0)
        logits = self.out_head(hidden.to(self.cfg["dtype"]))
        return logits

    @classmethod
    def from_local(cls, model_id, model_config, weights=None, weights_path=None):

        default_model_config = cls.config_from_id(model_id)
        param_config = dict(default_model_config)
        param_config.update(model_config)

        model = cls(param_config)

        # TP feature toggles (default: all enabled)
        tp_attention = param_config.get("tp_attention", True)
        tp_ffn = param_config.get("tp_ffn", True)
        tp_output = param_config.get("tp_output", True)

        if weights is None:
            if weights_path is None:
                raise ValueError("Either `weights` or `weights_path` must be provided.")
            params = read_weights_file(weights_path)
        else:
            params = weights

        # Tensor-parallel context
        if dist.is_available() and dist.is_initialized() and model.tp_group is not None:
            tp_world_size = dist.get_world_size(group=model.tp_group)
            tp_rank = dist.get_rank(group=model.tp_group)
        else:
            tp_world_size = 1
            tp_rank = 0

        hidden_dim = param_config["hidden_dim"]
        vocab_size = param_config["vocab_size"]

        # Sharding ranges for FFN (hidden) and output head (vocab) are only
        # required when the corresponding TP feature is enabled and world_size > 1.
        if tp_ffn and tp_world_size > 1:
            assert (
                hidden_dim % tp_world_size == 0
            ), f"hidden_dim={hidden_dim} must be divisible by tp_world_size={tp_world_size}."
            local_hidden = hidden_dim // tp_world_size
            hidden_start = tp_rank * local_hidden
            hidden_end = hidden_start + local_hidden
        else:
            hidden_start = hidden_end = None

        if tp_output and tp_world_size > 1:
            assert (
                vocab_size % tp_world_size == 0
            ), f"vocab_size={vocab_size} must be divisible by tp_world_size={tp_world_size}."
            local_vocab = vocab_size // tp_world_size
            vocab_start = tp_rank * local_vocab
            vocab_end = vocab_start + local_vocab
        else:
            vocab_start = vocab_end = None

        # Head / kv-group sizes for attention sharding
        num_heads = param_config["n_heads"]
        num_kv_groups = param_config["n_kv_groups"]
        if param_config["head_dim"] is None:
            head_dim = param_config["emb_dim"] // num_heads
        else:
            head_dim = param_config["head_dim"]

        att_out_dim = num_heads * head_dim
        kv_dim = num_kv_groups * head_dim

        if tp_attention and tp_world_size > 1:
            assert (
                att_out_dim % tp_world_size == 0
            ), f"att_out_dim={att_out_dim} must be divisible by tp_world_size={tp_world_size}."
            assert (
                kv_dim % tp_world_size == 0
            ), f"kv_dim={kv_dim} must be divisible by tp_world_size={tp_world_size}."

            local_att_out = att_out_dim // tp_world_size
            local_kv = kv_dim // tp_world_size

            att_start = tp_rank * local_att_out
            att_end = att_start + local_att_out

            kv_start = tp_rank * local_kv
            kv_end = kv_start + local_kv
        else:
            att_start = att_end = None
            kv_start = kv_end = None

        load_qwen3(model, params, param_config,
                att_range=(att_start, att_end),
                kv_range=(kv_start, kv_end),
                ffn_range=(hidden_start, hidden_end),
                vocab_range=(vocab_start, vocab_end),
            )

        return model

    @classmethod
    def config_from_id(cls, model_name: str) -> dict:
        return default_qwen3_config(model_name)

    @classmethod
    def custom_tokenizer(cls, model_id):
        return Qwen3Tokenizer
