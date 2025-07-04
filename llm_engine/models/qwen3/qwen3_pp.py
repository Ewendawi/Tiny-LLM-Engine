import torch
import torch.nn as nn
import torch.distributed as dist

from llm_engine.utils.rank_config import RankConfig
from llm_engine.models.model import BaseModel
from llm_engine.utils.rope import compute_rope_params
from llm_engine.layers.attentions import GroupedQueryAttention
from llm_engine.layers.norms import RMSNorm
from llm_engine.layers.linears import FeedForward, MoEFeedForward, ColumnParallelLinear
from llm_engine.utils.hf_helper import read_weights_file
from llm_engine.models.qwen3.qwen3_layers import Qwen3TransformerBlockTP, Qwen3TransformerBlock
from llm_engine.models.qwen3.qwen3_config import (
    default_qwen3_config,
    Qwen3Tokenizer,
    load_tok_embedding,
    load_block,
    load_final_norm_and_head,
    create_mask,
)

class Qwen3PPModel(BaseModel):
    def __init__(self, cfg):
        super().__init__(cfg)

        rank_config: RankConfig = cfg.get("rank_config", None)

        self.n_stages = cfg.get("n_stages", 1)
        self.stage = rank_config.stage if rank_config else 0

        if self.n_stages <= 0:
            raise ValueError("n_stages must be positive.")
        if not (0 <= self.stage < self.n_stages):
            raise ValueError(
                f"Invalid stage={self.stage} for n_stages={self.n_stages}."
            )

        self.tok_emb = nn.Embedding(
            cfg["vocab_size"],
            cfg["emb_dim"],
            dtype=cfg["dtype"],
        )

        # 计算本 stage 负责的层范围
        n_layers = cfg["n_layers"]
        layers_per_stage = n_layers // self.n_stages
        layers_stage = layers_per_stage
        if self.stage == self.n_stages - 1:
            layers_stage += n_layers % self.n_stages

        start = self.stage * layers_per_stage
        end = start + layers_stage


        self.layer_start = start
        self.layer_end = end

        self.trf_blocks = nn.ModuleList(
            [Qwen3TransformerBlock(cfg) for _ in range(layers_stage)]
        )
        self.final_norm = RMSNorm(cfg["emb_dim"])

        self.out_head = nn.Linear(
            cfg["emb_dim"],
            cfg["vocab_size"],
            bias=False,
            dtype=cfg["dtype"],
        )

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

    def forward(self, in_idx, pad_mask=None, seq_lens=None, past_key_values=None, hidden_states=None):
        """
        Forward interface, supporting both single stage and multi-process pipeline parallelism (PP):
        - When n_stages == 1, the behavior is the same as Qwen3Model, with the complete model running forward in a single process;
        - When n_stages > 1 
          each stage forms a pipeline:
            * stage0 starts from token id, responsible for embedding + its segment of layers, and sends hidden to stage1
            * intermediate stages receive hidden from the previous stage, continue with their segment of layers, and send to the next stage
            * the last stage completes its segment of layers and applies final_norm to obtain the complete hidden
        """
        if in_idx is not None and in_idx.dim() == 1:
            in_idx = in_idx.unsqueeze(0)

        if in_idx is not None:
            batch_size, num_tokens = in_idx.shape[:2]
            device = in_idx.device
        elif hidden_states is not None:
            batch_size, num_tokens = hidden_states.shape[:2]
            device = hidden_states.device
        else:
            raise ValueError("Either in_idx or hidden_states must be provided.")

        mask = create_mask(num_tokens, pad_mask, past_key_values, device)

        # Stage 0: starts from token id; other stages receive hidden from the previous stage.
        if self.stage == 0:
            if in_idx is None:
                raise ValueError("Rank 0 requires in_idx.")
            x = self.tok_emb(in_idx)
        else:
            if hidden_states is None:
                raise ValueError(f"Rank {self.stage} requires hidden_states.")
            x = hidden_states

        present_key_values = []
        for local_idx, block in enumerate(self.trf_blocks):
            past_layer_kvs = None
            offsets = None
            if past_key_values is not None and len(past_key_values) > 0:
                if local_idx >= len(past_key_values[0]):
                    raise ValueError(
                        f"Expected past_key_values for at least {local_idx + 1} layers, "
                        f"but got {len(past_key_values)}."
                    )
                past_layer_kvs = past_key_values[:, local_idx, :, :, :, :]  # (batch_size, 2, num_kv_groups, seq_len, head_dim)
                offsets = seq_lens - num_tokens if seq_lens is not None else None

            x, layer_pkv = block(
                x,
                mask,
                self.cos,
                self.sin,
                past_key_value=past_layer_kvs,
                offsets= offsets,
            )
            # layer_pkv: tuple(keys, values) -> [batch_size, num_kv_groups, token_len, head_dim]
            present_key_values.append(torch.stack(layer_pkv, dim=1))  # (batch_size, 2, num_kv_groups, token_len, head_dim)


        # (batch, layers, keys/values, num_kv_groups, token_len, head_dim)
        tensor_present_key_values = torch.stack(present_key_values, dim=1)  

        if self.stage < self.n_stages - 1:
            return x, tensor_present_key_values

        # Last stage: apply final_norm to obtain the complete hidden.
        x = self.final_norm(x)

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

        if weights is None:
            if weights_path is None:
                raise ValueError("Either `weights` or `weights_path` must be provided.")
            params = read_weights_file(weights_path)
        else:
            params = weights

        # Embedding is shared across all stages (for easier comparison/demo)
        if model.stage == 0:
            load_tok_embedding(model.tok_emb, params)

        # Only load the layers responsible for this stage
        for local_idx in range(model.layer_end - model.layer_start):
            global_layer_idx = model.layer_start + local_idx
            block = model.trf_blocks[local_idx]
            load_block(block, global_layer_idx, params, param_config)

        if model.stage == model.n_stages - 1:
            load_final_norm_and_head(model, params, param_config)

        return model

    @classmethod
    def config_from_id(cls, model_name: str) -> dict:
        return default_qwen3_config(model_name)

    @classmethod
    def custom_tokenizer(cls, model_id):
        return Qwen3Tokenizer


