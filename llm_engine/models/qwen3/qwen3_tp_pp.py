
import torch
import torch.nn as nn
import torch.distributed as dist

from llm_engine.utils.rank_config import RankConfig
from llm_engine.models.model import BaseModel
from llm_engine.utils.rope import compute_rope_params
from llm_engine.layers.norms import RMSNorm
from llm_engine.layers.linears import ColumnParallelLinear
from llm_engine.utils.hf_helper import read_weights_file
from llm_engine.models.qwen3.qwen3_layers import Qwen3TransformerBlockTP 
from llm_engine.models.qwen3.qwen3_config import (
    default_qwen3_config,
    Qwen3Tokenizer,
    load_tok_embedding,
    load_block,
    load_final_norm_and_head,
    create_mask,
)


class Qwen3TPPPModel(BaseModel):
    """
    Hybrid tensor + pipeline parallel Qwen3 model.

    - Pipeline: each rank holds a contiguous shard of layers.
    - Tensor: attention/FFN/output within a stage are sharded across ranks in the stage group.
    """

    def __init__(self, cfg):
        super().__init__(cfg=cfg)

        self.cfg = cfg
        self.tp_group = cfg.get("tp_group", None)

        rank_config: RankConfig = cfg.get("rank_config", None)
        self.n_stages = cfg.get("n_stages", 1)
        self.stage = rank_config.stage if rank_config else 0

        if self.n_stages <= 0:
            raise ValueError("n_stages must be positive.")
        if not (0 <= self.stage < self.n_stages):
            raise ValueError(f"Invalid stage={self.stage} for n_stages={self.n_stages}.")

        self.tok_emb = nn.Embedding(
            cfg["vocab_size"],
            cfg["emb_dim"],
            dtype=cfg["dtype"],
        )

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
            [Qwen3TransformerBlockTP(cfg) for _ in range(layers_stage)]
        )
        self.final_norm = RMSNorm(cfg["emb_dim"])

        use_tp_output = cfg.get("tp_output", True)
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

    def forward(
        self,
        in_idx,
        pad_mask=None,
        seq_lens=None,
        past_key_values=None,
        hidden_states=None,
    ):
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
                past_layer_kvs = past_key_values[:, local_idx, :, :, :, :]
                offsets = seq_lens - num_tokens if seq_lens is not None else None

            x, layer_pkv = block(
                x,
                mask,
                self.cos,
                self.sin,
                past_key_value=past_layer_kvs,
                offsets=offsets,
            )
            present_key_values.append(torch.stack(layer_pkv, dim=1))

        tensor_present_key_values = torch.stack(present_key_values, dim=1)

        if self.stage < self.n_stages - 1:
            return x, tensor_present_key_values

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

        # Tensor-parallel context
        if dist.is_available() and dist.is_initialized():
            tp_pg = model.tp_group if model.tp_group is not None else dist.group.WORLD
            tp_world_size = dist.get_world_size(group=tp_pg)
            tp_rank = dist.get_rank(group=tp_pg)
        else:
            tp_world_size = 1
            tp_rank = 0

        tp_attention = param_config.get("tp_attention", True)
        tp_ffn = param_config.get("tp_ffn", True)
        tp_output = param_config.get("tp_output", True)

        hidden_dim = param_config["hidden_dim"]
        vocab_size = param_config["vocab_size"]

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

        num_heads = param_config["n_heads"]
        num_kv_groups = param_config["n_kv_groups"]
        head_dim = param_config["emb_dim"] // num_heads if param_config["head_dim"] is None else param_config["head_dim"]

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

        # Embedding only needed on stage 0 for pipeline input
        if model.stage == 0:
            load_tok_embedding(model.tok_emb, params)

        for local_idx in range(model.layer_end - model.layer_start):
            global_layer_idx = model.layer_start + local_idx
            block = model.trf_blocks[local_idx]
            load_block(
                block,
                global_layer_idx,
                params,
                param_config,
                att_range=(att_start, att_end),
                kv_range=(kv_start, kv_end),
                ffn_range=(hidden_start, hidden_end),
            )

        if model.stage == model.n_stages - 1:
            load_final_norm_and_head(model, params, param_config, range=(vocab_start, vocab_end))

        return model

    @classmethod
    def config_from_id(cls, model_name: str) -> dict:
        return default_qwen3_config(model_name)

    @classmethod
    def custom_tokenizer(cls, model_id):
        return Qwen3Tokenizer
