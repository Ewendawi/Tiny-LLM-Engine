
import torch
import torch.nn as nn

from llm_engine.models.model import BaseModel
from llm_engine.utils.rope import compute_rope_params
from llm_engine.layers.norms import RMSNorm
from llm_engine.utils.hf_helper import read_weights_file
from llm_engine.models.qwen3.qwen3_config import default_qwen3_config, Qwen3Tokenizer, load_qwen3, create_mask
from llm_engine.models.qwen3.qwen3_layers import Qwen3TransformerBlock

class Qwen3Model(BaseModel):
    def __init__(self, cfg):
        super().__init__(cfg)

        # Main model parameters
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])

        self.trf_blocks = nn.ModuleList(  # ModuleList since Sequential can only accept one input, and we need `x, mask, cos, sin`
            [Qwen3TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])

        # Reusable utilities
        if cfg["head_dim"] is None:
            head_dim = cfg["emb_dim"] // cfg["n_heads"]
        else:
            head_dim = cfg["head_dim"]
        cos, sin = compute_rope_params(
            head_dim=head_dim,
            theta_base=cfg["rope_base"],
            context_length=cfg["context_length"]
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, in_idx, pad_mask=None, seq_lens=None, past_key_values=None):
        """
        Forward pass that returns hidden states.

        Args:
            in_idx: [B, T]
            pad_mask: [B, T] boolean mask where True indicates invalid tokens
            seq_lens: List[int] of sequence lengths(without padding) per batch item
            past_key_values: (batch, layers, kys/vals, num_kv_groups, seq_len, head_dim)
        """
        tok_embeds = self.tok_emb(in_idx)
        x = tok_embeds

        num_tokens = x.shape[1]
        if past_key_values is not None and len(past_key_values) > 0:
            # Validate KV cache structure and infer past sequence length
            if len(past_key_values[0]) != len(self.trf_blocks):
                raise ValueError(
                    f"Expected past_key_values for {len(self.trf_blocks)} layers, "
                    f"but got {len(past_key_values[0])}."
                )

        # create causal mask based on pad_mask if provided
        mask = create_mask(
            num_tokens,
            pad_mask,
            past_key_values,
            x.device
        )

        present_key_values = []
        for layer_idx, block in enumerate(self.trf_blocks):
            past_layer_kvs = None
            offsets = None
            if past_key_values is not None:
                past_layer_kvs = past_key_values[:, layer_idx, :, :, :, :]  # (batch_size, 2, num_kv_groups, seq_len, head_dim)
                offsets = seq_lens - num_tokens  # position offsets for each sequence in the batch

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
        """
        Project hidden states to vocabulary logits.

        Accepts hidden of shape [B, T, D] and returns
        logits of shape [B, T, V].
        """
        logits = self.out_head(hidden.to(self.cfg["dtype"]))

        return logits

    @classmethod
    def from_local(cls, model_id, model_config, weights=None, weights_path=None):
        default_model_config = cls.config_from_id(model_id)

        # Only keep keys that are actual model hyperparameters; engine-level
        # options (device, use_kv_cache, etc.) are ignored here.
        overrides = {k: v for k, v in model_config.items() if k in default_model_config}
        param_config = {**default_model_config, **overrides}

        model = cls(param_config)

        params = weights
        if params is None:
            if weights_path is None:
                raise ValueError("Either `weights` or `weights_path` must be provided.")
            params = read_weights_file(weights_path)

        load_qwen3(model, params, param_config)

        return model


    @classmethod
    def config_from_id(cls, model_name: str) -> dict:
        return default_qwen3_config(model_name)

    @classmethod
    def custom_tokenizer(cls, model_id):
        return Qwen3Tokenizer
