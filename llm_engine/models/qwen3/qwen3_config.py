

import re
from pathlib import Path
import torch

from llm_engine.utils.hf_helper import download_from_huggingface
from llm_engine.utils.rank_config import RankConfigs

class Qwen3Tokenizer:
    _SPECIALS = [
        "<|endoftext|>",
        "<|im_start|>", "<|im_end|>",
        "<|object_ref_start|>", "<|object_ref_end|>",
        "<|box_start|>", "<|box_end|>",
        "<|quad_start|>", "<|quad_end|>",
        "<|vision_start|>", "<|vision_end|>",
        "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
        "<think>", "</think>"
    ]
    _SPLIT_RE = re.compile(r"(<\|[^>]+?\|>|<think>|</think>)")

    def __init__(self, repo_id, tokenizer_file_path=None, 
                 apply_chat_template=True, add_generation_prompt=False, add_thinking=False):
        from tokenizers import Tokenizer

        self.apply_chat_template = apply_chat_template
        self.add_generation_prompt = add_generation_prompt
        self.add_thinking = add_thinking

        repo_name = repo_id.replace("/", "_")
        file_name = "tokenizer.json" 
        tok_file = Path(f"checkpoints/{repo_name}_tokenizer.json")
        if tokenizer_file_path is not None:
            tok_file = Path(tokenizer_file_path)

        if not tok_file.is_file() and repo_id:
            download_from_huggingface(
                repo_id=repo_id,
                filename=file_name,
                dest_path=str(tok_file),
            )
        self._tok = Tokenizer.from_file(str(tok_file))
        self._special_to_id = {}
        for t in self._SPECIALS:
            tid = self._tok.token_to_id(t)
            if tid is not None:
                self._special_to_id[t] = tid

        self.pad_token_id = self._special_to_id["<|endoftext|>"]
        self.eos_token_id = self.pad_token_id

        if repo_id and "Base" not in repo_id:
            eos_token = "<|im_end|>"
        else:
            eos_token = "<|endoftext|>"
        if eos_token in self._special_to_id:
            self.eos_token_id = self._special_to_id[eos_token]

    def encode(self, text, chat_wrapped=None):
        if chat_wrapped is None:
            chat_wrapped = self.apply_chat_template

        stripped = text.strip()
        if stripped in self._special_to_id and "\n" not in stripped:
            return [self._special_to_id[stripped]]

        if chat_wrapped:
            text = self._wrap_chat(text)

        ids = []
        for part in filter(None, self._SPLIT_RE.split(text)):
            if part in self._special_to_id:
                ids.append(self._special_to_id[part])
            else:
                ids.extend(self._tok.encode(part).ids)
        return ids

    def decode(self, ids):
        return self._tok.decode(ids, skip_special_tokens=False)

    def _wrap_chat(self, user_msg):
        s = f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        if self.add_generation_prompt:
            s += "<|im_start|>assistant"
            if self.add_thinking:
                s += "\n"
            else:
                s += "\n<think>\n\n</think>\n\n"
        return s


def qwen3_model_cls_from_config(rank_configs: RankConfigs| None):
    from llm_engine.models.qwen3.qwen3 import Qwen3Model
    from llm_engine.models.qwen3.qwen3_tp import Qwen3TPModel
    from llm_engine.models.qwen3.qwen3_pp import Qwen3PPModel 
    from llm_engine.models.qwen3.qwen3_tp_pp import Qwen3TPPPModel

    if rank_configs is None:
        return Qwen3Model

    if rank_configs.get_world_size() == 1:
        return Qwen3Model

    n_stages = rank_configs.get_stage_size()
    stage_ids = {rc.stage for rc in rank_configs.ranks.values()}
    max_tp_per_stage = max(rank_configs.get_stage_world_size(stage) for stage in stage_ids)
    if n_stages > 1:
        if max_tp_per_stage > 1:
            return Qwen3TPPPModel
        return Qwen3PPModel
    else:
        return Qwen3TPModel


# 0.6 billion parameters
QWEN_CONFIG_06_B = {
    "vocab_size": 151_936,           # Vocabulary size
    "context_length": 40_960,        # Context length that was used to train the model
    "emb_dim": 1024,                 # Embedding dimension
    "n_heads": 16,                   # Number of attention heads
    "n_layers": 28,                  # Number of layers
    "hidden_dim": 3072,              # Size of the intermediate dimension in FeedForward
    "head_dim": 128,                 # Size of the heads in GQA
    "qk_norm": True,                 # Whether to normalize queries and keys in GQA
    "n_kv_groups": 8,                # Key-Value groups for grouped-query attention
    "rope_base": 1_000_000.0,        # The base in RoPE's "theta"
    "dtype": torch.bfloat16,         # Lower-precision dtype to reduce memory usage
}

# 1.7 billion parameters
QWEN3_CONFIG_1_7B = {
    "vocab_size": 151_936,
    "context_length": 40_960,
    "emb_dim": 2048,                 # 2x larger than above
    "n_heads": 16,
    "n_layers": 28,
    "hidden_dim": 6144,              # 2x larger than above
    "head_dim": 128,
    "qk_norm": True,
    "n_kv_groups": 8,
    "rope_base": 1_000_000.0,
    "dtype": torch.bfloat16,
}

# 4 billion parameters
QWEN3_CONFIG_4B = {
    "vocab_size": 151_936,
    "context_length": 40_960,
    "emb_dim": 2560,                 # 25% larger than above
    "n_heads": 32,                   # 2x larger than above
    "n_layers": 36,                  # 29% larger than above
    "hidden_dim": 9728,              # ~3x larger than above
    "head_dim": 128,
    "qk_norm": True,
    "n_kv_groups": 8,
    "rope_base": 1_000_000.0,
    "dtype": torch.bfloat16,
}

# 8 billion parameters
QWEN3_CONFIG_8B = {
    "vocab_size": 151_936,
    "context_length": 40_960,
    "emb_dim": 4096,                 # 60% larger than above
    "n_heads": 32,
    "n_layers": 36,
    "hidden_dim": 12288,             # 26% larger than above
    "head_dim": 128,
    "qk_norm": True,
    "n_kv_groups": 8,
    "rope_base": 1_000_000.0,
    "dtype": torch.bfloat16,
}

# 14 billion parameters
QWEN3_CONFIG_14B = {
        "vocab_size": 151_936,
        "context_length": 40_960,
        "emb_dim": 5120,                 # 25% larger than above
        "n_heads": 40,                   # 25% larger than above
        "n_layers": 40,                  # 11% larger than above
        "hidden_dim": 17408,             # 42% larger than above
        "head_dim": 128,
        "qk_norm": True,
        "n_kv_groups": 8,
        "rope_base": 1_000_000.0,
        "dtype": torch.bfloat16,
}

QWEN3_CONFIG_32B = {
        "vocab_size": 151_936,
        "context_length": 40_960,
        "emb_dim": 5120,
        "n_heads": 64,                   # 60% larger than above
        "n_layers": 64,                  # 60% larger than above
        "hidden_dim": 25600,             # 47% larger than above
        "head_dim": 128,
        "qk_norm": True,
        "n_kv_groups": 8,
        "rope_base": 1_000_000.0,
        "dtype": torch.bfloat16,
}

# Mixture of Experts Model
QWEN3_CONFIG_30B_A3B = {
    "vocab_size": 151_936,
    "context_length": 262_144,
    "emb_dim": 2048,
    "n_heads": 32,
    "n_layers": 48,
    "head_dim": 128,
    "qk_norm": True,
    "n_kv_groups": 4,
    "rope_base": 10_000_000.0,
    "dtype": torch.bfloat16,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 768,
}


def default_qwen3_config(model_name: str) -> dict:
    """Get the default Qwen3 model config by model name."""
    if model_name.endswith("0.6B"):
        return QWEN_CONFIG_06_B
    elif model_name.endswith("1.7B"):
        return QWEN3_CONFIG_1_7B
    elif model_name.endswith("4B"):
        return QWEN3_CONFIG_4B
    elif model_name.endswith("8B"):
        return QWEN3_CONFIG_8B
    elif model_name.endswith("14B"):
        return QWEN3_CONFIG_14B
    elif model_name.endswith("32B"):
        return QWEN3_CONFIG_32B
    elif model_name.endswith("30B-A3B"):
        return QWEN3_CONFIG_30B_A3B
    else:
        raise ValueError(f"Unknown Qwen3 model name: {model_name}")



def _load_assign(left, right, tensor_name="unknown"):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch in tensor '{tensor_name}'. Left: {left.shape}, Right: {right.shape}")

    with torch.no_grad():
        if isinstance(right, torch.Tensor):
            left.copy_(right)
        else:
            left.copy_(torch.as_tensor(right, dtype=left.dtype, device=left.device))

    return left

def load_tok_embedding(tok_emb, params):
    _load_assign(tok_emb.weight, params["model.embed_tokens.weight"], "model.embed_tokens.weight")

def load_attention(att, l, params, att_range=(None, None), kv_range=(None, None)):
    # Attention weights (Q, K, V, Output projections)
    att_start, att_end = att_range
    kv_start, kv_end = kv_range

    full_q = params[f"model.layers.{l}.self_attn.q_proj.weight"]
    q = full_q
    if att_start is not None and att_end is not None:
        q = full_q[att_start:att_end]
    _load_assign(
        att.W_query.weight,
        q,
        f"model.layers.{l}.self_attn.q_proj.weight"
    )

    full_k = params[f"model.layers.{l}.self_attn.k_proj.weight"]
    k = full_k
    if kv_start is not None and kv_end is not None:
        k = full_k[kv_start:kv_end]
    _load_assign(
        att.W_key.weight,
        k,
        f"model.layers.{l}.self_attn.k_proj.weight"
    )

    full_v = params[f"model.layers.{l}.self_attn.v_proj.weight"]
    v = full_v
    if kv_start is not None and kv_end is not None:
        v = full_v[kv_start:kv_end]
    _load_assign(
        att.W_value.weight,
        v,
        f"model.layers.{l}.self_attn.v_proj.weight"
    )

    full_o = params[f"model.layers.{l}.self_attn.o_proj.weight"]
    o = full_o
    if att_start is not None and att_end is not None:
        o = full_o[:, att_start:att_end]
    _load_assign(
        att.out_proj.weight,
        o,
        f"model.layers.{l}.self_attn.o_proj.weight"
    )

    # QK norms
    if hasattr(att, "q_norm") and att.q_norm is not None:
        att.q_norm.scale = _load_assign(
            att.q_norm.scale,
            params[f"model.layers.{l}.self_attn.q_norm.weight"],
            f"model.layers.{l}.self_attn.q_norm.weight"
        )
    if hasattr(att, "k_norm") and att.k_norm is not None:
        att.k_norm.scale = _load_assign(
            att.k_norm.scale,
            params[f"model.layers.{l}.self_attn.k_norm.weight"],
            f"model.layers.{l}.self_attn.k_norm.weight"
        )

def load_experts(block, l, params, param_config):
    # Load router (gating) weights
    block.ff.gate.weight = _load_assign(
        block.ff.gate.weight,
        params[f"model.layers.{l}.mlp.gate.weight"],
        f"model.layers.{l}.mlp.gate.weight"
    )
    # Load expert weights
    for e in range(param_config["num_experts"]):
        expert_prefix = f"model.layers.{l}.mlp.experts.{e}"
        ffn_expert_map = {
            "fc1": "gate_proj",
            "fc2": "up_proj",
            "fc3": "down_proj",
        }
        for layer_name, hf_name in ffn_expert_map.items():
            param_name = f"{expert_prefix}.{hf_name}.weight"
            _load_assign(getattr(block.ff, layer_name)[e].weight, params[param_name], param_name)

def load_feedforward(block, l, params, range=(None, None)):
    # Feedforward weights

    full_fc1 = params[f"model.layers.{l}.mlp.gate_proj.weight"]
    full_fc2 = params[f"model.layers.{l}.mlp.up_proj.weight"]
    full_fc3 = params[f"model.layers.{l}.mlp.down_proj.weight"]

    fc1 = full_fc1
    fc2 = full_fc2
    fc3 = full_fc3
    start, end = range
    if start is not None and end is not None:
        fc1 = full_fc1[start:end, :]
        fc2 = full_fc2[start:end, :]
        fc3 = full_fc3[:, start:end]

    _load_assign(
        block.ff.fc1.weight,
        fc1,
        f"model.layers.{l}.mlp.gate_proj.weight"
    )

    _load_assign(
        block.ff.fc2.weight,
        fc2,
        f"model.layers.{l}.mlp.up_proj.weight"
    )

    _load_assign(
        block.ff.fc3.weight,
        fc3,
        f"model.layers.{l}.mlp.down_proj.weight"
    )

def load_block_feedforward(block, l, params, param_config, range=(None, None)):
    if param_config.get("num_experts", 0) > 0:
        load_experts(block, l, params, param_config)
    else:
        load_feedforward(block, l, params, range=range) 

def load_block(block, l, params, param_config, att_range=(None, None), kv_range=(None, None), ffn_range=(None, None)):
    # Attention weights
    load_attention(block.att, l, params, att_range=att_range, kv_range=kv_range)

    # Attention layernorm
    block.norm1.scale = _load_assign(
        block.norm1.scale,
        params[f"model.layers.{l}.input_layernorm.weight"],
        f"model.layers.{l}.input_layernorm.weight"
    )

    load_block_feedforward(block, l, params, param_config, range=ffn_range)

    block.norm2.scale = _load_assign(
        block.norm2.scale,
        params[f"model.layers.{l}.post_attention_layernorm.weight"],
        f"model.layers.{l}.post_attention_layernorm.weight"
    )

def load_final_norm_and_head(model, params, param_config, range=(None, None)):
    # Final normalization
    model.final_norm.scale = _load_assign(
        model.final_norm.scale,
        params["model.norm.weight"],
        "model.norm.weight"
    )

    # Output head
    if "lm_head.weight" in params:
        full_lm = params["lm_head.weight"]
        lm = full_lm
        if range[0] is not None and range[1] is not None:
            lm = full_lm[range[0]:range[1], :]
        model.out_head.weight = _load_assign(
            model.out_head.weight,
            lm,
            "lm_head.weight"
        )
    else:
        full_tok_weight = params["model.embed_tokens.weight"]
        tok_weight = full_tok_weight
        if range[0] is not None and range[1] is not None:
            tok_weight = full_tok_weight[range[0]:range[1], :]
        _load_assign(
            model.out_head.weight,
            tok_weight,
            "model.embed_tokens.weight"
        )

def load_qwen3(model, params, param_config, 
              att_range=(None, None), 
              kv_range=(None, None), 
              ffn_range=(None, None), 
              vocab_range=(None, None)):

    # Token embedding
    load_tok_embedding(model.tok_emb, params)

    # Transformer blocks
    for l in range(param_config["n_layers"]):
        load_block(model.trf_blocks[l], l, params, param_config, 
                   att_range=att_range, 
                   kv_range=kv_range, 
                   ffn_range=ffn_range)

    # Final normalization and output head
    load_final_norm_and_head(model, params, param_config, range=vocab_range)


def create_mask(num_tokens, pad_mask=None, past_key_values=None, device=None):
    # create causal mask based on pad_mask if provided
    history_len = 0 if past_key_values is None else past_key_values.size(4)
    full_len = history_len + num_tokens
    batch_size = 1 if pad_mask is None else pad_mask.size(0)
    final_mask = torch.zeros((batch_size, num_tokens, full_len), device=device, dtype=torch.bool)

    if num_tokens > 1:
        causal_mask = torch.triu(
            torch.ones((batch_size, num_tokens, num_tokens), device=device, dtype=torch.bool),
            diagonal=1,
        )
        if history_len > 0:
            final_mask[:, -num_tokens:, -num_tokens:] = causal_mask
        else:
            final_mask = causal_mask
    
    if pad_mask is not None:
        final_mask = final_mask | pad_mask.unsqueeze(1)

    # final_mask (True is masked)
    # ===============================================
    # without cache (num_tokens = 8, history_len = 0):
    #   pad_mask (len=5): 0 0 0 0 0 1 1 1
    #   pad_mask.unsqueeze(1):
    #     0 0 0 0 0 1 1 1
    #     ...
    #     0 0 0 0 0 1 1 1
    #
    #   causal_mask:
    #     0 1 1 1 1 1 1 1
    #     0 0 1 1 1 1 1 1
    #     0 0 0 1 1 1 1 1
    #     0 0 0 0 1 1 1 1
    #     0 0 0 0 0 1 1 1
    #     0 0 0 0 0 0 1 1
    #     0 0 0 0 0 0 0 1
    #     0 0 0 0 0 0 0 0
    #
    #   final_mask = causal_mask | pad_mask.unsqueeze(1):
    #     j:  0 1 2 3 4 5 6 7
    #  i
    #     0:  0 1 1 1 1 1 1 1
    #     1:  0 0 1 1 1 1 1 1
    #     2:  0 0 0 1 1 1 1 1
    #     3:  0 0 0 0 1 1 1 1
    #     4:  0 0 0 0 0 1 1 1
    #     5:  0 0 0 0 0 1 1 1
    #     6:  0 0 0 0 0 1 1 1
    #     7:  0 0 0 0 0 1 1 1
    # ===============================================
    # with cache (num_tokens = 1, history_len = 7):
    #   pad_mask (len=5): 0 0 0 0 1 1 1 0
    #   causal_mask: (not used, num_tokens=1)
    #
    #   final_mask = pad_mask.unsqueeze(1):
    #     j:  0 1 2 3 4 5 6 7
    #  i
    #     0:  0 0 0 0 1 1 1 0
    # ==============================================
    # with cache (batch_size=2, num_tokens=2, history_len=6):
    #   Item 0: seq_len=8 (full history)
    #   Item 1: seq_len=5 (history=3, new=2, padding=3 in middle)
    #
    #   pad_mask (2, 8):
    #     Item 0: 0 0 0 0 0 0 0 0
    #     Item 1: 0 0 0 1 1 1 0 0  (indices 3,4,5 masked)
    #
    #   causal_mask (2, 2, 2) - applied to last 2x2 of final_mask:
    #     0 1
    #     0 0
    #
    #   final_mask (2, 2, 8):
    #     Item 0:
    #       j:  0 1 2 3 4 5 6 7
    #    i (new)
    #       0:  0 0 0 0 0 0 0 1  (attends to 0..6)
    #       1:  0 0 0 0 0 0 0 0  (attends to 0..7)
    #
    #     Item 1:
    #       j:  0 1 2 3 4 5 6 7
    #    i (new)
    #       0:  0 0 0 1 1 1 0 1  (attends to 0,1,2,6)
    #       1:  0 0 0 1 1 1 0 0  (attends to 0,1,2,6,7)

    return final_mask
