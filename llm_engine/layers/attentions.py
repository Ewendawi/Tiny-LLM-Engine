import torch
import torch.nn as nn

from llm_engine.layers.norms import RMSNorm
from llm_engine.utils.rope import apply_rope
from llm_engine.layers.linears import ColumnParallelLinear, RowParallelLinear


class GroupedQueryAttention(nn.Module):
    def __init__(
        self, d_in, num_heads, num_kv_groups, head_dim=None, qk_norm=False, dtype=None
    ):
        super().__init__()
        assert num_heads % num_kv_groups == 0, "num_heads must be divisible by num_kv_groups"

        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups

        if head_dim is None:
            assert d_in % num_heads == 0, "`d_in` must be divisible by `num_heads` if `head_dim` is not set"
            head_dim = d_in // num_heads

        self.head_dim = head_dim
        self.d_out = num_heads * head_dim

        self.W_query = nn.Linear(d_in, self.d_out, bias=False, dtype=dtype)
        self.W_key = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
        self.W_value = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)

        self.out_proj = nn.Linear(self.d_out, d_in, bias=False, dtype=dtype)

        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)
            self.k_norm = RMSNorm(head_dim, eps=1e-6)
        else:
            self.q_norm = self.k_norm = None

    def forward(
        self,
        x,
        mask,
        cos,
        sin,
        past_key_value=None, 
        position_offsets:torch.Tensor = None,  # batch of ints
    ):
        # x: [B, T, D]
        # mask: [B, T_q, T_k]
        b, num_tokens, _ = x.shape

        # Apply projections
        queries = self.W_query(x)  # (b, num_tokens, num_heads * head_dim)
        keys = self.W_key(x)       # (b, num_tokens, num_kv_groups * head_dim)
        values = self.W_value(x)   # (b, num_tokens, num_kv_groups * head_dim)

        # Reshape
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys = keys.view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)

        # Optional normalization
        if self.q_norm:
            queries = self.q_norm(queries)
        if self.k_norm:
            keys = self.k_norm(keys)

        # Apply RoPE with optional position offset
        queries = apply_rope(queries, cos, sin, offsets=position_offsets)
        keys = apply_rope(keys, cos, sin, offsets=position_offsets)

        # Concatenate past key/values if provided
        if past_key_value is not None:
            # past_key_value: (batch_size, 2, num_kv_groups, past_len, head_dim)
            past_k, past_v = past_key_value[:, 0], past_key_value[:, 1]
            # past_k, past_v: (batch_size, num_kv_groups, past_len, head_dim)
            keys = torch.cat([past_k, keys], dim=2)
            values = torch.cat([past_v, values], dim=2)

        # Expand K and V to match number of heads for attention computation
        attn_keys = keys.repeat_interleave(self.group_size, dim=1)
        attn_values = values.repeat_interleave(self.group_size, dim=1)

        # Attention
        attn_scores = queries @ attn_keys.transpose(2, 3)
        if mask is not None:
            # mask: [B, T_q, T_k] -> broadcast to [B, H, T_q, T_k]
            attn_scores = attn_scores.masked_fill(mask.unsqueeze(1), -torch.inf)
        attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)

        context = (attn_weights @ attn_values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        out = self.out_proj(context)

        return out, (keys, values)


class TPGroupedQueryAttention(nn.Module):
    """
    Tensor-parallel grouped-query attention.

    - Q, K, V: ColumnParallelLinear (sharded on heads / kv groups)
    - Output projection: RowParallelLinear (sharded on input, all-reduced)
    """

    def __init__(
        self, d_in, num_heads, num_kv_groups, head_dim=None, qk_norm=False, dtype=None, process_group=None,
    ):
        super().__init__()
        assert num_heads % num_kv_groups == 0, "num_heads must be divisible by num_kv_groups"

        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups

        if head_dim is None:
            assert d_in % num_heads == 0, "`d_in` must be divisible by `num_heads` if `head_dim` is not set"
            head_dim = d_in // num_heads

        self.head_dim = head_dim
        self.d_out = num_heads * head_dim

        # Column-parallel projections; outputs are sharded across ranks.
        self.W_query = ColumnParallelLinear(
            d_in,
            self.d_out,
            bias=False,
            gather_output=False,
            dtype=dtype,
            process_group=process_group,
        )
        self.W_key = ColumnParallelLinear(
            d_in,
            num_kv_groups * head_dim,
            bias=False,
            gather_output=False,
            dtype=dtype,
            process_group=process_group,
        )
        self.W_value = ColumnParallelLinear(
            d_in,
            num_kv_groups * head_dim,
            bias=False,
            gather_output=False,
            dtype=dtype,
            process_group=process_group,
        )

        # Row-parallel output projection; expects sharded input.
        self.out_proj = RowParallelLinear(
            self.d_out,
            d_in,
            bias=False,
            dtype=dtype,
            process_group=process_group,
        )

        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)
            self.k_norm = RMSNorm(head_dim, eps=1e-6)
        else:
            self.q_norm = self.k_norm = None

    def forward(
        self,
        x,
        mask,
        cos,
        sin,
        past_key_value=None,
        position_offsets:torch.Tensor = None,  # batch of ints
    ):
        """
        x: [B, T, D]
        past_key_value: (keys, values) where each is [num_kv_groups, past_len, head_dim]
        Returns:
          out: [B, T, D] (full D after TP all-reduce)
          present_kv: (keys, values) with local kv groups per rank.
        """
        # Visualization of Tensor Parallelism (TP=2, H=4, KV=2):
        # Input x: [B, T, D] (replicated)
        #
        # Projections (ColumnParallel):
        #   W_q split as [W_q_a | W_q_b] (heads 0,1 on rank 0; 2,3 on rank 1)
        #   W_k split as [W_k_a | W_k_b] (kv group 0 on rank 0; 1 on rank 1)
        #   W_v split as [W_v_a | W_v_b]
        #
        #   Rank 0:
        #     q_local = x @ W_q_a -> [B, T, 2*Hd]
        #     k_local = x @ W_k_a -> [B, T, 1*Hd]
        #     v_local = x @ W_v_a -> [B, T, 1*Hd]
        #
        #   Rank 1:
        #     q_local = x @ W_q_b -> [B, T, 2*Hd]
        #     k_local = x @ W_k_b -> [B, T, 1*Hd]
        #     v_local = x @ W_v_b -> [B, T, 1*Hd]
        #
        # Local Attention:
        #   Each rank computes attention for its own heads independently.
        #   Rank 0 computes context for heads 0,1.
        #   Rank 1 computes context for heads 2,3.
        #   context_local: [B, T, 2*Hd]
        #
        # Output Projection (RowParallel):
        #   W_out split as [W_out_a]
        #                  [W_out_b]
        #
        #   Rank 0: y_a = context_local_0 @ W_out_a -> [B, T, D] (partial)
        #   Rank 1: y_b = context_local_1 @ W_out_b -> [B, T, D] (partial)
        #
        # AllReduce (Sum):
        #   out = y_a + y_b -> [B, T, D] (replicated)

        b, num_tokens, _ = x.shape

        # Projections (sharded on heads / kv groups).
        queries = self.W_query(x)  # [B, T, d_out_local]
        keys = self.W_key(x)       # [B, T, kv_local * head_dim]
        values = self.W_value(x)   # [B, T, kv_local * head_dim]

        # Derive local head / kv-group counts from sharded dimensions.
        world_size = self.W_query.world_size
        local_num_heads = self.num_heads // world_size
        local_num_kv_groups = self.num_kv_groups // world_size

        # Cheap sanity checks to ensure shards and configuration agree.
        assert local_num_heads * self.head_dim == queries.size(-1)
        assert local_num_kv_groups * self.head_dim == keys.size(-1)

        # Reshape to [B, H_local, T, Hd] and [B, G_kv_local, T, Hd].
        queries = queries.view(b, num_tokens, local_num_heads, self.head_dim).transpose(1, 2)
        keys = keys.view(b, num_tokens, local_num_kv_groups, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, local_num_kv_groups, self.head_dim).transpose(1, 2)

        # Optional normalization
        if self.q_norm:
            queries = self.q_norm(queries)
        if self.k_norm:
            keys = self.k_norm(keys)

        # Apply RoPE with optional position offset
        queries = apply_rope(queries, cos, sin, offsets=position_offsets)
        keys = apply_rope(keys, cos, sin, offsets=position_offsets)

        if past_key_value is not None:
            past_k, past_v = past_key_value[:, 0], past_key_value[:, 1]
            keys = torch.cat([past_k, keys], dim=2)
            values = torch.cat([past_v, values], dim=2)

        # Expand K/V to match number of heads for attention computation.
        attn_keys = keys.repeat_interleave(self.group_size, dim=1)
        attn_values = values.repeat_interleave(self.group_size, dim=1)

        # Attention
        attn_scores = queries @ attn_keys.transpose(2, 3)
        if mask is not None:
            # mask: [B, T_q, T_k] -> broadcast to [B, H_local, T_q, T_k]
            attn_scores = attn_scores.masked_fill(
                mask.unsqueeze(1), -torch.inf
            )
        
        # calcuate attention weights per head
        attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)

        # Aggregate context per local shard of heads, then project out with TP.
        context = (attn_weights @ attn_values).transpose(1, 2).reshape(
            b, num_tokens, -1
        )  # [B, T, d_out_local]
        out = self.out_proj(context)  # [B, T, D] after RowParallel all-reduce

        return out, (keys, values)
