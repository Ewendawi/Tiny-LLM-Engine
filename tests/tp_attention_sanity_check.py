import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from llm_engine.layers.attentions import GroupedQueryAttention, TPGroupedQueryAttention
from llm_engine.utils.rope import compute_rope_params


WORLD_SIZE = 2


def _check_attention_single_process() -> None:
    """
    world_size=1 检查：
      - 构造 GroupedQueryAttention 和 TPGroupedQueryAttention
      - 同步权重（Q/K/V/out_proj 以及可选的 qk_norm）
      - 在相同输入、mask、RoPE 参数下比较输出和 KV cache
    """
    torch.manual_seed(0)

    batch_size = 2
    seq_len = 16
    past_len = 8

    emb_dim = 64
    num_heads = 8
    head_dim = 8  # emb_dim = num_heads * head_dim
    num_kv_groups = 4
    qk_norm = True

    dense_att = GroupedQueryAttention(
        d_in=emb_dim,
        num_heads=num_heads,
        num_kv_groups=num_kv_groups,
        head_dim=head_dim,
        qk_norm=qk_norm,
        dtype=torch.float32,
    )
    tp_att = TPGroupedQueryAttention(
        d_in=emb_dim,
        num_heads=num_heads,
        num_kv_groups=num_kv_groups,
        head_dim=head_dim,
        qk_norm=qk_norm,
        dtype=torch.float32,
    )

    # 同步权重
    with torch.no_grad():
        tp_att.W_query.weight.copy_(dense_att.W_query.weight)
        tp_att.W_key.weight.copy_(dense_att.W_key.weight)
        tp_att.W_value.weight.copy_(dense_att.W_value.weight)
        tp_att.out_proj.weight.copy_(dense_att.out_proj.weight)

        if qk_norm:
            tp_att.q_norm.scale.copy_(dense_att.q_norm.scale)
            tp_att.k_norm.scale.copy_(dense_att.k_norm.scale)

    # RoPE 参数：上下文长度覆盖 past + 当前序列
    cos, sin = compute_rope_params(
        head_dim=head_dim,
        theta_base=10000,
        context_length=seq_len + past_len,
        dtype=torch.float32,
    )

    # 输入和 mask
    x = torch.randn(batch_size, seq_len, emb_dim, dtype=torch.float32)
    mask = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1
    )  # 标准 causal mask

    # 不带 KV cache 的对比
    dense_out, (dense_k, dense_v) = dense_att(
        x,
        mask,
        cos,
        sin,
        past_key_value=None,
        position_offset=0,
    )
    tp_out, (tp_k, tp_v) = tp_att(
        x,
        mask,
        cos,
        sin,
        past_key_value=None,
        position_offset=0,
    )

    out_diff = (dense_out - tp_out).abs().max().item()
    k_diff = (dense_k - tp_k).abs().max().item()
    v_diff = (dense_v - tp_v).abs().max().item()

    print(f"[TP attention sanity] (single) no-cache out max diff = {out_diff:.6e}")
    print(f"[TP attention sanity] (single) no-cache K   max diff = {k_diff:.6e}")
    print(f"[TP attention sanity] (single) no-cache V   max diff = {v_diff:.6e}")

    assert out_diff < 1e-6, f"Attention output mismatch (no cache), diff={out_diff}"
    assert k_diff < 1e-6, f"K cache mismatch (no cache), diff={k_diff}"
    assert v_diff < 1e-6, f"V cache mismatch (no cache), diff={v_diff}"

    # 带 KV cache 的对比（decode 阶段不再使用 causal mask）
    past_k = torch.randn(
        batch_size,
        num_kv_groups,
        past_len,
        head_dim,
        dtype=torch.float32,
    )
    past_v = torch.randn(
        batch_size,
        num_kv_groups,
        past_len,
        head_dim,
        dtype=torch.float32,
    )

    dense_out2, (dense_k2, dense_v2) = dense_att(
        x,
        None,
        cos,
        sin,
        past_key_value=(past_k, past_v),
        position_offset=past_len,
    )
    tp_out2, (tp_k2, tp_v2) = tp_att(
        x,
        None,
        cos,
        sin,
        past_key_value=(past_k, past_v),
        position_offset=past_len,
    )

    out_diff2 = (dense_out2 - tp_out2).abs().max().item()
    k_diff2 = (dense_k2 - tp_k2).abs().max().item()
    v_diff2 = (dense_v2 - tp_v2).abs().max().item()

    print(f"[TP attention sanity] (single) with-cache out max diff = {out_diff2:.6e}")
    print(f"[TP attention sanity] (single) with-cache K   max diff = {k_diff2:.6e}")
    print(f"[TP attention sanity] (single) with-cache V   max diff = {v_diff2:.6e}")

    assert out_diff2 < 1e-6, f"Attention output mismatch (with cache), diff={out_diff2}"
    assert k_diff2 < 1e-6, f"K cache mismatch (with cache), diff={k_diff2}"
    assert v_diff2 < 1e-6, f"V cache mismatch (with cache), diff={v_diff2}"


def _init_dist(rank: int, world_size: int) -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29520")
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
    )


def _check_attention_distributed_worker(rank: int, world_size: int) -> None:
    """
    多进程 TP 检查：
      - 使用 GroupedQueryAttention 作为“全量”参考
      - 按照 TPGroupedQueryAttention 的切分方式把权重切到各 rank
      - 在各 rank 上运行 TP attention，并通过 RowParallel 的 all_reduce
        得到完整 out，比较与 dense attention 的差异
    """
    _init_dist(rank, world_size)
    torch.manual_seed(0)

    batch_size = 2
    seq_len = 16

    emb_dim = 64
    num_heads = 8
    head_dim = 8
    num_kv_groups = 4
    qk_norm = True

    att_out_dim = num_heads * head_dim
    kv_dim = num_kv_groups * head_dim

    world_size = dist.get_world_size()
    assert att_out_dim % world_size == 0, "att_out_dim must be divisible by world_size"
    assert kv_dim % world_size == 0, "kv_dim must be divisible by world_size"

    local_att = att_out_dim // world_size
    local_kv = kv_dim // world_size

    att_start = rank * local_att
    att_end = att_start + local_att
    kv_start = rank * local_kv
    kv_end = kv_start + local_kv

    # 参考 dense attention（全量权重）
    dense_att = GroupedQueryAttention(
        d_in=emb_dim,
        num_heads=num_heads,
        num_kv_groups=num_kv_groups,
        head_dim=head_dim,
        qk_norm=qk_norm,
        dtype=torch.float32,
    )
    # TP attention：内部使用 ColumnParallel / RowParallel
    tp_att = TPGroupedQueryAttention(
        d_in=emb_dim,
        num_heads=num_heads,
        num_kv_groups=num_kv_groups,
        head_dim=head_dim,
        qk_norm=qk_norm,
        dtype=torch.float32,
    )

    # 按照 Qwen3TP 的切分方式把 dense 权重切成各 rank 的 shard
    with torch.no_grad():
        full_q = dense_att.W_query.weight  # [att_out_dim, emb_dim]
        full_k = dense_att.W_key.weight    # [kv_dim, emb_dim]
        full_v = dense_att.W_value.weight  # [kv_dim, emb_dim]
        full_o = dense_att.out_proj.weight  # [emb_dim, att_out_dim]

        tp_att.W_query.weight.copy_(full_q[att_start:att_end, :])
        tp_att.W_key.weight.copy_(full_k[kv_start:kv_end, :])
        tp_att.W_value.weight.copy_(full_v[kv_start:kv_end, :])
        tp_att.out_proj.weight.copy_(full_o[:, att_start:att_end])

        if qk_norm:
            tp_att.q_norm.scale.copy_(dense_att.q_norm.scale)
            tp_att.k_norm.scale.copy_(dense_att.k_norm.scale)

    # RoPE（仅检查 prefill，无 KV cache）
    cos, sin = compute_rope_params(
        head_dim=head_dim,
        theta_base=10000,
        context_length=seq_len,
        dtype=torch.float32,
    )

    x = torch.randn(batch_size, seq_len, emb_dim, dtype=torch.float32)
    mask = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1
    )

    dense_out, _ = dense_att(
        x,
        mask,
        cos,
        sin,
        past_key_value=None,
        position_offset=0,
    )
    tp_out, _ = tp_att(
        x,
        mask,
        cos,
        sin,
        past_key_value=None,
        position_offset=0,
    )

    local_diff = (dense_out - tp_out).abs().max()
    max_diff_tensor = local_diff.detach().clone()
    dist.all_reduce(max_diff_tensor, op=dist.ReduceOp.MAX)
    global_max_diff = max_diff_tensor.item()

    if rank == 0:
        print(f"[TP attention sanity] (distributed) world_size={world_size}")
        print(f"[TP attention sanity] (distributed) no-cache out max diff = {global_max_diff:.6e}")

    assert global_max_diff < 1e-4, f"TP attention mismatch, max diff = {global_max_diff}"

    dist.barrier()
    dist.destroy_process_group()


def _check_attention_distributed() -> None:
    mp.spawn(
        _check_attention_distributed_worker,
        args=(WORLD_SIZE,),
        nprocs=WORLD_SIZE,
        join=True,
    )


def main() -> None:
    _check_attention_single_process()
    _check_attention_distributed()


if __name__ == "__main__":
    main()
