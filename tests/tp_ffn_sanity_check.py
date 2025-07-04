import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from llm_engine.layers.linears import ColumnParallelLinear, RowParallelLinear


WORLD_SIZE = 2


def init_dist(rank: int, world_size: int) -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29510")
    dist.init_process_group(
        backend="gloo",  # CPU 上用 gloo
        rank=rank,
        world_size=world_size,
    )


def run_worker(rank: int, world_size: int) -> None:
    """
    使用随机权重验证并行 FFN 等价于非并行 FFN：
      - 非并行版本：普通三层前馈
      - 并行版本：ColumnParallelLinear + RowParallelLinear
    """
    init_dist(rank, world_size)

    torch.manual_seed(1234)

    batch_size = 2
    seq_len = 4
    emb_dim = 16
    hidden_dim = 32  # 需能被 world_size 整除

    # 构造输入和“全量”权重
    x = torch.randn(batch_size, seq_len, emb_dim)
    W1 = torch.randn(hidden_dim, emb_dim)
    W2 = torch.randn(hidden_dim, emb_dim)
    W3 = torch.randn(emb_dim, hidden_dim)

    # 标准（非并行）FFN： y = W3^T (silu(W1 x) * (W2 x))
    def dense_ffn(x_in: torch.Tensor) -> torch.Tensor:
        x1 = torch.nn.functional.linear(x_in, W1)
        x2 = torch.nn.functional.linear(x_in, W2)
        h = torch.nn.functional.silu(x1) * x2
        y = torch.nn.functional.linear(h, W3)
        return y

    y_dense = dense_ffn(x)

    # 并行版本：按照 Qwen3TPModel 中 TPFeedForward 的切分方式构造
    world_size = dist.get_world_size()
    rank = dist.get_rank()

    assert hidden_dim % world_size == 0
    local_hidden = hidden_dim // world_size
    hidden_start = rank * local_hidden
    hidden_end = hidden_start + local_hidden

    fc1 = ColumnParallelLinear(
        emb_dim,
        hidden_dim,
        bias=False,
        gather_output=False,  # 按 hidden 维切分
        dtype=torch.float32,
    )
    fc2 = ColumnParallelLinear(
        emb_dim,
        hidden_dim,
        bias=False,
        gather_output=False,
        dtype=torch.float32,
    )
    fc3 = RowParallelLinear(
        hidden_dim,
        emb_dim,
        bias=False,
        dtype=torch.float32,
    )

    # 将全量权重切成各 rank 的局部 shard
    with torch.no_grad():
        fc1.weight.copy_(W1[hidden_start:hidden_end, :])
        fc2.weight.copy_(W2[hidden_start:hidden_end, :])
        fc3.weight.copy_(W3[:, hidden_start:hidden_end])

    def tp_ffn(x_in: torch.Tensor) -> torch.Tensor:
        x1 = fc1(x_in)
        x2 = fc2(x_in)
        h = torch.nn.functional.silu(x1) * x2
        y = fc3(h)
        return y

    y_tp = tp_ffn(x)

    # 由于并行版本会通过 all_reduce / all_gather 改变加法顺序，
    # float32 下会有轻微数值误差，这里放宽到 1e-4 并在所有 rank 上取全局最大值。
    local_max_diff = (y_tp - y_dense).abs().max()
    max_diff_tensor = local_max_diff.detach().clone()
    dist.all_reduce(max_diff_tensor, op=dist.ReduceOp.MAX)
    global_max_diff = max_diff_tensor.item()

    if rank == 0:
        print(f"[TP FFN sanity] world_size={world_size}")
        print(f"max |dense - tp| = {global_max_diff:.6e}")

    assert global_max_diff < 1e-4, f"TP FFN mismatch, max diff = {global_max_diff}"

    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    mp.spawn(run_worker, args=(WORLD_SIZE,), nprocs=WORLD_SIZE, join=True)


if __name__ == "__main__":
    main()
