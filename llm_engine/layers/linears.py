
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc2 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc3 = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], dtype=cfg["dtype"], bias=False)

    def forward(self, x):
        x_fc1 = self.fc1(x)
        x_fc2 = self.fc2(x)
        x = nn.functional.silu(x_fc1) * x_fc2
        return self.fc3(x)


class MoEFeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_experts_per_tok = cfg["num_experts_per_tok"]
        self.num_experts = cfg["num_experts"]
        self.emb_dim = cfg["emb_dim"]
        self.gate = nn.Linear(cfg["emb_dim"], cfg["num_experts"], bias=False, dtype=cfg["dtype"])

        self.fc1 = nn.ModuleList([nn.Linear(cfg["emb_dim"], cfg["moe_intermediate_size"], bias=False, dtype=cfg["dtype"])
                                  for _ in range(cfg["num_experts"])])
        self.fc2 = nn.ModuleList([nn.Linear(cfg["emb_dim"], cfg["moe_intermediate_size"], bias=False, dtype=cfg["dtype"])
                                  for _ in range(cfg["num_experts"])])
        self.fc3 = nn.ModuleList([nn.Linear(cfg["moe_intermediate_size"], cfg["emb_dim"], bias=False, dtype=cfg["dtype"])
                                  for _ in range(cfg["num_experts"])])

    def forward(self, x):
        # Visualization of MoE Routing (Top-K=2, NumExperts=4):
        # Input x: [B, S, D]
        #
        # 1. Gating (Router):
        #    scores = x @ gate_weight -> [B, S, 4]
        #    For a single token t: [s0, s1, s2, s3]
        #
        # 2. Top-K Selection (k=2):
        #    Select top 2 scores.
        #    Indices: [idx1, idx2] (e.g., Expert 1 and Expert 3)
        #    Scores:  [s1, s3]
        #    Probs:   Softmax([s1, s3]) -> [p1, p3]
        #
        # 3. Expert Computation (Sparse):
        #    We iterate over unique experts required by the batch.
        #    
        #    Expert 1 processes token t:
        #      out1 = Expert1(t)
        #
        #    Expert 3 processes token t:
        #      out3 = Expert3(t)
        #
        # 4. Weighted Combination:
        #    out_t = (out1 * p1) + (out3 * p3)
        #
        # Output: [B, S, D]

        scores = self.gate(x)  # (b, seq_len, num_experts)
        topk_scores, topk_indices = torch.topk(scores, self.num_experts_per_tok, dim=-1)
        topk_probs = torch.softmax(topk_scores, dim=-1)

        batch, seq_len, _ = x.shape
        x_flat = x.reshape(batch * seq_len, -1)
        out_flat = torch.zeros(batch * seq_len, self.emb_dim, device=x.device, dtype=x.dtype)

        topk_indices_flat = topk_indices.reshape(-1, self.num_experts_per_tok)
        topk_probs_flat = topk_probs.reshape(-1, self.num_experts_per_tok)

        unique_experts = torch.unique(topk_indices_flat)

        for expert_id_tensor in unique_experts:
            expert_id = int(expert_id_tensor.item())
            mask = topk_indices_flat == expert_id
            if not mask.any():
                continue

            token_mask = mask.any(dim=-1)
            selected_idx = token_mask.nonzero(as_tuple=False).squeeze(-1)
            if selected_idx.numel() == 0:
                continue

            expert_input = x_flat.index_select(0, selected_idx)
            hidden = torch.nn.functional.silu(self.fc1[expert_id](expert_input)) * self.fc2[expert_id](expert_input)
            expert_out = self.fc3[expert_id](hidden)

            mask_selected = mask[selected_idx]
            slot_indices = mask_selected.int().argmax(dim=-1, keepdim=True)
            selected_probs = torch.gather(topk_probs_flat.index_select(0, selected_idx), dim=-1, index=slot_indices).squeeze(-1)

            out_flat.index_add_(0, selected_idx, expert_out * selected_probs.unsqueeze(-1))

        return out_flat.reshape(batch, seq_len, self.emb_dim)


def _get_tp_group(process_group=None):
    """
    Resolve the process group used for tensor parallel.

    If no group is provided and distributed is initialized, use the default
    WORLD group; otherwise, return None (meaning world_size == 1).
    """
    if process_group is not None:
        return process_group
    if dist.is_available() and dist.is_initialized():
        return dist.group.WORLD
    return None


class ColumnParallelLinear(nn.Module):
    """
    Linear layer sharded on the output (column) dimension.

    Each rank holds a slice of the output features. Optionally gathers
    the outputs across ranks.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        gather_output: bool = False,
        process_group=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gather_output = gather_output

        self.process_group = _get_tp_group(process_group)
        if self.process_group is not None:
            world_size = dist.get_world_size(self.process_group)
            rank = dist.get_rank(self.process_group)
        else:
            world_size = 1
            rank = 0

        assert (
            out_features % world_size == 0
        ), f"out_features={out_features} must be divisible by world_size={world_size} for ColumnParallelLinear."

        self.world_size = world_size
        self.rank = rank
        self.out_per_rank = out_features // world_size

        self.weight = nn.Parameter(
            torch.empty(self.out_per_rank, in_features, dtype=dtype)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_per_rank, dtype=dtype))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [..., in_features]
        Returns:
            If gather_output: [..., out_features]
            else:            [..., out_features/world_size]
        """
        local_out = F.linear(x, self.weight, self.bias)

        if self.world_size == 1 or not self.gather_output:
            return local_out

        # Gather outputs along the last dimension from all ranks.
        outputs = [torch.empty_like(local_out) for _ in range(self.world_size)]
        dist.all_gather(outputs, local_out, group=self.process_group)
        return torch.cat(outputs, dim=-1)


class RowParallelLinear(nn.Module):
    """
    Linear layer sharded on the input (row) dimension.

    Each rank holds a slice of the input features. Inputs are assumed
    to be full-sized; this module internally selects the local slice
    and all-reduces the partial outputs across ranks.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        process_group=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.process_group = _get_tp_group(process_group)
        if self.process_group is not None:
            world_size = dist.get_world_size(self.process_group)
            rank = dist.get_rank(self.process_group)
        else:
            world_size = 1
            rank = 0

        assert (
            in_features % world_size == 0
        ), f"in_features={in_features} must be divisible by world_size={world_size} for RowParallelLinear."

        self.world_size = world_size
        self.rank = rank
        self.in_per_rank = in_features // world_size
        self.in_start = self.rank * self.in_per_rank
        self.in_end = self.in_start + self.in_per_rank

        self.weight = nn.Parameter(
            torch.empty(out_features, self.in_per_rank, dtype=dtype)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [..., in_features]
        Returns:
            [..., out_features]
        """
        # In the TP feed-forward we already operate on sharded inputs:
        # the last dimension of `x` is expected to be `in_per_rank`.
        if self.world_size == 1:
            return F.linear(x, self.weight, self.bias)

        if x.size(-1) != self.in_per_rank:
            raise RuntimeError(
                f"RowParallelLinear expected local input dim {self.in_per_rank}, "
                f"but got {x.size(-1)}. Make sure inputs are sharded consistently."
            )

        x_local = x
        out = F.linear(x_local, self.weight, self.bias)

        # Sum partial outputs from all ranks.
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.process_group)
        return out
