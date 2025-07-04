# sampling.py
from typing import List 
import torch
from llm_engine.utils.session import SamplingParams



def sample_logits(
    logits: torch.Tensor,  # [B, vocab_size] or [B, seq_len, vocab_size]
    params: List[SamplingParams] # [SamplingParams]
) -> List[List[int]]: # [B, seq_len]

    if logits.dim() == 3:
        B, T, V = logits.shape
        is_token_level = True
        logits = logits.reshape(-1, V)
    else:
        B, V = logits.shape
        T = 1
        is_token_level = False

    device = logits.device
    dtype = logits.dtype

    # Extract params
    p_temps = [max(p.temperature, 1e-6) for p in params]
    p_top_ks = [p.top_k for p in params]
    p_top_ps = [p.top_p if p.top_p is not None else 1.0 for p in params]

    temps = torch.tensor(p_temps, device=device, dtype=dtype)
    top_ks = torch.tensor(p_top_ks, device=device, dtype=torch.long)
    top_ps = torch.tensor(p_top_ps, device=device, dtype=dtype)

    if is_token_level:
        # Expand [B] -> [B, T] -> [B*T]
        temps = temps.unsqueeze(1).expand(B, T).reshape(-1)
        top_ks = top_ks.unsqueeze(1).expand(B, T).reshape(-1)
        top_ps = top_ps.unsqueeze(1).expand(B, T).reshape(-1)

    # Apply temperature
    logits = logits / temps.unsqueeze(1)
    probs = torch.softmax(logits, dim=-1)

    # Handle Top-K
    # -1 or 0 means disabled -> V
    top_ks = torch.where(top_ks <= 0, torch.tensor(V, device=device), top_ks)
    top_ks = torch.clamp(top_ks, max=V)
    
    max_k = int(top_ks.max().item())
    
    # Get top-k
    # topk returns sorted values
    topk_vals, topk_inds = torch.topk(probs, k=max_k, dim=-1)
    
    # Mask out values beyond each row's top_k
    k_range = torch.arange(max_k, device=device).unsqueeze(0) # [1, max_k]
    mask_k = k_range < top_ks.unsqueeze(1)
    topk_vals[~mask_k] = 0.0
    
    # Normalize
    def _normalize(p):
        p = torch.clamp(p, min=0.0)
        p[torch.isnan(p)] = 0.0
        p[torch.isinf(p)] = 0.0
        s = p.sum(dim=-1, keepdim=True)
        uniform = torch.ones_like(p) / p.size(-1)
        # If sum is valid and > 0, normalize. Else uniform.
        valid = (s > 0) & torch.isfinite(s)
        return torch.where(valid, p / s, uniform)

    topk_vals = _normalize(topk_vals)
    
    # Handle Top-P
    # topk_vals are sorted
    cum_probs = torch.cumsum(topk_vals, dim=-1)
    mask_p = cum_probs <= top_ps.unsqueeze(1)
    # Ensure at least one
    mask_p[:, 0] = True
    
    topk_vals[~mask_p] = 0.0
    topk_vals = _normalize(topk_vals)
    
    # Sample
    sampled_idx_in_topk = torch.multinomial(topk_vals, num_samples=1)
    final_ids = torch.gather(topk_inds, 1, sampled_idx_in_topk).squeeze(1)
    
    if is_token_level:
        final_ids = final_ids.reshape(B, T)

    # final_return = list(torch.unbind(final_ids, dim=0))
    
    # return final_return

    return final_ids.tolist()


def _safe_normalize_probs(probs: torch.Tensor) -> torch.Tensor:
    """
    Normalize a probability vector robustly:
    - clamp negatives
    - zero-out NaN/inf
    - if sum <= 0, fall back to uniform.
    """
    probs = torch.clamp(probs, min=0.0)
    probs[torch.isnan(probs)] = 0.0
    probs[torch.isinf(probs)] = 0.0

    total = probs.sum()
    if not torch.isfinite(total) or total <= 0:
        # Fall back to uniform distribution to avoid RuntimeError in multinomial.
        probs = torch.ones_like(probs) / probs.numel()
        return probs

    return probs / total


def _sample_logits(
    logits: torch.Tensor,  # [B, vocab_size]
    params: List[SamplingParams] # [SamplingParams]
) -> List[int]:

    temperatures = torch.tensor(
        [max(p.temperature, 1e-6) for p in params],
        device=logits.device,
        dtype=logits.dtype,
    )
    logits = logits / temperatures.unsqueeze(1)

    # temperature = max(params.temperature, 1e-6)
    # logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)

    # TODO: optimize batch sampling
    def _get_token_id_for_single_example(probs: torch.Tensor, params: SamplingParams) -> int:
        # top-k
        if params.top_k > 0 and params.top_k < probs.size(-1):
            topk_vals, topk_idx = torch.topk(probs, params.top_k)
            filtered = torch.zeros_like(probs)
            filtered[topk_idx] = topk_vals
            probs = _safe_normalize_probs(filtered)
        else:
            probs = _safe_normalize_probs(probs)

        # top-p
        if params.top_p is not None and params.top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=-1)
            mask = cum <= params.top_p
            if mask.numel() > 0:
                mask[0] = True
            filtered = torch.zeros_like(probs)
            filtered[sorted_idx[mask]] = sorted_probs[mask]
            probs = _safe_normalize_probs(filtered)

        token_id = torch.multinomial(probs, num_samples=1)
        return int(token_id.item())

    sampled_ids = []
    for i in range(logits.size(0)):
        probs_i = probs[i]
        params_i = params[i]
        token_id = _get_token_id_for_single_example(probs_i, params_i)
        sampled_ids.append(token_id)

    return sampled_ids
