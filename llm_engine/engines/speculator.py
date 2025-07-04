from typing import List
import torch

from llm_engine.utils.session import BatchTask, Task, TaskResult
from llm_engine.engines.model_runner import ModelRunner
from llm_engine.sampling import sample_logits
from llm_engine.utils.logger import ev_logger


class Speculator:
    def __init__(
        self,
        main_runner: ModelRunner,
        draft_runner: ModelRunner,
        block_size: int = 1,
    ) -> None:
        self.main_runner = main_runner
        self.draft_runner = draft_runner
        self.block_size = max(1, int(block_size))

    def should_speculate(self, batch: BatchTask) -> bool:
        if not batch.tasks:
            return False
        # If any sample is already at or beyond its max token budget, skip speculation
        min_remaining = min(
            t.sampling.max_new_tokens - len(t.generated_ids) for t in batch.tasks
        )
        return min_remaining > 0

    def run_decode(self, batch: BatchTask) -> None:
        if self.should_speculate(batch):
            self._speculate_decode(batch)
        else:
            self.main_runner.run_decode(batch)

    def run_prefill(self, batch: BatchTask) -> None:
        # self.draft_runner.run_prefill(batch)
        self.main_runner.run_prefill(batch)

    def _clone_batch(self, batch: BatchTask) -> BatchTask:
        """Create a shallow clone of the batch for simulation (does not copy results)."""
        tasks: List[Task] = []
        for t in batch.tasks:
            tasks.append(
                Task(
                    session_id=t.session_id,
                    sampling=t.sampling,
                    prompt_ids=list(t.prompt_ids),
                    generated_ids=list(t.generated_ids),
                    generated_logits=list(t.generated_logits),
                    is_prefill=t.is_prefill,
                )
            )
        cloned = BatchTask(stage=batch.stage, is_prefill=batch.is_prefill, tasks=tasks)
        cloned.hidden_states = batch.hidden_states
        return cloned

    @torch.no_grad()
    def _speculate_decode(self, batch: BatchTask) -> None:
        if not batch.tasks:
            return
        use_cache_for_draft = self.draft_runner.kv_pool is not None
        # Respect remaining token budget in this batch.
        current_block = min(
            self.block_size,
            min(t.sampling.max_new_tokens - len(t.generated_ids) for t in batch.tasks),
        )

        if current_block <= 0:
            return

        use_cache_for_main = self.main_runner.kv_pool is not None

        # 1) Draft model Q: generate a speculative block token-by-token.
        # generate current_block tokens
        draft_batch = self._clone_batch(batch)
        for _ in range(current_block):
            self.draft_runner._run_decode(draft_batch, use_cache=use_cache_for_draft)
            for t in draft_batch.tasks:
                t.generated_ids.extend(t.result.next_tokens)
                t.generated_logits.extend(t.result.next_logits)
                t.result = None
                t.finished = False

        q_logits = draft_batch.get_logits(last_n=current_block)  # [B, block, V] 
        q_tokens_per_step = draft_batch.get_token_ids(last_n=current_block)
        q_tokens = torch.tensor(q_tokens_per_step, device=q_logits.device)  # [B, block]

        # 2) Target model P: compute true logits for the same context.
        # generate one more token to get P's logits for all tokens in the block
        draft_batch.save_last_n_logits = current_block + 1  # include k+1 for full-accept path
        self.main_runner._run_decode(draft_batch, use_cache=use_cache_for_main)
        p_logits_all = draft_batch.get_logits(last_n=current_block + 1)  # [B, block+1, V]
        draft_batch.save_last_n_logits = 1
        draft_batch.clear_results()  # clean simulation results

        # Convert to probabilities for the candidate tokens.
        q_probs = torch.softmax(q_logits, dim=-1)  # [B, block, V]
        p_probs = torch.softmax(p_logits_all[:, :current_block, :], dim=-1)

        # 3) Rejection sampling.
        indices = q_tokens.unsqueeze(-1)  # [B, block, 1]
        _p_probs = p_probs.gather(dim=2, index=indices).squeeze(-1)  # [B, block]
        _q_probs = q_probs.gather(dim=2, index=indices).squeeze(-1)  # [B, block]

        ratio = (_p_probs / (_q_probs + 1e-9)).clamp(max=1.0)  # [B, block_size]
        mask = torch.rand(ratio.shape, device=ratio.device) <= ratio  # [B, block_size]

        has_reject = (~mask).any(dim=1)
        first_reject = (~mask).float().argmax(dim=1)
        accepted_counts = torch.where(
            has_reject, first_reject, torch.full_like(first_reject, current_block)
        )  # [B]

        # Visualization of Rejection Sampling (block_size=3):
        # q_tokens: [T1, T2, T3]
        #
        # Shapes:
        #   q_logits: [B, block, V]
        #   p_logits_all: [B, block+1, V]
        #     idx 0: logits after prompt (for verifying T1)
        #     idx 1: logits after prompt+T1 (for verifying T2)
        #     ...
        #     idx k: logits after prompt+T1+...+Tk (bonus token)
        #
        # Example:
        #   ratio: [1.0, 0.6, 0.9]
        #   rand:  [0.2, 0.8, 0.1]
        #   mask:  [ T ,  F ,  T ]  (T=Accept, F=Reject)
        #
        #   first_reject index: 1
        #   accepted_counts: 1
        #   accepted_tokens: [T1]
        #
        # Next Token Sampling:
        #   We need to sample from P given the accepted prefix.
        #   
        #   Case 1: Partial Acceptance (accepted_counts = 1)
        #     Accepted sequence: Prompt + [T1]
        #     We need logits for the next token after T1.
        #     p_logits_all index 1 contains logits generated from input (Prompt + T1).
        #     So we select p_logits_all[:, 1, :]
        #
        #   Case 2: Full Acceptance (accepted_counts = 3)
        #     Accepted sequence: Prompt + [T1, T2, T3]
        #     We need logits for the next token after T3 (the bonus token).
        #     p_logits_all index 3 contains logits generated from input (Prompt + T1 + T2 + T3).
        #     So we select p_logits_all[:, 3, :]
        #
        #   General Rule:
        #     We select p_logits_all[batch_idx, accepted_counts, :]

        # Select logits from P to sample the "next" token after the accepted prefix
        batch_indices = torch.arange(p_logits_all.size(0), device=p_logits_all.device)
        p_logits_to_sample = p_logits_all[batch_indices, accepted_counts]  # [B, V]

        samplings = [t.sampling for t in batch.tasks]
        final_tokens = sample_logits(p_logits_to_sample, samplings)  # List[int]

        # Build results per task.
        for i, t in enumerate(batch.tasks):
            accept_n = int(accepted_counts[i].item())
            accepted_tokens = q_tokens[i, :accept_n].tolist()

            #TODO: use p_logits or q_logits?
            accepted_logits = [p_logits_all[i, j] for j in range(accept_n)]

            next_token = final_tokens[i]
            next_logit = p_logits_to_sample[i]

            t.result = TaskResult(
                next_tokens=accepted_tokens + [next_token],
                next_logits=accepted_logits + [next_logit],
                speculative_accepted=accept_n,
                speculative_proposed=current_block,
            )
            t.finished = True

            ev_logger().info(
                f"Speculative decoding: task {i} accepted {accept_n}/{current_block} tokens."
            )

            # KV Cache management

            # truncate the draft runner KV cache to the accepted tokens
            if use_cache_for_draft:
                session_ids = [t.session_id]
                # minus 1 because the new generated token is not stored in KV yet
                new_token_len = len(t.generated_ids) + len(t.prompt_ids) + len(accepted_tokens) 
                self.draft_runner.truncate_kv_cache(session_ids, [new_token_len])

            # truncate the main runner KV cache to the accepted tokens 
            if use_cache_for_main:
                session_ids = [t.session_id]
                new_token_len = len(t.generated_ids) + len(t.prompt_ids) + accept_n 
                self.main_runner.truncate_kv_cache(session_ids, [new_token_len])

        total_accepted = accepted_counts.sum().item()
        if has_reject.any():
            ev_logger().info(
                f"Speculative decoding: accepted {total_accepted}/{current_block * len(batch.tasks)} tokens across batch."
            )
        else:
            ev_logger().info(f"Speculative decoding: all {current_block} tokens accepted.")
