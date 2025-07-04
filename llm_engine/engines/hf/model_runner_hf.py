# model_runner_hf.py
from typing import List, Any
import torch
from transformers import PreTrainedModel
from transformers.cache_utils import DynamicCache

from llm_engine.utils.session import Session, SessionStatus, BatchTask, TaskResult 
from llm_engine.sampling import sample_logits
from llm_engine.utils.kv_cache import KVPool


class HFModelRunner:
    def __init__(self, model: PreTrainedModel, kv_pool: KVPool, device: str = "cuda", use_kv_cache: bool = True):
        self.model = model.to(device)
        self.model.eval()
        self.kv_pool = kv_pool
        self.device = device
        self.num_layers = self.model.config.num_hidden_layers
        self.use_kv_cache = use_kv_cache

    def _to_legacy_pkv(self, past_key_values: Any):
        """
        Ensure past_key_values is in legacy tuple format:
        tuple[num_layers] -> (K_batch, V_batch)
        """
        # New HF versions return a Cache instance with to_legacy_cache()
        if hasattr(past_key_values, "to_legacy_cache"):
            return past_key_values.to_legacy_cache()
        # Older versions already return the legacy tuple
        return past_key_values

    @torch.no_grad()
    def run_prefill(self, batch_task: BatchTask, pad_token_id: int):
        if not batch_task:
            return

        # 如果不用 KV cache，prefill 只负责把状态切到 DECODE
        if not self.use_kv_cache:
            for s in batch_task.tasks:
                s.finished = True
            return

        # build input_ids & attention_mask
        max_len = max(len(s.prompt_ids) for s in batch_task.tasks)
        B = len(batch_task.tasks)

        input_ids = torch.full(
            (B, max_len),
            fill_value=pad_token_id,
            dtype=torch.long,
            device=self.device,
        )
        attention_mask = torch.zeros((B, max_len), dtype=torch.long, device=self.device)

        for i, s in enumerate(batch_task.tasks):
            ids = torch.tensor(s.prompt_ids, dtype=torch.long, device=self.device)
            L = len(ids)
            input_ids[i, :L] = ids
            attention_mask[i, :L] = 1

        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )

        for s in batch_task.tasks:
            s.finished = True

        # tuple[num_layers] -> (K, V) -> [B, H, T, Hd]
        pkv = self._to_legacy_pkv(out.past_key_values)  
        self._update_kv_pool(batch_task, pkv)

    @torch.no_grad()
    def run_decode(self, batch_task: BatchTask) -> None:
        if not batch_task:
            return

        # 不使用 KV cache：每个 session 全上下文重算
        if not self.use_kv_cache:
            for s in batch_task.tasks:
                full_ids = s.prompt_ids + s.generated_ids
                input_ids = torch.tensor(full_ids, dtype=torch.long, device=self.device).unsqueeze(0)

                out = self.model(
                    input_ids=input_ids,
                    use_cache=False,
                )
                logits = out.logits[0, -1, :]
                next_id = sample_logits(logits, [s.sampling])

                s.result = TaskResult(next_tokens=next_id, next_logits=[logits.cpu().tolist()])
                s.finished = True
            return

        session_ids = [s.session_id for s in batch_task.tasks]

        # last token
        last_tokens = []
        for s in batch_task.tasks:
            if len(s.generated_ids) == 0:
                last_tokens.append(s.prompt_ids[-1])
            else:
                last_tokens.append(s.generated_ids[-1])

        input_ids = torch.tensor(last_tokens, dtype=torch.long, device=self.device).unsqueeze(1)  # [B, 1]

        pkv_batch = self.kv_pool.get_batch_pkv_hf(session_ids)
        cache = DynamicCache.from_legacy_cache(pkv_batch)

        out = self.model(
            input_ids=input_ids,
            use_cache=True,
            past_key_values=cache,
        )
        logits = out.logits[:, -1, :]  # [B, vocab]

        next_ids = sample_logits(logits, [s.sampling])

        s.result = TaskResult(next_tokens=next_ids, next_logits=[logits.cpu().tolist()])
        s.finished = True

        new_pkv_batch = self._to_legacy_pkv(out.past_key_values)

        self._update_kv_pool(batch_task, new_pkv_batch)

    def _update_kv_pool(self, batch_task: BatchTask, pkv_batch: Any) -> None:
        # pkv_batch: list of tuple(num_layers) -> (K_batch, V_batch) -> [b, H, T, Hd]
        for i, s in enumerate(batch_task.tasks):
            per_layer = []
            for layer_idx in range(self.num_layers):
                K_batch, V_batch = pkv_batch[layer_idx]
                K_single = K_batch[i:i+1]  # [1, H, T, Hd]
                V_single = V_batch[i:i+1]
                per_layer.append((K_single, V_single))
            self.kv_pool.set_session_pkv(s.session_id, tuple(per_layer))

    def _free_kv_cache(self, session_ids: List[str]) -> None:
        for session_id in session_ids:
            self.kv_pool.free_session(session_id)
