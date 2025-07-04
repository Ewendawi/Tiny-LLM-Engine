# engine_hf.py
from typing import Dict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_engine.utils.session import SamplingParams
from llm_engine.utils.kv_cache import KVPool 
from llm_engine.engines.hf.model_runner_hf import HFModelRunner
from llm_engine.scheduler import Scheduler


class LLMEngineHF:
    def __init__(self, model_name: str = "gpt2", config: Dict = None):
        if config is None:
            config = {}

        device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(device)
        self.kv_pool = KVPool()

        self.model_runner = HFModelRunner(
            self.model,
            self.kv_pool,
            device=device,
            use_kv_cache=config.get("use_kv_cache", True),
        )

        schedule_strategy = config.get("schedule_strategy", "fifo")
        schedule_microbatch_wait_ms = float(
            config.get("schedule_microbatch_wait_ms", 0.0)
        )
        self.scheduler = Scheduler(
            max_decode_batch_size=config.get("max_batch_size", 16),
            strategy=schedule_strategy,
            microbatch_wait_ms=schedule_microbatch_wait_ms,
        )

    def tick(self) -> None:
        """
        Single step advances one scheduling + model execution:
        - Scheduler decides which Sessions to prefill / decode this round
        - Specific run_prefill / run_decode are completed inside the engine
        """
        prefill_batch, decode_batch = self.scheduler.schedule()
        if prefill_batch:
            self.model_runner.run_prefill(prefill_batch, pad_token_id=self.tokenizer.pad_token_id)
            self.scheduler.update_sessions(prefill_batch)
        if decode_batch:
            self.model_runner.run_decode(decode_batch)
            self.scheduler.update_sessions(decode_batch)

    def generate(self, text: str, sampling: SamplingParams) -> str:
        prompt_ids = self.tokenizer.encode(text, add_special_tokens=False)
        session = self.scheduler.create_session(prompt_ids, sampling)

        self.scheduler.add_sessions([session])

        while not session.is_finished():
            self.tick()

        try:
            all_ids = session.prompt_ids + session.generated_ids
            return self.tokenizer.decode(all_ids)
        finally:
            self.model_runner._free_kv_cache([session.session_id])

    def stream_generate(self, text: str, sampling: SamplingParams):
        prompt_ids = self.tokenizer.encode(text, add_special_tokens=False)
        session = self.scheduler.create_session(prompt_ids, sampling)

        self.scheduler.add_sessions([session])

        prev_len = 0
        while not session.is_finished():
            self.tick()
            if len(session.generated_ids) > prev_len:
                new_ids = session.generated_ids[prev_len:]
                prev_len = len(session.generated_ids)
                out = self.tokenizer.decode(new_ids)
                yield out

        self.model_runner._free_kv_cache([session.session_id])
