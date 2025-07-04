import time
from typing import Tuple

from llm_engine.engines.hf.engine_hf import LLMEngineHF
from llm_engine.utils.session import SamplingParams


def run_once(engine: LLMEngineHF, text: str, sampling: SamplingParams) -> Tuple[str, float]:
    start = time.time()
    out = engine.generate(text, sampling)
    end = time.time()
    return out, end - start


def benchmark_kv_cache(model_name: str = "Qwen/Qwen3-0.6B", device: str = "cpu"):
    text = "The meaning of life is"
    sampling = SamplingParams(
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        max_new_tokens=32,
        stop_token_id=None,
    )

    num_runs = 3

    for use_kv_cache in (True, False):
        engine = LLMEngineHF(
            model_name=model_name,
            config={
                "device": device,
                "max_batch_size": 8,
                "use_kv_cache": use_kv_cache,
            },
        )

        # warmup
        _out, _t = run_once(engine, text, sampling)

        times = []
        for _ in range(num_runs):
            _out, dt = run_once(engine, text, sampling)
            times.append(dt)

        avg_time = sum(times) / len(times)
        print(f"use_kv_cache={use_kv_cache} avg_time={avg_time:.3f}s over {num_runs} runs")


def benchmark_block_kv(model_name: str = "Qwen/Qwen3-0.6B", device: str = "cpu"):
    text = "The meaning of life is"
    sampling = SamplingParams(
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        max_new_tokens=32,
        stop_token_id=None,
    )

    num_runs = 3

    for kv_pool_type in ("dense", "block"):
        for use_kv_cache in (True, False):
            engine = LLMEngineHF(
                model_name=model_name,
                config={
                    "device": device,
                    "max_batch_size": 8,
                    "use_kv_cache": use_kv_cache,
                    "kv_pool_type": kv_pool_type,
                    # 可以调整 block_size 做更细致的 benchmark
                    "block_size": 16,
                },
            )

            # warmup
            _out, _t = run_once(engine, text, sampling)

            times = []
            for _ in range(num_runs):
                _out, dt = run_once(engine, text, sampling)
                times.append(dt)

            avg_time = sum(times) / len(times)
            print(
                f"kv_pool_type={kv_pool_type} use_kv_cache={use_kv_cache} "
                f"avg_time={avg_time:.3f}s over {num_runs} runs"
            )


if __name__ == "__main__":
    benchmark_block_kv()
