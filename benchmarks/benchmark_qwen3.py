import argparse
import time
from typing import Tuple

from llm_engine.engines.engine import LLMEngineQwen3
from llm_engine.models.qwen3 import Qwen3Model
from llm_engine.utils.session import SamplingParams


def run_once(
    engine: LLMEngineQwen3,
    text: str,
    sampling: SamplingParams,
) -> Tuple[str, float, int]:
    """
    Run a single generate() call and return:
    - output text
    - elapsed time (seconds)
    - number of generated tokens (approximate, excluding prompt tokens)
    """
    start = time.time()
    out = engine.generate(text, sampling)
    end = time.time()

    prompt_ids = engine.tokenizer.encode(text, add_special_tokens=False)
    out_ids = engine.tokenizer.encode(out, add_special_tokens=False)
    gen_tokens = max(0, len(out_ids) - len(prompt_ids))

    return out, end - start, gen_tokens


def benchmark_qwen3(
    model_name: str = "Qwen/Qwen3-0.6B",
    device: str = "cpu",
    max_new_tokens: int = 32,
    num_runs: int = 3,
) -> None:
    """
    Simple latency + throughput benchmark for LLMEngineQwen3.

    Measures:
    - average end-to-end generate() latency
    - average tokens/sec over all measured runs (generated tokens only)
    """
    text = "The meaning of life is"
    sampling = SamplingParams(
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        max_new_tokens=max_new_tokens,
        stop_token_id=None,
    )

    for _compile in [False, True]:
        engine = LLMEngineQwen3(
            model_cls=Qwen3Model,
            model_name=model_name,
            config={
                "device": device,
                "max_batch_size": 8,
                "compile": _compile,
            },
        )

        # warmup (ignored in stats)
        _out, _t, _tok = run_once(engine, text, sampling)

        times = []
        total_tokens = 0
        total_time = 0.0

        for _ in range(num_runs):
            _out, dt, gen_tokens = run_once(engine, text, sampling)
            times.append(dt)
            total_time += dt
            total_tokens += gen_tokens

        avg_time = sum(times) / len(times)
        tokens_per_sec = (total_tokens / total_time) if total_time > 0 else 0.0
        avg_tokens = total_tokens / num_runs if num_runs > 0 else 0.0

        print(
            f"Qwen3Engine model_name={model_name} device={device} "
            f"max_new_tokens={max_new_tokens} num_runs={num_runs} "
            f"avg_time={avg_time:.3f}s avg_generated_tokens={avg_tokens:.1f} "
            f"tokens_per_sec={tokens_per_sec:.1f}"
        )

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen/Qwen3-1.7B",
        help="HF model name whose weights are loaded into the custom Qwen3Model.",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Number of tokens to generate in the benchmark.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=3,
        help="How many timed runs to average over (excluding warmup).",
    )
    args = parser.parse_args()

    benchmark_qwen3(
        model_name=args.model_name,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        num_runs=args.num_runs,
    )

