import os
import torch
import logging
import time

from llm_engine import LLMEngine, SamplingParams
from llm_engine.utils.logger import ev_logger, setup_logger_level, switch_to_file_logging


def run_qwen() -> None:
    """
    Basic playground for running Qwen3 in single-process mode.

    This demo:
      - Builds an EngineConfig for a Qwen3 model.
      - Runs batched `generate` calls.
      - Measures end-to-end throughput.
      - Shows how to use the streaming API.

    To experiment with pipeline/tensor parallelism, see the commented `rank_configs`
    block below and connect it to EngineConfig via `RankConfigs(config)`.
    """

    # HF model name to load. You can switch to a larger one if your hardware allows.
    model_name = "Qwen/Qwen3-0.6B"

    # Example RankConfigs topology for multi-rank PP/TP experiments on a single host.
    # This is not used in the default run (kept here as a reference).
    config = {
        # torch.distributed backend; "gloo" works on CPU and most setups.
        "backend": "gloo",
        # Initialization method for torch.distributed; the URL + port must be reachable
        # by all ranks in a real multi-machine deployment.
        "init_method": "tcp://localhost:29501",
        # Each entry in `global_ranks` describes one worker rank:
        #   - `rank`: global rank id (0..world_size-1)
        #   - `stage`: pipeline stage index
        #   - `device`: device string for that rank ("cpu", "cuda:0", ...)
        #   - `backend`: per-rank backend (optional; overrides global backend)
        "global_ranks": [
            {
                "rank": 0,
                "stage": 0,
                "device": "cpu",
                "backend": "gloo",
            },
            {
                "rank": 1,
                "stage": 1,
                "device": "cpu",
                "backend": "gloo",
            },
            {
                "rank": 2,
                "stage": 1,
                "device": "cpu",
                "backend": "gloo",
            },
            {
                "rank": 3,
                "stage": 1,
                "device": "cpu",
                "backend": "gloo",
            },
            {
                "rank": 4,
                "stage": 1,
                "device": "cpu",
                "backend": "gloo",
            },
        ],
    }

    # Optionally fix the random seed to get repeatable generations.
    # torch.manual_seed(1234)

    from llm_engine.utils.config import EngineConfig, ModelConfig
    from llm_engine.utils.rank_config import RankConfigs

    # EngineConfig controls how the engine is constructed:
    #   - model_name: HF repo id to load.
    #   - max_batch_size: upper bound on concurrent sessions per batch.
    #   - use_custom_tokenizer: set True to use the model-provided custom tokenizer.
    #   - rank_configs: enable PP/TP when provided (commented out here for single-process).
    #   - model_config: passes low-level knobs into the underlying model.
    engine_config = EngineConfig(
        model_name=model_name,
        max_batch_size=2,
        use_custom_tokenizer=False,
        # Uncomment the next line to enable PP/TP based on the `config` rank topology:
        # rank_configs=RankConfigs(config),
        model_config=ModelConfig(
            model_name=model_name,
            # Enable KV cache to reuse past tokens during decoding.
            use_kv_cache=True,
        ),
    )

    # Construct the high-level engine. This will:
    #   - Download model weights/tokenizer on first run.
    #   - Instantiate the appropriate Qwen3 model variant.
    #   - Set up the scheduler and (optionally) PP workers.
    engine = LLMEngine(config=engine_config)

    # Sampling configuration for both `generate` and `stream_generate`.
    sampling = SamplingParams(
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        max_new_tokens=32,
        stop_token_id=engine.tokenizer.eos_token_id,
    )

    # === Batched, blocking generation ===
    start = time.time()
    promts = [
        "The meaning of life is",
        "Once upon a time in a land far, far away",
        # Add more prompts here to see batching effects.
    ]
    out = engine.generate(promts, sampling)
    end = time.time()
    total_tokens = sampling.max_new_tokens * len(promts)
    throughput = total_tokens / (end - start)

    for i, text in enumerate(out):
        print(f"[{i}] {text}")

    print(
        f"Total: {total_tokens}tok, Time: {end - start:.2f}s, "
        f"Throughput: {throughput:.2f}tok/s"
    )

    # === Streaming generation demo ===
    print("\n=== Stream generation ===")

    prompt = "The meaning of life is"
    print(f"{prompt}", end="", flush=True)
    start = time.time()
    # `stream_generate` yields small text chunks as they are decoded.
    for i, chunk in engine.stream_generate([prompt], sampling):
        print(chunk, end="", flush=True)
    end = time.time()
    print()
    total_tokens = sampling.max_new_tokens
    throughput = total_tokens / (end - start)
    print(
        f"Total: {total_tokens}tok, Time: {end - start:.2f}s, "
        f"Throughput: {throughput:.2f}tok/s"
    )

    # Always shut down the engine to clean up worker threads/processes.
    engine.shutdown()


def speculative_decode():
    """
    Playground showing how to benchmark speculative decoding.

    We compare:
      - Normal decoding: single model P only.
      - Speculative decoding: a large target model P + cheaper draft model Q.

    The draft model proposes multiple tokens, and the target model verifies
    them in chunks, potentially reducing the number of full forward passes.
    """

    import time
    from llm_engine.engines.engine import LLMEngine
    from llm_engine.utils.session import SamplingParams

    # Example prompts to stress-test decode throughput.
    PROMPTS = [
        # "The future of AI is",
        "How to",
        # "In a distant galaxy,",
        # "Once upon a time,",
        "The secrets of the universe",
    ]

    # P: target model (larger / more accurate, slower per step).
    MODEL_P = "Qwen/Qwen3-1.7B"
    # MODEL_P = "Qwen/Qwen3-0.6B"
    # Q: draft model (cheaper, faster per step).
    MODEL_Q = "Qwen/Qwen3-0.6B"

    def run_generate(engine, prompts, repeat=1):
        """Run `generate` `repeat` times and collect all outputs."""
        out = []
        for _ in range(repeat):
            result = engine.generate(
                prompts,
                SamplingParams(
                    temperature=1.0,
                    top_k=40,
                    top_p=0.95,
                    max_new_tokens=16,
                ),
            )
            out.append(result)
        return out

    def test(normal=True):
        """
        Build an engine configuration and run one benchmark:

        - normal=True: standard decoding with KV cache only.
        - normal=False: enable speculative decoding with draft model Q.
        """
        if normal:
            print("\n=== Normal Decoding (no speculative) ===")
            config = {
                "use_kv_cache": True,
            }
        else:
            print("\n=== Speculative Decoding (with draft model) ===")

            # Configure the draft model used by Speculator(Q, P).
            speculative_draft_config = {
                "model_name": MODEL_Q,
                # Number of tokens the draft model is allowed to propose
                # ahead of the target model before verification.
                "speculative_block_size": 4,
                "use_kv_cache": True,
            }
            config = {
                "use_kv_cache": True,
                "speculative_draft_config": speculative_draft_config,
            }

        # Build LLMEngine for the target model P with the chosen config.
        engine = LLMEngine(MODEL_P, config=config)
        t0 = time.time()
        outputs = run_generate(engine, PROMPTS)
        dt = time.time() - t0
        print(f"Time: {dt:.3f}s")
        for i, s in enumerate(outputs):
            print(f"[{i}] {s}")
        engine.shutdown()
        return outputs, dt

    # Run the normal vs speculative benchmarks.
    base, t1 = test(normal=True)
    spec, t2 = test(normal=False)

    print("\n=== Result Summary ===")
    print(f"Normal avg time:      {t1:.3f}s")
    print(f"Speculative avg time: {t2:.3f}s")
    print(f"Speedup: {t1/t2:.2f}x (if >1, you win)")
    print("\n=== Output Similarity (just eyeballing) ===")
    for b, s in zip(base, spec):
        for i in range(len(b)):
            print("-----")
            print("Base:", b[i])
            print("Spec:", s[i])


if __name__ == "__main__":
    # Enable these for more verbose logging or to log to a file:
    # setup_logger_level(logging.DEBUG)
    # switch_to_file_logging(logging.DEBUG)

    # Default: run the basic Qwen3 playground.
    run_qwen()
    # Uncomment to run speculative decoding benchmark instead:
    # speculative_decode()

