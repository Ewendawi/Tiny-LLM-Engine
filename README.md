# LLM Engine: An Educational LLM Inference Guide

This repository shows how a modern large language model (LLM) inference engine grows from a single-process demo into a modern system. The guide below walks through each milestone in roughly the order they appear in the codebase so you can understand how the engine is assembled.

> Tip: Each step builds on top of the previous one. If you are exploring the code, start with the simplest files listed for a given milestone before branching out to the more advanced modules.

## Features

- Step‑by‑step, educational walkthrough of how a modern LLM inference engine is put together, simulating the path from a single-process loop to a multi-worker system.
- Clear separation of concerns between engine orchestration, model runners, transformer layers, and shared utilities so you can navigate and modify the code easily.
- Production-inspired scheduler with prompt batching, session lifecycle management, and a backpressure-aware event loop that simulates real-world serving behavior.
- Continuous batching and token-level scheduling that merge fresh arrivals into every tick, keeping latency low without sacrificing throughput.
- Scalable execution primitives including tensor parallelism (TP), pipeline parallelism (PP), and multi-rank worker setups for experimenting with distributed inference.
- Efficient decoding stack built around KV cache reuse and optional speculative decoding.
- Ready-to-run Qwen3 model variants. 
- Ability to simulate multi-device / multi-rank environments.


## Quickstart

Install the package in editable mode while you explore the code:

```bash
pip install -e .
```

This installs `llm-engine` plus its core dependencies from `pyproject.toml`.


After installation, you can run a minimal single-process example on CPU:

```python
from llm_engine.engines.engine import LLMEngine

engine = LLMEngine(model_name="Qwen/Qwen3-0.6B")
outputs = engine.generate(
    prompts=["Hello, world!"],
    sampling_params={"max_tokens": 16},
)

print(outputs[0].text)
```

The first run will download model weights and tokenizer from Hugging Face. For tensor/pipeline parallelism or speculative decoding, see `playground_multi_worker.py` and the milestone sections below.

## Backend Service (HTTP API)

You can wrap the engine in an HTTP API to use it as a backend service.

```bash
python playground_service.py --model-name Qwen/Qwen3-0.6B --port 8012
```

### Endpoints

The service exposes a small, JSON-based HTTP API:

- `GET /` or `GET /health`  
  Basic readiness status and configured model.
- `GET /monitor`  
  Monitoring endpoint with basic scheduler / engine stats.  
  Example response:

  ```json
  {
    "model_name": "Qwen/Qwen3-0.6B",
    "engine_loaded": true,
    "stats": {
      "jobs_total": 0,
      "jobs_active": 0,
      "generate_jobs": 0,
      "stream_jobs": 0,
      "sessions_total": 0,
      "scheduler_sessions": 0,
      "scheduler_prefill_waiting": 0,
      "scheduler_prefill_running": 0,
      "scheduler_decode_waiting": 0,
      "scheduler_decode_running": 0
    }
  }
  ```
- `POST /generate`  
  Blocking text generation; returns once all outputs are ready. The response JSON includes the fully decoded `outputs` plus the `model_name`.
- `POST /generate_stream`  
  Streaming Server-Sent Events (SSE). Each event is a line starting with
  `data: ` followed by a JSON payload like:

  ```json
  {"index": 0, "text": "chunk of text"}
  ```


### HTTP client example

An example HTTP client script is provided in `playground_service_client.py`:

```bash
python playground_service_client.py \
  --host localhost \
  --port 8012 \
  --prompt "The meaning of life is" 
```

By default this client streams tokens from `/generate_stream` using SSE and prints them as they arrive.

## LLM Models
- Only the Qwen3-style model names wired into this repo are supported; other model families are not.
- Model weights are pulled from the Hugging Face Hub by default when you pass a standard HF id (for example `Qwen/Qwen3-0.6B`). The weights are cached locally after the first download in `checkpoints/`.
- The tokenizer is instantiated from Hugging Face by default, but you can plug in a custom tokenizer implementation as long as it exposes compatible encode/decode methods.
- You can also implement your own model family by subclassing the provided `BaseModel` and wiring it into the engine (see below).

## Project Structure

```
llm_engine/
	engines/
		engine.py           # High-level engine orchestration and scheduler integration
		model_runner.py     # Execution against the underlying model
		pp_scheduler.py     # Pipeline-parallel microbatch coordination
		speculator.py       # Speculative decoding handshake between draft and target models
	layers/
		attentions.py       # Attention blocks shared across model variants
		linears.py
		norms.py
	models/
		model.py            # Base model interfaces
		qwen3/              # Qwen3 model definitions (TP, PP, KP variants)
	utils/
		config.py           # Engine/model configuration dataclasses
		helper.py           # Misc helper utilities
		kv_cache.py         # KV cache helpers used by runners and sessions
		rank_config.py      # Rank / parallelism configuration helpers
		rope.py             # Rotary positional embedding utilities
		service.py          # FastAPI HTTP backend for LLMEngine
		session.py          # Session and SamplingParams data structures
	sampling.py             # Sampling utilities for standalone use
	scheduler.py            # Request batching, session lifecycles, scheduling policies
tests/                  # Scheduler, PP, and TP regression tests
benchmarks/             # Throughput and latency measurement scripts
playground_multi_worker.py      # Example script to launch multi-worker setups
playground_service.py           # Example script to run the HTTP backend
playground_service_client.py    # Example HTTP client for the backend
```



## Milestone Summary

| Step | Capability | Key Components |
| --- | --- | --- |
| 1 | Basic inference loop | `LLMEngine`, `ModelRunner`, `SamplingParams` |
| 2 | Key/Value cache reuse | `kv_cache.py` |
| 3 | Prompt batching | `BatchTask`, `_pad_inputs()` |
| 4 | Tensor Parallelism (TP) | `RankConfigs`, `Qwen3TPModel` |
| 5 | Pipeline Parallelism (PP) | `PipelineScheduler`, `Qwen3PPModel` |
| 6 | Speculative decoding | `Speculator`|
| 7 | Production scheduler | `EngineLoop`, `Scheduler`|

## 1. Basic Inference

The starting point is a single-model, single-request loop that executes prefilling followed by token-by-token decoding. At this stage there is no batching, no distributed communication, and the control flow all lives on one process.

- **Module roles**
	- `llm_engine/engines/engine.py`: owns `LLMEngine`, wires the tokenizer, constructs a single `ModelRunner`, and provides the public `generate` API for blocking requests.
	- `llm_engine/engines/model_runner.py`: wraps the underlying transformer; exposes `run_prefill` and `run_decode` helpers that accept token IDs and optional KV cache state.
	- `llm_engine/utils/session.py`: defines `Session` and `SamplingParams`, capturing prompt IDs, generation buffers, stop criteria, and sampling configuration (temperature, top-p, max tokens, etc.).

- **Execution flow**
	1. `LLMEngine.generate` encodes each prompt with the tokenizer and creates a `Session` seeded with those IDs and the requested `SamplingParams`.
	2. The engine sends the prompt batch to `ModelRunner.run_prefill`, which forwards the tokens through the network, gathers logits for the last position, and records the KV cache tensors returned by the model.
	3. The next-token loop begins: `ModelRunner.run_decode` receives the newly sampled token, reuses cached keys/values, and emits logits for the next step. `Session.append_token` (via scheduler helpers) updates stopping criteria after each decode.
	4. The loop exits when every session reports `is_finished()` based on EOS, length limits, or other sampling stops. The engine then decodes the collected token IDs back to text and returns results.

- **Try it**: call `LLMEngine.generate(["Hello"], sampling)` with a small `max_tokens` setting to observe the blocking loop defined in `engine.py`.

## 2. Add a KV Cache

Scaling beyond toy prompts requires caching transformer key/value tensors so we can reuse them during decoding.

- **What changes from basic inference**
	- `ModelRunner` enables the `KVPool`, a per-runner cache keyed by session ID. 
	- `ModelRunner.run_decode` now receives the cached tensors pulled from `KVPool` and forwards only the fresh tokens through attention, rather than replaying the full prompt each step.
	- Memory lifecycle becomes explicit: once a session finishes, the engine calls `free_kv_cache` (via `LLMEngine._free_kv_cache`) so the runner can drop per-session entries from `KVPool`.

- **Module roles**
	- `llm_engine/utils/kv_cache.py`: defines container structures for KV blocks, utilities for concatenating or slicing cache segments, and helpers used when freeing caches.
	- `llm_engine/engines/model_runner.py`: owns the `KVPool`, persists caches produced by `run_prefill`, threads them into `run_decode`, and exposes `free_kv_cache` so higher layers can drop stale allocations; sessions never hold the heavyweight tensors themselves.

- **Execution flow with caching**
	1. During `run_prefill`, the model emits logits plus a packed KV tensor (`pkv`). `ModelRunner` stores that tensor in `KVPool` under the session IDs.
	2. For every decode step, `ModelRunner.run_decode` gathers the cached tensors from `KVPool` and invokes the model with `past_key_values`; inside each attention layer the fresh key/value blocks are concatenated onto the cached history so the model can compute attention scores against the full context without replaying it.
	3. `unpack_save_kv_cache` merges the updated tensors back into `KVPool`, preserving the growing cache for the next step.
	4. When a session finishes or errors out, `LLMEngine._free_kv_cache` delegates to `ModelRunner.free_kv_cache` (or `PipelineScheduler.broadcast_free_kv` in PP mode) to release GPU memory immediately.

- **Impact**: latency drops dramatically for long prompts because earlier tokens never re-run through the attention layers, and throughput increases since more GPU time goes to generating new tokens instead of recomputing the prefix.

## 3. Batch Multiple Prompts

Once a single request is fast, the next challenge is keeping the GPU full by batching unrelated prompts. The system must align different sequence lengths and reuse KV cache while still honoring each session’s sampling rules.

- **What changes from single-request mode**
	- The `Scheduler` maintains separate queues for prefill and decode sessions, forming `BatchTask`s that contain multiple `Session`s targeting the same phase.
	- `ModelRunner._pad_inputs` now pads each batch to the longest sequence so the model can process a dense tensor, producing an attention mask that hides padded tokens.
	- KV cache aware runs split the attention mask into “cached” history and “fresh” tokens per row, so decode only touches trailing positions for each prompt.

- **Module roles**
	- `llm_engine/scheduler.py`: selects which sessions to group, assigns batch IDs, and tracks per-session completion so the engine can interleave prefill and decode work.
	- `llm_engine/utils/session.py`: stores token buffers and per-session offsets (`prompt_len`, `generated_len`) that drive masking and cache alignment.
	- `llm_engine/engines/model_runner.py`: builds the padded tensors and masks, forwards the joint batch through the model, and demultiplexes logits back to individual `TaskResult`s.

- **Mask differences**
	- **Pad mask without cache**: `_pad_inputs` right-pads shorter prompts so every row in the batch shares the longest length. With prompts of length 5 and 8, the boolean mask becomes `0 0 0 0 0 1 1 1` for the shorter prompt and `0 0 0 0 0 0 0 0` for the longer one (`0` = keep token, `1` = pad). This mask is later broadcast inside `create_mask` to hide padded columns for every attention head.
	- **Pad mask with cache**: when previous tokens already live in `past_key_values`, `_pad_inputs` keeps only the uncached suffix in `input_ids`. Suppose history length is 6 and **two** new tokens arrive; the returned mask will shift two left positions because new tokens will be concatenated after the cached history such as `0 0 0 1 1 1 0 0` (mirroring the example in `_pad_inputs`).
	

- **Impact**: batching hides tokenizer and decode overheads by running prompts together, while tailored masks and cache handling keep per-session behavior correct even when sequence lengths diverge.

## 4. Tensor Parallelism (TP)

When a single GPU is not enough, we slice each transformer layer across multiple devices so the model state and GEMM workloads are split across a tensor-parallel (TP) group.

- **Core files**: `llm_engine/models/qwen3/qwen3_tp.py`, `llm_engine/models/qwen3/qwen3_layers.py`
- **Flow overview**: `Qwen3TPModel` loads sharded weights and swaps standard attention/FFN blocks for TP-aware variants (`Qwen3TransformerBlockTP`). `ModelRunner` stays oblivious: it still ships batches to the model, which now performs collective ops internally.
- **Layer internals**:
	- **Attention projections** (`TPGroupedQueryAttention`): query/key/value matrices are column-sharded across ranks. Each rank projects its slice, applies RoPE, and produces partial attention scores. During the output projection the row shards are reduced (all-reduced) so every rank receives the same combined result.
	- **Feed-forward network** (`Qwen3TPFeedForward`):
		1. `fc1` and `fc2` are `ColumnParallelLinear`, so each rank owns a distinct chunk of the hidden dimension (e.g., with TP=2, rank 0 holds `W1_a`, rank 1 holds `W1_b`). The intermediate activation (`SiLU` × gated branch) is computed locally.
		2. `fc3` is `RowParallelLinear`, so each rank multiplies its partial activation with the matching weight shard to produce a slice of the output embedding.
		3. A final all-reduce sums the partial outputs, yielding the same `[batch, seq, emb_dim]` tensor on every rank.
	- **Output head** (`ColumnParallelLinear`): the vocabulary projection is optionally sharded column-wise, letting each rank compute logits for its vocabulary slice before gathering the result.
- **Communication pattern**: TP layers rely on collective ops (`all_reduce`, `all_gather`) within the TP group. Because these happen after each parallel linear, the model can scale width-wise without exposing distributed details to the scheduler.
- **Impact**: TP increases model capacity and throughput when memory-bound matrices are split, while keeping the upstream batching and scheduling logic unchanged.

## 5. Pipeline Parallelism (PP) and the PP Scheduler

Tensor parallelism splits matrices width-wise; pipeline parallelism slices the vertical stack of transformer layers into stages that run on different ranks. Micro-batches move stage by stage so multiple tokens are in-flight simultaneously, hiding per-stage latency.

- **Core files**: `llm_engine/engines/pp_scheduler.py`, `llm_engine/models/qwen3/qwen3_pp.py`, `llm_engine/utils/rank_config.py`
- **How the model is partitioned**:
	- `RankConfigs` assigns each process a `stage` index. `Qwen3PPModel` loads only the layers in its assigned slice (`layer_start` → `layer_end`).
	- Stage 0 owns token embedding plus its block slice. Intermediate stages receive hidden states from the previous stage and continue forward propagation. The final stage applies `final_norm` and the output head.
	- During `forward`, stages exchange hidden states and the per-layer KV tensors so every stage can update cache entries for its layers before passing tensors downstream.
- **Scheduler architecture** (`pp_scheduler.py`):
	- `PipelineScheduler` spawns a worker process for each rank (stage) using `_worker_main`. Each worker hosts a `ModelRunner` bound to the stage-specific `Qwen3PPModel` and optional TP group.
	- The scheduler maintains `task_waitings`/`task_runnings` per stage. When `LLMEngine` enqueues a `BatchTask`, the scheduler pushes it into stage 0’s queue and assigns an arrival timestamp (used by custom policies like `FIFO_TIME_AWARE`).
	- `tick()` selects runnable batches via `schedule()` (default FIFO). It dispatches the micro-batch to the appropriate stage queue with a command (`prefill` or `decode`).
	- Scheduling strategy is configurable through `EngineConfig.model_config.extra_kwargs["pp_schedule_strategy"]`, with options like `fifo`, `fifo_time_aware`, `priority`, `shortest_job_first`, `fair_round_robin`, and `pipeline_aware`, letting deployments tune fairness versus throughput without touching engine code.
	- Worker processes execute locally, then send results back through a shared `result_queue`. The scheduler’s `_result_thread_main` listens for completions, moves the batch to the next stage, or notifies the engine once the final stage finishes.
- **Micro-batch flow example**:
	1. Stage 0 embeds tokens, runs its transformer slice, and returns hidden states + stage-local KV cache in the result message.
	2. `PipelineScheduler` bumps the batch’s `stage` field and enqueues it for stage 1. Stage 1 receives the hidden states via the task object (`task.hidden_states`), continues the forward pass, and appends its own KV slice.
	3. After the final stage completes, the scheduler calls `pp_update_task`, which hands control back to the main `LLMEngine` loop (scheduler updates, session state, etc.).
- **Coordination with the global scheduler**: From `LLMEngine`’s perspective, `_tick` simply hands tasks to `PipelineScheduler`. Once the PP stack signals completion, `pp_update_task` feeds results back into the same session bookkeeping as single-node mode. KV cache freeing is similarly broadcast via `broadcast_free_kv` so each stage drops its shards.
- **Impact**: PP enables models with tens of billions of parameters to run by distributing layers across devices. With micro-batching, different stages work on different steps concurrently, increasing throughput while keeping the high-level scheduling interface unchanged.

## 6. Speculative Decoding

Speculative decoding pairs the main model with a cheaper draft model so multiple tokens can be proposed at once. Accepted proposals skip full verification, shrinking decode steps per token.

- **Core files**: `llm_engine/engines/speculator.py`, `llm_engine/engines/model_runner.py`
- **Initialization**: setting `EngineConfig.speculative_draft_config` creates a second `ModelRunner` for the draft network. `Speculator` wraps both runners and exposes `run_prefill`/`run_decode` hooks that slot into the normal scheduler loop.
- **Decode workflow** (`Speculator._speculate_decode`):
	1. Clone the current `BatchTask` so the draft runner can simulate ahead without mutating real session state.
	2. Draft model (`Q`) iteratively decodes up to `block_size` tokens, using its own KV cache.
	3. Main model (`P`) verifies the same prefix in one shot, producing logits for each intermediate step plus a “bonus” next-token logit.
	4. Rejection sampling compares `P` vs `Q` probabilities for the proposed tokens; accepted tokens are appended directly, while a rejection triggers fallback to `P`’s logits for the next token.
	5. KV caches on both runners are truncated to the accepted length so stale proposals never inflate memory.
- **Blocking vs speculative switch**: `Speculator.should_speculate` ensures batches near their `max_new_tokens` budget or empty batches fall back to normal decode.
- **Impact**: decode latency drops substantially when the draft guesses align with the target distribution (common at moderate temperatures). Worst case falls back to standard decode, so accuracy is unchanged.

## 7. Session Scheduler and Service Loop

The final step is wrapping the batch scheduler and model runners in a service loop that can safely handle many user requests at once.

- **EngineLoop orchestration** (`engine.py`):
	- `EngineLoop.start()` launches a background thread that owns all interactions with `LLMEngine`. This thread drains a job queue, advances the scheduler via `_engine._tick()`, collects finished tokens, and updates per-job state.
	- Jobs are simple dataclasses (`GenerateJob`, `StreamJob`) holding prompt lists, sampling parameters, and result buffers. `submit_generate` and `submit_stream` enqueue work without blocking the caller.
	- The loop tracks active sessions in `_job_sessions` and uses `_prev_lens` to know which tokens have already been streamed to each client. Statistics (latency, queue depth) are updated under `_stats_lock` for observability.
	- Shutdown is graceful: `stop()` signals the thread, `_fail_all_jobs` propagates exceptions, and `scheduler.update_sessions` plus KV cleanup ensure no leaked state.

- **HTTP service wrapper** (`utils/service.py`):
	- Exposes `LLMEngine` and `EngineLoop` over HTTP using FastAPI. 
	- Configuration comes from environment variables: `MODEL_NAME` and `LLM_ENGINE_CONFIG` (JSON). 
	- `/generate` creates a `GenerateJob` via `engine_loop.submit_generate` and blocks until it is marked done, then returns the concatenated outputs. `/generate_stream` creates a `StreamJob` via `submit_stream` and streams chunks as Server‑Sent Events by repeatedly reading from the job’s queue.

- **Session scheduler**:
	- `Scheduler` owns every `Session` object plus the per-phase queues: `_prefill_waitings`, `_prefill_runnings`, `_decode_waitings`, and `_decode_runnings`. New sessions start in PREFILL, then transition to DECODE via `_move_session_to_decode_waiting` once the first logits arrive.
	- `schedule()` inspects the queues each tick and returns up to two `BatchTask`s (prefill and decode). Prefill is simple FIFO; decode selection depends on the configured `ScheduleStrategy` (`fifo`, `priority`, `fair_round_robin`, `shortest_job_first`, `auto`, etc.), balancing latency, fairness, and throughput.
	- Continuous batching: New batch will be formed from all waiting sessions each tick. This allows fresh arrivals to join ongoing decode work quickly, reducing wait times. 
	- Token-level batching keeps the system responsive by advancing each session a single decode step (or speculative chunk) at a time.
	- After model execution, `update_sessions()` folds `Task` results back into the owning sessions, advances token pointers, updates telemetry (`SchedulerTelemetry`) with speculative stats, and either requeues or finalizes sessions.


- **Impact**: by isolating scheduler advancement inside a single thread and exposing thread-safe submission/streaming APIs, the engine behaves like a production service with built-in backpressure, error propagation, and clean lifecycle management.

## Simulating Multi-Device Setups on a Single Host

You can exercise the full TP/PP stack without a physical cluster by simulating multiple devices as separate ranks on a single node. This is driven entirely by `RankConfigs`, which tells the engine how many ranks exist, which pipeline stage each belongs to, and how TP groups are formed inside each stage.

- **`RankConfig` (per rank)**:
	- `rank`: global rank ID used by `torch.distributed` (0 → `world_size - 1`).
	- `stage`: pipeline stage index. All ranks with the same `stage` form one PP stage.
	- `tp_rank`: tensor-parallel index within a stage; automatically assigned based on order in the config.
	- `device`: local device string, e.g. `"cpu"`, `"cuda:0"`, `"cuda:1"`. When simulating a multi-machine cluster on one host, you typically map ranks to local devices here.
	- `backend`: distributed backend (e.g. `"gloo"` or `"nccl"`). All ranks in the same stage must share the same backend.
- **`RankConfigs` (global topology)**:
	- Constructed either from a Python `dict` or from a JSON file path. The top-level keys are:
		- `init_method`: passed to `torch.distributed.init_process_group` (e.g. `"tcp://localhost:29501"` for single-host simulation).
		- `backend`: default backend if not overridden per-rank.
		- `global_ranks`: list of per-rank dicts, each containing at least `rank`, `stage`, `device`, and optional `backend`.
	- Helper methods:
		- `get_world_size()`: total number of ranks.
		- `get_stage_size()`: number of pipeline stages (distinct `stage` values).
		- `get_stage_ranks(stage)`: all ranks that participate in a given stage (i.e., TP group members).
		- `get_stage_world_size(stage)`: TP width (number of ranks) in that stage.

### How `RankConfigs` Drives TP

For pure TP (no PP), all ranks share the same `stage` index (e.g., `stage = 0`), and `get_stage_world_size(0)` is the TP size:

- In `pp_scheduler._worker_main`, the engine:
	- Calls `rank_configs.get_stage_ranks(stage)` and builds a `dist.new_group(...)` for each stage.
	- Picks the TP group for the current worker by matching `worker_config.stage`.
- The chosen `tp_group` and `rank_config.tp_rank` are handed into `ModelRunner`:
	- TP-aware models such as `Qwen3TPModel` and `Qwen3TPPPModel` shard attention and feed-forward matrices across the TP group using collectives (`all_reduce`, `all_gather`), exactly as they would across real machines.
- Because every rank is just a local process, you can simulate a multi-GPU or multi-node TP topology on one machine by:
	- Assigning different `device` values per rank (e.g., `"cuda:0"`, `"cuda:1"`, ...), or
	- Running everything on `"cpu"` when you only want to validate correctness.

### How `RankConfigs` Drives PP

For PP, different `stage` values define vertical slices of the transformer:

- `model_cls_from_config(rank_configs)` inspects:
	- `get_stage_size()` to determine the number of pipeline stages.
	- `get_stage_world_size(stage)` to detect whether each stage is TP>1 (and thus choose `Qwen3TPPPModel`) or TP=1 (pure `Qwen3PPModel`).
- In `Qwen3PPModel`:
	- `n_stages` is set from `cfg["n_stages"]` (usually `rank_configs.get_stage_size()`).
	- `stage` comes from `rank_config.stage`.
	- The model computes a contiguous layer range `[layer_start, layer_end)` for each stage, so each rank only loads the subset of transformer blocks it owns.
- `PipelineScheduler`:
	- Spawns one worker process per rank in `RankConfigs`.
	- Groups workers by `stage` into `EnginePPWorker` instances; each group represents one PP stage and may contain multiple TP workers.
	- Routes micro-batches stage-by-stage, using `task.hidden_states` to pass activations between stages, just as if they were running on different machines.

### Example: Simulating a 2-Stage PP + TP Setup Locally

`playground_multi_worker.py` shows how to define a topology and drive it through `EngineConfig`. A minimal example:

```python
rank_topology = {
    "backend": "gloo",
    "init_method": "tcp://localhost:29501",
    "global_ranks": [
        {"rank": 0, "stage": 0, "device": "cpu"},  # Stage 0
        {"rank": 1, "stage": 1, "device": "cpu"},  # Stage 1, TP worker 0
        {"rank": 2, "stage": 1, "device": "cpu"},  # Stage 1, TP worker 1
    ],
}

engine_config = EngineConfig(
    model_name="Qwen/Qwen3-0.6B",
    max_batch_size=2,
    rank_configs=RankConfigs(rank_topology),
    model_config=ModelConfig(
        model_name="Qwen/Qwen3-0.6B",
        use_kv_cache=True,
    ),
)

engine = LLMEngine(config=engine_config)
```

- All three ranks live on the same physical host, but:
	- Ranks `1` and `2` form a TP group for stage 1.
	- Stage `0` runs embeddings and its layer slice; stage `1` runs the remaining layers and the output head.
- To simulate a larger “multi-machine” topology, extend `global_ranks` accordingly (more stages and/or more TP workers per stage). The engine will automatically pick the appropriate model class and spawn one worker process per rank.


## Implementing Your Own Model

You can plug in a custom LLM as long as it follows the same interface as the built-in Qwen3 models:

1. **Create a model class**
   - Subclass `llm_engine.models.model.BaseModel` and implement:
     - `forward(...)` – returns hidden states and (optionally) KV cache tensors.
     - `compute_logits(hidden)` – projects hidden states to vocabulary logits.
     - `from_local(model_id, model_config, weights_path=...)` – loads weights from disk or a download helper.
     - `config_from_id(model_id)` – returns a default config dict (e.g., `emb_dim`, `n_layers`).
   - Use `llm_engine/models/qwen3/qwen3_tp.py` and `llm_engine/models/qwen3/qwen3_pp.py` as concrete examples.

2. **Optionally define a custom tokenizer**
   - Implement `custom_tokenizer(cls, model_id)` on your model class if you want a non‑Hugging‑Face tokenizer.
   - See `Qwen3Tokenizer` in `llm_engine/models/qwen3/qwen3_config.py` for a minimal implementation compatible with `LLMEngine`.

3. **Wire the model into the engine**
   - Modify `model_cls_from_name` in `llm_engine/utils/helper.py` to return your model class when your model name prefix is detected.
   - Once wired, you can call `LLMEngine(model_name="YourOrg/YourModel")` and use the same `generate(...)` API and scheduler as the Qwen3 models.


## License

This project is licensed under the MIT License. See `LICENSE` for details.
