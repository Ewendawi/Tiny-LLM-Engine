"""
EngineLoop-based benchmarks that exercise the full LLMEngine stack
for different workload scenarios.

Compared to benchmark_scheduler_scenarios.py (which is synthetic and
scheduler-only), this script:
  - Instantiates a real LLMEngine (Qwen3-based).
  - Uses EngineLoop.submit_generate() to run actual generate() calls.
  - Measures end-to-end job latencies under various mixes of jobs.

Example usage:

    python benchmarks/benchmark_engine_loop_scenarios.py \\
        --scenario latency --strategies auto --num-jobs 16 --concurrency 4

    python benchmarks/benchmark_engine_loop_scenarios.py \\
        --scenario mixed --strategies fifo priority auto
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence

from llm_engine.engines.engine import LLMEngine, EngineLoop
from llm_engine.utils.session import SamplingParams


@dataclass
class JobSpec:
    prompts: List[str]
    sampling: SamplingParams
    kind: str
    tenant_id: str


@dataclass
class RunMetrics:
    strategy: str
    scenario: str
    num_jobs: int
    concurrency: int
    wall_time: float
    latencies: List[float]
    latencies_by_kind: Dict[str, List[float]]
    latencies_by_tenant: Dict[str, List[float]]
    tokens_generated_total: int


def _p(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    idx = max(0, min(len(vals) - 1, int(q * len(vals))))
    return float(vals[idx])


def _random_prompt(base: str, min_words: int, max_words: int) -> str:
    n = random.randint(min_words, max_words)
    words = [base] + ["token"] * (n - 1)
    return " ".join(words)


def _run_jobs(
    loop: EngineLoop,
    num_jobs: int,
    concurrency: int,
    build_job: Callable[[int], JobSpec],
) -> RunMetrics:
    latencies: List[float] = []
    by_kind: Dict[str, List[float]] = defaultdict(list)
    by_tenant: Dict[str, List[float]] = defaultdict(list)

    inflight: List[tuple] = []
    created = 0

    start_wall = time.time()
    while created < num_jobs or inflight:
        # Submit new jobs up to concurrency.
        while created < num_jobs and len(inflight) < concurrency:
            spec = build_job(created)
            job = loop.submit_generate(spec.prompts, spec.sampling)
            inflight.append((job, time.time(), spec))
            created += 1

        if not inflight:
            time.sleep(0.001)
            continue

        # Check for completed jobs.
        remaining: List[tuple] = []
        for job, start_t, spec in inflight:
            if job.done.is_set():
                end_t = time.time()
                dt = end_t - start_t
                latencies.append(dt)
                by_kind[spec.kind].append(dt)
                by_tenant[spec.tenant_id].append(dt)
            else:
                remaining.append((job, start_t, spec))

        inflight = remaining
        if inflight:
            time.sleep(0.001)

    wall_time = time.time() - start_wall

    # Engine telemetry is attached to the scheduler; we read it outside
    # this helper in the scenario function since it needs the engine.
    return RunMetrics(
        strategy="",
        scenario="",
        num_jobs=num_jobs,
        concurrency=concurrency,
        wall_time=wall_time,
        latencies=latencies,
        latencies_by_kind=dict(by_kind),
        latencies_by_tenant=dict(by_tenant),
        tokens_generated_total=0,
    )


# ---- Scenario definitions -----------------------------------------------


def _scenario_latency(engine: LLMEngine, loop: EngineLoop, num_jobs: int, concurrency: int) -> RunMetrics:
    def build_job(_: int) -> JobSpec:
        prompt = _random_prompt(
            "The meaning of life is",
            min_words=6,
            max_words=16,
        )
        sampling = SamplingParams(
            temperature=0.8,
            top_k=50,
            top_p=0.95,
            max_new_tokens=random.randint(16, 48),
        )
        return JobSpec(
            prompts=[prompt],
            sampling=sampling,
            kind="interactive",
            tenant_id="tenant-interactive",
        )

    metrics = _run_jobs(loop, num_jobs=num_jobs, concurrency=concurrency, build_job=build_job)
    tokens_total = engine.scheduler.telemetry.workload.tokens_generated_total
    metrics.tokens_generated_total = tokens_total
    return metrics


def _scenario_throughput(engine: LLMEngine, loop: EngineLoop, num_jobs: int, concurrency: int) -> RunMetrics:
    def build_job(_: int) -> JobSpec:
        prompt = _random_prompt(
            "You are a batch job:",
            min_words=64,
            max_words=128,
        )
        sampling = SamplingParams(
            temperature=0.7,
            top_k=50,
            top_p=0.95,
            max_new_tokens=random.randint(64, 128),
        )
        return JobSpec(
            prompts=[prompt],
            sampling=sampling,
            kind="batch",
            tenant_id="tenant-batch",
        )

    metrics = _run_jobs(loop, num_jobs=num_jobs, concurrency=concurrency, build_job=build_job)
    tokens_total = engine.scheduler.telemetry.workload.tokens_generated_total
    metrics.tokens_generated_total = tokens_total
    return metrics


def _scenario_mixed(engine: LLMEngine, loop: EngineLoop, num_jobs: int, concurrency: int) -> RunMetrics:
    def build_job(i: int) -> JobSpec:
        half = max(1, num_jobs // 2)
        if i < half:
            prompt = _random_prompt(
                "The meaning of life is",
                min_words=6,
                max_words=16,
            )
            sampling = SamplingParams(
                temperature=0.8,
                top_k=50,
                top_p=0.95,
                max_new_tokens=random.randint(16, 48),
            )
            return JobSpec(
                prompts=[prompt],
                sampling=sampling,
                kind="interactive",
                tenant_id="tenant-A",
            )
        prompt = _random_prompt(
            "You are a batch job:",
            min_words=64,
            max_words=128,
        )
        sampling = SamplingParams(
            temperature=0.7,
            top_k=50,
            top_p=0.95,
            max_new_tokens=random.randint(64, 128),
        )
        return JobSpec(
            prompts=[prompt],
            sampling=sampling,
            kind="batch",
            tenant_id="tenant-B",
        )

    metrics = _run_jobs(loop, num_jobs=num_jobs, concurrency=concurrency, build_job=build_job)
    tokens_total = engine.scheduler.telemetry.workload.tokens_generated_total
    metrics.tokens_generated_total = tokens_total
    return metrics


def _scenario_multi_tenant(engine: LLMEngine, loop: EngineLoop, num_jobs: int, concurrency: int) -> RunMetrics:
    tenants = ["tenant-X", "tenant-Y", "tenant-Z"]

    def build_job(i: int) -> JobSpec:
        tenant_id = tenants[i % len(tenants)]
        prompt = _random_prompt(
            f"Tenant {tenant_id} request:",
            min_words=12,
            max_words=32,
        )
        sampling = SamplingParams(
            temperature=0.8,
            top_k=50,
            top_p=0.95,
            max_new_tokens=random.randint(24, 64),
        )
        return JobSpec(
            prompts=[prompt],
            sampling=sampling,
            kind="interactive",
            tenant_id=tenant_id,
        )

    metrics = _run_jobs(loop, num_jobs=num_jobs, concurrency=concurrency, build_job=build_job)
    tokens_total = engine.scheduler.telemetry.workload.tokens_generated_total
    metrics.tokens_generated_total = tokens_total
    return metrics


# ---- CLI and main -------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EngineLoop-based LLMEngine scheduler benchmarks."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen/Qwen3-0.6B",
        help="Model name to load into LLMEngine.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        choices=["latency", "throughput", "mixed", "multi_tenant"],
        default="latency",
        help="Workload scenario to run.",
    )
    parser.add_argument(
        "--strategies",
        type=str,
        nargs="*",
        default=["auto"],
        help="Scheduler strategies to test (schedule_strategy config value).",
    )
    parser.add_argument(
        "--num-jobs",
        type=int,
        default=16,
        help="Total number of generate jobs to submit.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Maximum concurrently active jobs.",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=4,
        help="Engine max_batch_size / scheduler max_decode_batch_size.",
    )
    parser.add_argument(
        "--schedule-microbatch-wait-ms",
        type=float,
        default=0.0,
        help="schedule_microbatch_wait_ms passed into Scheduler config.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducible workloads (0 means no seeding).",
    )
    return parser.parse_args()


def _run_for_strategy(
    args: argparse.Namespace,
    strategy: str,
) -> None:
    if args.seed:
        random.seed(args.seed)

    engine_config: Dict[str, Any] = {
        "max_batch_size": args.max_batch_size,
        "use_custom_tokenizer": False,
        "schedule_strategy": strategy,
        "schedule_microbatch_wait_ms": args.schedule_microbatch_wait_ms,
    }

    print(
        f"\n=== Strategy={strategy} scenario={args.scenario} "
        f"model={args.model_name} jobs={args.num_jobs} "
        f"concurrency={args.concurrency} ==="
    )

    engine = LLMEngine(model_name=args.model_name, config=engine_config)
    loop = EngineLoop(engine)
    loop.start()

    try:
        if args.scenario == "latency":
            metrics = _scenario_latency(engine, loop, args.num_jobs, args.concurrency)
        elif args.scenario == "throughput":
            metrics = _scenario_throughput(engine, loop, args.num_jobs, args.concurrency)
        elif args.scenario == "mixed":
            metrics = _scenario_mixed(engine, loop, args.num_jobs, args.concurrency)
        elif args.scenario == "multi_tenant":
            metrics = _scenario_multi_tenant(engine, loop, args.num_jobs, args.concurrency)
        else:
            raise ValueError(f"Unknown scenario: {args.scenario}")
    finally:
        loop.stop()
        engine.shutdown()

    metrics.strategy = strategy
    metrics.scenario = args.scenario

    if not metrics.latencies:
        print("No successful jobs; skipping stats.")
        return

    avg_lat = statistics.mean(metrics.latencies)
    p50 = _p(metrics.latencies, 0.50)
    p95 = _p(metrics.latencies, 0.95)
    p99 = _p(metrics.latencies, 0.99)

    tps = (
        metrics.tokens_generated_total / metrics.wall_time
        if metrics.wall_time > 0
        else 0.0
    )

    print(f"Wall time: {metrics.wall_time:.2f}s for {metrics.num_jobs} jobs")
    print(f"Mean latency: {avg_lat:.3f}s  p50={p50:.3f}s  p95={p95:.3f}s  p99={p99:.3f}s")
    print(f"Tokens generated (telemetry): {metrics.tokens_generated_total}  tokens/s≈{tps:.1f}")

    if metrics.latencies_by_kind:
        for kind, vals in metrics.latencies_by_kind.items():
            if not vals:
                continue
            print(
                f"  kind={kind}: n={len(vals)} "
                f"mean={statistics.mean(vals):.3f}s p95={_p(vals,0.95):.3f}s"
            )

    if metrics.latencies_by_tenant:
        for tenant, vals in metrics.latencies_by_tenant.items():
            if not vals:
                continue
            print(
                f"  tenant={tenant}: n={len(vals)} "
                f"mean={statistics.mean(vals):.3f}s p95={_p(vals,0.95):.3f}s"
            )


def main() -> None:
    args = parse_args()
    strategies: Sequence[str] = args.strategies or ["auto"]
    for strategy in strategies:
        _run_for_strategy(args, strategy)


if __name__ == "__main__":
    main()

