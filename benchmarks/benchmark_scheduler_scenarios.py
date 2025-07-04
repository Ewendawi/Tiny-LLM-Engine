"""
Synthetic scheduler benchmarks for different workload scenarios.

These benchmarks do NOT run a real model; they simulate prefill/decode
steps against the in-process Scheduler to compare strategies using
the existing scoring functions and telemetry.

Usage examples:

    python benchmarks/benchmark_scheduler_scenarios.py --scenario latency
    python benchmarks/benchmark_scheduler_scenarios.py --scenario mixed --strategies auto priority fifo
"""

from __future__ import annotations

import argparse
import random
import statistics
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from llm_engine.scheduler import Scheduler, ScheduleStrategy
from llm_engine.utils.session import SamplingParams, SessionStatus, TaskResult


# Simple cost model (arbitrary units):
# - Prefill cost scales with prompt tokens.
# - Decode cost scales with current sequence length.
PREFILL_COST_PER_TOKEN = 1.0
DECODE_COST_PER_TOKEN = 0.25


@dataclass
class SimulationResult:
    strategy: ScheduleStrategy
    total_ticks: int
    total_time: float
    avg_first_token_time: float
    p95_first_token_time: float
    avg_finish_time: float
    p95_finish_time: float
    tokens_generated_total: int
    per_tenant_tokens: Dict[str, int]
    per_request_type_tokens: Dict[str, int]
    speculative_accepted_total: int
    speculative_proposed_total: int


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    values_sorted = sorted(values)
    idx = max(0, min(len(values_sorted) - 1, int(q * len(values_sorted))))
    return float(values_sorted[idx])


def _simulate_once(
    num_sessions: int,
    build_session_config: callable,
    strategy: ScheduleStrategy,
    max_decode_batch_size: int = 8,
    microbatch_wait_ms: float = 0.0,
    simulate_speculative: bool = False,
) -> SimulationResult:
    """
    Core synthetic simulation:
    - build-session-config callback should, given an index, return a dict with:
        - prompt_len: int
        - max_new_tokens: int
        - priority: int
        - tenant_id: str
        - request_type: str
    """
    scheduler = Scheduler(
        max_decode_batch_size=max_decode_batch_size,
        strategy=strategy,
        microbatch_wait_ms=microbatch_wait_ms,
    )

    sessions = []
    for i in range(num_sessions):
        cfg = build_session_config(i)
        prompt_ids = [0] * cfg["prompt_len"]
        sampling = SamplingParams(max_new_tokens=cfg["max_new_tokens"])
        s = scheduler.create_session(prompt_ids, sampling)
        s.priority = cfg.get("priority", 0)
        s.tenant_id = cfg.get("tenant_id")
        s.request_type = cfg.get("request_type", "interactive")
        sessions.append(s)

    scheduler.add_sessions(sessions)

    first_token_time: Dict[str, float] = {}
    finish_time: Dict[str, float] = {}

    ticks = 0
    sim_time = 0.0

    while not all(s.status == SessionStatus.FINISHED for s in sessions):
        prefill_batch, decode_batch = scheduler.schedule()

        # Estimate cost for this scheduler tick before applying results.
        prefill_cost = 0.0
        decode_cost = 0.0

        if prefill_batch is not None:
            prefill_cost = PREFILL_COST_PER_TOKEN * sum(
                len(t.prompt_ids) for t in prefill_batch.tasks
            )

        if decode_batch is not None:
            decode_cost = DECODE_COST_PER_TOKEN * sum(
                len(t.prompt_ids) + len(t.generated_ids) for t in decode_batch.tasks
            )

        tick_cost = prefill_cost + decode_cost

        if prefill_batch is not None:
            for t in prefill_batch.tasks:
                t.result = TaskResult(next_tokens=[], next_logits=[])
                t.finished = True
            scheduler.update_sessions(prefill_batch)

        if decode_batch is not None:
            for t in decode_batch.tasks:
                if simulate_speculative:
                    # Simulate a speculative block with random accept rate.
                    block_size = random.randint(1, 4)
                    accept_prob = random.uniform(0.5, 0.9)
                    accepted = sum(
                        1 for _ in range(block_size) if random.random() < accept_prob
                    )
                    # Ensure we always generate at least one token in this step.
                    next_token_count = max(1, accepted + 1)
                    next_tokens = [0] * next_token_count
                    next_logits = [0.0] * next_token_count
                    t.result = TaskResult(
                        next_tokens=next_tokens,
                        next_logits=next_logits,
                        speculative_accepted=accepted,
                        speculative_proposed=block_size,
                    )
                else:
                    # Simulate one token per decode step, with slight jitter
                    # in effective compute cost already modeled above.
                    next_tokens = [0]
                    next_logits = [0.0]
                    t.result = TaskResult(
                        next_tokens=next_tokens,
                        next_logits=next_logits,
                    )
                t.finished = True
            scheduler.update_sessions(decode_batch)

        # Time advances by tick_cost for this scheduler step, with mild jitter
        # to mimic runtime noise (e.g., GPU scheduling, other processes).
        jitter = random.uniform(0.9, 1.1)
        tick_cost *= jitter

        # Tokens produced in this step are observable at the end of the step.
        # Tokens produced in this step are observable at the end of the step.
        event_time = sim_time + tick_cost

        # Track first-token and finish times.
        for s in sessions:
            if s.generated_ids and s.session_id not in first_token_time:
                first_token_time[s.session_id] = event_time
            if s.status == SessionStatus.FINISHED and s.session_id not in finish_time:
                finish_time[s.session_id] = event_time

        sim_time = event_time
        ticks += 1

    # Aggregate metrics.
    first_vals = list(first_token_time.values())
    finish_vals = list(finish_time.values())

    tokens_generated_total = sum(len(s.generated_ids) for s in sessions)

    per_tenant_tokens: Dict[str, int] = {}
    per_request_type_tokens: Dict[str, int] = {}
    for s in sessions:
        tenant = s.tenant_id or "default"
        per_tenant_tokens[tenant] = per_tenant_tokens.get(tenant, 0) + len(s.generated_ids)
        rtype = s.request_type or "interactive"
        per_request_type_tokens[rtype] = per_request_type_tokens.get(rtype, 0) + len(
            s.generated_ids
        )

    telemetry = scheduler.telemetry
    spec_accepted = telemetry.workload.speculative_accepted_total
    spec_proposed = telemetry.workload.speculative_proposed_total

    return SimulationResult(
        strategy=strategy,
        total_ticks=ticks,
        total_time=sim_time,
        avg_first_token_time=statistics.mean(first_vals) if first_vals else 0.0,
        p95_first_token_time=_percentile(first_vals, 0.95),
        avg_finish_time=statistics.mean(finish_vals) if finish_vals else 0.0,
        p95_finish_time=_percentile(finish_vals, 0.95),
        tokens_generated_total=tokens_generated_total,
        per_tenant_tokens=per_tenant_tokens,
        per_request_type_tokens=per_request_type_tokens,
        speculative_accepted_total=spec_accepted,
        speculative_proposed_total=spec_proposed,
    )


# ---- Scenario definitions -------------------------------------------------


def _scenario_latency(num_sessions: int, strategies: Sequence[ScheduleStrategy]) -> None:
    def build_cfg(_: int) -> Dict:
        return {
            "prompt_len": random.randint(24, 40),
            "max_new_tokens": random.randint(48, 80),
            "priority": 0,
            "tenant_id": "tenant-interactive",
            "request_type": "interactive",
        }

    print(f"=== Latency-critical interactive workload ({num_sessions} sessions) ===")
    for strat in strategies:
        res = _simulate_once(num_sessions, build_cfg, strat, max_decode_batch_size=8)
        print(
            f"[{strat.value}] avg_first_token_time={res.avg_first_token_time:.2f} "
            f"p95_first_token_time={res.p95_first_token_time:.2f} "
            f"avg_finish_time={res.avg_finish_time:.2f} "
            f"tokens_total={res.tokens_generated_total}"
        )


def _scenario_throughput(num_sessions: int, strategies: Sequence[ScheduleStrategy]) -> None:
    def build_cfg(_: int) -> Dict:
        return {
            "prompt_len": random.randint(384, 640),
            "max_new_tokens": random.randint(192, 320),
            "priority": 5,
            "tenant_id": "tenant-batch",
            "request_type": "batch",
        }

    print(f"=== High-throughput batch workload ({num_sessions} sessions) ===")
    for strat in strategies:
        res = _simulate_once(
            num_sessions,
            build_cfg,
            strat,
            max_decode_batch_size=8,
            microbatch_wait_ms=5.0 if strat == ScheduleStrategy.FIFO_TIME_AWARE else 0.0,
        )
        tokens_per_time = (
            res.tokens_generated_total / res.total_time if res.total_time > 0 else 0.0
        )
        print(
            f"[{strat.value}] tokens_total={res.tokens_generated_total} "
            f"total_time={res.total_time:.2f} "
            f"tokens_per_time={tokens_per_time:.2f}"
        )


def _scenario_mixed(num_sessions: int, strategies: Sequence[ScheduleStrategy]) -> None:
    def build_cfg(i: int) -> Dict:
        # Half interactive, half batch.
        if i < num_sessions // 2:
            return {
                "prompt_len": random.randint(24, 40),
                "max_new_tokens": random.randint(48, 80),
                "priority": 0,
                "tenant_id": "tenant-A",
                "request_type": "interactive",
            }
        return {
            "prompt_len": random.randint(384, 640),
            "max_new_tokens": random.randint(192, 320),
            "priority": 5,
            "tenant_id": "tenant-B",
            "request_type": "batch",
        }

    print(f"=== Mixed interactive + batch workload ({num_sessions} sessions) ===")
    for strat in strategies:
        res = _simulate_once(num_sessions, build_cfg, strat, max_decode_batch_size=8)
        print(
            f"[{strat.value}] "
            f"interactive_tokens={res.per_request_type_tokens.get('interactive', 0)} "
            f"batch_tokens={res.per_request_type_tokens.get('batch', 0)} "
            f"avg_first_token_time={res.avg_first_token_time:.2f} "
            f"avg_finish_time={res.avg_finish_time:.2f}"
        )


def _scenario_multi_tenant(num_sessions: int, strategies: Sequence[ScheduleStrategy]) -> None:
    tenants = ["tenant-X", "tenant-Y", "tenant-Z"]

    def build_cfg(i: int) -> Dict:
        tenant = tenants[i % len(tenants)]
        return {
            "prompt_len": random.randint(48, 96),
            "max_new_tokens": random.randint(96, 192),
            "priority": 1,
            "tenant_id": tenant,
            "request_type": "interactive",
        }

    print(f"=== Multi-tenant fairness workload ({num_sessions} sessions) ===")
    for strat in strategies:
        res = _simulate_once(num_sessions, build_cfg, strat, max_decode_batch_size=6)
        print(f"[{strat.value}] tokens_per_tenant={res.per_tenant_tokens}")


def _scenario_speculative(num_sessions: int, strategies: Sequence[ScheduleStrategy]) -> None:
    def build_cfg(_: int) -> Dict:
        return {
            "prompt_len": random.randint(96, 160),
            "max_new_tokens": random.randint(96, 192),
            "priority": 0,
            "tenant_id": "tenant-spec",
            "request_type": "interactive",
        }

    print(f"=== Speculative decoding telemetry workload ({num_sessions} sessions) ===")
    for strat in strategies:
        res = _simulate_once(
            num_sessions,
            build_cfg,
            strat,
            max_decode_batch_size=8,
            simulate_speculative=True,
        )
        acc = res.speculative_accepted_total
        prop = res.speculative_proposed_total
        rate = (acc / prop) if prop > 0 else 0.0
        print(
            f"[{strat.value}] speculative_accepted={acc} "
            f"speculative_proposed={prop} "
            f"accept_rate={rate:.2f}"
        )


def _scenario_long_context(num_sessions: int, strategies: Sequence[ScheduleStrategy]) -> None:
    def build_cfg(i: int) -> Dict:
        # Mix of very long and short prompts.
        if i % 3 == 0:
            return {
                "prompt_len": random.randint(768, 1280),
                "max_new_tokens": random.randint(48, 96),
                "priority": 2,
                "tenant_id": "tenant-long",
                "request_type": "batch",
            }
        return {
            "prompt_len": random.randint(48, 96),
            "max_new_tokens": random.randint(48, 96),
            "priority": 1,
            "tenant_id": "tenant-short",
            "request_type": "interactive",
        }

    print(f"=== Long-context / KV-like workload ({num_sessions} sessions) ===")
    for strat in strategies:
        res = _simulate_once(num_sessions, build_cfg, strat, max_decode_batch_size=6)
        print(
            f"[{strat.value}] "
            f"short_tokens={res.per_tenant_tokens.get('tenant-short', 0)} "
            f"long_tokens={res.per_tenant_tokens.get('tenant-long', 0)} "
            f"avg_first_token_time={res.avg_first_token_time:.2f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthetic scheduler benchmarks for different workload scenarios."
    )
    parser.add_argument(
        "--scenario",
        type=str,
        choices=[
            "latency",
            "throughput",
            "mixed",
            "multi_tenant",
            "speculative",
            "long_context",
        ],
        default="latency",
        help="Scenario to run.",
    )
    parser.add_argument(
        "--strategies",
        type=str,
        nargs="*",
        default=["fifo", "priority", "auto"],
        help="Schedule strategies to test (by value, e.g. fifo, priority, auto).",
    )
    parser.add_argument(
        "--num-sessions",
        type=int,
        default=32,
        help="Number of synthetic sessions to simulate.",
    )
    return parser.parse_args()


def _parse_strategies(names: Sequence[str]) -> List[ScheduleStrategy]:
    out: List[ScheduleStrategy] = []
    for name in names:
        try:
            out.append(ScheduleStrategy(name))
        except ValueError:
            # Skip unknown names to avoid hard failure.
            continue
    if not out:
        out = [ScheduleStrategy.FIFO]
    return out


def main() -> None:
    args = parse_args()
    strategies = _parse_strategies(args.strategies)

    if args.scenario == "latency":
        _scenario_latency(args.num_sessions, strategies)
    elif args.scenario == "throughput":
        _scenario_throughput(args.num_sessions, strategies)
    elif args.scenario == "mixed":
        _scenario_mixed(args.num_sessions, strategies)
    elif args.scenario == "multi_tenant":
        _scenario_multi_tenant(args.num_sessions, strategies)
    elif args.scenario == "speculative":
        _scenario_speculative(args.num_sessions, strategies)
    elif args.scenario == "long_context":
        _scenario_long_context(args.num_sessions, strategies)


if __name__ == "__main__":
    main()
