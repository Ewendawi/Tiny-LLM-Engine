"""
Simple load generator for the FastAPI LLM service.

Example:
    python benchmarks/benchmark_service.py --requests 50 --concurrency 5 \\
        --endpoint http://localhost:8012 --prompt "The meaning of life is"
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import json
import time
from typing import Dict, List, Tuple

import httpx
from httpx import ConnectError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark LLM Engine HTTP service.")
    parser.add_argument(
        "--endpoint",
        type=str,
        default="http://localhost:8320",
        help="Base URL of the running service.",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=10,
        help="Total number of requests to send.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Number of in-flight requests allowed.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="The meaning of life is",
        help="Prompt to send in every request.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Generation max_new_tokens parameter.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-request timeout in seconds.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Benchmark the /generate_stream SSE endpoint instead of /generate.",
    )
    return parser.parse_args()


async def _ensure_service_available(endpoint: str, timeout: float) -> None:
    """
    Check service health before running the benchmark to fail fast with
    a clear error if the server is not reachable.
    """
    try:
        async with httpx.AsyncClient(base_url=endpoint, timeout=timeout) as client:
            resp = await client.get("/health")
            resp.raise_for_status()
    except ConnectError as exc:
        raise SystemExit(
            f"Cannot connect to service at {endpoint}. Is it running? ({exc})"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Service health check failed at {endpoint}: {exc}") from exc


async def _run_request(
    client: httpx.AsyncClient, payload: Dict, semaphore: asyncio.Semaphore
) -> Tuple[bool, float, int]:
    async with semaphore:
        start = time.perf_counter()
        try:
            resp = await client.post("/generate", json=payload, timeout=None)
            resp.raise_for_status()
            elapsed = time.perf_counter() - start
            data = resp.json()
            outputs: List[str] = data.get("outputs") or []
            return True, elapsed, len(outputs[0]) if outputs else 0
        except Exception:  # noqa: BLE001
            elapsed = time.perf_counter() - start
            return False, elapsed, 0


async def _run_stream_request(
    client: httpx.AsyncClient, payload: Dict, semaphore: asyncio.Semaphore
) -> Tuple[bool, float, int]:
    """
    Single streaming benchmark request against /generate_stream.

    Returns (ok, elapsed_seconds, total_chars_received).
    """
    async with semaphore:
        start = time.perf_counter()
        try:
            async with client.stream(
                "POST", "/generate_stream", json=payload, timeout=None
            ) as response:
                response.raise_for_status()
                chunks: List[str] = []
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data: "):
                        data_str = line[len("data: ") :]
                        try:
                            event = json.loads(data_str)
                        except Exception:  # noqa: BLE001
                            continue
                        text = event.get("text")
                        if isinstance(text, str):
                            chunks.append(text)
                elapsed = time.perf_counter() - start
                combined = "".join(chunks)
                return (bool(chunks), elapsed, len(combined))
        except Exception:  # noqa: BLE001
            elapsed = time.perf_counter() - start
            return False, elapsed, 0


def _p(values: List[float], percentile: float) -> float:
    if not values:
        return 0.0
    k = max(0, min(len(values) - 1, int(percentile * len(values))))
    return sorted(values)[k]


async def run_benchmark(args: argparse.Namespace) -> None:
    payload = {
        "prompts": [args.prompt],
        "sampling": {"max_new_tokens": args.max_new_tokens},
    }
    semaphore = asyncio.Semaphore(args.concurrency)
    latencies: List[float] = []
    failures = 0
    total_chars = 0

    await _ensure_service_available(args.endpoint, args.timeout)

    async with httpx.AsyncClient(base_url=args.endpoint, timeout=args.timeout) as client:
        # Warm-up single request to trigger lazy model load.
        runner = _run_stream_request if args.stream else _run_request
        await runner(client, payload, asyncio.Semaphore(1))

        tasks = [runner(client, payload, semaphore) for _ in range(args.requests)]
        start = time.perf_counter()
        for coro in asyncio.as_completed(tasks):
            ok, elapsed, text_len = await coro
            if ok:
                latencies.append(elapsed)
                total_chars += text_len
            else:
                failures += 1
        total_time = time.perf_counter() - start

    successes = len(latencies)
    print(f"Requests: {args.requests} (success: {successes}, fail: {failures})")
    if successes == 0:
        print("No successful requests; aborting stats.")
        return

    print(f"Throughput: {successes / total_time:.2f} req/s over {total_time:.2f}s")
    print(f"Mean latency: {statistics.mean(latencies):.3f}s")
    print(
        "p50/p95/p99 latency: "
        f"{_p(latencies, 0.50):.3f}s / {_p(latencies, 0.95):.3f}s / {_p(latencies, 0.99):.3f}s"
    )
    print(f"Avg output length: {total_chars / successes:.1f} chars")


def main() -> None:
    args = parse_args()
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
