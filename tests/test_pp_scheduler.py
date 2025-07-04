import time
from typing import List

from llm_engine.engines.pp_scheduler import (
    PipelineScheduler,
    PipelineScheduleStrategy,
)
from llm_engine.utils.session import BatchTask, Task, SamplingParams


class DummyPipelineScheduler(PipelineScheduler):
    """
    Lightweight test double for PipelineScheduler that bypasses
    multiprocessing / distributed init and only exercises the
    pure scheduling logic.
    """

    def __init__(
        self,
        pp_world_size: int = 2,
        stage_worker_size: int = 1,
        strategy: PipelineScheduleStrategy = PipelineScheduleStrategy.FIFO,
        microbatch_wait_ms: float = 0.0,
    ) -> None:
        # Do NOT call super().__init__ to avoid spawning worker processes.
        self.pp_world_size = pp_world_size
        self.stage_worker_size = stage_worker_size
        self._strategy = strategy
        self._microbatch_wait_sec = microbatch_wait_ms / 1000.0
        self._fair_rr_cursors = {stage: 0 for stage in range(self.pp_world_size)}

        self._task_arrival_times = {}
        self.task_waitings = {stage: [] for stage in range(self.pp_world_size)}
        self.task_runnings = {stage: {} for stage in range(self.pp_world_size)}


def _make_batch(
    batch_id: str,
    stage: int,
    is_prefill: bool,
    generated_len: int,
    max_new_tokens: int,
) -> BatchTask:
    sampling = SamplingParams(max_new_tokens=max_new_tokens)
    task = Task(
        session_id=f"s-{batch_id}",
        sampling=sampling,
        prompt_ids=[],
        generated_ids=[0] * generated_len,
    )
    batch = BatchTask(stage=stage, is_prefill=is_prefill, tasks=[task])
    # Override random UUID for deterministic testing.
    batch.batch_id = batch_id
    return batch


def _schedule_ids(scheduler: DummyPipelineScheduler) -> List[str]:
    return [b.batch_id for b in scheduler.schedule()]


def test_fifo_strategy_orders_by_insertion_per_stage() -> None:
    sched = DummyPipelineScheduler(
        pp_world_size=2,
        stage_worker_size=2,
        strategy=PipelineScheduleStrategy.FIFO,
    )

    b0 = _make_batch("b0", stage=0, is_prefill=True, generated_len=0, max_new_tokens=10)
    b1 = _make_batch("b1", stage=0, is_prefill=True, generated_len=0, max_new_tokens=10)
    b2 = _make_batch("b2", stage=1, is_prefill=True, generated_len=0, max_new_tokens=10)
    b3 = _make_batch("b3", stage=1, is_prefill=True, generated_len=0, max_new_tokens=10)

    sched.task_waitings[0] = [b0, b1]
    sched.task_waitings[1] = [b2, b3]

    ids = _schedule_ids(sched)
    assert ids == ["b0", "b1", "b2", "b3"]


def test_fifo_time_aware_respects_wait_time() -> None:
    wait_ms = 50.0
    sched = DummyPipelineScheduler(
        pp_world_size=1,
        stage_worker_size=2,
        strategy=PipelineScheduleStrategy.FIFO_TIME_AWARE,
        microbatch_wait_ms=wait_ms,
    )

    now = time.time()
    old_batch = _make_batch(
        "old",
        stage=0,
        is_prefill=True,
        generated_len=0,
        max_new_tokens=10,
    )
    new_batch = _make_batch(
        "new",
        stage=0,
        is_prefill=True,
        generated_len=0,
        max_new_tokens=10,
    )

    sched.task_waitings[0] = [old_batch, new_batch]
    sched._task_arrival_times["old"] = now - (wait_ms / 1000.0 + 0.01)
    sched._task_arrival_times["new"] = now

    ids = _schedule_ids(sched)
    # Only the old batch should be scheduled immediately;
    # the new one is still within the microbatch waiting window.
    assert ids == ["old"]


def test_shortest_job_first_prefers_less_remaining_tokens() -> None:
    sched = DummyPipelineScheduler(
        pp_world_size=1,
        stage_worker_size=1,
        strategy=PipelineScheduleStrategy.SHORTEST_JOB_FIRST,
    )

    long_batch = _make_batch(
        "long",
        stage=0,
        is_prefill=True,
        generated_len=1,
        max_new_tokens=10,  # remaining = 9
    )
    short_batch = _make_batch(
        "short",
        stage=0,
        is_prefill=True,
        generated_len=8,
        max_new_tokens=10,  # remaining = 2
    )

    sched.task_waitings[0] = [long_batch, short_batch]

    ids = _schedule_ids(sched)
    assert ids == ["short"]


def test_fair_round_robin_rotates_selection() -> None:
    sched = DummyPipelineScheduler(
        pp_world_size=1,
        stage_worker_size=2,
        strategy=PipelineScheduleStrategy.FAIR_ROUND_ROBIN,
    )

    a = _make_batch("a", stage=0, is_prefill=True, generated_len=0, max_new_tokens=10)
    b = _make_batch("b", stage=0, is_prefill=True, generated_len=0, max_new_tokens=10)
    c = _make_batch("c", stage=0, is_prefill=True, generated_len=0, max_new_tokens=10)

    sched.task_waitings[0] = [a, b, c]

    first_ids = _schedule_ids(sched)
    second_ids = _schedule_ids(sched)

    assert first_ids == ["a", "b"]
    assert second_ids == ["c", "a"]


def test_prefill_decode_biased_prioritizes_decode_on_stage0() -> None:
    sched = DummyPipelineScheduler(
        pp_world_size=1,
        stage_worker_size=2,
        strategy=PipelineScheduleStrategy.PREFILL_DECODE_BIASED,
    )

    prefill1 = _make_batch(
        "p1", stage=0, is_prefill=True, generated_len=0, max_new_tokens=10
    )
    decode1 = _make_batch(
        "d1", stage=0, is_prefill=False, generated_len=0, max_new_tokens=10
    )
    decode2 = _make_batch(
        "d2", stage=0, is_prefill=False, generated_len=0, max_new_tokens=10
    )
    prefill2 = _make_batch(
        "p2", stage=0, is_prefill=True, generated_len=0, max_new_tokens=10
    )

    sched.task_waitings[0] = [prefill1, decode1, decode2, prefill2]

    ids = _schedule_ids(sched)
    # Decode tasks should be scheduled before prefills on stage 0.
    assert ids == ["d1", "d2"]


def test_pipeline_aware_prioritizes_deeper_stages() -> None:
    sched = DummyPipelineScheduler(
        pp_world_size=2,
        stage_worker_size=1,
        strategy=PipelineScheduleStrategy.PIPELINE_AWARE,
    )

    stage0_batch = _make_batch(
        "s0", stage=0, is_prefill=True, generated_len=0, max_new_tokens=10
    )
    stage1_batch = _make_batch(
        "s1", stage=1, is_prefill=True, generated_len=0, max_new_tokens=10
    )

    sched.task_waitings[0] = [stage0_batch]
    sched.task_waitings[1] = [stage1_batch]

    ids = _schedule_ids(sched)
    # Deeper stage (1) should be scheduled before stage 0.
    assert ids == ["s1", "s0"]


def test_priority_strategy_prefers_decode_and_shorter_remaining() -> None:
    sched = DummyPipelineScheduler(
        pp_world_size=1,
        stage_worker_size=2,
        strategy=PipelineScheduleStrategy.PRIORITY,
    )

    # Prefill with many remaining tokens.
    prefill_long = _make_batch(
        "prefill_long",
        stage=0,
        is_prefill=True,
        generated_len=1,
        max_new_tokens=20,
    )
    # Decode with many remaining tokens.
    decode_long = _make_batch(
        "decode_long",
        stage=0,
        is_prefill=False,
        generated_len=1,
        max_new_tokens=20,
    )
    # Decode with fewer remaining tokens.
    decode_short = _make_batch(
        "decode_short",
        stage=0,
        is_prefill=False,
        generated_len=10,
        max_new_tokens=20,
    )

    sched.task_waitings[0] = [prefill_long, decode_long, decode_short]

    ids = _schedule_ids(sched)
    # Decode batches first, among them the one with fewer remaining tokens.
    assert ids == ["decode_short", "decode_long"]
