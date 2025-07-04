import time
from typing import List

from llm_engine.scheduler import Scheduler, ScheduleStrategy
from llm_engine.utils.session import SamplingParams, Session, SessionStatus


def _make_decode_session(
    sid: str,
    generated_len: int,
    max_new_tokens: int,
    priority: int = 0,
) -> Session:
    sampling = SamplingParams(max_new_tokens=max_new_tokens)
    return Session(
        session_id=sid,
        prompt_ids=[],
        sampling=sampling,
        status=SessionStatus.DECODE,
        generated_ids=[0] * generated_len,
        priority=priority,
    )


def _decode_ids(scheduler: Scheduler) -> List[str]:
    _, decode_batch = scheduler.schedule()
    if not decode_batch:
        return []
    return [t.session_id for t in decode_batch.tasks]


def test_fifo_strategy_orders_by_insertion() -> None:
    sched = Scheduler(
        max_decode_batch_size=2,
        strategy=ScheduleStrategy.FIFO,
    )

    s0 = _make_decode_session("s0", generated_len=0, max_new_tokens=10)
    s1 = _make_decode_session("s1", generated_len=0, max_new_tokens=10)

    sched.add_sessions([s0, s1])

    ids = _decode_ids(sched)
    assert ids == ["s0", "s1"]


def test_fifo_time_aware_respects_wait_time() -> None:
    wait_ms = 50.0
    sched = Scheduler(
        max_decode_batch_size=2,
        strategy=ScheduleStrategy.FIFO_TIME_AWARE,
        microbatch_wait_ms=wait_ms,
    )

    now = time.time()
    old_s = _make_decode_session("old", generated_len=0, max_new_tokens=10)
    new_s = _make_decode_session("new", generated_len=0, max_new_tokens=10)

    sched.add_sessions([old_s, new_s])
    sched._decode_arrival_times["old"] = now - (wait_ms / 1000.0 + 0.01)
    sched._decode_arrival_times["new"] = now

    ids = _decode_ids(sched)
    assert ids == ["old"]


def test_shortest_job_first_prefers_less_remaining_tokens() -> None:
    sched = Scheduler(
        max_decode_batch_size=1,
        strategy=ScheduleStrategy.SHORTEST_JOB_FIRST,
    )

    long_s = _make_decode_session(
        "long",
        generated_len=1,
        max_new_tokens=10,  # remaining = 9
    )
    short_s = _make_decode_session(
        "short",
        generated_len=8,
        max_new_tokens=10,  # remaining = 2
    )

    sched.add_sessions([long_s, short_s])

    ids = _decode_ids(sched)
    assert ids == ["short"]


def test_fair_round_robin_rotates_selection_across_ticks() -> None:
    sched = Scheduler(
        max_decode_batch_size=2,
        strategy=ScheduleStrategy.FAIR_ROUND_ROBIN,
    )

    a = _make_decode_session("a", generated_len=0, max_new_tokens=10)
    b = _make_decode_session("b", generated_len=0, max_new_tokens=10)
    c = _make_decode_session("c", generated_len=0, max_new_tokens=10)

    sched.add_sessions([a, b, c])

    # First tick: take a, b.
    _, batch1 = sched.schedule()
    first_ids = [t.session_id for t in batch1.tasks]

    # Simulate "not finished yet" so they go back to waiting.
    for t in batch1.tasks:
        t.finished = False
    sched.update_sessions(batch1)

    # Second tick: rotation should start from c/b.
    _, batch2 = sched.schedule()
    second_ids = [t.session_id for t in batch2.tasks]

    assert first_ids == ["a", "b"]
    assert second_ids == ["b", "c"]


def test_priority_strategy_prefers_higher_priority_and_shorter_jobs() -> None:
    sched = Scheduler(
        max_decode_batch_size=2,
        strategy=ScheduleStrategy.PRIORITY,
    )

    # Lower value => higher priority.
    low_priority_long = _make_decode_session(
        "low_long",
        generated_len=1,
        max_new_tokens=20,
        priority=5,
    )
    high_priority_long = _make_decode_session(
        "high_long",
        generated_len=1,
        max_new_tokens=20,
        priority=0,
    )
    high_priority_short = _make_decode_session(
        "high_short",
        generated_len=10,
        max_new_tokens=20,
        priority=0,
    )

    sched.add_sessions([low_priority_long, high_priority_long, high_priority_short])

    ids = _decode_ids(sched)
    # High priority sessions first; among them, the shorter job first.
    assert ids == ["high_short", "high_long"]


def test_prefill_decode_biased_skips_prefill_when_decode_backlog_high() -> None:
    sched = Scheduler(
        max_decode_batch_size=2,
        strategy=ScheduleStrategy.PREFILL_DECODE_BIASED,
    )

    sampling = SamplingParams(max_new_tokens=10)
    prefill_session = Session(
        session_id="p1",
        prompt_ids=[],
        sampling=sampling,
        status=SessionStatus.PREFILL,
    )
    d1 = _make_decode_session("d1", generated_len=0, max_new_tokens=10)
    d2 = _make_decode_session("d2", generated_len=0, max_new_tokens=10)

    sched.add_sessions([prefill_session, d1, d2])

    prefill_batch, decode_batch = sched.schedule()

    # With decode backlog >= max_decode_batch_size, no new prefills.
    assert prefill_batch is None
    assert [t.session_id for t in decode_batch.tasks] == ["d1", "d2"]
