import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import torch

from llm_engine.utils.session import (
    BatchTask,
    SamplingParams,
    Session,
    SessionStatus,
    Task,
)


class ScheduleStrategy(Enum):
    """
    High-level scheduling strategies for the single-node Scheduler.

    Strategy can be selected via:
    - Direct ctor argument: Scheduler(strategy="priority", ...)
    - Engine config extra_kwargs["schedule_strategy"]
    - HF engine config["schedule_strategy"]
    """

    FIFO = "fifo"
    FIFO_TIME_AWARE = "fifo_time_aware"
    PRIORITY = "priority"
    SHORTEST_JOB_FIRST = "shortest_job_first"
    FAIR_ROUND_ROBIN = "fair_round_robin"
    PREFILL_DECODE_BIASED = "prefill_decode_biased"
    AUTO = "auto"


@dataclass
class SessionRuntimeStats:
    """
    Lightweight per-session statistics for scheduling / monitoring.
    """

    session_id: str
    tenant_id: Optional[str] = None
    request_type: str = "interactive"

    prompt_len: int = 0
    generated_len: int = 0

    decode_steps: int = 0
    tokens_generated: int = 0

    speculative_accepted: int = 0
    speculative_proposed: int = 0


@dataclass
class WorkloadStats:
    """
    Aggregate workload-level statistics.
    """

    sessions_total: int = 0
    sessions_active: int = 0
    sessions_finished: int = 0

    tokens_generated_total: int = 0

    speculative_accepted_total: int = 0
    speculative_proposed_total: int = 0


class SchedulerTelemetry:
    """
    Tracks per-session and workload-level statistics, including
    sequence lengths and speculative decoding behavior.
    """

    def __init__(self) -> None:
        self.sessions: Dict[str, SessionRuntimeStats] = {}
        self.workload = WorkloadStats()

    # --- Session lifecycle ----------------------------------------------

    def on_session_created(self, session: Session) -> None:
        if session.session_id in self.sessions:
            return

        stats = SessionRuntimeStats(
            session_id=session.session_id,
            tenant_id=session.tenant_id,
            request_type=session.request_type,
            prompt_len=len(session.prompt_ids),
            generated_len=len(session.generated_ids),
        )
        self.sessions[session.session_id] = stats
        self.workload.sessions_total += 1
        self.workload.sessions_active += 1

    def on_session_finished(self, session: Session) -> None:
        stats = self.sessions.get(session.session_id)
        if stats is not None:
            stats.generated_len = len(session.generated_ids)
            stats.tokens_generated = len(session.generated_ids)

        if self.workload.sessions_active > 0:
            self.workload.sessions_active -= 1
        self.workload.sessions_finished += 1
        self.workload.tokens_generated_total += len(session.generated_ids)

    # --- Decode / model step hooks --------------------------------------

    def on_decode_step(self, session: Session, task: Task) -> None:
        stats = self.sessions.get(session.session_id)
        if stats is None:
            self.on_session_created(session)
            stats = self.sessions.get(session.session_id)
        if stats is None:
            return

        stats.decode_steps += 1
        stats.generated_len = len(session.generated_ids)
        stats.tokens_generated = len(session.generated_ids)

        if task.result is not None:
            accepted = getattr(task.result, "speculative_accepted", 0) or 0
            proposed = getattr(task.result, "speculative_proposed", 0) or 0
        else:
            accepted = 0
            proposed = 0

        stats.speculative_accepted += accepted
        stats.speculative_proposed += proposed

        self.workload.speculative_accepted_total += accepted
        self.workload.speculative_proposed_total += proposed


class Scheduler:
    def __init__(
        self,
        max_decode_batch_size: int = 16,
        strategy: str | ScheduleStrategy = ScheduleStrategy.FIFO.value,
        microbatch_wait_ms: float = 0.0,
    ) -> None:
        self.max_decode_batch_size = max_decode_batch_size

        if isinstance(strategy, ScheduleStrategy):
            self._strategy = strategy
        else:
            try:
                self._strategy = ScheduleStrategy(str(strategy))
            except ValueError:
                # Fallback for unknown strategy names.
                self._strategy = ScheduleStrategy.FIFO

        # For time-aware microbatching (in seconds).
        self._microbatch_wait_sec: float = float(microbatch_wait_ms) / 1000.0

        # RR cursor over decode waiting queue.
        self._decode_rr_cursor: int = 0

        # Arrival times for decode sessions (session_id -> timestamp).
        self._decode_arrival_times: Dict[str, float] = {}

        self.sessions: Dict[str, Session] = {}

        self._prefill_waitings: List[Session] = []
        self._prefill_runnings: List[Session] = []

        self._decode_waitings: List[Session] = []
        self._decode_runnings: List[Session] = []

        # Telemetry for workload/model/speculation statistics.
        self.telemetry = SchedulerTelemetry()

    def create_session(self, prompt_ids: List[int], sampling: SamplingParams) -> Session:
        sid = str(uuid.uuid4())
        session = Session(session_id=sid, prompt_ids=prompt_ids, sampling=sampling)
        self.sessions[sid] = session
        self.telemetry.on_session_created(session)
        return session

    def add_sessions(self, sessions: List[Session]) -> None:
        for session in sessions:
            self.sessions[session.session_id] = session
            self.telemetry.on_session_created(session)
            if session.status == SessionStatus.PREFILL:
                self._prefill_waitings.append(session)
            elif session.status == SessionStatus.DECODE:
                self._decode_waitings.append(session)
                self._decode_arrival_times[session.session_id] = time.time()

    def get_session(self, session_id: str) -> Optional[Session]:
        return self.sessions.get(session_id)

    def _move_session_to_running(self, session: Session) -> None:
        if session.status == SessionStatus.PREFILL:
            if session in self._prefill_waitings:
                self._prefill_waitings.remove(session)
            self._prefill_runnings.append(session)
        elif session.status == SessionStatus.DECODE:
            if session in self._decode_waitings:
                self._decode_waitings.remove(session)
            self._decode_runnings.append(session)

    def _move_session_to_waiting(self, session: Session) -> None:
        if session.status == SessionStatus.PREFILL:
            if session in self._prefill_runnings:
                self._prefill_runnings.remove(session)
            self._prefill_waitings.append(session)
        elif session.status == SessionStatus.DECODE:
            if session in self._decode_runnings:
                self._decode_runnings.remove(session)
            self._decode_waitings.append(session)
            self._decode_arrival_times[session.session_id] = time.time()

    def _move_session_to_decode_waiting(self, session: Session) -> None:
        if session in self._prefill_runnings:
            self._prefill_runnings.remove(session)
        session.status = SessionStatus.DECODE
        self._decode_waitings.append(session)
        self._decode_arrival_times[session.session_id] = time.time()

    def _finish_session(self, session: Session) -> None:
        if session.status == SessionStatus.DECODE:
            if session in self._decode_runnings:
                self._decode_runnings.remove(session)
        session.status = SessionStatus.FINISHED
        self.telemetry.on_session_finished(session)

    # ---- Helper utilities -------------------------------------------------

    def _remaining_tokens(self, session: Session) -> int:
        max_new = getattr(session.sampling, "max_new_tokens", 0)
        return max(max_new - len(session.generated_ids), 0)

    def _priority_key(self, session: Session) -> Tuple[int, int, float]:
        """
        Lower tuple values have higher priority.

        - priority: lower numeric priority scheduled first
        - remaining tokens: prefer shorter jobs
        - created_at: older sessions first
        """
        remaining = self._remaining_tokens(session)
        return (session.priority, remaining, session.created_at)

    # ---- Generic scoring helpers -----------------------------------------

    def score_latency(self, session: Session) -> Tuple[int, int, float]:
        """
        Latency-oriented score:
        - lower Session.priority first (e.g., interactive vs batch)
        - then fewer remaining tokens
        - then older sessions
        """
        return self._priority_key(session)

    def score_throughput(
        self,
        session: Session,
        target_seq_len: int,
        tokens_per_sec: float | None = None,
    ) -> Tuple[int, float]:
        """
        Throughput-oriented score:
        - padding_cost: prefer sequence lengths close to target_seq_len
        - -tokens_per_sec: prefer sessions observed to run faster

        tokens_per_sec can come from external telemetry; when None, it
        is treated as 0.0 (no preference on speed).
        """
        seq_len = len(session.prompt_ids) + len(session.generated_ids)
        padding_cost = abs(seq_len - target_seq_len)
        speed = float(tokens_per_sec or 0.0)
        return (padding_cost, -speed)

    def score_fairness(self, session: Session) -> Tuple[float, float]:
        """
        Fairness-oriented score:
        - longer waiting since last_step_time first
        - then longer waiting since created_at
        """
        now = time.time()
        wait_since_last = now - session.last_step_time
        wait_since_created = now - session.created_at
        # Use negative so "older" (longer waiting) sessions get lower tuple values.
        return (-wait_since_last, -wait_since_created)

    def score_cost(
        self,
        session: Session,
        cost_per_token: float | None = None,
    ) -> Tuple[int, float, int]:
        """
        Cost-oriented score:
        - Session.priority: lower means higher business value
        - total remaining cost = cost_per_token * remaining_tokens
        - current sequence length as a weak tiebreaker

        cost_per_token can be derived from model size, KV usage, or
        external billing; when None, it defaults to 1.0.
        """
        remaining = self._remaining_tokens(session)
        per_token = float(cost_per_token or 1.0)
        total_cost = per_token * remaining
        seq_len = len(session.prompt_ids) + len(session.generated_ids)
        return (session.priority, total_cost, seq_len)

    def score_interactive(self, session: Session) -> Tuple[int, int, float, float]:
        """
        Interactive UX score:
        - latency priority / remaining tokens (via score_latency)
        - plus time since last token step to favor sessions that have
          not advanced recently (for smoother streaming).
        """
        priority, remaining, created_at = self.score_latency(session)
        now = time.time()
        wait_since_last = now - session.last_step_time
        # Negative so longer-waiting sessions get lower scores.
        return (priority, remaining, created_at, -wait_since_last)

    # ---- Dynamic strategy helper -----------------------------------------

    def _pick_decode_sessions_auto(self) -> List[Session]:
        """
        Dynamic strategy that chooses between interactive/latency-focused and
        fairness-focused ordering based on current waiting times.

        - When some sessions have waited "too long" since last_step_time,
          sort by score_fairness (to avoid starvation).
        - Otherwise, sort by score_interactive to keep active streams moving
          while honoring priority and remaining length.
        """
        if not self._decode_waitings:
            return []

        sessions = list(self._decode_waitings)
        now = time.time()
        max_wait_since_last = max(now - s.last_step_time for s in sessions)

        # Fairness threshold in seconds; tie it loosely to microbatch wait if set.
        fairness_threshold = max(0.5, self._microbatch_wait_sec * 2.0)

        if max_wait_since_last >= fairness_threshold:
            ordered = sorted(sessions, key=self.score_fairness)
        else:
            ordered = sorted(sessions, key=self.score_interactive)

        return ordered[: self.max_decode_batch_size]

    def _pick_prefill_batch(self) -> Optional[BatchTask]:
        """
        Currently prefill is always simple FIFO.
        Strategies are primarily applied to decode scheduling; changing
        prefill ordering has smaller impact and is left straightforward
        for now.
        """
        if self._strategy == ScheduleStrategy.PREFILL_DECODE_BIASED:
            # When decode backlog is high, skip new prefills to keep
            # interactive streams moving.
            decode_backlog = len(self._decode_waitings) + len(self._decode_runnings)
            if decode_backlog >= self.max_decode_batch_size:
                return None

        batch_size = 2

        if not self._prefill_waitings:
            return None

        batch_sessions: List[Session] = []
        for _ in range(min(batch_size, len(self._prefill_waitings))):
            batch_sessions.append(self._prefill_waitings.pop(0))

        if not batch_sessions:
            return None

        for s in batch_sessions:
            self._prefill_runnings.append(s)

        return BatchTask(
            stage=0,
            is_prefill=True,
            tasks=[Task.from_session(s) for s in batch_sessions],
        )

    def _pick_decode_sessions_fifo(self) -> List[Session]:
        if not self._decode_waitings:
            return []

        candidates = list(self._decode_waitings)
        candidates.sort(key=lambda s: (s.last_step_time, s.created_at))
        return candidates[: self.max_decode_batch_size]

    def _pick_decode_sessions_fifo_time_aware(self) -> List[Session]:
        if not self._decode_waitings:
            return []

        if self._microbatch_wait_sec <= 0.0:
            return self._pick_decode_sessions_fifo()

        now = time.time()
        capacity = self.max_decode_batch_size

        old_enough: List[Session] = []
        for s in self._decode_waitings:
            arrival = self._decode_arrival_times.get(s.session_id, now)
            if now - arrival >= self._microbatch_wait_sec:
                old_enough.append(s)
            if len(old_enough) >= capacity:
                break

        if old_enough:
            return old_enough[:capacity]

        # Avoid deadlock in case nothing is running: schedule immediately.
        if not self._decode_runnings:
            return self._pick_decode_sessions_fifo()

        return []

    def _pick_decode_sessions_shortest_job_first(self) -> List[Session]:
        if not self._decode_waitings:
            return []

        sorted_sessions = sorted(
            self._decode_waitings,
            key=self._remaining_tokens,
        )
        return sorted_sessions[: self.max_decode_batch_size]

    def _pick_decode_sessions_fair_round_robin(self) -> List[Session]:
        n_wait = len(self._decode_waitings)
        capacity = self.max_decode_batch_size
        if n_wait == 0 or capacity <= 0:
            return []

        cursor = self._decode_rr_cursor % max(n_wait, 1)
        picks: List[Session] = []
        idx = cursor
        limit = min(capacity, n_wait)
        while len(picks) < limit:
            picks.append(self._decode_waitings[idx])
            idx = (idx + 1) % n_wait

        self._decode_rr_cursor = idx
        return picks

    def _pick_decode_sessions_prefill_decode_biased(self) -> List[Session]:
        """
        Decode-biased scheduling: when decode backlog is high, always
        pick a full decode batch. When backlog is light, fall back to FIFO.
        """
        if not self._decode_waitings:
            return []

        backlog = len(self._decode_waitings)
        if backlog >= self.max_decode_batch_size:
            return self._pick_decode_sessions_fifo()

        return self._pick_decode_sessions_fifo()

    def _pick_decode_sessions_priority(self) -> List[Session]:
        if not self._decode_waitings:
            return []

        sorted_sessions = sorted(
            self._decode_waitings,
            key=self._priority_key,
        )
        return sorted_sessions[: self.max_decode_batch_size]

    def _pick_decode_batch(self) -> Optional[BatchTask]:
        if not self._decode_waitings:
            return None

        if self._strategy == ScheduleStrategy.FIFO:
            sessions = self._pick_decode_sessions_fifo()
        elif self._strategy == ScheduleStrategy.FIFO_TIME_AWARE:
            sessions = self._pick_decode_sessions_fifo_time_aware()
        elif self._strategy == ScheduleStrategy.SHORTEST_JOB_FIRST:
            sessions = self._pick_decode_sessions_shortest_job_first()
        elif self._strategy == ScheduleStrategy.FAIR_ROUND_ROBIN:
            sessions = self._pick_decode_sessions_fair_round_robin()
        elif self._strategy == ScheduleStrategy.PREFILL_DECODE_BIASED:
            sessions = self._pick_decode_sessions_prefill_decode_biased()
        elif self._strategy == ScheduleStrategy.PRIORITY:
            sessions = self._pick_decode_sessions_priority()
        elif self._strategy == ScheduleStrategy.AUTO:
            sessions = self._pick_decode_sessions_auto()
        else:
            sessions = self._pick_decode_sessions_fifo()

        if not sessions:
            return None

        # Move chosen sessions from waiting -> running.
        for s in sessions:
            self._decode_runnings.append(s)
            if s in self._decode_waitings:
                self._decode_waitings.remove(s)

        return BatchTask(
            stage=0,
            is_prefill=False,
            tasks=[Task.from_session(s) for s in sessions],
        )

    def schedule(self) -> tuple[BatchTask, BatchTask]:
        """
        基于当前所有 Session 的状态，给出：
        - 需要做 prefill 的 batch（PREFILL 状态）
        - 需要做 decode 的 batch（DECODE 状态，按时间片/公平性限制 batch 大小）

        具体的模型执行（run_prefill / run_decode）由上层 engine 完成。
        """
        if not self.sessions:
            return None, None

        prefill_batch = self._pick_prefill_batch()
        decode_batch = self._pick_decode_batch()

        return prefill_batch, decode_batch

    def _update_session_from_task(self, session: Session, task: Task) -> None:
        if task.result is None:
            return

        if task.dirty_history:
            session.generated_ids = task.generated_ids.copy()
            session.generated_logits = task.generated_logits.copy()
            task.dirty_history = False

        next_ids = task.result.next_tokens
        if next_ids:
            session.generated_ids.extend(next_ids)

        next_logits = task.result.next_logits
        if next_logits:
            session.generated_logits.extend(next_logits)

    def update_sessions(self, batch: BatchTask) -> None:
        """
        基于模型执行层返回的 Task 列表，更新调度器中的 Session 状态。
        """
        if not batch:
            return

        for t in batch.tasks:
            session = self.sessions.get(t.session_id)
            if session is None:
                continue

            if not t.finished:
                self._move_session_to_waiting(session)
                continue

            if session.status == SessionStatus.PREFILL:
                self._update_session_from_task(session, t)
                session.position = len(session.prompt_ids)
                self._move_session_to_decode_waiting(session)
            else:
                self._update_session_from_task(session, t)
                session.position += 1
                session.last_step_time = time.time()

                # Update telemetry with latest model/sequence/speculation stats.
                self.telemetry.on_decode_step(session, t)

                if (
                    session.sampling.stop_token_id is not None
                    and t.result.next_tokens[-1] == session.sampling.stop_token_id
                ):
                    self._finish_session(session)
                elif session.is_finished():
                    self._finish_session(session)
                else:
                    self._move_session_to_waiting(session)

    def clear_finished_sessions(self) -> None:
        """
        从调度器中批量移除所有已处于 FINISHED 状态的 Session。
        """
        finished_ids = [
            sid for sid, s in self.sessions.items() if s.status == SessionStatus.FINISHED
        ]
        for sid in finished_ids:
            del self.sessions[sid]
