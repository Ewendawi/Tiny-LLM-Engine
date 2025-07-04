from typing import List, Dict, Any, Tuple, Callable
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol
import threading

import torch.multiprocessing as mp
import torch.distributed as dist
import queue

from llm_engine.utils.helper import find_open_port 
from llm_engine.utils.logger import ev_logger, setup_logger_level
from llm_engine.utils.session import Task, BatchTask
from llm_engine.utils.rank_config import RankConfigs, RankConfig
from llm_engine.engines.model_runner import ModelRunner
from llm_engine.utils.config import ModelConfig


class taskCallback(Protocol):
    def pp_update_task(self, tasks: BatchTask, error = None) -> None:
        ...


class TaskType(Enum):
    PREFILL = "prefill"
    DECODE = "decode"
    FREE_KV = "free_kv"
    SHUTDOWN = "shutdown"


class PipelineScheduleStrategy(Enum):
    """
    Scheduling strategies for pipeline-parallel execution.

    Strategy can be selected via model_config.extra_kwargs["pp_schedule_strategy"].
    """

    FIFO = "fifo"
    FIFO_TIME_AWARE = "fifo_time_aware"
    PRIORITY = "priority"
    SHORTEST_JOB_FIRST = "shortest_job_first"
    FAIR_ROUND_ROBIN = "fair_round_robin"
    PREFILL_DECODE_BIASED = "prefill_decode_biased"
    PIPELINE_AWARE = "pipeline_aware"

def _worker_main(
    worker_id: int,
    model_cls,
    model_name: str,
    rank_configs: RankConfigs,
    model_config: ModelConfig,
    task_queue: mp.Queue,
    result_queue: mp.Queue,
    log_level: int,
) -> None:
    setup_logger_level(log_level)

    ev_logger().debug(f"[Worker {worker_id}] Starting worker process.")

    rank = worker_id

    worker_config = rank_configs.get_rank_config(rank)
    if worker_config is None:
        raise ValueError(f"Worker config for rank {rank} not found.")
    backend = rank_configs.backend

    if dist.is_available() and not dist.is_initialized():
        init_method = rank_configs.init_method 
        dist.init_process_group(
            backend=backend,
            init_method=init_method,
            rank=rank,
            world_size=rank_configs.get_world_size(),
        )

    tp_group = None
    # all group should be created on all ranks
    for stage in range(rank_configs.get_stage_size()):
        _group_ranks = rank_configs.get_stage_ranks(stage=stage)
        _tp_group = dist.new_group(ranks=_group_ranks, backend=rank_configs.backend)
        if stage == worker_config.stage:
            tp_group = _tp_group

    runner = ModelRunner(
        model_cls=model_cls,
        model_name=model_name,
        model_config=model_config,
        n_stages=rank_configs.get_stage_size(),
        tp_group=tp_group,
        rank_config=worker_config,
    )

    ev_logger().debug(f"[Worker {worker_id}] Initialized and entering main loop.")

    while True:
        ev_logger().debug(f"[Worker {worker_id}] Waiting for task...")
        try:
            cmd, batch, extra = task_queue.get(timeout=1.0)
        except queue.Empty:
            continue
        except Exception as e:  # noqa: BLE001
            ev_logger().error(f"[Worker {worker_id}] Exception while getting task: {repr(e)}")
            continue
        if cmd == TaskType.SHUTDOWN.value:
            break
        elif cmd == TaskType.PREFILL.value:
            try:
                ev_logger().debug(f"[Worker {worker_id}] Running prefill for batch {batch.batch_id}.")
                runner.run_prefill(batch)
                ev_logger().debug(f"[Worker {worker_id}] Finished prefill for batch {batch.batch_id}.")
                result_queue.put((worker_id, batch, None, cmd))
            except Exception as e:  # noqa: BLE001
                result_queue.put((worker_id, batch, repr(e), cmd))
                break
        elif cmd == TaskType.DECODE.value:
            try:
                ev_logger().debug(f"[Worker {worker_id}] Running decode for batch {batch.batch_id}.")
                runner.run_decode(batch)
                ev_logger().debug(f"[Worker {worker_id}] Finished decode for batch {batch.batch_id}.")
                result_queue.put((worker_id, batch, None, cmd))
            except Exception as e:  # noqa: BLE001
                result_queue.put((worker_id, batch, repr(e), cmd))
                break
        elif cmd == TaskType.FREE_KV.value:
            # 释放指定 session 的 KV cache，避免长时间运行时泄露。
            session_ids = extra or []
            if isinstance(session_ids, str):
                session_ids = [session_ids]
            try:
                runner.free_kv_cache(session_ids=session_ids)
                result_queue.put((worker_id, None, None, cmd))
            except Exception as e:  # noqa: BLE001
                result_queue.put((worker_id, None, repr(e), cmd))

@dataclass
class EngineWorker:
    worker_id: str
    stage: int
    process: mp.Process
    task_queue: mp.Queue

@dataclass
class EnginePPWorker():
    stage: int
    tp_workers: List[EngineWorker]


class BasePipelineScheduler:
    """
    Engine-side Pipeline Scheduler.
    Orchestrates the execution of micro-batches across multiple workers.
    """
    def __init__(
        self,
        model_cls,
        model_name: str,
        task_callback: taskCallback,
        rank_configs,
        model_config: ModelConfig,
        stage_worker_size: int = 1,
    ):
        self.pp_world_size = rank_configs.get_stage_size()
        self.stage_worker_size = stage_worker_size
        # self.engine = engine
        self._model_cls = model_cls
        self._model_name = model_name
        self._rank_configs = rank_configs
        self._model_config = model_config
        self.task_callback = task_callback

        # Track task arrival time (by batch_id) for time-aware strategies.
        self._task_arrival_times: Dict[str, float] = {}

        self.task_waitings: Dict[int, List[BatchTask]] = {}
        self.task_runnings: Dict[int, Dict[str, BatchTask]] = {}
        for stage in range(self.pp_world_size):
            self.task_waitings[stage] = []
            self.task_runnings[stage] = {}

        # stage workers
        self._worker_group: Dict[int, EnginePPWorker] = {}
        self._all_workers: Dict[str, EngineWorker] = {}
        self._result_queue: mp.Queue | None = mp.Queue()
        self._result_thread = threading.Thread(target=self._result_thread_main, daemon=True)
        self._result_thread.start()

        for worker_config in self._rank_configs.ranks.values():
            q: mp.Queue = mp.Queue()
            p = mp.Process(
                target=_worker_main,
                args=(
                    worker_config.rank,
                    self._model_cls,
                    self._model_name,
                    self._rank_configs,
                    self._model_config,
                    q,
                    self._result_queue,
                    ev_logger().getEffectiveLevel(),
                ),
            )
            p.daemon = True
            p.start()
            ev_logger().debug(f"[PP Scheduler] Started worker process {worker_config.rank} for stage {worker_config.stage}.")
            worker = EngineWorker(
                worker_id=str(worker_config.rank),
                stage=worker_config.stage,
                process=p,
                task_queue=q,
            )
            self._all_workers[worker.worker_id] = worker
            pp_worker = self._worker_group.get(worker.stage)
            if pp_worker is None:
                pp_worker = EnginePPWorker(
                    stage=worker.stage,
                    tp_workers=[],
                )
                self._worker_group[worker.stage] = pp_worker
            pp_worker.tp_workers.append(worker)

    def _result_thread_main(self):
        while True:
            try:
                result = self._result_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            except Exception as e:  # noqa: BLE001
                ev_logger().info(f"[PP Scheduler] Exception in result thread: {repr(e)}")
                continue

            if result is None:
                continue

            rank, updated_batch, error, cmd = result

            if cmd == TaskType.SHUTDOWN.value:
                continue
            elif cmd in (TaskType.PREFILL.value, TaskType.DECODE.value):
                ev_logger().debug(f"[PP Scheduler] Received result for batch {updated_batch.batch_id} from worker {rank} with error: {error}")
                if self.is_running(updated_batch):
                    self._task_did_finish(updated_batch, error)
                else:
                    # already removed
                    # could from TP worker
                    ev_logger().debug(f"[PP Scheduler] Ignoring result for batch {updated_batch.batch_id} as it is no longer running.")
                    continue
            elif cmd == TaskType.FREE_KV.value:
                # nothing to do
                continue

    def add_batch(self, task: BatchTask) -> None:
        """
        Adds a new batch task to the scheduler.
        """
        if task is None:
            return
        if task.batch_id not in self._task_arrival_times:
            self._task_arrival_times[task.batch_id] = time.time()
        self.task_waitings[task.stage].append(task)
        ev_logger().debug(f"[PP Scheduler] Added task {task.batch_id} at stage {task.stage}.")

    def is_running(self, task:BatchTask) -> bool:
        if task is None:
            return False

        _runnings = self.task_runnings.get(task.stage)
        if _runnings and task.batch_id in _runnings:
            return True
        return False

    def remove_task(self, task: BatchTask) -> bool:
        """
        Removes a task from the scheduler.
        """
        if self.is_running(task):
            return False
        if task:
            self._task_arrival_times.pop(task.batch_id, None)
            stage_tasks = self.task_waitings.get(task.stage, [])
            if task in stage_tasks:
                stage_tasks.remove(task)
        return True

    def schedule(self) -> List[BatchTask]:
        """
        Schedules tasks for execution in micro-batches.
        Returns a list of tasks ready for processing.
        """
        raise NotImplementedError

    def tick(self) -> None:
        """
        Advances the scheduler by one tick, moving tasks to the next stage.
        """
        stage_tasks = self.schedule()

        for batch_task in stage_tasks:
            # TODO: performance consideration: avoid remove from list
            self.task_waitings[batch_task.stage].remove(batch_task)
            self.task_runnings[batch_task.stage][batch_task.batch_id] = batch_task
            self.dispatch_task(batch_task)

    def dispatch_task(self, task: BatchTask) -> None:
        # Dispatch logic to send task to the correct worker
        if not task:
            return
        pp_worker = self._worker_group.get(task.stage)
        if pp_worker is None:
            return
        cmd = TaskType.PREFILL.value if task.is_prefill else TaskType.DECODE.value

        for tp_worker in pp_worker.tp_workers:
            ev_logger().debug(f"[PP Scheduler] Dispatching task {task.batch_id} to worker {tp_worker.worker_id} at stage {tp_worker.stage}.")
            tp_worker.task_queue.put((cmd, task, None))

    def notify_task_finished(self, task: BatchTask, error = None) -> None:
        # notify the engine that a task has finished
        self.task_callback.pp_update_task(task, error)

        ev_logger().debug(f"[PP Scheduler] Task {task.batch_id} finished at stage {task.stage}.")

    def _task_did_finish(self, task: BatchTask, error = None):

        ev_logger().debug(f"[PP Scheduler] Task {task.batch_id} finished at stage {task.stage} with error: {error}")

        if error:
            # Handle error logging or cleanup if necessary
            self.task_runnings[task.stage].pop(task.batch_id, None)
            self.remove_task(task)
            self.notify_task_finished(task, error)
            return

        task_stage = task.stage

        if task_stage < self.pp_world_size - 1:
            # Move to next stage
            self.task_runnings[task.stage].pop(task.batch_id, None)
            task.stage += 1
            self.task_waitings[task.stage].append(task)
            # Reset arrival time for the new stage.
            self._task_arrival_times[task.batch_id] = time.time()
            self.tick()
        else:
            # Final stage, task is complete
            self.task_runnings[task.stage].pop(task.batch_id, None)
            self.remove_task(task)

            self.notify_task_finished(task)

    def broadcast_free_kv(self, sids: List[str]) -> None:
        for worker in self._all_workers.values():
            worker.task_queue.put(("free_kv", None, sids))

    def shutdown(self) -> None:
        for worker in self._all_workers.values():
            worker.task_queue.put(("shutdown", None, None))

        for worker in self._all_workers.values():
            worker.process.join(timeout=5.0)

class PipelineScheduler(BasePipelineScheduler):

    def __init__(
        self,
        model_cls,
        model_name: str,
        task_callback: taskCallback,
        rank_configs,
        model_config: ModelConfig,
        stage_worker_size: int = 1,
    ):
        super().__init__(
            model_cls=model_cls,
            model_name=model_name,
            task_callback=task_callback,
            rank_configs=rank_configs,
            model_config=model_config,
            stage_worker_size=stage_worker_size,
        )

        extra = self._model_config.extra_kwargs or {}
        strategy_name = extra.get("pp_schedule_strategy", PipelineScheduleStrategy.FIFO.value)
        try:
            self._strategy = PipelineScheduleStrategy(strategy_name)
        except ValueError:
            ev_logger().warning(
                f"[PP Scheduler] Unknown pp_schedule_strategy='{strategy_name}', "
                f"falling back to '{PipelineScheduleStrategy.FIFO.value}'."
            )
            self._strategy = PipelineScheduleStrategy.FIFO

        # For time-aware batching (in milliseconds).
        self._microbatch_wait_sec: float = float(extra.get("pp_microbatch_wait_ms", 0.0)) / 1000.0

        # Per-stage round-robin cursors for FAIR_ROUND_ROBIN strategy.
        self._fair_rr_cursors: Dict[int, int] = {
            stage: 0 for stage in range(self.pp_world_size)
        }

    # ---- Helper utilities -------------------------------------------------

    def _stage_capacity(self, stage: int) -> int:
        running_tasks = self.task_runnings[stage]
        return max(self.stage_worker_size - len(running_tasks), 0)

    def _estimate_batch_remaining_tokens(self, batch: BatchTask) -> int:
        remaining = 0
        for t in batch.tasks:
            max_new = getattr(t.sampling, "max_new_tokens", 0)
            remaining += max(max_new - len(t.generated_ids), 0)
        return remaining

    def _priority_key(self, batch: BatchTask) -> Tuple[int, int, float]:
        # Lower tuple values have higher priority.
        # 0: decode before prefill
        is_decode_score = 0 if not batch.is_prefill else 1
        remaining = self._estimate_batch_remaining_tokens(batch)
        arrival = self._task_arrival_times.get(batch.batch_id, 0.0)
        return (is_decode_score, remaining, arrival)

    # ---- Concrete strategies ---------------------------------------------

    def _schedule_fifo(self) -> List[BatchTask]:
        scheduled_batches: List[BatchTask] = []
        for stage in range(self.pp_world_size):
            capacity = self._stage_capacity(stage)
            if capacity <= 0:
                continue

            stage_tasks = self.task_waitings[stage]
            if not stage_tasks:
                continue

            mb_tasks = stage_tasks[:capacity]
            scheduled_batches.extend(mb_tasks)

        return scheduled_batches

    def _schedule_fifo_time_aware(self) -> List[BatchTask]:
        scheduled_batches: List[BatchTask] = []
        now = time.time()

        for stage in range(self.pp_world_size):
            capacity = self._stage_capacity(stage)
            if capacity <= 0:
                continue

            stage_tasks = self.task_waitings[stage]
            if not stage_tasks:
                continue

            if self._microbatch_wait_sec <= 0.0:
                mb_tasks = stage_tasks[:capacity]
                scheduled_batches.extend(mb_tasks)
                continue

            old_enough: List[BatchTask] = []
            for task in stage_tasks:
                arrival = self._task_arrival_times.get(task.batch_id, now)
                if now - arrival >= self._microbatch_wait_sec:
                    old_enough.append(task)
                if len(old_enough) >= capacity:
                    break

            if old_enough:
                mb_tasks = old_enough
            elif len(self.task_runnings[stage]) == 0:
                # Avoid deadlock: if nothing is running at this stage,
                # schedule immediately even if tasks are "young".
                mb_tasks = stage_tasks[:capacity]
            else:
                mb_tasks = []

            scheduled_batches.extend(mb_tasks)

        return scheduled_batches

    def _schedule_shortest_job_first(self) -> List[BatchTask]:
        scheduled_batches: List[BatchTask] = []

        for stage in range(self.pp_world_size):
            capacity = self._stage_capacity(stage)
            if capacity <= 0:
                continue

            stage_tasks = self.task_waitings[stage]
            if not stage_tasks:
                continue

            sorted_tasks = sorted(
                stage_tasks,
                key=self._estimate_batch_remaining_tokens,
            )
            mb_tasks = sorted_tasks[:capacity]
            scheduled_batches.extend(mb_tasks)

        return scheduled_batches

    def _schedule_fair_round_robin(self) -> List[BatchTask]:
        scheduled_batches: List[BatchTask] = []

        for stage in range(self.pp_world_size):
            capacity = self._stage_capacity(stage)
            stage_tasks = self.task_waitings[stage]
            n_wait = len(stage_tasks)

            if capacity <= 0 or n_wait == 0:
                continue

            cursor = self._fair_rr_cursors.get(stage, 0) % max(n_wait, 1)
            picks: List[BatchTask] = []
            idx = cursor
            limit = min(capacity, n_wait)
            while len(picks) < limit:
                picks.append(stage_tasks[idx])
                idx = (idx + 1) % n_wait

            self._fair_rr_cursors[stage] = idx
            scheduled_batches.extend(picks)

        return scheduled_batches

    def _schedule_prefill_decode_biased(self) -> List[BatchTask]:
        scheduled_batches: List[BatchTask] = []

        for stage in range(self.pp_world_size):
            capacity = self._stage_capacity(stage)
            if capacity <= 0:
                continue

            stage_tasks = self.task_waitings[stage]
            if not stage_tasks:
                continue

            if stage == 0:
                decode_tasks = [t for t in stage_tasks if not t.is_prefill]
                prefill_tasks = [t for t in stage_tasks if t.is_prefill]

                chosen: List[BatchTask] = []
                for t in decode_tasks:
                    if len(chosen) >= capacity:
                        break
                    chosen.append(t)
                if len(chosen) < capacity:
                    for t in prefill_tasks:
                        if len(chosen) >= capacity:
                            break
                        chosen.append(t)
                mb_tasks = chosen
            else:
                # For deeper stages, simple FIFO is sufficient.
                mb_tasks = stage_tasks[:capacity]

            scheduled_batches.extend(mb_tasks)

        return scheduled_batches

    def _schedule_pipeline_aware(self) -> List[BatchTask]:
        """
        Pipeline-aware scheduling: prioritize deeper stages first to keep
        the pipeline as full as possible.
        """
        scheduled_batches: List[BatchTask] = []

        for stage in range(self.pp_world_size - 1, -1, -1):
            capacity = self._stage_capacity(stage)
            if capacity <= 0:
                continue

            stage_tasks = self.task_waitings[stage]
            if not stage_tasks:
                continue

            mb_tasks = stage_tasks[:capacity]
            scheduled_batches.extend(mb_tasks)

        return scheduled_batches

    def _schedule_priority(self) -> List[BatchTask]:
        """
        Priority scheduling: decode batches first, then those with fewer
        remaining tokens and longer waiting time.
        """
        scheduled_batches: List[BatchTask] = []

        for stage in range(self.pp_world_size):
            capacity = self._stage_capacity(stage)
            if capacity <= 0:
                continue

            stage_tasks = self.task_waitings[stage]
            if not stage_tasks:
                continue

            sorted_tasks = sorted(stage_tasks, key=self._priority_key)
            mb_tasks = sorted_tasks[:capacity]
            scheduled_batches.extend(mb_tasks)

        return scheduled_batches

    def schedule(self) -> List[BatchTask]:
        """
        Schedules tasks for execution in micro-batches.
        Returns a list of tasks ready for processing.
        """
        if self._strategy == PipelineScheduleStrategy.FIFO:
            return self._schedule_fifo()
        if self._strategy == PipelineScheduleStrategy.FIFO_TIME_AWARE:
            return self._schedule_fifo_time_aware()
        if self._strategy == PipelineScheduleStrategy.SHORTEST_JOB_FIRST:
            return self._schedule_shortest_job_first()
        if self._strategy == PipelineScheduleStrategy.FAIR_ROUND_ROBIN:
            return self._schedule_fair_round_robin()
        if self._strategy == PipelineScheduleStrategy.PREFILL_DECODE_BIASED:
            return self._schedule_prefill_decode_biased()
        if self._strategy == PipelineScheduleStrategy.PIPELINE_AWARE:
            return self._schedule_pipeline_aware()
        if self._strategy == PipelineScheduleStrategy.PRIORITY:
            return self._schedule_priority()

        # Fallback – should not normally be hit.
        return self._schedule_fifo()
