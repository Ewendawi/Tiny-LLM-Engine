from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import queue
import threading
import time
import uuid

from transformers import AutoTokenizer

from llm_engine.utils.logger import ev_logger

from llm_engine.engines.pp_scheduler import PipelineScheduler
from llm_engine.engines.model_runner import ModelRunner
from llm_engine.engines.speculator import Speculator
from llm_engine.scheduler import Scheduler
from llm_engine.utils.session import SamplingParams, BatchTask, Session
from llm_engine.utils.rank_config import RankConfigs
from llm_engine.utils.config import EngineConfig, ModelConfig
from llm_engine.utils.helper import model_cls_from_name


class LLMEngine:
    def __init__(
        self,
        model_name: str | None = None,
        config: Dict | EngineConfig | None = None,
    ) -> None:
        if isinstance(config, EngineConfig):
            self.engine_config = config
            if model_name is None:
                model_name = config.model_name
        else:
            if config is None:
                config = {}
            if model_name is None:
                raise ValueError("model_name must be provided if config is a dict or None")
            
            _rank_configs = None
            rank_config_data = config.get("rank_config", None)
            if rank_config_data:
                _rank_configs = RankConfigs(rank_config_data)
            
            self.engine_config = EngineConfig(
                model_name=model_name,
                max_batch_size=config.get("max_batch_size", 16),
                stage_worker_size=config.get("stage_worker_size", 1),
                rank_configs=_rank_configs,
                speculative_draft_config=config.get("speculative_draft_config"),
                use_custom_tokenizer=config.get("use_custom_tokenizer", False),
                model_config=ModelConfig(
                    model_name=model_name,
                    extra_kwargs=config
                )
            )

        self._model_name = self.engine_config.model_name
        # For backward compatibility logging
        if self.engine_config.model_config is None:
             # Should be handled by post_init
             self.engine_config.model_config = ModelConfig(model_name=self._model_name)
        self._config = self.engine_config.model_config.extra_kwargs

        ev_logger().info(f"Initializing LLMEngine with config: {self.engine_config}")

        _rank_configs = self.engine_config.rank_configs
        if _rank_configs:
            log_string = f"Using RankConfigs:\n world size {_rank_configs.get_world_size()}, pipeline size {_rank_configs.get_stage_size()}"
            for stage in range(_rank_configs.get_stage_size()):
                ranks = _rank_configs.get_stage_ranks(stage)
                log_string += f"\n Stage:{stage}, Backend: {_rank_configs.get_stage_backend(stage)}, TP ranks:"
                for rank in ranks: 
                    rc = _rank_configs.get_rank_config(rank)
                    if rc:
                        log_string += f" ({rc.rank},{rc.device})"
            ev_logger().info(log_string)

        model_cls = model_cls_from_name(self._model_name, _rank_configs)
        if model_cls is None:
            raise ValueError(f"Unsupported model: {self._model_name}") 
        
        ev_logger().info(f"Initializing LLMEngine for model {self._model_name} on {model_cls.__name__}") 

        # Tokenizer for text <-> ids.
        use_custom_tokenizer = self.engine_config.use_custom_tokenizer
        if use_custom_tokenizer:
            tokenizer_cls = model_cls.custom_tokenizer(self._model_name)
            self.tokenizer = tokenizer_cls(repo_id=self._model_name, apply_chat_template=False)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        if _rank_configs and _rank_configs.get_world_size() > 1:
            self.pp_scheduler = PipelineScheduler(
                model_cls=model_cls,
                model_name=self._model_name,
                task_callback=self,
                rank_configs=_rank_configs,
                model_config=self.engine_config.model_config,
                stage_worker_size=self.engine_config.stage_worker_size,
            )
            self.model_runner = None  # type: ignore[assignment]
        else:
            self.model_runner = ModelRunner(
                model_cls=model_cls,
                model_name=self._model_name,
                model_config=self.engine_config.model_config,
            )
            self.pp_scheduler = None

        # Optional speculative decoding support 
        # When `speculative_draft_config` is provided in config, we create
        # a second runner as draft model Q and wrap both in a Speculator.
        self._init_draft_runner_if_need(self.engine_config.speculative_draft_config)

        # Scheduler configuration (single-node, non-pipeline).
        schedule_strategy = self._config.get("schedule_strategy", "fifo")
        schedule_microbatch_wait_ms = float(
            self._config.get("schedule_microbatch_wait_ms", 0.0)
        )
        self.scheduler = Scheduler(
            max_decode_batch_size=self.engine_config.max_batch_size,
            strategy=schedule_strategy,
            microbatch_wait_ms=schedule_microbatch_wait_ms,
        )

    def _init_draft_runner_if_need(self, draft_config: ModelConfig | None) -> None:
        self.speculator = None
        self.draft_runner = None  # type: ignore[assignment]
        if draft_config is not None and self.pp_scheduler is None:
            draft_model_name = draft_config.get("model_name", None)
            ev_logger().info(
                f"Initializing draft runner for speculative decoding: {draft_model_name}"
            )
            draft_model_cls = model_cls_from_name(draft_model_name, None) 
            if draft_model_cls is None:
                raise ValueError(f"Unsupported model: {draft_model_name}")
            self.draft_runner = ModelRunner(
                model_cls=draft_model_cls,
                model_name=draft_model_name,
                config=draft_config,
            )
            self.speculator = Speculator(
                main_runner=self.model_runner,
                draft_runner=self.draft_runner,
                block_size=draft_config.get("speculative_block_size", 1),
            )
            ev_logger().info("Speculative decoding enabled.")

    def _tick(self) -> None:
        prefill_batch, decode_batch = self.scheduler.schedule()

        if self.pp_scheduler is None:
            if prefill_batch:
                if self.speculator is not None:
                    # Speculative decoding: Q proposes, P verifies.
                    self.speculator.run_prefill(prefill_batch)
                else:
                    self.model_runner.run_prefill(prefill_batch)
                self._update_task(prefill_batch)
            if decode_batch:
                if self.speculator is not None:
                    # Speculative decoding: Q proposes, P verifies.
                    self.speculator.run_decode(decode_batch)
                else:
                    self.model_runner.run_decode(decode_batch)
                self._update_task(decode_batch)
        else:
            # TODO: two pp schedulers?
            self.pp_scheduler.add_batch(prefill_batch)
            self.pp_scheduler.add_batch(decode_batch)
            self.pp_scheduler.tick()
    
    def pp_update_task(self, tasks: BatchTask, error = None) -> None:
        self._update_task(tasks, error)
        self._tick()

    def _update_task(self, tasks: BatchTask, error = None) -> None:
        if not tasks:
            return
        self.scheduler.update_sessions(tasks)

    def generate(self, texts: List[str], sampling: SamplingParams) -> List[str]:
        """
        Blocking text generation in batch using the shared Scheduler loop.
        """
        sessions = []
        for text in texts:
            prompt_ids = self.tokenizer.encode(text)
            session = self.scheduler.create_session(prompt_ids, sampling)
            sessions.append(session)

        self.scheduler.add_sessions(sessions)

        self._tick()
        while not all(s.is_finished() for s in sessions):
            # wait for all sessions to finish
            if self.pp_scheduler is not None:
                time.sleep(0.01)
            else:
                self._tick()

        results = []
        try:
            for s in sessions:
                all_ids = s.prompt_ids + s.generated_ids
                result_text = self.tokenizer.decode(all_ids)
                results.append(result_text)
            return results
        finally:
            sids = [s.session_id for s in sessions]
            self._free_kv_cache(sids)
            

    def stream_generate(self, texts: List[str], sampling: SamplingParams):
        """
        Streaming generation in batch: yields (index, token) tuples as they are generated.
        """
        sessions = []
        for text in texts:
            prompt_ids = self.tokenizer.encode(text)
            session = self.scheduler.create_session(prompt_ids, sampling)
            sessions.append(session)

        self.scheduler.add_sessions(sessions)

        prev_lens = [0] * len(sessions)
        try:
            self._tick()
            while not all(s.is_finished() for s in sessions):
                if self.pp_scheduler is not None:
                    time.sleep(0.01)
                else:
                    self._tick()
                for i, s in enumerate(sessions):
                    if len(s.generated_ids) > prev_lens[i]:
                        new_ids = s.generated_ids[prev_lens[i]:]
                        prev_lens[i] = len(s.generated_ids)
                        yield (i, self.tokenizer.decode(new_ids))
        finally:
            sids = [s.session_id for s in sessions]
            self._free_kv_cache(sids)

    def _free_kv_cache(self, sids: List[str]) -> None:
        # Clean up scheduler state; KVPool cleanup (if any) should be
        # handled by the model_runner / engine if needed.
        if self.model_runner is not None:
            self.model_runner.free_kv_cache(sids)
        elif self.pp_scheduler is not None:
            self.pp_scheduler.broadcast_free_kv(sids)

    def shutdown(self) -> None:
        if self.pp_scheduler is not None:
            self.pp_scheduler.shutdown()


@dataclass
class _BaseJob:
    job_id: str
    prompts: List[str]
    sampling: SamplingParams


@dataclass
class GenerateJob(_BaseJob):
    done: threading.Event = field(default_factory=threading.Event)
    outputs: Optional[List[str]] = None
    error: Optional[BaseException] = None


@dataclass
class StreamJob(_BaseJob):
    queue: "queue.Queue[Optional[Dict[str, Any]]]" = field(
        default_factory=queue.Queue
    )
    error: Optional[BaseException] = None
    finished: bool = False


class EngineLoop:
    """
    Single-threaded loop that owns Scheduler / Session state and
    advances the LLMEngine in small steps, serving both blocking and
    streaming jobs via thread-safe queues.
    """

    def __init__(self, engine: LLMEngine) -> None:
        self._engine = engine
        self._job_queue: "queue.Queue[_BaseJob]" = queue.Queue()
        self._jobs: Dict[str, _BaseJob] = {}
        self._job_sessions: Dict[str, List[Session]] = {}
        self._prev_lens: Dict[str, List[int]] = {}

        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._stats_lock = threading.Lock()
        self._stats: Dict[str, Any] = {}

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self, timeout: float | None = 5.0) -> None:
        self._stop_event.set()
        self._thread.join(timeout=timeout)

    def submit_generate(self, prompts: List[str], sampling: SamplingParams) -> GenerateJob:
        job = GenerateJob(
            job_id=str(uuid.uuid4()),
            prompts=list(prompts),
            sampling=sampling,
        )
        self._jobs[job.job_id] = job
        self._job_queue.put(job)
        return job

    def submit_stream(self, prompts: List[str], sampling: SamplingParams) -> StreamJob:
        job = StreamJob(
            job_id=str(uuid.uuid4()),
            prompts=list(prompts),
            sampling=sampling,
        )
        self._jobs[job.job_id] = job
        self._job_queue.put(job)
        return job

    # Internal helpers -------------------------------------------------

    def _run(self) -> None:
        ev_logger().info("EngineLoop thread started.")
        try:
            while not self._stop_event.is_set():
                has_work = self._accept_new_jobs()

                # If there is no active session, sleep briefly to avoid busy-spin.
                if not self._job_sessions and not has_work:
                    time.sleep(0.001)
                    continue

                try:
                    self._engine._tick()
                except BaseException as exc:  # noqa: BLE001
                    ev_logger().exception("EngineLoop: exception during engine tick")
                    self._fail_all_jobs(exc)
                    continue

                self._collect_generate_results()
                self._collect_stream_results()
                self._update_stats()
        finally:
            ev_logger().info("EngineLoop thread exiting.")

    def _accept_new_jobs(self) -> bool:
        """
        Drain pending jobs from the queue and create Scheduler sessions.
        Returns True if any new jobs were accepted.
        """
        accepted = False
        while True:
            try:
                job = self._job_queue.get_nowait()
            except queue.Empty:
                break

            accepted = True
            try:
                sessions: List[Session] = []
                for text in job.prompts:
                    prompt_ids = self._engine.tokenizer.encode(text)
                    session = self._engine.scheduler.create_session(
                        prompt_ids, job.sampling
                    )
                    sessions.append(session)

                # Add sessions to scheduler's waiting queues.
                self._engine.scheduler.add_sessions(sessions)
                self._job_sessions[job.job_id] = sessions

                if isinstance(job, StreamJob):
                    self._prev_lens[job.job_id] = [0] * len(sessions)
            except BaseException as exc:  # noqa: BLE001
                ev_logger().exception("EngineLoop: failed to accept job")
                if isinstance(job, GenerateJob):
                    job.error = exc
                    job.done.set()
                elif isinstance(job, StreamJob):
                    job.error = exc
                    job.queue.put({"error": str(exc)})
                    job.queue.put(None)
                self._jobs.pop(job.job_id, None)

        return accepted

    def _collect_generate_results(self) -> None:
        to_remove: List[str] = []
        for job_id, job in list(self._jobs.items()):
            if not isinstance(job, GenerateJob) or job.done.is_set():
                continue

            sessions = self._job_sessions.get(job_id)
            if not sessions:
                continue

            if not all(s.is_finished() for s in sessions):
                continue

            try:
                outputs: List[str] = []
                for s in sessions:
                    all_ids = s.prompt_ids + s.generated_ids
                    outputs.append(self._engine.tokenizer.decode(all_ids))
                job.outputs = outputs
            except BaseException as exc:  # noqa: BLE001
                job.error = exc
            finally:
                job.done.set()
                sids = [s.session_id for s in sessions]
                try:
                    self._engine._free_kv_cache(sids)
                except BaseException:  # noqa: BLE001
                    pass
                to_remove.append(job_id)

        for job_id in to_remove:
            self._job_sessions.pop(job_id, None)
            self._prev_lens.pop(job_id, None)

    def _collect_stream_results(self) -> None:
        to_remove: List[str] = []
        for job_id, job in list(self._jobs.items()):
            if not isinstance(job, StreamJob) or job.finished:
                continue

            sessions = self._job_sessions.get(job_id)
            if not sessions:
                continue

            prev_lens = self._prev_lens.setdefault(
                job_id, [0] * len(sessions)
            )

            # Emit new tokens for each session.
            try:
                for idx, session in enumerate(sessions):
                    current_len = len(session.generated_ids)
                    if current_len > prev_lens[idx]:
                        new_ids = session.generated_ids[prev_lens[idx]:current_len]
                        prev_lens[idx] = current_len
                        text = self._engine.tokenizer.decode(new_ids)
                        job.queue.put({"index": idx, "text": text})
            except BaseException as exc:  # noqa: BLE001
                job.error = exc
                job.queue.put({"error": str(exc)})
                job.queue.put(None)
                job.finished = True
                to_remove.append(job_id)
                continue

            # Check for completion.
            if all(s.is_finished() for s in sessions):
                sids = [s.session_id for s in sessions]
                try:
                    self._engine._free_kv_cache(sids)
                except BaseException:  # noqa: BLE001
                    pass
                job.finished = True
                job.queue.put(None)
                to_remove.append(job_id)

        for job_id in to_remove:
            self._job_sessions.pop(job_id, None)
            self._prev_lens.pop(job_id, None)

    def _fail_all_jobs(self, exc: BaseException) -> None:
        for job in self._jobs.values():
            if isinstance(job, GenerateJob):
                if not job.done.is_set():
                    job.error = exc
                    job.done.set()
            elif isinstance(job, StreamJob):
                if not job.finished:
                    job.error = exc
                    job.queue.put({"error": str(exc)})
                    job.queue.put(None)
                    job.finished = True

        self._job_sessions.clear()
        self._prev_lens.clear()

    # Monitoring -------------------------------------------------------

    def _update_stats(self) -> None:
        """
        Collect a lightweight snapshot of engine loop and scheduler state.
        Intended for monitoring only; values are approximate.
        """
        try:
            sched = self._engine.scheduler
            stats: Dict[str, Any] = {
                "jobs_total": len(self._jobs),
                "jobs_active": len(self._job_sessions),
                "generate_jobs": sum(
                    1 for j in self._jobs.values() if isinstance(j, GenerateJob)
                ),
                "stream_jobs": sum(
                    1 for j in self._jobs.values() if isinstance(j, StreamJob)
                ),
                "sessions_total": sum(len(s) for s in self._job_sessions.values()),
                "scheduler_sessions": len(sched.sessions),
                "scheduler_prefill_waiting": len(sched._prefill_waitings),
                "scheduler_prefill_running": len(sched._prefill_runnings),
                "scheduler_decode_waiting": len(sched._decode_waitings),
                "scheduler_decode_running": len(sched._decode_runnings),
            }
        except BaseException:  # noqa: BLE001
            return

        with self._stats_lock:
            self._stats = stats

    def get_stats(self) -> Dict[str, Any]:
        """
        Return the latest monitoring snapshot.
        """
        with self._stats_lock:
            return dict(self._stats)
