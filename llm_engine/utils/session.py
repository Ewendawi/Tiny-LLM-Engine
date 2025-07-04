# session.py
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import List, Optional, Any, Dict
import time
import uuid
import torch


class SessionStatus(Enum):
    PREFILL = auto()
    DECODE = auto()
    FINISHED = auto()


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.95
    max_new_tokens: int = 128
    stop_token_id: Optional[int] = None


@dataclass
class Session:
    session_id: str
    prompt_ids: List[int]
    sampling: SamplingParams
    status: SessionStatus = SessionStatus.PREFILL
    generated_ids: List[int] = field(default_factory=list)
    generated_logits: List[Any] = field(default_factory=list)
    position: int = 0
    created_at: float = field(default_factory=time.time)
    last_step_time: float = field(default_factory=time.time)
    # Optional per-session priority for scheduling.
    # Lower values indicate higher priority.
    priority: int = 0
    # Optional metadata for scheduling / accounting.
    tenant_id: Optional[str] = None
    request_type: str = "interactive"
    sla_ms: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_finished(self) -> bool:
        if self.status == SessionStatus.FINISHED:
            return True
        if len(self.generated_ids) >= self.sampling.max_new_tokens:
            return True
        return False

@dataclass
class TaskResult:
    next_tokens: List[int]
    next_logits: List[Any]
    # Speculative decoding stats (if applicable).
    speculative_accepted: int = 0
    speculative_proposed: int = 0

   

@dataclass
class Task:
    """
    Task 是模型执行层使用的轻量结构。
    Scheduler 仍然持有 Session，调度完成后将 Session 映射为 Task，
    ModelRunner 只依赖 Task，而不直接依赖 Session。
    """

    session_id: str
    sampling: SamplingParams
    prompt_ids: List[int]
    generated_ids: List[int]
    generated_logits: List[Any] = field(default_factory=list)

    is_prefill: bool = True

    finished: bool = False
    result: TaskResult = None

    dirty_history: bool = False

    @classmethod
    def from_session(cls, session: Session) -> "Task":
        """
        基于当前 Session 状态构造一个 Task 副本，用于本轮模型执行。
        """
        return cls(
            session_id=session.session_id,
            sampling=session.sampling,
            prompt_ids=session.prompt_ids,
            generated_ids=session.generated_ids.copy(),
            generated_logits=session.generated_logits.copy(),
            is_prefill=(session.status == SessionStatus.PREFILL),
        )

    def trim_history(self, max_length: int) -> None:
        length = max_length
        if len(self.generated_ids) <= max_length:
            length = len(self.generated_ids)

        self.generated_ids = self.generated_ids[:-length]
        self.generated_logits = self.generated_logits[:-length]

        self.dirty_history = True

    def update_history(self, ids: List[int], logits: List[Any]) -> None:
        self.generated_ids[-len(ids):] = ids
        self.generated_logits[-len(logits):] = logits

@dataclass
class BatchTask:
    batch_id: str
    stage: int
    is_prefill: bool
    tasks: List[Task]

    # use in pipeline parallelism, pass intermediate activations across stages
    hidden_states: Optional[Any] = None

    # decide how many last logits to save on result
    save_last_n_logits: int = 1

    def __init__(self, stage: int, is_prefill: bool, tasks: List[Task]):
        self.batch_id = str(uuid.uuid4())
        self.stage = stage
        self.is_prefill = is_prefill
        self.tasks = tasks

    def clear_results(self) -> None:
        for t in self.tasks:
            t.finished = False
            t.result = None

    def trim_histories(self, max_length: int) -> None:
        for t in self.tasks:
            t.trim_history(max_length)

    

    def get_logits(self, last_n: int = 1) -> torch.Tensor:
        logits = []
        for t in self.tasks:
            _logits = []
            if t.result is not None and t.result.next_logits is not None:
                _logits.extend(t.result.next_logits)

            rest = last_n - len(_logits)
            if rest > 0:
                # ensure the order is correct
                _logits = t.generated_logits[-rest:] + _logits
            logits.append(torch.stack(_logits))
        return torch.stack(logits)

    def get_token_ids(self, last_n: int = 1) -> List[List[int]]:
        token_ids = []
        for t in self.tasks:
            _ids = []
            if t.result is not None and t.result.next_tokens is not None:
                _ids.extend(t.result.next_tokens)
            rest = last_n - len(_ids)
            if rest > 0:
                # ensure the order is correct
                _ids = t.generated_ids[-rest:] + _ids
            token_ids.append(_ids)
        return token_ids
    
    def numbers_of_generated_tokens(self) -> int:
        num = len(self.tasks[0].generated_ids)
        return num


    def __hash__(self):
        return hash(self.batch_id)
