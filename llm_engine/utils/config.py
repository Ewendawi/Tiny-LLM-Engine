from dataclasses import dataclass, field
from typing import Dict, Optional, Any
from llm_engine.utils.rank_config import RankConfigs

@dataclass
class ModelConfig:
    model_name: str
    device: Optional[str] = None
    compile: bool = False
    use_kv_cache: bool = False
    
    # Architecture overrides or other params
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)

@dataclass
class EngineConfig:
    model_name: str
    # If model_config is not provided, it can be constructed from other fields/dict
    model_config: Optional[ModelConfig] = None
    
    max_batch_size: int = 16
    stage_worker_size: int = 1
    rank_configs: Optional[RankConfigs] = None
    speculative_draft_config: Optional[ModelConfig] = None
    use_custom_tokenizer: bool = False
    
    def __post_init__(self):
        if self.model_config is None:
            self.model_config = ModelConfig(model_name=self.model_name)
