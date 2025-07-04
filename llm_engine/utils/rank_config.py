
from dataclasses import dataclass
from typing import Dict, List
import os


@dataclass
class RankConfig:
    rank: int = 0
    stage: int = 0
    tp_rank: int = 0
    device: str = "cpu"
    backend: str = "gloo"

@dataclass
class RankConfigs:
    ranks: Dict[int, RankConfig]
    init_method: str | None = None
    backend: str = "gloo"

    def __init__(self, config: str|Dict) -> None:
        data = config
        if isinstance(config, str):
            config_path = config
            if not os.path.isfile(config_path):
                raise ValueError(f"Rank config file not found: {config_path}")

            import json
            with open(config_path, "r") as f:
                data = json.load(f)
        
        if not isinstance(data, dict):
            raise ValueError("Rank config must be a dict or a valid file path.")

        _ranks = data.get("global_ranks", data)

        self.init_method = data.get("init_method", None)
        self.backend = data.get("backend", "gloo")
        
        self.ranks = {}
        tp_rank_counter: Dict[int, int] = {}
        tp_backends: Dict[int, str] = {}
        for rank_dict in _ranks:
            rank = int(rank_dict["rank"])
            stage = int(rank_dict["stage"])
            backend = rank_dict.get("backend", "gloo")
            if stage not in tp_backends:
                tp_backends[stage] = backend
            elif tp_backends[stage] != backend:
                raise ValueError(f"All ranks in stage {stage} must have the same backend.")
            tp_rank = tp_rank_counter.get(stage, 0)
            tp_rank_counter[stage] = tp_rank + 1
            self.ranks[rank] = RankConfig(
                rank=rank,
                tp_rank=tp_rank,
                stage=stage,
                device=rank_dict.get("device", "cpu"),
                backend=rank_dict.get("backend", "gloo"),
            )

    def get_rank_config(self, rank: int) -> RankConfig | None:
        return self.ranks.get(rank)
    
    def get_stage_ranks(self, stage: int) -> List[int]:
        return [rc.rank for rc in self.ranks.values() if rc.stage == stage]

    def get_stage_backend(self, stage: int) -> str | None:
        for rc in self.ranks.values():
            if rc.stage == stage:
                return rc.backend
        return None
    
    def get_world_size(self) -> int:
        return len(self.ranks)
    
    def get_stage_size(self) -> int:
        return len(set(rc.stage for rc in self.ranks.values()))
    
    def get_stage_world_size(self, stage: int) -> int:
        return len(self.get_stage_ranks(stage))
