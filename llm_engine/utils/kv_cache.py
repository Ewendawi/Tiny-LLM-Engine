# kv_cache.py
from typing import Dict, List, Optional, Any
import torch

from llm_engine.utils.logger import ev_logger


def pack_kv_cache(kv_pool, session_ids: List[str]) -> Optional[torch.Tensor]:
    pkv_batch = []
    for session_id in session_ids:
        if not kv_pool.has_session(session_id):
            ev_logger().warning(f"KV cache missing for session {session_id}.")
            return None

        pkv = kv_pool.get_session_pkv(session_id) # (num_layers, 2(k,v), num_kv_groups, token_len, head_dim)

        pkv = pkv.permute(3,1,2,0,4)  # (token_len, 2, num_kv_groups, num_layers, head_dim)

        pkv_batch.append(pkv)

    pad_pkvs = torch.nn.utils.rnn.pad_sequence(pkv_batch, batch_first=True)  # (B, token_len, 2, num_kv_groups,num_layers, head_dim)
    pad_pkvs = pad_pkvs.permute(0,4,2,3,1,5)  # (B, num_layers, 2, num_kv_groups, max_token_len, head_dim)

    return pad_pkvs

def unpack_save_kv_cache(kv_pool, session_ids: List[str], 
                        pkv_batch:torch.Tensor, 
                        token_lens: List[int],
                        new_input_lens: List[int] = None,
                        ) -> None:
    # pkv_batch: (batch_size, num_layers, 2, num_kv_groups, token_len, head_dim)
    for i, session_id in enumerate(session_ids):
        # extract pkv for each session in the batch
        session_pkv = pkv_batch[i]
        token_len = token_lens[i]
        offset = new_input_lens[i] if new_input_lens is not None else 0

        truncated_pkv = session_pkv[:, :, :, :token_len-offset, :]  # (num_layers, 2, num_kv_groups, token_len, head_dim)
        if offset > 0:
            o_truncated_pkv = session_pkv[:, :, :, -offset:, :]
            truncated_pkv = torch.cat([truncated_pkv, o_truncated_pkv], dim=3)

        kv_pool.set_session_pkv(session_id, truncated_pkv)

class KVPool:
    """
    Dense KV cache: every session stores a full past_key_values
    store[session_id] = pkv_single
    where pkv_single has shape (layers, 2, num_kv_groups, token_len, head_dim)
    """

    def __init__(self):
        self.store: Dict[str, torch.Tensor] = {}

    def has_session(self, session_id: str) -> bool:
        return session_id in self.store

    def init_session(self, session_id: str, num_layers: int, example_k: torch.Tensor, example_v: torch.Tensor):
        if session_id not in self.store:
            pass

    def set_session_pkv(self, session_id: str, pkv_single: torch.Tensor):
        self.store[session_id] = pkv_single

    def get_batch_pkv_hf(self, session_ids: List[str]) -> Any:
        pkv_list = []
        for session_id in session_ids:
            # tuple(layers) -> (K, V) -> [b, H, T, Hd]
            pkv = self.store[session_id]
            pkv_list.append(pkv)

        # combine pkv_list into tuple(num_layers) -> tuple(K, V) -> [b, H, T, Hd]
        num_layers = len(pkv_list[0])
        combined_pkv = []
        for layer_idx in range(num_layers):
            K_batch = []
            V_batch = []
            for pkv in pkv_list:
                K, V = pkv[layer_idx]
                K_batch.append(K)
                V_batch.append(V)
            K_batch = torch.cat(K_batch, dim=0)  # [B, H, T, Hd]
            V_batch = torch.cat(V_batch, dim=0)  # [B, H, T, Hd]
            combined_pkv.append((K_batch, V_batch))
        return tuple(combined_pkv)

    def get_session_pkv(self, session_id: str) -> torch.Tensor:
        return self.store[session_id]

    def truncate_session(self, session_id: str, token_len: int) -> None:
        if session_id in self.store:
            pkv = self.store[session_id]
            ori_token_len = pkv.shape[3]
            if ori_token_len > token_len:
                truncated_pkv = pkv[:, :, :, :token_len, :]
                self.store[session_id] = truncated_pkv

    def free_session(self, session_id: str):
        if session_id in self.store:
            del self.store[session_id]
