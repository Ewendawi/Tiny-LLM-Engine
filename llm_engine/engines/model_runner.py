from typing import Dict, List, Tuple, Optional

import torch

from llm_engine.utils.logger import ev_logger
from llm_engine.models.model import BaseModel
from llm_engine.sampling import sample_logits
from llm_engine.utils.session import BatchTask, TaskResult
from llm_engine.utils.kv_cache import KVPool, pack_kv_cache, unpack_save_kv_cache
from llm_engine.utils.hf_helper import from_hf_pretrained
from llm_engine.utils.rank_config import RankConfig
from llm_engine.utils.config import ModelConfig

class ModelRunner:
    def __init__(
        self,
        model_cls: BaseModel,
        model_name: str,
        n_stages:int =1,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        rank_config: RankConfig | None = None,
        config: Dict | None = None,
        model_config: ModelConfig | None = None,
    ) -> None:
        if model_config is None:
            if config is None:
                config = {}
            
            model_config = ModelConfig(
                model_name=model_name,
                device=config.get("device"),
                compile=bool(config.get("compile", False)),
                use_kv_cache=bool(config.get("use_kv_cache", False)),
                extra_kwargs=config
            )

        self.model_config = model_config
        self.model_name = model_name

        self.rank_config = rank_config
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if model_config.device is not None:
            device = model_config.device
        if self.rank_config is not None:
            device = self.rank_config.device
        
        # Update config device
        model_config.device = device

        # Prepare config for model initialization (needs distributed info)
        model_init_config = model_config.extra_kwargs.copy()
        model_init_config["rank_config"] = self.rank_config
        model_init_config["n_stages"] = n_stages
        model_init_config["tp_group"] = tp_group
        model_init_config["device"] = device

        self.stage = self.rank_config.stage if self.rank_config else 0
        self.n_stages = n_stages
        self.rank = self.rank_config.rank if self.rank_config else 0
        self.tp_rank = self.rank_config.tp_rank if self.rank_config else 0

        # Load weights from HF checkpoints into our custom model.
        model = from_hf_pretrained(
            model_cls=model_cls,
            model_config=model_init_config,
            repo_id=model_name,
        )

        compile_model = model_config.compile
        if compile_model and hasattr(torch, "compile"):
            try:
                model = torch.compile(model, mode="max-autotune", fullgraph=False, dynamic=True)
            except Exception as e:
                print(f"torch.compile failed ({e}); continuing without compilation.")

        self.model = model.to(device)
        self.model.eval()
        self.device = torch.device(device)

        kv_pool = None
        use_kv_cache = model_config.use_kv_cache
        if use_kv_cache:
            kv_pool = KVPool()
        self.kv_pool = kv_pool

    def _pad_inputs(self, input_lists: List[List[int]], 
                    kv_cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Pad a batch of input ID lists to the same length and create
        attention masks and position IDs.

        Args:
            input_lists: List of input ID lists, one per batch item.
            kv_cache: [B, num_layers, 2, num_kv_groups, token_len, head_dim]
                Optional KV cache tensor to determine how many new tokens to process.
        Returns:
            input_ids: [B, T] tensor of padded input IDs
            attn_mask: [B, T] tensor where False indicates real tokens and True indicates padding
            position_ids: [B, T] tensor of position IDs
        """
        batch_size = len(input_lists)

        max_len = max(len(ids) for ids in input_lists)

        input_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=self.device)
        pad_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=self.device)
        seq_lens = torch.zeros((batch_size), dtype=torch.long, device=self.device)

        if kv_cache is None:
            for i, ids in enumerate(input_lists):
                seq_len = len(ids)
                input_ids[i, :seq_len] = torch.tensor(ids, dtype=torch.long, device=self.device)
                seq_lens[i] = seq_len
                pad_mask[i, seq_len:] = True
        else:
            # When using KV cache, we only need to process the tokens that are not yet cached.
            cache_input_len = max_len - kv_cache.shape[4] 

            # ev_logger().info(f"ModelRunner._pad_inputs: {self.model_name} is using KV cache, processing {cache_input_len} new tokens per input.")

            input_ids = input_ids[:, -cache_input_len:]
            # Assume new tokens are always at the end. (It is how attention is implemented in the model.)
            # shift pad_mask back cache_input_len tokens
            for i, ids in enumerate(input_lists):
                seq_len = len(ids)
                input_ids[i, :] = torch.tensor(ids[-cache_input_len:], dtype=torch.long, device=self.device)

                history_len = seq_len - cache_input_len
                pad_mask[i, history_len:-cache_input_len] = True

                seq_lens[i] = seq_len

            # if cache_input_len > 1:
            #     ev_logger().warning(f"ModelRunner._pad_inputs: processing {cache_input_len} new tokens per input with KV cache.")

        # pad_mask (True is masked: padding)
        # without cache (max_len = 8):
        #     j:  0 1 2 3 4 5 6 7
        #  i
        #     0:  0 0 0 0 0 1 1 1  (len=5)
        #     1:  0 0 0 0 0 0 0 0  (len=8)
        
        # with cache (max_len = 8, cache_input_len = 2):
        #     j:  0 1 2 3 4 5 6 7
        #  i
        #     0:  0 0 0 1 1 1 0 0  (len=5)
        #     1:  0 0 0 0 0 0 0 0  (len=8)

        return input_ids, pad_mask, seq_lens

    def _pack_sampling_params(
        self,
        task: BatchTask,
    ) :
        sampling_params = []
        for t in task.tasks:
            sampling_params.append(t.sampling)
        return sampling_params

    def _compute_logits(self, task_batch: BatchTask, hidden: torch.Tensor, seq_lens: torch.Tensor, use_cache=False) -> torch.Tensor:
        logits = self.model.compute_logits(hidden)  # [B, T, vocab_size]

        n_logits_to_return = task_batch.save_last_n_logits

        _last_logits = []
        for i in range(len(logits)):
            _logit = logits[i]
            seq_len = seq_lens[i]
            if use_cache:
                _b_logit = _logit[-n_logits_to_return: , :]
            else:
                _b_logit = _logit[seq_len-n_logits_to_return: seq_len, :]
            _last_logits.append(_b_logit)

        last_logits = torch.stack(_last_logits, dim=0) # [B, n_logits_to_return, V]
        # _last_logits = logits[range(len(logits)), seq_lens - 1 , :] # [B, n_logits_to_return, V]
        return last_logits

    def _update_task_results(self, task_batch: BatchTask, last_logits: torch.Tensor) -> None:
        samplings = self._pack_sampling_params(task_batch)
        _last_logits = last_logits.to("cpu")

        next_ids = sample_logits(_last_logits, samplings) # [B, n_logits_to_return]
    
        for i, t in enumerate(task_batch.tasks):
            next_id = next_ids[i]
            last_logit = list(torch.unbind(_last_logits[i], dim=0))
            t.result = TaskResult(next_tokens=next_id, next_logits=last_logit)
            t.finished = True

    @torch.no_grad()
    def run_prefill(self, task_batch: BatchTask) -> None:
        if not task_batch:
            return None

        if self.kv_pool is None:
            for t in task_batch.tasks:
                t.finished = True
        else:
            self._run_prefill_with_kv_cache(task_batch)

        ev_logger().debug(f"[ModelRunner] Completed prefill for batch {task_batch.batch_id}. (rank:{self.rank},tp_rank:{self.tp_rank}, stage:{self.stage})")

    def _run_prefill_with_kv_cache(self, task_batch: BatchTask) -> None:
        input_hidden_states = task_batch.hidden_states
        input_ids, attn_mask, seq_lens = self._pad_inputs([t.prompt_ids for t in task_batch.tasks])
        
        if self.stage == 0:
            hidden, pkv = self.model(input_ids, pad_mask=attn_mask)
        else:
            # For subsequent stages, we use input_hidden_states
            # We still need attn_mask and seq_lens for position embeddings etc.
            if input_hidden_states is None:
                raise ValueError(f"Rank {self.stage} requires input_hidden_states for prefill")
            input_hidden_states = input_hidden_states.to(self.device)
            hidden, pkv = self.model(in_idx=None, pad_mask=attn_mask, seq_lens=seq_lens, hidden_states=input_hidden_states)

        unpack_save_kv_cache(self.kv_pool, [t.session_id for t in task_batch.tasks], pkv, seq_lens.tolist())

        if self.stage == self.n_stages - 1:
            last_logits = self._compute_logits(task_batch, hidden, seq_lens)
            self._update_task_results(task_batch, last_logits)
        else:
            task_batch.hidden_states = hidden.to("cpu")

    @torch.no_grad()
    def run_decode(self, task_batch: BatchTask) -> None:
        if not task_batch:
            return None

        if self.kv_pool is not None:
            self._run_decode(task_batch, use_cache=True)
        else:
            self._run_decode(task_batch, use_cache=False)

    def _run_decode(self, task_batch: BatchTask, use_cache: bool = False, commit_cache: bool = True) -> None:

        sids = [t.session_id for t in task_batch.tasks]
        all_input_ids = [t.prompt_ids + t.generated_ids for t in task_batch.tasks]

        kv_caches = None
        if use_cache:
            kv_caches = pack_kv_cache(self.kv_pool, sids)

        # For rank > 0, we don't strictly need input_ids for embedding, but we need seq_lens and pad_mask.
        input_ids, pad_mask, seq_lens = self._pad_inputs(all_input_ids, kv_cache=kv_caches)
        
        if self.stage == 0:
            hidden, pkv = self.model(input_ids, 
                                    pad_mask=pad_mask, 
                                    seq_lens=seq_lens,
                                    past_key_values=kv_caches)
        else:
            input_hidden_states = task_batch.hidden_states
            if input_hidden_states is None:
                raise ValueError(f"Rank {self.stage} requires input_hidden_states for decode")
            input_hidden_states = input_hidden_states.to(self.device)
            hidden, pkv = self.model(in_idx=None, 
                                    pad_mask=pad_mask, 
                                    seq_lens=seq_lens, 
                                    past_key_values=kv_caches, 
                                    hidden_states=input_hidden_states)

        if use_cache and commit_cache:
            # ev_logger().info(f"ModelRunner._run_decode: {self.model_name} saving KV cache with {pkv.shape[4]} tokens for {len(sids)} sessions.") 
            token_lens = seq_lens.tolist()
            if kv_caches is None:
                # If kv_caches is None, it means we processed all tokens in input_ids.
                # input_ids has been padded to the max length in the batch.
                new_input_lens = token_lens
            else:
                # When using KV cache, we only processed the new tokens.
                new_input_lens=[len(input) for input in input_ids]
            unpack_save_kv_cache(self.kv_pool, 
                session_ids=sids, 
                pkv_batch=pkv,
                token_lens=token_lens,
                new_input_lens=new_input_lens
            )

        if self.stage == self.n_stages - 1:
            last_logits = self._compute_logits(task_batch, hidden, seq_lens, use_cache=use_cache) # [B, n_logits_to_return, V]
            self._update_task_results(task_batch, last_logits)
        else:
            task_batch.hidden_states = hidden.to("cpu")


    # KV Cache management
    def truncate_kv_cache(self, session_ids: List[str], token_lens: List[int]) -> None:
        if self.kv_pool is not None:
            for session_id, token_len in zip(session_ids, token_lens):
                self.kv_pool.truncate_session(session_id, token_len)

    def free_kv_cache(self, session_ids: List[str]) -> None:
        if self.kv_pool is not None:
            for session_id in session_ids:
                self.kv_pool.free_session(session_id)