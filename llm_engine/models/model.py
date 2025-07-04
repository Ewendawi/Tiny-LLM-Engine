

import torch.nn as nn

class BaseModel(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    @classmethod
    def from_local(cls, model_id, model_config, weights=None, weights_path=None):
        raise NotImplementedError()

    @classmethod
    def config_from_id(cls, model_id):
        return {}  # Default: empty config

    @classmethod
    def custom_tokenizer(cls, model_id):
        return None

    def forward(self, *args, **kwargs):
        raise NotImplementedError()

    def compute_logits(self, hidden):
        raise NotImplementedError()
