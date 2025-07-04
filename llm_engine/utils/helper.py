
import socket
from llm_engine.models.model import BaseModel
from llm_engine.models.qwen3.qwen3_config import qwen3_model_cls_from_config

def find_open_port(start_port: int) -> int:
    """
    Returns the first available port at or after start_port.
    Ensures pipeline stages don't fight over the same default MASTER_PORT.
    """
    port = start_port
    while port < 65535:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                port += 1

    raise RuntimeError("No free port available for torch.distributed init_process_group")


def model_cls_from_name(model_name: str, rank_configs):
    if "Qwen3" in model_name:
        model_cls = qwen3_model_cls_from_config(rank_configs)
    return model_cls
