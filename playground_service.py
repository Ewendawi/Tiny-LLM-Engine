import argparse
import json
import os
from typing import Any, Dict

import uvicorn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the LLM Engine HTTP backend service."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=os.getenv("MODEL_NAME", "Qwen/Qwen3-0.6B"),
        help="Hugging Face model id to load (overrides MODEL_NAME env var).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host interface to bind.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8012,
        help="Port to listen on.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=os.getenv("LOG_LEVEL", "INFO"),
        help="Logging level for the service (DEBUG, INFO, etc.).",
    )
    return parser.parse_args()


default_rank_config: Dict[str, Any] = {
    "backend": "gloo",
    "init_method": "tcp://localhost:29501",
    "global_ranks": [
        {
            "rank": 0,
            "stage": 0,
            "device": "cpu",
        },
        {
            "rank": 1,
            "stage": 1,
            "device": "cpu",
        },
        {
            "rank": 2,
            "stage": 1,
            "device": "cpu"
        },
        {
            "rank": 3,
            "stage": 1,
            "device": "cpu"
        },
        { 
            "rank": 4,
            "stage": 1,
            "device": "cpu",
        },
    ]
}


default_engine_config: Dict[str, Any] = {
    "max_batch_size": 4,
    "use_custom_tokenizer": False,
    "use_kv_cache": True,
    # "rank_config": default_rank_config,
}


def main() -> None:
    args = parse_args()

    # Configure environment for the service module.
    os.environ["MODEL_NAME"] = args.model_name
    os.environ["LOG_LEVEL"] = args.log_level.upper()
    # Provide an engine config JSON if none is set yet.
    if "LLM_ENGINE_CONFIG" not in os.environ:
        os.environ["LLM_ENGINE_CONFIG"] = json.dumps(default_engine_config)

    # Import here so env vars are set before module initialization.
    from llm_engine.utils.service import app

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
