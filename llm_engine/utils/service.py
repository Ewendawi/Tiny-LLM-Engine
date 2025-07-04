"""
HTTP service wrapper around ``LLMEngine``.

Run with:
    uvicorn llm_engine.service:app --host 0.0.0.0 --port 8012
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from llm_engine.engines.engine import LLMEngine, EngineLoop
from llm_engine.utils.logger import ev_logger, setup_logger_level
from llm_engine.utils.session import SamplingParams

# Basic logging setup that respects LOG_LEVEL; defaults to INFO.
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
setup_logger_level(getattr(logging, LOG_LEVEL, logging.INFO))

# Model and engine configuration are pulled from environment variables to avoid
# hard-coding runtime decisions in code.
_model_name = os.getenv("MODEL_NAME", "Qwen/Qwen3-0.6B")
_engine_config: Dict[str, Any] = {} 
if os.getenv("LLM_ENGINE_CONFIG"):
    try:
        _engine_config = json.loads(os.environ["LLM_ENGINE_CONFIG"])
    except json.JSONDecodeError as exc:  # noqa: PERF203
        ev_logger().warning("Invalid LLM_ENGINE_CONFIG JSON: %s", exc)

# Engine lifecycle is managed at module scope so it can be reused across requests.
_engine: Optional[LLMEngine] = None
_engine_init_lock = asyncio.Lock()
_engine_loop: Optional[EngineLoop] = None
_engine_loop_lock = asyncio.Lock()


class SamplingParamsPayload(BaseModel):
    temperature: float = Field(1.0, ge=0.0, description="Softmax temperature.")
    top_k: int = Field(50, ge=0, description="Top-k sampling cutoff.")
    top_p: float = Field(0.95, ge=0.0, le=1.0, description="Nucleus sampling threshold.")
    max_new_tokens: int = Field(128, gt=0, description="Maximum tokens to generate.")
    stop_token_id: Optional[int] = Field(
        None, description="Optional token id that will terminate generation."
    )


class GenerateRequest(BaseModel):
    prompts: List[str] = Field(
        ...,
        min_length=1,
        description="Prompts to generate from.",
    )
    sampling: SamplingParamsPayload = Field(
        default_factory=SamplingParamsPayload,
        description="Sampling configuration applied to all prompts.",
    )


class GenerateResponse(BaseModel):
    outputs: List[str]
    model_name: str


class HealthResponse(BaseModel):
    status: str
    model_name: str
    engine_loaded: bool


class MonitorResponse(BaseModel):
    model_name: str
    engine_loaded: bool
    stats: Dict[str, Any]


def _create_engine() -> LLMEngine:
    ev_logger().info(
        "Starting LLMEngine for model '%s' with config keys: %s",
        _model_name,
        list(_engine_config.keys()),
    )
    return LLMEngine(model_name=_model_name, config=_engine_config)


async def _get_engine() -> LLMEngine:
    """
    Lazily initialize the engine once and reuse it for all requests.
    """
    global _engine
    if _engine is None:
        async with _engine_init_lock:
            if _engine is None:
                _engine = await asyncio.to_thread(_create_engine)
    return _engine

async def _get_engine_loop() -> EngineLoop:
    """
    Lazily initialize a single EngineLoop bound to the shared engine.
    """
    global _engine_loop
    if _engine_loop is None:
        async with _engine_loop_lock:
            if _engine_loop is None:
                engine = await _get_engine()
                loop = EngineLoop(engine)
                loop.start()
                _engine_loop = loop
    return _engine_loop


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """
    FastAPI lifespan handler to initialize and shutdown the shared engine.
    """
    engine = await _get_engine()
    loop = await _get_engine_loop()
    try:
        yield
    finally:
        global _engine, _engine_loop
        if _engine_loop is not None:
            await asyncio.to_thread(_engine_loop.stop)
            _engine_loop = None
        await asyncio.to_thread(engine.shutdown)
        _engine = None


app = FastAPI(
    title="LLM Engine Service",
    version="0.1.0",
    description="HTTP API for text generation backed by LLMEngine.",
    lifespan=_lifespan,
)


@app.get("/", response_model=HealthResponse)
async def root() -> HealthResponse:
    """
    Basic health endpoint that returns the currently configured model.
    """
    return HealthResponse(status="ok", model_name=_model_name, engine_loaded=_engine is not None)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return await root()


@app.get("/monitor", response_model=MonitorResponse)
async def monitor() -> MonitorResponse:
    """
    Monitoring endpoint exposing basic engine / scheduler stats.
    """
    engine = await _get_engine()
    engine_loop = await _get_engine_loop()
    stats: Dict[str, Any] = {}
    if engine_loop is not None:
        stats = engine_loop.get_stats()
    return MonitorResponse(
        model_name=_model_name,
        engine_loaded=engine is not None,
        stats=stats,
    )


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest) -> GenerateResponse:
    ev_logger().info(
        "Received generate request: %d prompts, sampling=%s",
        len(request.prompts),
        request.sampling.model_dump(),
    )

    loop = asyncio.get_running_loop()
    engine_loop = await _get_engine_loop()
    sampling = SamplingParams(**request.sampling.model_dump())
    job = engine_loop.submit_generate(request.prompts, sampling)

    try:
        # Wait for the background engine loop to finish this job.
        await loop.run_in_executor(None, job.done.wait)
    except BaseException as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if job.error is not None:
        raise HTTPException(status_code=500, detail=str(job.error))

    outputs = job.outputs or []

    return GenerateResponse(outputs=outputs, model_name=_model_name)


@app.post("/generate_stream")
async def generate_stream(request: GenerateRequest) -> StreamingResponse:
    """
    Streaming generation endpoint using Server-Sent Events (SSE).
    The request body matches /generate; each SSE event carries a JSON payload:
      {"index": int, "text": str}
    where "index" is the prompt index in the input list.
    """

    engine_loop = await _get_engine_loop()
    sampling = SamplingParams(**request.sampling.model_dump())

    async def event_generator():
        loop = asyncio.get_running_loop()
        job = engine_loop.submit_stream(request.prompts, sampling)

        while True:
            # Stream items from the job's blocking queue using a threadpool.
            item = await loop.run_in_executor(None, job.queue.get)
            if item is None:
                break
            if "error" in item:
                data = json.dumps({"error": item["error"]})
                yield f"event: error\ndata: {data}\n\n"
                break
            data = json.dumps(item)
            yield f"data: {data}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
