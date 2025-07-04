import os
import json
from typing import Dict, Any

import httpx
from httpx import ConnectError
import pytest


SERVICE_URL = os.getenv("LLM_ENGINE_SERVICE_URL", "http://localhost:8320")


def _payload() -> Dict[str, Any]:
    return {
        "prompts": ["The meaning of life is"],
        "sampling": {
            "max_new_tokens": 8,
        },
    }


def test_deployed_service_generate() -> None:
    """
    Simple integration test that calls a running LLM Engine HTTP service.

    By default it targets http://localhost:8000, but you can override this
    with the LLM_ENGINE_SERVICE_URL environment variable.

    If the service is not reachable, the test is skipped instead of failing.
    """
    try:
        with httpx.Client(base_url=SERVICE_URL, timeout=15.0) as client:
            # Health check first to confirm the service is up.
            resp = client.get("/health")
            resp.raise_for_status()
            health = resp.json()
            assert isinstance(health.get("model_name"), str)

            # Call the /generate endpoint.
            resp = client.post("/generate", json=_payload())
            resp.raise_for_status()
            data = resp.json()
    except ConnectError:
        pytest.skip(f"LLM Engine service not running at {SERVICE_URL}")

    outputs = data.get("outputs")
    assert isinstance(outputs, list)
    assert len(outputs) == 1
    assert isinstance(outputs[0], str)
    assert len(outputs[0]) > 0


def test_deployed_service_generate_stream() -> None:
    """
    Integration test for the streaming SSE endpoint on a running service.

    It connects to /generate_stream and ensures at least one chunk of text
    is received. If the service is not reachable, or the endpoint is missing,
    the test is skipped.
    """
    try:
        with httpx.Client(base_url=SERVICE_URL, timeout=30.0) as client:
            # Health check first to confirm the service is up.
            resp = client.get("/health")
            resp.raise_for_status()

            # Call the /generate_stream endpoint using a streaming request.
            with client.stream("POST", "/generate_stream", json=_payload()) as response:
                if response.status_code == 404:
                    pytest.skip(f"/generate_stream not available on service at {SERVICE_URL}")
                response.raise_for_status()

                chunks = []
                for line in response.iter_lines():
                    if not line:
                        continue
                    if line.startswith("data: "):
                        data_str = line[len("data: ") :]
                        try:
                            event = json.loads(data_str)
                        except Exception:
                            continue
                        text = event.get("text")
                        if isinstance(text, str):
                            chunks.append(text)
                assert chunks, "No streaming chunks received from /generate_stream"
                combined = "".join(chunks)
                assert isinstance(combined, str)
                assert len(combined) > 0
    except ConnectError:
        pytest.skip(f"LLM Engine service not running at {SERVICE_URL}")


def test_deployed_service_monitor() -> None:
    """
    Integration test for the /monitor endpoint on a running service.

    It verifies that the endpoint exists and returns a JSON payload
    containing model and basic stats information. If the service is not
    reachable, or the endpoint is missing, the test is skipped.
    """
    try:
        with httpx.Client(base_url=SERVICE_URL, timeout=15.0) as client:
            resp = client.get("/monitor")
            if resp.status_code == 404:
                pytest.skip(f"/monitor not available on service at {SERVICE_URL}")
            resp.raise_for_status()
            data = resp.json()
    except ConnectError:
        pytest.skip(f"LLM Engine service not running at {SERVICE_URL}")

    assert isinstance(data.get("model_name"), str)
    assert isinstance(data.get("engine_loaded"), bool)
    stats = data.get("stats")
    assert isinstance(stats, dict)

# if __name__ == "__main__":  
#     test_deployed_service_generate()
#     test_deployed_service_generate_stream()
#     test_deployed_service_monitor()
