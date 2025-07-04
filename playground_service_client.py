import argparse
import json
from typing import Any, Dict

import httpx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Example client for the LLM Engine HTTP backend service."
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Service host (default: localhost).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8012,
        help="Service port (default: 8012).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="The meaning of life is",
        help="Prompt to send to the backend.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Maximum number of new tokens to generate.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use the streaming /generate_stream endpoint.",
    )
    return parser.parse_args()


def build_payload(prompt: str, max_new_tokens: int) -> Dict[str, Any]:
    return {
        "prompts": [prompt],
        "sampling": {
            "temperature": 0.8,
            "top_k": 50,
            "top_p": 0.95,
            "max_new_tokens": max_new_tokens,
        },
    }


def main() -> None:
    args = parse_args()
    base_url = f"http://{args.host}:{args.port}"
    payload = build_payload(args.prompt, args.max_new_tokens)

    args.stream = True

    if args.stream:
        # Stream incremental chunks from /generate_stream using SSE.
        url = f"{base_url}/generate_stream"
        with httpx.Client(timeout=60.0) as client:
            with client.stream("POST", url, json=payload) as response:
                response.raise_for_status()
                chunks = []
                for line in response.iter_lines():
                    if not line:
                        continue
                    if not line.startswith("data: "):
                        continue
                    data_str = line[len("data: ") :]
                    try:
                        event = json.loads(data_str)
                    except Exception:
                        continue
                    text = event.get("text")
                    if isinstance(text, str):
                        chunks.append(text)
                        print(text, end="", flush=True)
                if not chunks:
                    print("No streaming chunks received from /generate_stream.")
                else:
                    print()
    else:
        # Default: single blocking /generate call.
        url = f"{base_url}/generate"
        with httpx.Client(timeout=60.0) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        outputs = data.get("outputs", [])
        if not outputs:
            print("No outputs returned from service.")
            return

        print("Response from service:")
        print(outputs[0])


if __name__ == "__main__":
    main()
