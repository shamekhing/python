"""Command-line smoke tool for the LLM client (Phase 1).

Usage:
  .venv/bin/python -m client.cli chat "Say hello"
  .venv/bin/python -m client.cli stream "Say hello"

Configuration comes from the environment (LLM_BASE_URL, LLM_API_KEY,
LLM_MODEL — see .env.example). The key is handled by LLMClient and is never
printed; errors are reported without echoing secrets.
"""

from __future__ import annotations

import argparse
import logging
import sys

from .llm_client import LLMClient, LLMError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Call an OpenAI-compatible chat endpoint.")
    parser.add_argument("mode", choices=["chat", "stream"], help="non-streaming or streaming call")
    parser.add_argument("prompt", help="single user message")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    messages = [{"role": "user", "content": args.prompt}]

    try:
        client = LLMClient()
        if args.mode == "chat":
            result = client.chat(messages, temperature=args.temperature, max_tokens=args.max_tokens)
            print(result.text)
            usage = result.usage
            print(
                f"[usage] prompt={usage.prompt_tokens} completion={usage.completion_tokens} "
                f"total={usage.total_tokens}"
            )
            print(f"[timings] latency={result.latency_s:.3f}s")
        else:
            stream = client.stream(messages, temperature=args.temperature, max_tokens=args.max_tokens)
            for delta in stream:
                print(delta, end="", flush=True)
            print()
            usage = stream.usage
            print(
                f"[usage] prompt={usage.prompt_tokens} completion={usage.completion_tokens} "
                f"total={usage.total_tokens}"
            )
            ttft = f"{stream.ttft_s:.3f}s" if stream.ttft_s is not None else "n/a"
            print(f"[timings] ttft={ttft} latency={stream.latency_s:.3f}s")
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
