"""Command-line smoke tool for the Phase 1 LLM client.

This is one of the "three commands" in client/README.md — the fastest way to
prove the whole chain works end to end:

    1) cp .env.example .env                        # then edit in real values
    2) .venv/bin/python -m backend.mock_backend.app # or a real vLLM (backend/README.md)
    3) .venv/bin/python -m client.cli chat|stream "prompt"

WHAT IT SHOWS
-------------
- chat:   the full text, the usage triple, and total latency.
- stream: deltas printed AS THEY ARRIVE (flush=True per delta — that is the
          whole point of streaming), then usage, TTFT and total latency.

The API key is read from the environment by LLMClient and is never printed;
errors surface as a one-line `error: ...` message with exit code 1 so the
tool stays scriptable.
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

    # INFO level surfaces the client's own log lines (request id, latency,
    # TTFT, token counts) — useful both for demos and for debugging.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    messages = [{"role": "user", "content": args.prompt}]

    try:
        # LLMClient() reads LLM_BASE_URL / LLM_API_KEY / LLM_MODEL from the
        # environment and fails fast with a clear message if any is missing.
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
            # Streaming: print each delta the moment it arrives. flush=True is
            # essential — without it the terminal buffers everything and the
            # user sees one big block at the end, defeating the purpose.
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
        # Typed client errors (auth, rate limit, transport...) become a clean
        # one-line stderr message and a non-zero exit code for scripting.
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
