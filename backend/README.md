# Backend

Two backends exist in this build:

1. **Real vLLM** — runs on the GPU server (rootful Podman, one GPU pinned by UUID). This file records the exact validated start commands, transcribed from the personal docs (`docs/Vllm_gemma/`, `docs/vllm_qwen3.8/`) with secrets replaced by placeholders. Label: the commands are validated in the source docs; re-running them from this repo is pending (`DESIGN ONLY` here).
2. **Mock backend** (`backend/mock_backend/`) — FastAPI app imitating the OpenAI chat-completions API for tests and Kubernetes. Label: `MOCK` + `TESTED`.

Ground rule (README §1.8): services bind to localhost only. The runbooks below publish container ports as `-p 127.0.0.1:PORT:8000`; the source docs published on all interfaces (`-p 8002:8000`) — that one line is the only deviation from them.

## Real vLLM — Gemma 4 26B-A4B NVFP4 (vLLM 0.26.0)

Source doc: `docs/Vllm_gemma/VLLM_0.26.0_nvidia_gemma4_nvfp4_podman_MTP.md` (validated there).

- Image: `docker.io/vllm/vllm-openai:v0.26.0-ubuntu2404`
- Model: `nvidia/Gemma-4-26B-A4B-NVFP4`; MTP assistant `google/gemma-4-26B-A4B-it-assistant` (speculative decoding, 4 tokens; the source doc's §5.1 in-container patch is required — see that doc)
- Served model name: **`gemma:latest`** — the client/gateway must use exactly this
- Host port **8002** → container 8000; KV cache fp8 (skip `sliding_window` layers); `--gpu-memory-utilization 0.40`; `--max-num-seqs 6` (reduce to 4 first if startup fails on memory); context 50000 in the stable final command
- Requires `VLLM_API_KEY`; every request must send `Authorization: Bearer <key>`

```bash
# Run on the GPU server. Set real values in the shell, never in files.
export GPU_ID="GPU-<uuid-from-nvidia-smi -L>"   # pin ONE GPU by UUID
export VLLM_API_KEY="<set-at-runtime>"          # rotate if ever written down
MODEL_DIR="/home/compute/models/gemma-4-26b-a4b-nvfp4-nvidia"
MTP_MODEL_DIR="/home/compute/models/gemma-4-26b-a4b-it-assistant"
MEDIA_DIR="/home/compute/media"

sudo podman run -d --name vllm-gemma4 \
  --restart always \
  --device="nvidia.com/gpu=${GPU_ID}" \
  --add-host=host.docker.internal:host-gateway \
  --security-opt=label=disable \
  --ipc=host \
  -p 127.0.0.1:8002:8000 \
  -v "$MODEL_DIR":/model:Z \
  -v "$MTP_MODEL_DIR":/mtp-model:Z \
  -v "$MEDIA_DIR":/media:Z \
  -e VLLM_API_KEY="$VLLM_API_KEY" \
  docker.io/vllm/vllm-openai:v0.26.0-ubuntu2404 \
  /model \
  --served-model-name gemma:latest \
  --host 0.0.0.0 \
  --port 8000 \
  --trust-remote-code \
  --max-model-len 50000 \
  --kv-cache-dtype fp8 \
  --kv-cache-dtype-skip-layers sliding_window \
  --enable-chunked-prefill \
  --gpu-memory-utilization 0.40 \
  --max-num-seqs 6 \
  --enable-prefix-caching \
  --speculative-config '{"method":"mtp","model":"/mtp-model","num_speculative_tokens":4}' \
  --reasoning-parser gemma4 \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --chat-template examples/tool_chat_template_gemma4.jinja \
  --limit-mm-per-prompt '{"image":8,"audio":0}' \
  --mm-processor-kwargs '{"max_soft_tokens":280}' \
  --allowed-local-media-path /media
```

Smoke checks (acceptance for task 0.5 — run on the server, record output):

```bash
curl -s http://127.0.0.1:8002/v1/models -H "Authorization: Bearer $VLLM_API_KEY"
# expect served model name: gemma:latest

curl -s http://127.0.0.1:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $VLLM_API_KEY" \
  -d '{"model":"gemma:latest","messages":[{"role":"user","content":"Say hello in one short sentence."}],"max_tokens":64}'
# expect a response containing "usage"
```

## Real vLLM — Qwen3.8 27B Agentic NVFP4 (vLLM 0.30.0)

Source doc: `docs/vllm_qwen3.8/VLLM_0.30.0_Qwen3.8_27B_DSpark.md` (validated there).

- Image: `docker.io/vllm/vllm-openai:v0.30.0`
- Model: `reality-interface/qwen3.8-27b-agentic-nvfp4`; DSpark draft `gittensor-model-hub/Qwen3.8-27B-DSpark-NVFP4` (7 speculative tokens; native MTP with 3 tokens is the alternative — never both at once)
- Served model name: **`beast:small`**; host port **8004**
- Context 262144; KV cache fp8; `--gpu-memory-utilization 0.90`; `--max-num-seqs 4`; `--max-num-batched-tokens 8192`
- **API difference:** the source doc's examples use the OpenAI **Responses API** (`/v1/responses`), not `/v1/chat/completions`. vLLM serves both paths, but any Phase 1+ experiments against this backend must account for the difference.
- Licence warning (from the source doc): the checkpoint is CC BY-NC-ND 4.0 — non-commercial use; review before any commercial deployment.
- GPU binding: exactly one UUID, never `gpu=all`. The DSpark checkpoint may need the §5a metadata repair on a fresh copy (see source doc).

```bash
export GPU_ID="GPU-<uuid-from-nvidia-smi -L>"
export VLLM_API_KEY="<set-at-runtime>"
MODEL_DIR="/home/compute/models/qwen3.8-27b-agentic-nvfp4"
DSPARK_MODEL_DIR="/home/compute/models/qwen3.8-27b-dspark-nvfp4"
MEDIA_DIR="/home/compute/media"

sudo podman run -d --name vllm-qwen3.8-small \
  --restart always \
  --device="nvidia.com/gpu=${GPU_ID}" \
  --add-host=host.docker.internal:host-gateway \
  --security-opt=label=disable \
  --ipc=host \
  -p 127.0.0.1:8004:8000 \
  -v "$MODEL_DIR":/model:Z \
  -v "$DSPARK_MODEL_DIR":/dspark-model:Z \
  -v "$MEDIA_DIR":/media:Z \
  -e VLLM_API_KEY="$VLLM_API_KEY" \
  docker.io/vllm/vllm-openai:v0.30.0 \
  /model \
  --served-model-name 'beast:small' \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --quantization modelopt_fp4 \
  --chat-template /model/chat_template.jinja \
  --default-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"low","preserve_thinking":true,"tool_call_format":"xml"}' \
  --max-model-len 262144 \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --speculative-config '{"method":"dspark","model":"/dspark-model","num_speculative_tokens":7,"quantization":"modelopt_fp4","draft_sample_method":"greedy"}' \
  --limit-mm-per-prompt '{"image":20,"video":0}' \
  --mm-processor-cache-type shm \
  --mm-processor-cache-gb 4 \
  --allowed-local-media-path /media
```

Smoke checks:

```bash
curl -sS http://127.0.0.1:8004/v1/models -H "Authorization: Bearer $VLLM_API_KEY" | jq
# expect model id: beast:small

curl -sS http://127.0.0.1:8004/v1/responses \
  -H "Authorization: Bearer $VLLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"beast:small","input":"Reply with exactly: beast online","max_output_tokens":32}' | jq
```

## Mock backend (this repo) — `MOCK` + `TESTED`

```bash
# from the repo root
.venv/bin/python -m backend.mock_backend.app        # binds 127.0.0.1:8100 (MOCK_HOST / MOCK_PORT)
```

- `GET /health` → `{"status": "ok"}`
- `POST /v1/chat/completions` accepts `model`, `messages`, `stream`, `max_tokens`, `stream_options` and returns the OpenAI response shape with a `usage` object. **Token counts are approximate word-count estimates** (~1.33 tokens per word), not tokenizer output — documented in code and here; never quote them as real vLLM usage.
- Streaming: SSE `data: {...}\n\n` events ending with `data: [DONE]`; the first chunk carries the assistant `role`; the last content chunk has `finish_reason: "stop"`; when `stream_options.include_usage` is true, a final usage-only chunk with an empty `choices` list is sent before `[DONE]`.
- Env knobs: `MOCK_LATENCY_MS` (per-token delay; non-streaming replies sleep once per completion token so load tests show queueing), `MOCK_ERROR_RATE_429` / `MOCK_ERROR_RATE_500` (fractions 0–1), plus deterministic test hooks `MOCK_FAIL_FIRST_N` and `MOCK_FAIL_FIRST_N_STATUS` (fail the first N requests with the given status — this is what makes "429 then success" testable).
- `GET /stats` — mock-only helper returning request counters (`started`/`completed`/`disconnected`), used by later phases to assert disconnect/cancellation behavior. Not an OpenAI endpoint.

Run the tests: `./scripts/run_checks.sh` or `.venv/bin/python -m pytest tests/ -v`.

## Assumptions about the OpenAI response format (per the plan's prompt block)

- Non-streaming: `id` (string), `object: "chat.completion"`, `created` (unix seconds), `model` (echoes the request), `choices[].message {role, content}`, `choices[].finish_reason` (`"stop"`), `usage {prompt_tokens, completion_tokens, total_tokens}`.
- Streaming: each event is `data: <json>\n\n` with `object: "chat.completion.chunk"`, deltas under `choices[].delta`, a terminal chunk with empty delta and `finish_reason: "stop"`, an optional usage-only chunk with `choices: []` when `include_usage` was requested, and a final `data: [DONE]` line with no JSON.
- Errors: OpenAI-style body `{"error": {"message", "type", "code"}}` for 429/500.

