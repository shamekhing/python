# Environment record (task 0.3)

Two machines are involved in this build. Every fact is labelled with how it was obtained.

## Build machine (this laptop) — measured 2026-12-02

| Item | Value | How obtained |
|---|---|---|
| OS | Ubuntu 26.04.1 LTS (Resolute Raccoon), kernel 7.0.0-44-generic | `/etc/os-release`, `uname -r` |
| Python | 3.14.4 (project venv `.venv`), pip 25.1.1 | `.venv/bin/python --version`, `pip --version` |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB | `nvidia-smi` |
| NVIDIA driver | 595.99.02 (reports CUDA 13.2) | `nvidia-smi` |
| Podman | not installed | `command -v podman` |
| kind / kubectl / docker | not installed | `command -v ...` |

Consequence: this machine builds and tests all Python code against the **mock backend** (`MOCK`). Containers and clusters are handled on the GPU server (runbooks), which is why those steps are labelled `DESIGN ONLY` in the status table until executed there.

## GPU server (inference host) — transcribed from personal vLLM docs, not re-verified from this machine

| Item | Value | Source |
|---|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB (compute capability 12.0 / SM120) | personal docs |
| NVIDIA driver | 580.95.05 | personal docs |
| CUDA | 13.0 | personal docs |
| Container runtime | rootful Podman (`sudo podman`), one GPU pinned by UUID via CDI (`--device=nvidia.com/gpu=GPU-...`), never `gpu=all` for Qwen | personal docs |
| vLLM image (Gemma) | `docker.io/vllm/vllm-openai:v0.26.0-ubuntu2404` | `docs/Vllm_gemma/VLLM_0.26.0_nvidia_gemma4_nvfp4_podman_MTP.md` |
| vLLM image (Qwen) | `docker.io/vllm/vllm-openai:v0.30.0` | `docs/vllm_qwen3.8/VLLM_0.30.0_Qwen3.8_27B_DSpark.md` |
| Served names / ports | `gemma:latest` on host port 8002; `beast:small` on host port 8004 (Responses API `/v1/responses`) | personal docs |
| Memory knobs | Gemma: `--gpu-memory-utilization 0.40`, `--max-num-seqs 4–6`, fp8 KV cache; Qwen: `0.90`, `--max-num-seqs 4`, fp8 KV cache, 262144 ctx | personal docs |

## Python dependencies (build machine, `.venv`)

Pinned in `requirements.txt` after install (Phase 0/1): fastapi 0.165.0, uvicorn 0.55.0, httpx 0.29.0, pytest 9.2.0, python-dotenv 1.2.4 — plus the pre-existing notebook dependencies kept untouched.
