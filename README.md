# gpu-arbiter

[![CI](https://github.com/xiaofengxyz/gpu-arbiter-oss/actions/workflows/ci.yml/badge.svg)](https://github.com/xiaofengxyz/gpu-arbiter-oss/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

[English](README.md) | [简体中文](README_CN.md)

**Deterministic single-GPU VRAM mutual-exclusion arbiter, dual-port API gateway, and multi-node ComfyUI auto-dispatcher** for running heavy local LLMs (`llama.cpp` router) alongside `ComfyUI` on consumer GPUs (e.g., **8 GB / 12 GB VRAM** RTX 4060 / 5060) **without OOM crashes**.

---

## Why `gpu-arbiter`?

If you run both a local LLM server (`llama-server`) and `ComfyUI` on a single 8 GB–16 GB GPU, concurrent requests immediately trigger CUDA Out-Of-Memory (OOM) errors. Manual model switching does not scale when AI agents, coding assistants, and image/video pipelines call your GPU concurrently.

`gpu-arbiter` solves this with a **strict, race-free GPU Handoff Protocol v2**:

- **Zero-OOM Mutual Exclusion**: Coordinates `llama.cpp` model unloading and `ComfyUI` VRAM release via an explicit state machine and synchronous unload confirmation before granting GPU ownership.
- **LLM-Priority Preemption with Grace Window**: Interactive LLM requests preempt queued ComfyUI jobs gracefully after the current prompt finishes, with a configurable follow-up grace window to avoid thrashing during multi-turn chats.
- **Bounded Proxy I/O (`proxy_io.py`)**: Disk-spooled streaming for large multimodal payloads (base64 images, ComfyUI uploads) with configurable memory caps and `429` backpressure.
- **Dedicated Dual-Port API-Key Gateway (`gateway.py`)**: Strict port & key isolation (`:8082` for OpenAI/Anthropic LLM APIs, `:8083` for ComfyUI APIs).
- **Multi-Node ComfyUI Pool (`cloud-deploy/comfy_pool.py`)**: Dispatches workloads across multiple local/remote GPU workers with prompt-to-node affinity, history recovery, and collision-safe output proxying.

---

## Architecture

```mermaid
flowchart TD
    ClientLLM["LLM Clients (OpenAI / Anthropic SDK)"] --> GW8082["gateway.py :8082\n(LLM_API_KEY auth)"]
    ClientComfy["ComfyUI Clients / Pipelines"] --> Pool["cloud-deploy/comfy_pool.py\n(Multi-Node Auto-Dispatcher)"]
    Pool --> GW8083["gateway.py :8083\n(COMFY_API_KEY auth)"]
    GW8082 --> Arbiter["arbiter.py :8081\n(GPU Handoff Protocol v2)"]
    Arbiter --> Llama["llama-server :18082\n(Router Mode)"]
    GW8083 --> Comfy["ComfyUI :8188\n+ gpu_arbiter_hook"]
    Comfy <-->|"Acquire / Release / Unload Confirm"| Arbiter
```

---

## Quick Start

### 1. Install Dependencies

```bash
git clone https://github.com/xiaofengxyz/gpu-arbiter-oss.git
cd gpu-arbiter-oss
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example api-keys.env
chmod 600 api-keys.env
# Edit api-keys.env and set strong LLM_API_KEY and COMFY_API_KEY
```

### 3. Install the ComfyUI Hook

Copy `comfyui_hook/gpu_arbiter_hook` into your ComfyUI `custom_nodes/` directory:

```bash
cp -r comfyui_hook/gpu_arbiter_hook /path/to/ComfyUI/custom_nodes/
```

The hook automatically negotiates GPU leases with `arbiter.py` (`GPU_ARBITER_URL`, default `http://127.0.0.1:8081`) before executing each prompt and confirms VRAM unload when an LLM request is waiting.

### 4. Start the Services

```bash
# Terminal 1: Start the GPU Arbiter (:8081)
python arbiter.py

# Terminal 2: Start the Dual-Port Gateway (:8082 LLM / :8083 ComfyUI)
set -a; source api-keys.env; set +a
python gateway.py
```

Verify arbiter state:

```bash
curl http://127.0.0.1:8081/arbiter/status
```

### 5. Optional: Multi-Node ComfyUI Pool

Configure your worker nodes in `cloud-deploy/nodes.json` and start `cloud-deploy/comfy_pool.py`:

```bash
COMFY_API_KEY="your-key" python cloud-deploy/comfy_pool.py
```

Systemd unit templates (`deploy/local/*.service`) and Nginx reverse-proxy templates (`cloud-deploy/nginx-gpu-arbiter.conf.example`) are included for production Linux deployments.

---

## Running Tests

`gpu-arbiter` includes an end-to-end async unit test suite covering scheduling preemption, warm handoffs, cancel-during-unload races, bounded proxy I/O, ComfyUI hook handshakes, and multi-node pool routing:

```bash
python -m unittest discover -s tests -v
```

---

## Roadmap

- [x] GPU Handoff Protocol v2 with unload confirmation & grace window
- [x] Bounded proxy I/O with disk spooling and backpressure
- [x] Multi-node ComfyUI pool with prompt affinity and output collision handling
- [ ] Ollama & vLLM upstream adapters
- [ ] Prometheus `/metrics` endpoint for VRAM handoff latency & queue depth
- [ ] CLI entrypoint (`gpu-arbiter up / status / drain`)

---

## Contributing & Security

- Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a Pull Request.
- Report security issues privately as described in [SECURITY.md](SECURITY.md).
- Licensed under the [MIT License](LICENSE).
