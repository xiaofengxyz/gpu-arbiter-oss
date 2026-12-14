# gpu-arbiter

[English](README.md) | [简体中文](README_CN.md)

**面向消费级单卡（8GB / 12GB 显存）的确定性 VRAM 互斥仲裁器、双端口 API 网关与多节点 ComfyUI 自动调度池**，让你在同一张显卡上稳定并发运行本地大模型（`llama.cpp` Router）与 `ComfyUI`，彻底告别 CUDA OOM。

---

## 核心特性

1. **零 OOM 显存互斥仲裁（GPU Handoff Protocol v2）**：通过严格的状态机与显式卸载确认机制，在 `llama.cpp` 与 `ComfyUI` 之间安全移交 GPU 所有权，杜绝并发争抢显存。
2. **LLM 优先抢占 + 宽限窗口（Grace Window）**：对话请求到达时，等待当前 ComfyUI 任务完成后优雅抢占并保持短暂宽限窗口，避免多轮对话期间反复卸载/重载模型。
3. **有界代理 I/O（`proxy_io.py`）**：支持大体积多模态/图片上传流式落盘缓冲与并发背压（`429`），保护宿主机内存。
4. **双端口 API-Key 隔离网关（`gateway.py`）**：`:8082` 专供 OpenAI/Anthropic 大模型协议，`:8083` 专供 ComfyUI 原生接口，鉴权完全隔离。
5. **多节点 ComfyUI 算力池（`cloud-deploy/comfy_pool.py`）**：自动按负载分发任务至多台 GPU Worker，支持 `prompt_id` 节点亲和、历史恢复与同名输出防冲突代理。

---

## 快速开始

```bash
git clone https://github.com/xiaofengxyz/gpu-arbiter-oss.git
cd gpu-arbiter-oss
pip install -r requirements.txt
cp .env.example api-keys.env
# 编辑 api-keys.env 填入强随机 LLM_API_KEY 与 COMFY_API_KEY
```

将 `comfyui_hook/gpu_arbiter_hook` 复制到 ComfyUI 的 `custom_nodes/` 目录后，分别启动：

```bash
python arbiter.py
python gateway.py
```

运行全量异步单元测试：

```bash
python -m unittest discover -s tests -v
```

详细配置模板见 `deploy/local/` 与 `cloud-deploy/` 目录。
