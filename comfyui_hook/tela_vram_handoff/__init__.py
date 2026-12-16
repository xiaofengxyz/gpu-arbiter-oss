"""轻量级独立 ComfyUI <-> tela-serve 跨引擎显存交接钩子。

适用于仅部署 ComfyUI 与 tela-serve、未启用 gpu-arbiter（无本地 LLM 仲裁）的节点：
- 执行包含 TelaVideoRender / TelaImageRender 的工作流前：
  自动卸载 ComfyUI 驻留的 GPU 模型，为 tela-serve 腾出完整显存预算；
- 执行原生 ComfyUI 工作流前：
  向 TELA_UPSTREAM/free（默认 http://127.0.0.1:8080/free）发送 POST 请求，
  在约 0.5 秒内停放 tela-serve 显存，避免双 CUDA 进程争抢 8 GB 显存导致 OOM。
"""

import asyncio
import gc
import logging
import os
import urllib.request

import comfy.model_management as mm
import execution

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

log = logging.getLogger("tela_vram_handoff")
TELA_URL = os.environ.get("TELA_UPSTREAM", "http://127.0.0.1:8080").rstrip("/")
TELA_RENDER_NODES = frozenset({"TelaVideoRender", "TelaImageRender"})


def _uses_tela(prompt) -> bool:
  """判断 ComfyUI 工作流字典中是否包含 tela 渲染薄节点。"""
  if not isinstance(prompt, dict):
    return False
  return any(
      isinstance(node, dict) and node.get("class_type") in TELA_RENDER_NODES
      for node in prompt.values()
  )


def _unload_comfy() -> None:
  """卸载 ComfyUI 当前占用的 GPU 模型并触发显存回收。"""
  mm.unload_all_models()
  mm.soft_empty_cache(True)
  gc.collect()
  log.info("Unloaded ComfyUI GPU models before tela-serve render")


def _free_tela_sync() -> None:
  """同步调用 tela-serve 的 POST /free 接口停放显存（最佳努力）。"""
  if not TELA_URL:
    return
  try:
    req = urllib.request.Request(f"{TELA_URL}/free", data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=5) as resp:
      if resp.status == 200:
        log.info(
            "Parked tela-serve VRAM via %s/free before native ComfyUI run",
            TELA_URL,
        )
      else:
        log.warning("tela /free returned HTTP %d", resp.status)
  except Exception:
    # tela-serve 为可选服务，未启动时静默忽略。
    pass


# 兼容不同版本 ComfyUI 的 PromptExecutor 异步执行入口名称。
_TARGET_ATTR = (
    "execute_async"
    if hasattr(execution.PromptExecutor, "execute_async")
    else "execute"
)
_original_execute = getattr(execution.PromptExecutor, _TARGET_ATTR)


async def _wrapped_execute(
    self, prompt, prompt_id, extra_data=None, execute_outputs=None
):
  """包装 PromptExecutor 执行入口，实现 ComfyUI 与 tela-serve 自动显存互让。"""
  if _uses_tela(prompt):
    _unload_comfy()
  else:
    await asyncio.to_thread(_free_tela_sync)
  return await _original_execute(
      self,
      prompt,
      prompt_id,
      extra_data,
      [] if execute_outputs is None else execute_outputs,
  )


setattr(execution.PromptExecutor, _TARGET_ATTR, _wrapped_execute)
log.info("tela_vram_handoff hook installed (TELA_UPSTREAM=%s)", TELA_URL)
