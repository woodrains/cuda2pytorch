from __future__ import annotations
import json
import time
import os
from typing import Optional, Dict, Any
from .clients import LLMBaseClient, LLMChatRequest, LLMChatResponse


class GLMClient(LLMBaseClient):
    """ZhipuAI GLM 对话接口客户端。

    注意：
    - 默认使用 OpenAI 兼容风格：POST {base_url}/chat/completions
    - Authorization: Bearer {api_key}
    - 请求/响应字段与具体版本可能有差异，请根据你的服务端文档设置 base_url/extra。
    - 为避免泄露，API Key 请通过环境变量传入：CUDA2TORCH_LLM_API_KEY
    """

    def __init__(self, base_url: str, api_key: str, timeout: float = 60.0, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = float(os.environ.get("CUDA2TORCH_LLM_TIMEOUT", timeout))
        self.retries = int(os.environ.get("CUDA2TORCH_LLM_RETRIES", retries))

    def chat(self, req: LLMChatRequest) -> LLMChatResponse:
        import requests  # 运行时依赖
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = req.to_payload()
        payload.setdefault("stream", False)
        last_err: Optional[Exception] = None
        data = None
        dt = 0.0
        for attempt in range(self.retries):
            try:
                t0 = time.time()
                resp = requests.post(
                    url, headers=headers, data=json.dumps(payload), timeout=self.timeout
                )
                dt = time.time() - t0
                if resp.status_code >= 400:
                    # 尽量保留服务端返回，方便日志诊断
                    try:
                        err_body = resp.text
                    except Exception:
                        err_body = f"<status {resp.status_code}>"
                    raise RuntimeError(f"GLM HTTP {resp.status_code}: {err_body[:500]}")
                data = resp.json()
                last_err = None
                break
            except Exception as e:
                last_err = e
                # 指数退避 + 抖动
                backoff = min(2 ** attempt * 0.5, 4.0)
                time.sleep(backoff)
        if last_err is not None:
            # 抛出最后一次错误（调用方会记录到 LLMLogger）
            raise last_err
        # 兼容 OpenAI 风格
        text = ""
        if isinstance(data, dict):
            choice0 = (data.get("choices") or [{}])[0]
            msg = choice0.get("message") or {}
            text = msg.get("content") or msg.get("reasoning_content") or ""
        usage = {"latency_s": dt}
        if isinstance(data, dict):
            ud = data.get("usage")
            if isinstance(ud, dict):
                usage.update(ud)
        return LLMChatResponse(text=text, usage=usage, raw=data)


def from_env() -> Optional[GLMClient]:
    base = os.environ.get("CUDA2TORCH_LLM_BASE_URL", "")
    key = os.environ.get("CUDA2TORCH_LLM_API_KEY", "")
    if not base or not key:
        return None
    return GLMClient(base_url=base, api_key=key)
