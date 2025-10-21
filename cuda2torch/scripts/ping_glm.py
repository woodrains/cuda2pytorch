from __future__ import annotations
import os
from cuda2torch.core.llm.glm_client import GLMClient
from cuda2torch.core.llm.clients import LLMMessage, LLMChatRequest
from cuda2torch.core.llm.logger import LLMLogger


def main():
    base = os.environ.get("CUDA2TORCH_LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
    key = os.environ.get("CUDA2TORCH_LLM_API_KEY")
    model = os.environ.get("CUDA2TORCH_LLM_MODEL", "glm-4.6")
    log_dir = os.environ.get("CUDA2TORCH_LOG_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "runs"))
    assert key, "CUDA2TORCH_LLM_API_KEY 未设置"
    client = GLMClient(base_url=base, api_key=key)
    logger = LLMLogger(log_dir)
    sys = LLMMessage(role="system", content="你是一个有用的AI助手。只输出简短回答。")
    user = LLMMessage(role="user", content="用一句话回答：1+1等于几？")
    req = LLMChatRequest(model=model, messages=[sys, user], temperature=0.0, top_p=1.0, max_tokens=16, response_format=None, extra={"stream": False})
    resp = client.chat(req)
    logger.log(tag="ping", provider="glm", model=model, messages=[sys, user], response={"text": resp.text, "usage": resp.usage, "raw": resp.raw})
    print(resp.text.strip())


if __name__ == "__main__":
    main()

