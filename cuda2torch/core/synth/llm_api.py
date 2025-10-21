from typing import Dict, Any


class LLMClient:
    def __init__(self, provider: str = "", model: str = ""):
        self.provider = provider
        self.model = model

    def generate(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """占位：后续由用户注入实际 LLM 调用。
        返回结构可包含 {"text": "...", "usage": {...}}
        """
        raise NotImplementedError("Please configure LLM provider and model.")

