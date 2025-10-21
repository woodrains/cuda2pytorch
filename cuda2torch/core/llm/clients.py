from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any


@dataclass
class LLMMessage:
    role: str  # system/user/assistant
    content: str


@dataclass
class LLMChatRequest:
    model: str
    messages: List[LLMMessage]
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 1024
    response_format: Optional[str] = None  # e.g., 'json'
    extra: Dict[str, Any] = None

    def to_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [asdict(m) for m in self.messages],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if self.response_format == "json":
            # 对于不支持 response_format 的服务，调用方应在 prompt 中注明 JSON-only
            payload["response_format"] = {"type": "json_object"}
        if self.extra:
            payload.update(self.extra)
        return payload


@dataclass
class LLMChatResponse:
    text: str
    usage: Optional[Dict[str, Any]] = None
    raw: Optional[Dict[str, Any]] = None


class LLMBaseClient:
    def chat(self, req: LLMChatRequest) -> LLMChatResponse:
        raise NotImplementedError

