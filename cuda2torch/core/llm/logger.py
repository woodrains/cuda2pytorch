from __future__ import annotations
import os
import json
import time
from typing import List, Dict, Any
from .clients import LLMMessage


class LLMLogger:
    def __init__(self, root: str):
        self.root = os.path.join(root, "llm_logs")
        os.makedirs(self.root, exist_ok=True)

    def log(self, tag: str, provider: str, model: str, messages: List[LLMMessage], response: Dict[str, Any]):
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.root, f"{ts}_{tag}.json")
        rec = {
            "provider": provider,
            "model": model,
            "messages": [m.__dict__ for m in messages],
            "response": response,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        return path

