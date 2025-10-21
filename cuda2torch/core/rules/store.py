import os
import json
from typing import Dict, Any, List


class RuleStore:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(self.root, exist_ok=True)

    def log_result(self, task_id: str, candidate_id: str, features: Dict[str, Any], perf: Dict[str, Any]):
        path = os.path.join(self.root, f"{task_id}__{candidate_id}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"features": features, "perf": perf}, f, ensure_ascii=False, indent=2)

    def load_all(self) -> List[Dict[str, Any]]:
        items = []
        for fn in os.listdir(self.root):
            if fn.endswith(".json"):
                with open(os.path.join(self.root, fn), "r", encoding="utf-8") as f:
                    it = json.load(f)
                    it["_file"] = fn
                    items.append(it)
        return items

