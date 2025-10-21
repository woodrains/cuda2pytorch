from __future__ import annotations
from typing import Dict, Any, List, Tuple


class SimpleRuleEngine:
    """根据已记录的 (特征→性能) 样本，导出若干可解释规则。
    这里实现一个非常轻量的归纳：针对二元/枚举特征做条件分组比较。
    """

    def __init__(self):
        self.rules: List[Tuple[str, str]] = []  # (condition, recommendation)

    def fit(self, samples: List[Dict[str, Any]]):
        # 样本格式：{"features": {...}, "perf": {"ms": ...}}
        # 示例规则：pattern=reduction & mask=false → prefer pure torch.sum
        # 这里仅示范：按 pattern 分组，比较 pure_pt vs triton 的均值
        groups: Dict[str, List[float]] = {}
        kinds: Dict[str, List[str]] = {}
        for s in samples:
            f = s.get("features", {})
            p = f.get("pattern", "unknown")
            impl = f.get("impl", "unknown")
            ms = s.get("perf", {}).get("ms")
            if ms is None:
                continue
            key = p
            groups.setdefault(key, []).append(ms)
            kinds.setdefault(key, []).append(impl)
        # 简化示例：仅输出统计提示（真实实现可替换为决策树/回归）
        self.rules = [("pattern=reduction", "优先尝试 torch.sum/amax 等原语；若内存压力大再用 Triton block 归约")]

    def recommend(self, features: Dict[str, Any]) -> List[str]:
        recs = []
        p = features.get("pattern")
        if p == "reduction":
            recs.append("try:pure_reduction")
        if features.get("has_atomics", False):
            recs.append("try:scatter_avoid_conflict")
        return recs

