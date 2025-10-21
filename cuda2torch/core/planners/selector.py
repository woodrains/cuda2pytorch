from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class Candidate:
    id: str
    parent_ids: List[str]
    metrics: Dict[str, float]  # e.g., time_ms@shapeA, correct_rate
    notes: Dict[str, Any]


def select_base_and_ref(population: List[Candidate]) -> Dict[str, str]:
    # 选择：Base 追求整体稳健（较低的几何平均时间 + 高正确率），Ref 选择差异化路径（不同父链/形状更优）
    if not population:
        raise ValueError("Empty population")
    # 粗略：按 metrics 中 'geo_time' 最小作为 Base
    base = min(population, key=lambda c: (c.metrics.get("fail", 0) > 0, c.metrics.get("geo_time", 1e9)))
    # Ref：找与 base 父链差异较大的且在部分形状有优势的
    def chain(c: Candidate):
        return set(c.parent_ids)
    ref = base
    best_delta = -1.0
    for c in population:
        if c.id == base.id:
            continue
        overlap = len(chain(c) & chain(base))
        advantage = sum(1 for k, v in c.metrics.items() if k.startswith("time_") and v < base.metrics.get(k, 1e9))
        score = advantage - 0.5 * overlap
        if score > best_delta:
            best_delta = score
            ref = c
    return {"base": base.id, "ref": ref.id}

