from __future__ import annotations
from typing import Dict, Any
from .ir import KernelIR


def summarize(ir: KernelIR) -> Dict[str, Any]:
    """将 IR 转为路由与检索友好的摘要特征。"""
    feats = {
        "pattern": ir.pattern,
        "has_atomics": bool(ir.atomics),
        "has_sync": bool(ir.sync),
        "shared_mem": bool(ir.shared_mem),
        "access_kinds": list({a.kind for a in ir.access}),
    }
    return feats


def route(feats: Dict[str, Any]) -> str:
    """决定首选实现路线。"""
    if feats.get("pattern") == "reduction":
        return "pure_pt"
    if feats.get("pattern") == "scatter" and feats.get("has_atomics"):
        return "pure_pt_scatter_add"
    return "pure_pt"

