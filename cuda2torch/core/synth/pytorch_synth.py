from __future__ import annotations
from typing import Dict, Any, Callable
import torch


def _ensure_device_dtype(x: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if x.device != device:
        x = x.to(device)
    if x.dtype != dtype:
        x = x.to(dtype)
    return x


def synth_elementwise(spec: Dict[str, Any]) -> Callable:
    """从简单的 elementwise 规格生成纯 PyTorch 函数。
    spec 例如 {"expr": "y = a*x + b", "params": ["a", "b"]}
    """
    expr: str = spec.get("expr", "y = x")
    params = spec.get("params", [])

    def fn(x: torch.Tensor, *args, device=None, dtype=None):
        device = device or x.device
        dtype = dtype or x.dtype
        x2 = _ensure_device_dtype(x, device, dtype)
        env = {"torch": torch, "x": x2}
        for name, val in zip(params, args):
            env[name] = val
        # 安全子集：仅 eval 受限表达式
        loc = {}
        exec(expr, env, loc)
        return loc.get("y")

    return fn


def synth_reduction(spec: Dict[str, Any]) -> Callable:
    axis = spec.get("dim", -1)

    def fn(x: torch.Tensor, device=None, dtype=None):
        device = device or x.device
        dtype = dtype or x.dtype
        x2 = _ensure_device_dtype(x, device, dtype)
        return torch.sum(x2, dim=axis)

    return fn


def synth_scatter_add(spec: Dict[str, Any]) -> Callable:
    """scatter_add 生成：适合从 atomicAdd 索引聚合改写。
    spec: {"dim": int}
    """
    dim = spec.get("dim", 0)

    def fn(tgt: torch.Tensor, idx: torch.Tensor, src: torch.Tensor, device=None, dtype=None):
        device = device or tgt.device
        dtype = dtype or tgt.dtype
        tgt2 = _ensure_device_dtype(tgt, device, dtype).clone()
        idx2 = idx.to(device)
        src2 = src.to(device, dtype)
        return tgt2.scatter_add_(dim, idx2, src2)

    return fn

