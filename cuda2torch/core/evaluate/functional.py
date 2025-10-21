from __future__ import annotations
from typing import Dict, Any
import torch


def relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    num = torch.linalg.norm((a - b).reshape(-1).to(torch.float64)).item()
    den = torch.linalg.norm(b.reshape(-1).to(torch.float64)).item() + 1e-12
    return num / den


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).abs().max().item()


def check_close(a: torch.Tensor, b: torch.Tensor, rtol=1e-4, atol=1e-6) -> bool:
    return torch.allclose(a, b, rtol=rtol, atol=atol)


def compare_outputs(y_ref: torch.Tensor, y_new: torch.Tensor) -> Dict[str, Any]:
    return {
        "rel_l2": relative_l2(y_new, y_ref),
        "max_abs": max_abs(y_new, y_ref),
        "allclose": check_close(y_new, y_ref),
    }

