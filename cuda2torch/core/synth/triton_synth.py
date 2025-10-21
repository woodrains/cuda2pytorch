"""Triton 代码生成占位。
提供最小模板与调参与占位接口；实际生成建议通过 LLM/模板组合。
"""
from typing import Dict, Any


def triton_kernel_template() -> str:
    return """
import triton
import triton.language as tl

@triton.jit
def kernel(X_ptr, Y_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask)
    y = x  # TODO: fill logic
    tl.store(Y_ptr + offs, y, mask=mask)
"""


def suggest_triton_config(ir_query: str) -> Dict[str, Any]:
    # 简单基于规模/模式的启发式配置
    cfg = {"BLOCK": 1024, "num_warps": 4}
    if "reduction" in ir_query:
        cfg.update({"BLOCK": 2048, "num_warps": 8})
    return cfg

