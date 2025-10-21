from __future__ import annotations
import os


def summarize_cuda_for_planning(path: str) -> str:
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            code = f.read()
    except Exception:
        return ""
    code_l = code.lower()
    has_shared = "__shared__" in code_l or "extern __shared__" in code_l
    has_sync = "__syncthreads" in code_l
    has_tree = "for (int s" in code or ">>=" in code
    has_atomic = "atomicadd" in code_l
    # 粗略判定：每个 block 处理一行（出现 row/cols 和 row*cols + j）
    row_access = "row * cols + j" in code.replace(" ", "")
    hints = []
    hints.append("- pattern: reduction (row-wise sum)")
    if row_access:
        hints.append("- mapping: one block per row; thread partial sums")
    if has_shared:
        hints.append("- uses shared memory buffer for partial sums")
    if has_sync:
        hints.append("- uses __syncthreads for intra-block sync")
    if has_tree:
        hints.append("- block-level tree reduction halving s")
    if has_atomic:
        hints.append("- atomics detected (unlikely for this kernel)")
    return "\n".join(hints)

