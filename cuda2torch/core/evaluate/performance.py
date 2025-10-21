from __future__ import annotations
from typing import Dict, Any, Callable
import time
import torch


def _sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_fn(fn: Callable, args: tuple, warmup: int = 10, iters: int = 50) -> Dict[str, Any]:
    # 使用 CUDA Event 更稳定
    if not torch.cuda.is_available():
        # CPU fallback
        for _ in range(warmup):
            fn(*args)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(*args)
        t1 = time.perf_counter()
        return {"ms": (t1 - t0) * 1000.0 / iters}

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    total = 0.0
    for _ in range(iters):
        start.record()
        fn(*args)
        end.record()
        end.synchronize()
        total += start.elapsed_time(end)
    return {"ms": total / iters}

