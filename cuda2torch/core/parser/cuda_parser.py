"""
CUDA 源码解析接口。

考虑到环境依赖（clang/nvcc/树状语法等），这里提供抽象接口与两条路径：
- 外部 AST 注入：调用者提供由 clang/nvcc 生成的 JSON AST（推荐），本模块从 AST 提取 IR。
- 轻量文本线索：在缺少 AST 的情况下，对常见 kernel 模式进行模式化线索提取（有限能力，仅作兜底）。

注意：不推荐依赖正则去解析完整 CUDA；生产环境请接入正式 AST。
"""
from __future__ import annotations
from typing import Optional, Dict, Any, List
from ..ir import KernelIR, TensorSpec, AccessPattern


def ir_from_ast(ast: Dict[str, Any]) -> KernelIR:
    # 期望 ast 为 clang -Xclang -ast-dump=json 的结构子集
    # 这里只做接口示例，真实实现需遍历 AST 并抽取索引/循环/共享内存/原子/归约等信息
    # 为避免伪造，这里不虚构提取逻辑，抛出 NotImplementedError，提示接入真实 AST
    raise NotImplementedError("Please provide a real JSON AST and implement extraction.")


def ir_from_text_heuristics(code: str, name: str = "kernel") -> Optional[KernelIR]:
    # 仅识别常见线索，避免伪造完整解析
    txt = code
    pattern = "elementwise"
    if any(k in txt for k in ["atomicAdd", "atomicMax", "atomicMin"]):
        pattern = "scatter"
    if any(k in txt for k in ["__syncthreads", "shared"]):
        shared_mem = True
    else:
        shared_mem = False
    if any(k in txt for k in ["reduce", "warp", "blockDim", "threadIdx"]):
        # 不能简单判定为 reduction，这里只做提示
        pass
    ir = KernelIR(
        name=name,
        inputs=[TensorSpec("x", [-1], "float32")],  # 真实实现需从签名推导
        outputs=[TensorSpec("y", [-1], "float32")],
        pattern=pattern,
        loops=["grid", "block", "thread"],
        reductions=None,
        atomics=["atomicAdd"] if "atomicAdd" in txt else None,
        sync="__syncthreads" in txt,
        shared_mem=shared_mem,
        access=[AccessPattern("global", "idx = blockIdx*blockDim+threadIdx")],
        notes={"heuristics": True},
    )
    return ir

