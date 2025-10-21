from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class TensorSpec:
    name: str
    shape: List[int]
    dtype: str
    contiguous: Optional[bool] = None
    layout: Optional[str] = None  # e.g., NCHW/NHWC/strided


@dataclass
class AccessPattern:
    kind: str  # global/shared/const
    indexing: str  # human-readable/index expr summary
    coalesced: Optional[bool] = None
    notes: Optional[str] = None


@dataclass
class KernelIR:
    name: str
    inputs: List[TensorSpec]
    outputs: List[TensorSpec]
    pattern: str  # elementwise/reduction/map-reduce/scan/gemm/conv/scatter/sort/other
    loops: List[str]  # grid/block/warp/thread loops summary
    reductions: Optional[List[str]] = None  # axes or expr
    atomics: Optional[List[str]] = None
    sync: Optional[bool] = None
    shared_mem: Optional[bool] = None
    access: List[AccessPattern] = field(default_factory=list)
    notes: Dict[str, Any] = field(default_factory=dict)

    def to_query(self) -> str:
        # 用于 KB 检索的查询串
        parts = [
            f"pattern:{self.pattern}",
            f"reductions:{','.join(self.reductions or [])}",
            f"atomics:{','.join(self.atomics or [])}",
            f"sync:{self.sync}",
            f"shared_mem:{self.shared_mem}",
        ]
        for a in self.access:
            parts.append(f"{a.kind}:{a.indexing}")
        return " ".join(p for p in parts if p)

