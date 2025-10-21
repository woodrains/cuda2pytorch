from typing import List, Dict, Any
from .builder import KBIndex


class KBRetriever:
    def __init__(self, index: KBIndex):
        self.index = index

    def retrieve_support(self, ir_summary: str, top_k: int = 8) -> List[Dict[str, Any]]:
        # ir_summary 由 IR 构建：包含模式、算子、同步/原子、访问模式等关键字
        return self.index.search(ir_summary, k=top_k)

