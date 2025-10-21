from __future__ import annotations
import os
from typing import Dict, Any, List
import json
import torch
from ..configs.settings import Settings
from ..core.kb.builder import load_kb, KBIndex, build_kb_from_text
from ..core.kb.retriever import KBRetriever
from ..core.planners.designer import design_experiments, llm_plan_interface
from ..core.evaluate.functional import compare_outputs
from ..core.evaluate.performance import time_fn
from ..core.rules.store import RuleStore
from ..core.rules.rule_engine import SimpleRuleEngine
from ..core.synth.pytorch_synth import synth_reduction, synth_elementwise, synth_scatter_add
from ..core.synth.llm_codegen import generate_pytorch_from_cuda, write_and_import_module
from ..core.ir import KernelIR, TensorSpec, AccessPattern
from ..core.pattern_recognizer import summarize


class Pipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = settings.resolve_device()
        self.rule_store = RuleStore(os.path.join(os.path.dirname(__file__), "..", "..", "runs"))
        self.rule_engine = SimpleRuleEngine()

    def ensure_kb(self):
        kb_docs_dir = os.path.join(os.path.dirname(__file__), "..", "core", "kb", "docs")
        kb_cards_dir = os.path.join(os.path.dirname(__file__), "..", "core", "kb", "cards")
        os.makedirs(kb_docs_dir, exist_ok=True)
        os.makedirs(kb_cards_dir, exist_ok=True)
        # 将提供的 GPU Kernel Scientist.pdf 作为示例数据源之一
        pdf_txt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "GPU Kernel Scientist.pdf.txt"))
        if os.path.exists(pdf_txt):
            build_kb_from_text(pdf_txt, kb_cards_dir, source_name="gpu_kernel_scientist")
        items = load_kb(kb_cards_dir)
        return KBIndex(items)

    def retrieve(self, ir: KernelIR, index: KBIndex):
        retriever = KBRetriever(index)
        return retriever.retrieve_support(ir.to_query(), top_k=8)

    def synthesize(self, ir: KernelIR, plan: Dict[str, Any]):
        # 简化：根据 IR 模式路由到合适的合成器
        if ir.pattern == "reduction":
            return synth_reduction({"dim": -1})
        if ir.pattern == "scatter":
            return synth_scatter_add({"dim": 0})
        return synth_elementwise({"expr": "y = x"})

    def run_task(self, task_path: str) -> Dict[str, Any]:
        with open(task_path, "r", encoding="utf-8") as f:
            task = json.load(f)
        # 组装 IR（真实系统应由 parser 提取，这里从任务描述加载）
        ird = task["ir"]
        inputs = [TensorSpec(**t) for t in ird.get("inputs", [])]
        outputs = [TensorSpec(**t) for t in ird.get("outputs", [])]
        access = [AccessPattern(**a) for a in ird.get("access", [])]
        ir = KernelIR(
            name=ird.get("name", "kernel"),
            inputs=inputs,
            outputs=outputs,
            pattern=ird.get("pattern", "elementwise"),
            loops=ird.get("loops", []),
            reductions=ird.get("reductions"),
            atomics=ird.get("atomics"),
            sync=ird.get("sync"),
            shared_mem=ird.get("shared_mem"),
            access=access,
            notes=ird.get("notes", {}),
        )
        # 构建/加载 KB
        index = self.ensure_kb()
        kb_hits = self.retrieve(ir, index)
        # 增强：按 pattern 注入对应主题卡片，提升相关性
        try:
            from ..core.kb.builder import load_kb
            kb_cards_dir = os.path.join(os.path.dirname(__file__), "..", "core", "kb", "cards")
            all_items = load_kb(kb_cards_dir)
            topic = ir.pattern
            cards = [it for it in all_items if it.get("meta", {}).get("type") == "card" and (it.get("topic") == topic or topic in (it.get("text", "")))]
            # 追加最多2条卡片，避免重复
            existing_texts = set(h.get("text", "") for h in kb_hits)
            added = 0
            for c in cards:
                if c.get("text", "") not in existing_texts:
                    kb_hits.append(c)
                    added += 1
                if added >= 2:
                    break
        except Exception:
            pass
        # 生成计划：优先用 LLM（若启用且配置完整），否则使用启发式
        if self.settings.use_llm_planner and self.settings.llm_provider == "glm" and self.settings.llm_api_key and self.settings.llm_base_url and self.settings.llm_model:
            from ..core.llm.glm_client import GLMClient
            from ..core.kb.builder import load_kb
            from ..core.kb.summarize import build_cards_text, filter_raw_by_keywords, keywords_for_pattern
            from ..core.parser.cuda_summary import summarize_cuda_for_planning
            client = GLMClient(self.settings.llm_base_url, self.settings.llm_api_key)
            # 构造更干净的上下文
            kb_cards_dir = os.path.join(os.path.dirname(__file__), "..", "core", "kb", "cards")
            all_items = load_kb(kb_cards_dir)
            cards_text = build_cards_text(all_items, topic=ir.pattern, max_chars=600)
            # 原文中仅保留与当前 pattern 相关的片段
            raw_texts = [h.get("text", "") for h in kb_hits if h.get("meta", {}).get("type") == "raw"]
            raw_filtered = filter_raw_by_keywords(raw_texts, keywords=keywords_for_pattern(ir.pattern), max_chars=600)
            # CUDA 摘要（如果提供了源文件）
            cuda_sum = ""
            if task.get("source_cuda"):
                cuda_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", task["source_cuda"]))
                cuda_sum = summarize_cuda_for_planning(cuda_path)
            extra_ctx = {"cards": cards_text + ("\n" + raw_filtered if raw_filtered else ""), "cuda_summary": cuda_sum}
            plan = llm_plan_interface(ir.to_query(), kb_hits, client, self.settings.llm_model, self.settings.log_dir, extra_context=extra_ctx)
        else:
            plan = design_experiments(ir.to_query(), kb_hits)
        feats = summarize(ir)
        recs = self.rule_engine.recommend(feats)

        # 生成实现：若启用 LLM codegen 且提供了 CUDA 源路径，则优先尝试
        impl = None
        cuda_src = task.get("source_cuda")
        if self.settings.use_llm_codegen and self.settings.llm_provider == "glm" and self.settings.llm_api_key and self.settings.llm_base_url and self.settings.llm_model and cuda_src:
            try:
                from ..core.llm.glm_client import GLMClient
                from ..core.kb.builder import load_kb
                from ..core.kb.summarize import build_cards_text, filter_raw_by_keywords, keywords_for_pattern
                client = GLMClient(self.settings.llm_base_url, self.settings.llm_api_key)
                contract = {"inputs": [t.__dict__ for t in ir.inputs], "outputs": [t.__dict__ for t in ir.outputs]}
                # 与 planner 一致：仅传入精简后的卡片与相关原文片段，避免噪声污染
                kb_cards_dir = os.path.join(os.path.dirname(__file__), "..", "core", "kb", "cards")
                all_items = load_kb(kb_cards_dir)
                cards_text = build_cards_text(all_items, topic=ir.pattern, max_chars=600)
                raw_texts = [h.get("text", "") for h in kb_hits if h.get("meta", {}).get("type") == "raw"]
                raw_filtered = filter_raw_by_keywords(raw_texts, keywords=keywords_for_pattern(ir.pattern), max_chars=600)
                kb_for_codegen = []
                if cards_text:
                    kb_for_codegen.append({"text": cards_text, "meta": {"type": "card"}})
                if raw_filtered:
                    kb_for_codegen.append({"text": raw_filtered, "meta": {"type": "raw"}})
                obj = generate_pytorch_from_cuda(client, self.settings.llm_model, ir.to_query(), kb_for_codegen,
                                                 os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", cuda_src)),
                                                 contract, self.settings.log_dir)
                if obj:
                    mod, mod_path = write_and_import_module(obj["code_py"], task["id"], os.path.join(os.path.dirname(__file__), "..", "..", "runs"))
                    entry = obj.get("entry")
                    if hasattr(mod, entry):
                        impl = getattr(mod, entry)
            except Exception:
                impl = None
        # 若 LLM 未成功，走内置合成
        if impl is None:
            impl = self.synthesize(ir, plan)
        # 构造输入（根据 IR 输入规格）
        inputs = []
        for spec in task["ir"]["inputs"]:
            dtype_name = spec.get("dtype", self.settings.dtype_default)
            if dtype_name.startswith("int"):
                # 索引张量：若命名为 idx 且存在目标长度，则限制范围
                shape = spec.get("shape", [])
                hi = None
                if ir.pattern == "scatter":
                    # 目标张量长度取第一个输出维度或第一个输入名为 tgt 的长度
                    out0 = task["ir"]["outputs"][0]["shape"][0]
                    hi = out0 if isinstance(out0, int) and out0 > 0 else 1024
                tensor = torch.randint(0, hi or 1024, tuple(s if isinstance(s, int) and s > 0 else 1024 for s in shape), device=self.device)
            else:
                shape = spec.get("shape", [])
                dtype = getattr(torch, dtype_name)
                tensor = torch.randn(*(s if isinstance(s, int) and s > 0 else 1024 for s in shape), device=self.device, dtype=dtype)
            inputs.append(tensor)
        # 参考实现（从 ground_truth 导入）
        import importlib
        gt_mod = importlib.import_module("cuda2torch.examples.ground_truth." + task["ground_truth"])  # e.g., reduction_sum
        y_ref = getattr(gt_mod, "reference")(*inputs)
        y_new = impl(*inputs)

        cmp = compare_outputs(y_ref, y_new)
        perf_ref = time_fn(lambda *ts: getattr(gt_mod, "reference")(*ts), tuple(inputs))
        perf_new = time_fn(lambda *ts: impl(*ts), tuple(inputs))

        # 记录
        features = {"pattern": ir.pattern, "impl": "pure_pt", "has_atomics": bool(ir.atomics)}
        self.rule_store.log_result(task["id"], "candidate_000", features, perf_new)

        return {"cmp": cmp, "perf_ref": perf_ref, "perf_new": perf_new, "plan": plan, "kb_hits": len(kb_hits), "recs": recs}
