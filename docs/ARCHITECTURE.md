架构概览（CUDA→PyTorch Scientist）

核心目标
- 将真实 CUDA kernel 转成高质量 PyTorch 实现（优先纯 PyTorch，其次 Triton，最后 ATen/C++ 扩展），并用“实验—评价—归纳—再生成”的闭环不断提升正确性与性能。

模块分层
- core/kb（知识库）
  - ingest：从 PDF/网页抓取、清洗去噪、分块摘要（目前支持 pdftotext + BM25）。
  - summarize：按模式关键词（reduction/scatter/...）组合小卡片，控制上下文长度与去重。
- core/ir（中间表示）
  - schema：统一描述 kernel 的算子模式、张量契约（shape/dtype/layout）、访存与同步行为。
  - recognizers：从任务/源码中识别常见模式（elementwise、reduction、scatter_add 等）。
- core/planners（实验规划）
  - designer：结合 KB 卡片 + 任务约束 → 产出 JSON 结构化的“实验与建议清单”。
  - JSON-only + 自修复：强制模型以 JSON 输出，失败时进行一次修复后回退启发式。
- core/synth（代码生成）
  - heuristics：基于模式的手工合成（如 reduction→torch.sum）。
  - llm_codegen：基于 LLM 的 Python 代码生成，AST 安全校验、静态禁用危险 API、动态导入与评测。
- core/evaluate（评测）
  - functional：功能对齐（allclose/边界行为/autograd）。
  - performance：CUDA Events/CPU perf_counter；后续将支持百分位统计、多形状 sweep。
- core/rules（经验规则）
  - store/engine：把“代码变更→耗时变化”记录为可复用的优化建议（例如 contiguous/accumulation dtype）。
- pipeline（端到端）
  - 将上述模块串联：准备上下文→规划→生成→评测→规则记录→迭代。

与 MAGE 的借鉴（不生搬硬套）
- 分层消息：system → 任务上下文 → 严格“ONLY JSON”输出约束（避免长文冗余）。
- Prompt 片段化与复用：模板化拼接 KB 卡片、任务契约、少量 few-shot；控制 token 预算。
- 自修复回路：输出不合规时的轻量修复，不反复“追问”，避免累积噪声。

安全与完整性约束
- 仅允许 `torch` 相关 import；禁用 `os/sys/subprocess/open/exec/eval/importlib/requests/socket/threading/multiprocessing/ctypes` 等。
- 生成后进行 AST 检查：拒绝 Import/Exec/With 到危险符号；必要时回退到启发式合成。
- 代码落盘到 `runs/generated/`，并以独立模块名动态导入用于验证，便于审计。

当前局限
- CUDA AST→IR 仍为 TODO（现以任务 JSON/模式识别替代）；
- 需要扩充任务集合、pass@k 评测、p50/p90 等稳定性指标；
- LLM 超时/稳定性与“严格 JSON”一致性需进一步增强（schema 校验 + 终止哨兵）。

