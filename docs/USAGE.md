使用指南

环境准备（建议）
- 使用 conda 环境 `llmulator`：
  - `bash env/setup_conda.sh`
  - 依据你的 CUDA 版本安装匹配的 PyTorch（脚本中给出提示，需手动选择）。

知识库构建
- 本地 PDF/网页抓取：
  - `bash cuda2torch/scripts/ingest_kb.sh`（需要联网），生成条目见 `cuda2torch/core/kb/docs/`。
  - 框架对 KB 做去噪/分块/关键词筛选，控制上下文长度（避免污染与截断）。

GLM-4.6 接入（联网）
- 环境变量：
  - `export CUDA2TORCH_LLM_PROVIDER=glm`
  - `export CUDA2TORCH_LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4`
  - `export CUDA2TORCH_LLM_MODEL=glm-4.6`
  - `export CUDA2TORCH_LLM_API_KEY=***`（不要写入仓库）
  - `export CUDA2TORCH_USE_LLM_PLANNER=1`（启用规划）
  - `export CUDA2TORCH_USE_LLM_CODEGEN=1`（启用代码生成）
  - 可选：`export CUDA2TORCH_LLM_MAX_TOKENS=4096`，`export CUDA2TORCH_LLM_TIMEOUT=120`，`export CUDA2TORCH_DEVICE=3`
- 连通性检查：
  - `PYTHONPATH=/root/cuda_pytorch python -m cuda2torch.scripts.ping_glm`
  - 日志保存在 `runs/llm_logs/*_ping.json`

运行端到端示例
- 以 reduction_sum 为例：
  - `PYTHONPATH=/root/cuda_pytorch python -m cuda2torch.scripts.run_pipeline --task cuda2torch/examples/tasks/reduction_sum.json`
  - 产物：
    - 规划与修复日志：`runs/llm_logs/*_plan*.json`
    - 代码生成与 refine 日志：`runs/llm_logs/*_codegen*.json`
    - 生成的可导入模块：`runs/generated/task_*_*.py`
    - 功能/性能评测结果会打印并写入同名 JSON 摘要。

常见问题
- LLM 输出非 JSON：框架会尝试一次“修复”，仍失败则回退启发式。
- 输出被截断：增大 `CUDA2TORCH_LLM_MAX_TOKENS` 与 `CUDA2TORCH_LLM_TIMEOUT`，取消通用 stop tokens；规划/生成已加“完整性 checklist”。
- 安全限制报错：检查是否引入了被禁 API；必要时可手动改为启发式合成或 Triton 实现。

评测（概览）
- 参见 `EVAL.md`：包含 pass@k、功能与性能、稳定性统计等说明。

