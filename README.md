CUDA→PyTorch Scientist (LLM-driven)

目标
- 将真实 CUDA kernel 转换为 PyTorch（优先纯 PyTorch，其次 Triton，最后 ATen/C++ 扩展），并用实验驱动的方法收敛到功能正确且高效的实现。

特点
- 多阶段：选择策略→实验设计→代码生成→测试评估→经验学习。
- 可插拔 LLM 接口：仅暴露调用接口，后续可注入具体供应商。
- 知识库与检索：从官方/权威资料构建文档卡片与可执行片段；BM25 检索优先，后续可扩展向量检索。
- 真实评测：CUDA Events/torch.profiler，覆盖多形状/多 dtype，不使用简化仿真。

目录
- cuda2torch/core：核心算法与模块（IR、检索、规划、生成、评测、规则学习）。
- cuda2torch/examples：包含真实 CUDA kernel 及任务描述；ground_truth 提供对照实现。
- cuda2torch/scripts：运行管线与知识库构建脚本。
- cuda2torch/configs：框架与评测配置。
- env：conda 环境脚本。
- docs：补充文档（架构、使用、评测）。

运行环境
- 建议在 conda 环境 `llmulator` 中运行，GPU 默认选择 `cuda:3`（若存在）。

GLM-4.6 接入（限制输入/输出格式 + 保存对话记录）
- 环境变量：
  - `CUDA2TORCH_LLM_PROVIDER=glm`
  - `CUDA2TORCH_LLM_BASE_URL`（例如 `https://open.bigmodel.cn/api/paas/v4`）
  - `CUDA2TORCH_LLM_MODEL`（你的 GLM 模型名，如 `glm-4.6`）
  - `CUDA2TORCH_LLM_API_KEY`（你的 API Key）
  - `CUDA2TORCH_USE_LLM_PLANNER=1`（启用基于 LLM 的实验规划）
- 约束：
  - Planner 会将知识库上下文截断（默认 12K 字符），避免超长输入；
  - 要求 LLM 严格以 JSON 输出（`{"avenues":[],"experiments":[]}`），解析失败回退启发式；
  - 所有对话记录保存在 `/root/cuda_pytorch/runs/llm_logs/` 下（包含 messages 与响应摘要）。

LLM 代码生成（从 CUDA 到 PyTorch）
- 启用：`CUDA2TORCH_USE_LLM_CODEGEN=1`，其余 GLM 变量同上；任务 JSON 中需包含 `source_cuda` 路径。
- 模式：
  - 输入：IR 查询 + 小型 CUDA 源码 + KB 片段（均做长度限制）+ 张量契约（inputs/outputs/dtype/shape）。
  - 输出：严格 JSON，字段为：
    - `impl`: `pure_torch|triton|aten`
    - `entry`: 生成函数名
    - `code_py`: 仅 Python 源码（需 `import torch`）；不允许使用 `os/sys/subprocess/open/exec/eval/importlib` 等。
    - `notes`: 简短说明
  - 解析失败或不安全即回退到内置启发式合成。
- 生成代码会保存到 `runs/generated/<task_id>_<ts>.py`，便于审计与复现。

快速开始
1) 创建并激活 conda 环境：见 `env/setup_conda.sh`。
2) 构建（或增量更新）知识库：见 `cuda2torch/scripts/ingest_kb.sh`。
3) 运行转换与评测：`python -m cuda2torch.scripts.run_pipeline --task examples/tasks/reduction_sum.json`。

文档
- 架构概览：`docs/ARCHITECTURE.md`
- 使用指南：`docs/USAGE.md`
- 评价体系：`EVAL.md`

评价体系
- 正确率：功能对齐（误差阈值、边界行为）、形状覆盖率。
- 性能：在多形状集合上的中位/分位数加速比与稳定性（方差）。
- 采样效率：pass@k（k∈{1,5,10}）从候选中找到“正确且更快”的比例。
- 规划质量：实验建议的命中率（提出的修改导致性能提升的比例）。

注意
- 本仓库提供 LLM 调用接口与严格的评测合约，但并不内置供应商调用秘钥。
- 真实知识库建议从官方文档拉取（CUDA/PyTorch/Triton/ATen 等），脚本已提供，需联网后执行。
- 出于安全考虑，`runs/` 目录默认忽略提交（含对话日志、生成代码与中间结果）。如需归档，可在本地导出或修改 `.gitignore`。
