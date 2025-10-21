评价体系（CUDA→PyTorch Scientist）

目标
- 衡量框架在“真实 CUDA 内核→PyTorch 实现”的功能正确性、性能、与搜索效率上的综合质量。

数据与任务
- 任务集合：包含多种模式（elementwise、reduction、map-reduce、scan、gather/scatter、GEMM/conv-like、histogram、topk/sort、插值）。
- 每个任务提供：
  - 内核 IR（或由解析器自动抽取），
  - ground_truth PyTorch 参考实现（确保可微/正确），
  - 形状/类型分布（Task-Shape Suite）。

指标
- 功能正确率（Functional Accuracy）
  - allclose@阈值（rtol/atol）覆盖率；
  - 边界行为（掩码/索引越界/随机性）一致性通过率；
  - Autograd 覆盖率（需要梯度的任务）。
- 性能（Performance）
  - 加速比：median/mean/ms 分布（相对 ground_truth）；
  - 稳定性：IQR/标准差，冷/热启动差异；
  - 显存峰值与中间张量规模（可选 profiler）。
- 搜索效率（Search Efficiency）
  - pass@k（k∈{1,5,10}）：从 k 个候选中找到“功能正确且优于基线”的比例；
  - 规划命中率：提出的实验中，带来正向性能变化的比例；
  - 迭代步数：达到目标阈值的平均迭代数。

基线对比
- 单一大模型（Single-LLM）基线：
  - 不使用知识库与演化，只给出一次转换（pass@1）与多次采样（pass@k）。
  - 采用相同的评测与形状集合。
- 纯启发式（No-LLM）基线：
  - 使用固定食谱（reduction→torch.sum；atomic→scatter_add；GEMM→matmul/einsum...）。

统计与显著性
- 在任务集合上汇总：宏/微平均；
- 使用 bootstrap 估计置信区间；
- 对 pass@k、加速比进行成对检验（如 Wilcoxon）。

日志与可复现
- 保存所有候选的：IR、知识库命中、实验计划、代码 diff、功能与性能日志；
- 存档规则引擎输出（条件→推荐），记录版本与依赖（PyTorch/CUDA/设备）。

