from typing import List, Dict, Any, Optional
from ..llm.clients import LLMMessage, LLMChatRequest
import os
from ..llm.io_constraints import clamp_text, extract_json_block_with_keys
from ..llm.logger import LLMLogger
from ..llm.glm_client import GLMClient


def design_experiments(ir_query: str, kb_hits: List[Dict[str, Any]]) -> Dict[str, Any]:
    """基于 IR 查询与检索到的知识卡，生成实验 avenues 与具体 rubrics。
    这里实现确定性启发式（无 LLM），同时保留接口以便后续接入 LLM。
    """
    avenues: List[str] = []
    rubrics: List[Dict[str, Any]] = []

    text = " ".join(hit.get("text", "") for hit in kb_hits).lower()
    if "reduction" in ir_query or "reduce" in text:
        avenues.append("改写为 torch.sum/amax with dim + 保持连续内存")
        rubrics.append({
            "name": "reduce-dim",
            "steps": [
                "识别归约维度，避免中间张量",
                "确保输入 contiguous 或使用 .contiguous()",
                "测多形状，记录事件计时",
            ],
            "expect_gain": "中等",
        })
    if "atomic" in ir_query or "scatter" in ir_query:
        avenues.append("冲突规避的 scatter_add 或排序-聚合策略")
        rubrics.append({
            "name": "scatter-conflict-avoid",
            "steps": [
                "统计索引冲突度",
                "低冲突用 index_add_/scatter_add，高冲突排序-聚合",
            ],
            "expect_gain": "中到高",
        })
    # 通用路线
    avenues.extend([
        "先纯 PyTorch，再考虑 Triton",
        "torch.compile 打开/关闭对比",
    ])
    rubrics.append({
        "name": "pure-pt-first",
        "steps": ["构造纯 PyTorch 参考实现", "确保 autograd 正确", "测性能"],
        "expect_gain": "低到中",
    })

    return {"avenues": avenues[:10], "experiments": rubrics[:5]}


def _validate_plan(obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """轻量结构校验：必须包含 avenues(list[str]) 与 experiments(list[object]{name,steps,expect_gain})."""
    if not isinstance(obj, dict):
        return None
    avenues = obj.get("avenues")
    exps = obj.get("experiments")
    if not isinstance(avenues, list) or not isinstance(exps, list):
        return None
    # 约束元素类型
    if not all(isinstance(a, str) for a in avenues):
        return None
    cleaned_exps = []
    for e in exps:
        if not isinstance(e, dict):
            continue
        name = e.get("name")
        steps = e.get("steps")
        gain = e.get("expect_gain")
        if isinstance(name, str) and isinstance(steps, list) and all(isinstance(s, str) for s in steps) and isinstance(gain, str):
            cleaned_exps.append({"name": name, "steps": steps, "expect_gain": gain})
    if not cleaned_exps:
        return None
    return {"avenues": avenues, "experiments": cleaned_exps}


def _repair_to_json(prev_text: str, client: GLMClient, model: str, logger: LLMLogger) -> Optional[Dict[str, Any]]:
    """当模型未按 JSON-only 返回时，请其将上一条输出修复为干净 JSON。"""
    sys = LLMMessage(
        role="system",
        content=(
            "你是一个JSON修复器。只输出有效JSON对象，不得包含任何额外文本、注释或标记。"
        ),
    )
    user = LLMMessage(
        role="user",
        content=(
            "以下是上一步模型的输出，可能混有说明文字。请提取并修复为纯JSON：\n\n"
            + prev_text
            + "\n\n只返回JSON对象，键包含avenues, experiments。"
        ),
    )
    req = LLMChatRequest(
        model=model,
        messages=[sys, user],
        temperature=0.0,
        top_p=1.0,
        max_tokens=700,
        response_format="json",
        extra={"stream": False},
    )
    try:
        resp = client.chat(req)
        logger.log(tag="plan_repair", provider="glm", model=model, messages=[sys, user], response={"text": resp.text, "usage": resp.usage, "raw": resp.raw})
    except Exception as e:
        logger.log(tag="plan_repair_error", provider="glm", model=model, messages=[sys, user], response={"error": str(e)})
        return None
    from ..llm.io_constraints import extract_json_block_with_keys
    try:
        obj = extract_json_block_with_keys(resp.text, ["avenues", "experiments"])
        return _validate_plan(obj)
    except Exception:
        return None


def llm_plan_interface(ir_query: str,
                       kb_snippets: List[Dict[str, Any]],
                       client: GLMClient,
                       model: str,
                       log_dir: str,
                       max_kb_chars: int = 2000,
                       extra_context: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """使用 LLM 生成 avenues 与 experiments（JSON 结构化输出）。
    - 限制上下文长度（clamp_text）
    - 明确要求 JSON-only，若输出含额外文本，进行 JSON 提取
    - 记录对话到 log_dir 下
    """
    logger = LLMLogger(log_dir)
    # 优先选择与 pattern/topic 匹配的卡片，其次少量原文片段，控制总长
    cards = [s for s in kb_snippets if s.get("meta", {}).get("type") == "card"]
    raws = [s for s in kb_snippets if s.get("meta", {}).get("type") == "raw"]
    # 去重并截断
    chosen: List[Dict[str, Any]] = []
    # 先放卡片（最多2）
    for c in cards[:2]:
        chosen.append(c)
    # 再放原文（最多1）
    for r in raws[:1]:
        chosen.append(r)
    kb_text = "\n\n".join([s.get("text", "") for s in chosen])
    kb_text = clamp_text(kb_text, max_chars=max_kb_chars)
    sys = LLMMessage(
        role="system",
        content=(
            "你是一个将 CUDA 内核转换为 PyTorch 实现的规划专家。"
            "严格输出 JSON，不要输出任何额外文字或推理。"
            "JSON 模式：{\"avenues\":[string...],\"experiments\":[{\"name\":str,\"steps\":[string...],\"expect_gain\":str}...]}."
        ),
    )
    # 提供最小few-shot范例，强化 JSON-only 行为
    demo = LLMMessage(
        role="assistant",
        content=(
            '{"avenues":["使用torch.sum按维度归约","确保输入contiguous","考虑torch.compile开关对比"],'
            '"experiments":[{"name":"reduce-dim","steps":["识别归约维度","避免中间张量","记录事件计时"],"expect_gain":"中等"}]}'
        ),
    )
    # 组装最小上下文：IR + 精简卡片 + CUDA 摘要
    cards_text = extra_context.get("cards", "") if extra_context else ""
    cuda_sum = extra_context.get("cuda_summary", "") if extra_context else ""
    user = LLMMessage(
        role="user",
        content=(
            f"任务IR查询:\n{ir_query}\n\n"
            f"要点卡片:\n{cards_text}\n\n"
            + (f"CUDA内核摘要:\n{cuda_sum}\n\n" if cuda_sum else "") +
            "请基于这些信息，输出 JSON：包含 8-10 条 avenues 和 3-5 个 experiments。"
        ),
    )
    # 追加 ORDER 风格的强约束提示，避免模型输出多余文本
    order = LLMMessage(
        role="user",
        content=(
            "你的响应将被程序解析。请严格输出一个有效的 JSON 对象，"
            "且不得包含任何额外的文字、注释或标记。输出格式示例：\n"
            "{\"avenues\":[\"示例1\",\"示例2\"],\"experiments\":[{\"name\":\"reduce-dim\",\"steps\":[\"步骤1\",\"步骤2\"],\"expect_gain\":\"中等\"}]}"
        ),
    )
    # 不轻易截断：不使用 stop 词，max_tokens 可通过环境变量调大
    max_tokens = int(os.environ.get("CUDA2TORCH_LLM_MAX_TOKENS", "1200"))
    req = LLMChatRequest(
        model=model,
        messages=[sys, demo, user, order],
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
        response_format="json",
        extra={"stream": False},
    )
    try:
        resp = client.chat(req)
        # 记录对话（含原始响应）
        logger.log(tag="plan", provider="glm", model=model, messages=[sys, user], response={"text": resp.text, "usage": resp.usage, "raw": resp.raw})
    except Exception as e:
        logger.log(tag="plan_error", provider="glm", model=model, messages=[sys, user], response={"error": str(e)})
        return design_experiments(ir_query, kb_snippets)
    # 解析 JSON
    try:
        obj = extract_json_block_with_keys(resp.text, ["avenues", "experiments"])
    except Exception:
        # 一次修复尝试
        repaired = _repair_to_json(prev_text=resp.text, client=client, model=model, logger=logger)
        if repaired:
            return {"avenues": repaired["avenues"][:10], "experiments": repaired["experiments"][:5]}
        # 失败则回退
        return design_experiments(ir_query, kb_snippets)
    valid = _validate_plan(obj)
    if not valid:
        # 结构不合规，尝试修复
        repaired = _repair_to_json(prev_text=resp.text, client=client, model=model, logger=logger)
        if repaired:
            return {"avenues": repaired["avenues"][:10], "experiments": repaired["experiments"][:5]}
        return design_experiments(ir_query, kb_snippets)
    return {"avenues": valid["avenues"][:10], "experiments": valid["experiments"][:5]}
