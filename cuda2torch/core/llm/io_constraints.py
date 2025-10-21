from __future__ import annotations
import json
import re


def clamp_text(s: str, max_chars: int = 12000) -> str:
    if len(s) <= max_chars:
        return s
    head = s[: max_chars // 2]
    tail = s[-max_chars // 2 :]
    return head + "\n...<TRUNCATED>...\n" + tail


def extract_json_block(s: str):
    """从模型输出中提取 JSON 对象（允许围绕文本），并返回解析后的对象。
    策略：寻找第一个以 { 开始、匹配花括号的片段。
    """
    # 尝试常见包装
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        raise ValueError("No JSON object found in output")
    frag = m.group(0)
    return json.loads(frag)


def extract_json_block_with_keys(s: str, required_keys):
    """从文本中提取包含指定键的 JSON 对象。若失败则抛出异常。"""
    # 粗暴扫描所有花括号片段，选择包含 required_keys 的最后一个
    matches = list(re.finditer(r"\{[\s\S]*?\}", s))
    for m in reversed(matches):
        frag = m.group(0)
        try:
            obj = json.loads(frag)
        except Exception:
            continue
        if all(k in obj for k in required_keys):
            return obj
    raise ValueError("No matching JSON object with required keys")
