from __future__ import annotations
from typing import List, Dict
import re


def build_cards_text(items: List[Dict], topic: str, max_chars: int = 800) -> str:
    texts: List[str] = []
    for it in items:
        if it.get("meta", {}).get("type") != "card":
            continue
        tpc = it.get("topic") or ""
        if tpc == topic or topic in (it.get("text", "")):
            txt = it.get("text", "").strip()
            if not txt:
                continue
            texts.append("- " + txt)
    s = "\n".join(texts)
    if len(s) > max_chars:
        s = s[: max_chars]
    return s


def filter_raw_by_keywords(texts: List[str], keywords: List[str], max_chars: int = 600) -> str:
    """保留与关键词强相关的原文片段，采用更严格的匹配与噪声剔除。

    - 使用大小写不敏感匹配；
    - 优先使用词边界（如 reduce|reduction|sum）；
    - 剔除明显与特定硬件无关的噪声（如 AMD/ROCWMMA/MFMA/LDS 等）。
    """
    # 预编译模式：对纯英文单词采用词边界；短语用包含判断
    word_like = [w for w in keywords if re.fullmatch(r"[A-Za-z_]+", w)]
    phrase_like = [w for w in keywords if w not in word_like]
    word_re = re.compile(r"\b(" + "|".join(map(re.escape, word_like)) + r")\b", re.IGNORECASE) if word_like else None

    def is_noise(s: str) -> bool:
        s2 = s.lower()
        noise_terms = ["rocwmma", "mfma", "lds", "hip ", "amd ", "gcn ", "wave size", "x dim"]
        return any(nt in s2 for nt in noise_terms)

    out: List[str] = []
    budget = max_chars
    for t in texts:
        if not t or is_noise(t):
            continue
        t2 = t.lower()
        ok = False
        if word_re and word_re.search(t2):
            ok = True
        if not ok and phrase_like:
            if any(p.lower() in t2 for p in phrase_like):
                ok = True
        if not ok:
            continue
        if budget <= 0:
            break
        take = t[: min(len(t), budget)]
        out.append(take)
        budget -= len(take) + 1
    # 去重（保持顺序）
    seen = set()
    deduped: List[str] = []
    for seg in out:
        key = seg.strip()
        if key and key not in seen:
            seen.add(key)
            deduped.append(seg)
    return "\n".join(deduped)


def keywords_for_pattern(pattern: str) -> List[str]:
    """返回针对不同算子模式的原文筛选关键词集合。避免过度宽泛词（如 dim）。"""
    p = (pattern or "").lower()
    if p == "reduction":
        return [
            "reduce", "reduction", "sum", "syncthreads", "__syncthreads",
            "shared memory", "warp", "tree reduction",
        ]
    if p == "scatter":
        return [
            "scatter", "index_add", "atomic", "atom", "race", "conflict",
            "sort", "gather",
        ]
    return ["torch", "kernel"]
