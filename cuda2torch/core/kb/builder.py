import os
import re
import json
from typing import List, Dict, Any


def _simple_tokenize(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9_+#.]+", text.lower())


class BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = docs
        self.N = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(self.N, 1)
        df: Dict[str, int] = {}
        for d in docs:
            seen = set()
            for t in d:
                if t not in seen:
                    df[t] = df.get(t, 0) + 1
                    seen.add(t)
        self.df = df
        self.idf = {t: max(0.0, __import__("math").log((self.N - df_t + 0.5) / (df_t + 0.5) + 1)) for t, df_t in df.items()}

    def score(self, query: List[str], doc: List[str]) -> float:
        from collections import Counter
        tf = Counter(doc)
        score = 0.0
        for q in query:
            if q not in self.idf:
                continue
            tf_q = tf.get(q, 0)
            denom = tf_q + self.k1 * (1 - self.b + self.b * (len(doc) / max(self.avgdl, 1e-9)))
            if denom == 0:
                continue
            score += self.idf[q] * (tf_q * (self.k1 + 1) / denom)
        return score


def chunk_text(text: str, max_tokens: int = 900) -> List[str]:
    tokens = _simple_tokenize(text)
    chunks = []
    step = max_tokens
    for i in range(0, len(tokens), step):
        chunk = tokens[i:i + step]
        chunks.append(" ".join(chunk))
    return chunks


def build_kb_from_text(in_path: str, out_dir: str, source_name: str) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    with open(in_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    chunks = chunk_text(text, max_tokens=900)
    uris = []
    for i, chunk in enumerate(chunks):
        item = {
            "source": source_name,
            "chunk_id": i,
            "text": chunk,
            "meta": {"type": "raw", "path": in_path},
        }
        out_path = os.path.join(out_dir, f"{source_name.replace(' ', '_').lower()}_{i:03d}.json")
        with open(out_path, "w", encoding="utf-8") as w:
            json.dump(item, w, ensure_ascii=False, indent=2)
        uris.append(out_path)
    return uris


def load_kb(dir_path: str) -> List[Dict[str, Any]]:
    items = []
    if not os.path.isdir(dir_path):
        return items
    for fn in sorted(os.listdir(dir_path)):
        if fn.endswith(".json"):
            with open(os.path.join(dir_path, fn), "r", encoding="utf-8") as f:
                items.append(json.load(f))
    return items


class KBIndex:
    def __init__(self, items: List[Dict[str, Any]]):
        self.items = items
        self.docs = [_simple_tokenize(it.get("text", "")) for it in items]
        self.bm25 = BM25(self.docs) if self.docs else None

    def search(self, query: str, k: int = 8) -> List[Dict[str, Any]]:
        if not self.bm25:
            return []
        qtok = _simple_tokenize(query)
        scored = []
        for idx, doc in enumerate(self.docs):
            score = self.bm25.score(qtok, doc)
            if score > 0:
                scored.append((score, idx))
        scored.sort(reverse=True)
        return [self.items[i] for _, i in scored[:k]]

