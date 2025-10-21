from __future__ import annotations
import argparse
import os
import re
from ..core.kb.builder import build_kb_from_text


def strip_html(html: str) -> str:
    # 非严格 HTML 去标签，仅用于粗略提取文本
    text = re.sub(r"<script[\s\S]*?</script>", " ", html)
    text = re.sub(r"<style[\s\S]*?</style>", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, required=True, help="directory with html docs")
    ap.add_argument("--out", type=str, required=True, help="kb cards output dir")
    args = ap.parse_args()
    for fn in os.listdir(args.dir):
        if not fn.endswith(".html"):
            continue
        path = os.path.join(args.dir, fn)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            html = f.read()
        text = strip_html(html)
        name = os.path.splitext(fn)[0]
        build_kb_from_text(in_path=path, out_dir=args.out, source_name=name)


if __name__ == "__main__":
    main()

