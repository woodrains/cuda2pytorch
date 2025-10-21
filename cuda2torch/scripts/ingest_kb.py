from __future__ import annotations
import argparse
from ..core.kb.builder import build_kb_from_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--name", type=str, required=True)
    args = ap.parse_args()
    build_kb_from_text(args.input, args.out, args.name)


if __name__ == "__main__":
    main()

