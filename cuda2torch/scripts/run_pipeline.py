from __future__ import annotations
import argparse
import json
try:
    from rich import print as rprint
except Exception:
    rprint = print
from ..configs.settings import Settings
from ..pipeline.pipeline import Pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, required=True)
    args = ap.parse_args()
    st = Settings()
    pipe = Pipeline(st)
    out = pipe.run_task(args.task)
    rprint(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
