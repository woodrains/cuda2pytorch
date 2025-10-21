#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
DOCS_DIR="${ROOT_DIR}/cuda2torch/core/kb/docs/external"
mkdir -p "${DOCS_DIR}"

echo "[kb] Fetching official docs (requires network)..."

urls=(
  "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html"
  "https://pytorch.org/docs/stable/tensors.html"
  "https://pytorch.org/docs/stable/generated/torch.sum.html"
  "https://pytorch.org/docs/stable/generated/torch.scatter_add_.html"
  "https://pytorch.org/docs/stable/generated/torch.einsum.html"
  "https://pytorch.org/docs/stable/notes/cuda.html"
  "https://triton-lang.org/main/getting-started/tutorials/index.html"
  "https://pytorch.org/docs/stable/torch.compiler.html"
  "https://pytorch.org/docs/stable/autograd.html"
)

for u in "${urls[@]}"; do
  fn=$(echo "$u" | sed 's/[^A-Za-z0-9]/_/g').html
  echo "[kb] -> $u"
  curl -fsSL "$u" -o "${DOCS_DIR}/$fn" || wget -q "$u" -O "${DOCS_DIR}/$fn" || echo "[warn] failed: $u"
done

echo "[kb] Done. Files at ${DOCS_DIR}"

