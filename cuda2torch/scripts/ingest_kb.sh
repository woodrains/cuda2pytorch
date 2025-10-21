#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
PDF_PATH="${ROOT_DIR}/GPU Kernel Scientist.pdf"
TXT_PATH="${ROOT_DIR}/GPU Kernel Scientist.pdf.txt"
CARDS_DIR="${ROOT_DIR}/cuda2torch/core/kb/cards"

echo "[kb] Extracting text from PDF..."
pdftotext -layout -q "${PDF_PATH}" "${TXT_PATH}"

echo "[kb] Building KB chunks..."
PYTHONPATH="${ROOT_DIR}" python -m cuda2torch.scripts.ingest_kb --input "${TXT_PATH}" --out "${CARDS_DIR}" --name "gpu_kernel_scientist"

echo "[kb] Done. Cards stored at ${CARDS_DIR}"
