#!/usr/bin/env bash
# Demo CLI de Semantic Geometry — Gating OOD Determinista (--gate-domain)
# Uso:
#   ./scripts/demo_gate_ood.sh [A|B|C|auto] [prompt]
#   ./scripts/demo_gate_ood.sh           # ejecuta batería de demostración
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${QGEO_BIN:-/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric}"
MODEL="${QGEO_MODEL:-/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf}"
TABLE="${QGEO_GATE_TABLE:-$ROOT_DIR/models/sg_gate_v31.bin}"
THRESH="${QGEO_GATE_THRESHOLD:-0.2082}"

if [[ ! -x "$BIN" ]]; then
  echo "Error: binario no encontrado en $BIN" >&2
  exit 1
fi

run_query() {
  local dom="$1"
  local prompt="$2"
  echo "────────────────────────────────────────────────────────────────"
  echo "Dominio objetivo: $dom | Prompt: $prompt"
  "$BIN" "$prompt" --model "$MODEL" --chat -t 0 -n 48 \
    --gate-domain "$dom" --gate-threshold "$THRESH" --gate-table "$TABLE" --gate-json 2>/dev/null
  local rc=$?
  echo "Exit code: $rc (0=ACCEPT, 2=REJECT_OOD)"
}

if [[ $# -ge 2 ]]; then
  dom="$1"; shift
  run_query "$dom" "$*"
else
  run_query "A" "Explícame cómo funciona un contrato de trabajo en Chile"
  run_query "A" "¿Cuál es el tratamiento para la diabetes tipo 2?"
  run_query "C" "¿Qué es la fotosíntesis?"
  run_query "auto" "¿Cómo funciona std::variant junto con std::visit?"
fi
