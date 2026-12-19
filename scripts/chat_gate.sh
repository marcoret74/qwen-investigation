#!/usr/bin/env bash
# Chat interactivo con Semantic Geometry Gating OOD
# Uso: ./scripts/chat_gate.sh [A|B|C|auto|off]
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${QGEO_BIN:-/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric}"
MODEL="${QGEO_MODEL:-/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf}"
TABLE="${QGEO_GATE_TABLE:-$ROOT_DIR/models/sg_gate_v31.bin}"
THRESH="${QGEO_GATE_THRESHOLD:-0.2082}"
MAX_TOKENS="${QGEO_MAX_TOKENS:-128}"

DOMAIN="${1:-auto}"

if [[ ! -x "$BIN" ]]; then
  echo "Error: binario no encontrado en $BIN" >&2
  exit 1
fi

echo "═══════════════════════════════════════════════════════════════"
echo " Semantic Geometry — Chat Interactivo con Gating OOD"
echo " Dominio activo: $DOMAIN (A=Legal, B=Medico, C=C++23, auto, off)"
echo " Comandos: /domain A|B|C|auto|off   /exit"
echo "═══════════════════════════════════════════════════════════════"

while true; do
  printf "\nTú> "
  IFS= read -r prompt || break
  [[ -z "$prompt" ]] && continue
  if [[ "$prompt" == "/exit" || "$prompt" == "/quit" ]]; then
    echo "Chao!"
    break
  fi
  if [[ "$prompt" == /domain\ * ]]; then
    DOMAIN="${prompt#/domain }"
    echo "-> Dominio cambiado a: $DOMAIN"
    continue
  fi

  if [[ "$DOMAIN" == "off" ]]; then
    "$BIN" "$prompt" --model "$MODEL" --chat -t 0 -n "$MAX_TOKENS" 2>/dev/null
  else
    json_out="$("$BIN" "$prompt" --model "$MODEL" --chat -t 0 -n "$MAX_TOKENS" \
      --gate-domain "$DOMAIN" --gate-threshold "$THRESH" --gate-table "$TABLE" --gate-json 2>/dev/null)"
    python3 -c '
import json, sys
try:
    d = json.loads(sys.argv[1])
except Exception:
    print(sys.argv[1])
    sys.exit(0)
dec = d.get("decision", "?")
sc = d.get("target_score", 0.0)
best = d.get("best_domain", "?")
bsc = d.get("best_score", 0.0)
tdom = d.get("target_domain")
th = d.get("threshold")
if dec == "ACCEPT":
    print(f"[ACCEPT | dom={tdom} score={sc:+.3f} | best={best} ({bsc:+.3f})]")
    print(d.get("response", ""))
else:
    print(f"[REJECT_OOD | dom={tdom} score={sc:+.3f} < {th} | best={best} ({bsc:+.3f})]")
    print("Consulta fuera del dominio autorizado.")
' "$json_out"
  fi
done
