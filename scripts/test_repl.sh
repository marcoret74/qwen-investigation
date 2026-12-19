#!/usr/bin/env bash
# Pruebas de regresión REPL: caché exacta, prefijo KV y gate OOD antes de caché.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

BIN="${QGEO_BIN:-/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric}"
MODEL="${QGEO_MODEL:-/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf}"

if [[ ! -x "$BIN" ]]; then echo "Falta binario: $BIN" >&2; exit 1; fi
if [[ ! -f "$MODEL" ]]; then echo "Falta modelo: $MODEL" >&2; exit 1; fi

echo "== 1) Caché exacta + prefijo KV en REPL"
printf "Explica qué es un puntero en C++\nExplica qué es un puntero en C++\n" | \
  "$BIN" --model "$MODEL" --chat -t 0 -n 16 --repl-json > /tmp/sg_test_repl.jsonl 2>/dev/null

echo "== 2) Gate OOD A no debe hacer bypass con caché médica B"
printf "Describe los síntomas de la hipertensión\n" | \
  "$BIN" --model "$MODEL" --chat -t 0 -n 8 \
  --cache-table "$ROOT_DIR/models/sg_cache_v3.bin" --cache-threshold 0.70 \
  --gate-domain A --gate-table "$ROOT_DIR/models/sg_gate_v31.bin" \
  --repl-json > /tmp/sg_test_gate.jsonl 2>/dev/null

python3 - <<'PY'
import json
repl = [json.loads(l) for l in open("/tmp/sg_test_repl.jsonl") if l.strip()]
assert len(repl) == 2, repl
assert repl[0]["decision"] == "OK", repl[0]
assert repl[1]["decision"] == "EXACT_CACHE_HIT", repl[1]
assert repl[0]["response"] == repl[1]["response"]
gate = [json.loads(l) for l in open("/tmp/sg_test_gate.jsonl") if l.strip()]
assert len(gate) == 1, gate
assert gate[0]["decision"] == "REJECT_OOD", gate[0]
assert gate[0]["response"] == ""
print("OK: exact cache hit + gate-before-cache sin bypass")
PY
rm -f /tmp/sg_test_repl.jsonl /tmp/sg_test_gate.jsonl
