#!/usr/bin/env bash
# Mide cache misses reales de semantic_cube_v1.2 con perf stat.
# Uso: ./scripts/run_with_perf.sh [ruta_al_binario]
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${1:-$ROOT_DIR/build/semantic_cube_v1.2}"

if [[ ! -x "$BIN" ]]; then
  echo "Binario no encontrado o no ejecutable: $BIN"
  echo "Compila primero: cmake -S . -B build && cmake --build build -j"
  exit 1
fi

if command -v perf >/dev/null 2>&1; then
  echo "=== perf stat sobre $BIN ==="
  if perf stat -e cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,cpu-cycles,instructions \
      -- "$BIN" >/tmp/sg_perf_stdout.txt 2>/tmp/sg_perf_stderr.txt; then
    cat /tmp/sg_perf_stdout.txt
    echo
    cat /tmp/sg_perf_stderr.txt
  else
    echo "perf fallo (puede requerir permisos: /proc/sys/kernel/perf_event_paranoid <= 2)"
    cat /tmp/sg_perf_stderr.txt
    echo
    echo "=== Fallback: ejecucion directa con /usr/bin/time ==="
    /usr/bin/time -v "$BIN" 2>&1 | tail -25
  fi
else
  echo "perf no instalado. Sugerencia: sudo apt install linux-tools-common linux-tools-generic linux-tools-\$(uname -r)"
  echo "=== Ejecucion directa con /usr/bin/time ==="
  /usr/bin/time -v "$BIN" 2>&1 | tail -25
fi
