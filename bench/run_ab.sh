#!/usr/bin/env bash
# run_ab.sh: compare two builds of es_gx on the same machine, interleaved.
# Writes bench/results/<tag>.jsonl (each line tagged "bin":"A" or "B") and
# <tag>.env.txt, then prints the B / A ratios.
#
#   BIN_A=build-before/bench_gx BIN_B=build-after/bench_gx ./bench/run_ab.sh [tag]
#
# Every round runs each configuration once with each binary, and the order
# flips between rounds, as in run_baseline.sh. Defaults: the app's sampler and
# greedy decoding at a 512-token prompt, 5 rounds, on Qwen2.5 0.5B and
# Llama 3.2 3B (override with MODELS, REPS, PP).

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TAG="${1:-$(date +%Y-%m-%d)-ab}"
: "${BIN_A:?set BIN_A to the reference build}" "${BIN_B:?set BIN_B to the build under test}"
DATA="$ROOT/bench/data"
OUT="$ROOT/bench/results/$TAG.jsonl"
TEXT="$DATA/wiki.test.raw"
REPS="${REPS:-5}"
COOL="${COOL:-3}"
PP="${PP:-512}"
read -r -a MODELS <<< "${MODELS:-qwen2.5-0.5b-instruct-q4_k_m.gguf Llama-3.2-3B-Instruct-Q4_K_M.gguf}"

for b in "$BIN_A" "$BIN_B"; do [ -x "$b" ] || { echo "not executable: $b"; exit 1; }; done
[ -f "$TEXT" ] || { echo "run ./bench/fetch.sh first"; exit 1; }

. "$ROOT/bench/conditions.sh"
check_conditions start

{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "chip: $(sysctl -n machdep.cpu.brand_string)"
  echo "memory_bytes: $(sysctl -n hw.memsize)"
  echo "macos: $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
  echo "power: $(pmset -g batt | head -1 | sed "s/.*'\(.*\)'.*/\1/")"
  echo "commit: $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty)')"
  echo "A: ${BIN_A#"$ROOT"/} $(shasum -a 256 "$BIN_A" | cut -d' ' -f1)"
  echo "B: ${BIN_B#"$ROOT"/} $(shasum -a 256 "$BIN_B" | cut -d' ' -f1)"
  echo "rounds: $REPS (interleaved), cool-down: ${COOL}s, prompt: $PP"
  echo "load average at start: $(sysctl -n vm.loadavg)"
  echo "swap used at start: $(swap_used_mib) MiB"
  for m in "${MODELS[@]}"; do echo "model: $m $(shasum -a 256 "$DATA/$m" | cut -d' ' -f1)"; done
} > "$ROOT/bench/results/$TAG.env.txt"
: > "$OUT"

one() {   # A|B, then bench_gx speed args
  local which="$1" bin; shift
  if [ "$which" = A ]; then bin="$BIN_A"; else bin="$BIN_B"; fi
  check_conditions run "$OUT"
  echo "▸ $which $*" >&2
  measure "$OUT" ",\"bin\":\"$which\"" "$bin" speed "$@" --backend gx --reps 1 || echo "  FAILED: $which $*" >&2
  sleep "$COOL"
}

for round in $(seq 1 "$REPS"); do
  echo "── round $round / $REPS" >&2
  if [ $((round % 2)) -eq 1 ]; then order="A B"; else order="B A"; fi
  for m in "${MODELS[@]}"; do
    for smp in app greedy; do
      for w in $order; do one "$w" "$DATA/$m" "$TEXT" --pp "$PP" --tg 128 --sampler "$smp"; done
    done
  done
done

python3 - "$OUT" <<'PY'
import json, statistics, sys
from collections import defaultdict
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
g = defaultdict(list)
for r in rows:
    g[(r["model"], r["sampler"], r["bin"])].append(r)
print("| model | sampler | decode A | decode B | B / A | same text |")
print("|---|---|---|---|---|---|")
for (model, smp) in sorted({(m, s) for m, s, _ in g}):
    a, b = g.get((model, smp, "A"), []), g.get((model, smp, "B"), [])
    if not a or not b:
        continue
    da = [r["decode_tps"] for r in a]; db = [r["decode_tps"] for r in b]
    fmt = lambda v: f"{statistics.mean(v):.1f} ± {statistics.stdev(v):.1f}" if len(v) > 1 else f"{v[0]:.1f}"
    same = {r["out_fnv"] for r in a} == {r["out_fnv"] for r in b}
    print(f"| {model} | {smp} | {fmt(da)} | {fmt(db)} | {statistics.mean(db) / statistics.mean(da):.2f} | {'yes' if same else 'NO'} |")
PY
echo "done: $OUT" >&2
