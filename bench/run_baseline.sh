#!/usr/bin/env bash
# run_baseline.sh: the fixed baseline protocol. Writes raw JSON lines to
# bench/results/<tag>.jsonl and a machine description to <tag>.env.txt.
#
#   ./bench/run_baseline.sh [tag]        # default tag: <date>-baseline
#
# Needs: ./bench/fetch.sh run first, and the build/bench_gx target built.
# Close other GPU-heavy apps, keep the Mac on power, and do not use it while
# this runs: decode throughput is sensitive to background load and heat.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TAG="${1:-$(date +%Y-%m-%d)-baseline}"
BIN="$ROOT/build/bench_gx"
DATA="$ROOT/bench/data"
OUT="$ROOT/bench/results/$TAG.jsonl"
TEXT="$DATA/wiki.test.raw"
REPS="${REPS:-5}"
COOL="${COOL:-10}"      # seconds of idle between runs

# Override with MODELS="a.gguf b.gguf" and ABLATION_MODEL="" to run a subset.
read -r -a MODELS <<< "${MODELS:-qwen2.5-0.5b-instruct-q4_k_m.gguf qwen2.5-1.5b-instruct-q4_k_m.gguf Llama-3.2-3B-Instruct-Q4_K_M.gguf}"
ABLATION_MODEL="${ABLATION_MODEL-Llama-3.2-3B-Instruct-Q4_K_M.gguf}"

[ -x "$BIN" ] || { echo "build bench_gx first: cmake --build build --target bench_gx"; exit 1; }
[ -f "$TEXT" ] || { echo "run ./bench/fetch.sh first"; exit 1; }

{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "chip: $(sysctl -n machdep.cpu.brand_string)"
  echo "memory_bytes: $(sysctl -n hw.memsize)"
  echo "macos: $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
  echo "power: $(pmset -g batt | head -1 | sed "s/.*'\(.*\)'.*/\1/")"
  echo "commit: $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty)')"
  echo "llama.cpp: $(git -C vendor/llama.cpp rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "reps: $REPS, cool-down: ${COOL}s"
  for m in "${MODELS[@]}"; do echo "model: $m $(shasum -a 256 "$DATA/$m" | cut -d' ' -f1)"; done
  echo "corpus: wiki.test.raw $(shasum -a 256 "$TEXT" | cut -d' ' -f1)"
} > "$ROOT/bench/results/$TAG.env.txt"
: > "$OUT"

run() {   # args passed to bench_gx; stdout appended, stderr dropped
  echo "▸ $*" >&2
  "$BIN" "$@" 2>/dev/null >> "$OUT" || echo "  FAILED: $*" >&2
  sleep "$COOL"
}

# 1. Speed: prefill at three prompt lengths, 128 decoded tokens, both engines.
for m in "${MODELS[@]}"; do
  for pp in 128 512 2048; do
    for be in gx llama; do
      run speed "$DATA/$m" "$TEXT" --backend "$be" --pp "$pp" --tg 128 --reps "$REPS"
    done
  done
done

# 2. Quality: perplexity on 16 chunks of 512 tokens, both engines.
for m in "${MODELS[@]}"; do
  for be in gx llama; do
    run ppl "$DATA/$m" "$TEXT" --backend "$be" --chunk 512 --chunks 16
  done
done

# 3. Ablation: KV cache type (F16, Q8_0, Q4_0) on one model.
[ -n "$ABLATION_MODEL" ] && for kv in 1 2; do
  for be in gx llama; do
    run speed "$DATA/$ABLATION_MODEL" "$TEXT" --backend "$be" --pp 2048 --tg 128 --reps "$REPS" --kv "$kv"
    run ppl   "$DATA/$ABLATION_MODEL" "$TEXT" --backend "$be" --chunk 512 --chunks 16 --kv "$kv"
  done
done

echo "done: $OUT" >&2
