#!/usr/bin/env bash
# run_baseline.sh: the fixed baseline protocol. Writes raw JSON lines to
# bench/results/<tag>.jsonl and a machine description to <tag>.env.txt.
#
#   ./bench/run_baseline.sh [tag]        # default tag: <date>-baseline
#
# Needs: ./bench/fetch.sh run first, and the build/bench_gx target built.
# Close other GPU-heavy apps, keep the Mac on power, and do not use it while
# this runs: decode throughput is sensitive to background load and heat. The
# script refuses to start, and stops, while on battery or while another local
# LLM server is running (see gpu_peers below).

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TAG="${1:-$(date +%Y-%m-%d)-baseline}"
BIN="${BIN:-$ROOT/build/bench_gx}"   # override to measure another build
DATA="$ROOT/bench/data"
OUT="$ROOT/bench/results/$TAG.jsonl"
TEXT="$DATA/wiki.test.raw"
REPS="${REPS:-5}"
COOL="${COOL:-3}"       # seconds of idle between runs

# Override with MODELS="a.gguf b.gguf" and ABLATION_MODEL="" to run a subset.
read -r -a MODELS <<< "${MODELS:-qwen2.5-0.5b-instruct-q4_k_m.gguf qwen2.5-1.5b-instruct-q4_k_m.gguf Llama-3.2-3B-Instruct-Q4_K_M.gguf}"
ABLATION_MODEL="${ABLATION_MODEL-Llama-3.2-3B-Instruct-Q4_K_M.gguf}"

[ -x "$BIN" ] || { echo "build bench_gx first: cmake --build build --target bench_gx"; exit 1; }
[ -f "$TEXT" ] || { echo "run ./bench/fetch.sh first"; exit 1; }

on_ac() { pmset -g batt | head -1 | grep -q "AC Power"; }
if ! on_ac && [ -z "${ALLOW_BATTERY:-}" ]; then
  echo "not on AC power: plug in the Mac (or set ALLOW_BATTERY=1 for a test run)" >&2
  exit 1
fi

# Other processes that run models on the GPU. They share the GPU and memory
# bandwidth with the engine under test, so their presence invalidates speed
# numbers. Override with ALLOW_GPU_PEERS=1 for a test run.
gpu_peers() { pgrep -ilx 'ollama|llama-server|LM Studio|Embershard' | awk '{print $2}' | sort -u | paste -sd, -; }
if [ -n "$(gpu_peers)" ] && [ -z "${ALLOW_GPU_PEERS:-}" ]; then
  echo "other model servers are running ($(gpu_peers)): stop them first (or set ALLOW_GPU_PEERS=1 for a test run)" >&2
  exit 1
fi
swap_used_mib() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }

{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "chip: $(sysctl -n machdep.cpu.brand_string)"
  echo "memory_bytes: $(sysctl -n hw.memsize)"
  echo "macos: $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
  echo "power: $(pmset -g batt | head -1 | sed "s/.*'\(.*\)'.*/\1/")"
  echo "commit: $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty)')"
  echo "bench_gx: ${BIN#"$ROOT"/} $(shasum -a 256 "$BIN" | cut -d' ' -f1)"
  echo "llama.cpp: $(git -C vendor/llama.cpp rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "rounds: $REPS (interleaved), cool-down: ${COOL}s"
  echo "load average at start: $(sysctl -n vm.loadavg)"
  echo "swap used at start: $(swap_used_mib) MiB"
  for m in "${MODELS[@]}"; do echo "model: $m $(shasum -a 256 "$DATA/$m" | cut -d' ' -f1)"; done
  echo "corpus: wiki.test.raw $(shasum -a 256 "$TEXT" | cut -d' ' -f1)"
} > "$ROOT/bench/results/$TAG.env.txt"
: > "$OUT"

run() {   # args passed to bench_gx; stdout appended, stderr dropped
  # Stop cleanly if the Mac switches to battery mid-protocol: measurements on
  # battery are not comparable, and a flat battery would kill the run anyway.
  if ! on_ac && [ -z "${ALLOW_BATTERY:-}" ]; then
    echo "switched to battery: stopping; results so far are in $OUT" >&2
    exit 2
  fi
  if [ -n "$(gpu_peers)" ] && [ -z "${ALLOW_GPU_PEERS:-}" ]; then
    echo "other model servers started ($(gpu_peers)): stopping; results so far are in $OUT" >&2
    exit 3
  fi
  echo "▸ $*" >&2
  # Each JSON line also records when it was measured, the swap in use and any
  # GPU peers, so a disturbed stretch of the run can be found afterwards.
  local ts swap peers
  ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"; swap="$(swap_used_mib)"; peers="$(gpu_peers)"
  "$BIN" "$@" 2>/dev/null \
    | sed -E "s/}\$/,\"ts\":\"$ts\",\"swap_used_mib\":$swap,\"gpu_peers\":\"$peers\"}/" >> "$OUT" \
    || echo "  FAILED: $*" >&2
  sleep "$COOL"
}

# Speed runs are interleaved: every round runs each configuration once on both
# engines, and the engine order flips between rounds. A machine whose load
# drifts during the protocol then affects both engines alike, so the es_gx /
# libllama ratios stay meaningful even when absolute numbers move. Each process
# does one untimed warm-up and one timed rep.
pair() {   # round, then bench_gx speed args without --backend
  local round="$1"; shift
  if [ $((round % 2)) -eq 1 ]; then order="gx llama"; else order="llama gx"; fi
  for be in $order; do run speed "$@" --backend "$be" --reps 1; done
}

for round in $(seq 1 "$REPS"); do
  echo "── round $round / $REPS" >&2
  for m in "${MODELS[@]}"; do
    # 1. Greedy decoding at three prompt lengths.
    for pp in 128 512 2048; do
      pair "$round" "$DATA/$m" "$TEXT" --pp "$pp" --tg 128
    done
    # 2. The app's real path: its default sampler settings.
    pair "$round" "$DATA/$m" "$TEXT" --pp 512 --tg 128 --sampler app
  done
  # 3. Ablation: KV cache type (Q8_0, Q4_0; F16 is covered above) on one model.
  if [ -n "$ABLATION_MODEL" ]; then
    for kv in 1 2; do
      pair "$round" "$DATA/$ABLATION_MODEL" "$TEXT" --pp 2048 --tg 128 --kv "$kv"
    done
  fi
done

# 4. Quality: perplexity is deterministic, one run per engine and setting.
for m in "${MODELS[@]}"; do
  for be in gx llama; do
    run ppl "$DATA/$m" "$TEXT" --backend "$be" --chunk 512 --chunks 16
  done
done
if [ -n "$ABLATION_MODEL" ]; then
  for kv in 1 2; do
    for be in gx llama; do
      run ppl "$DATA/$ABLATION_MODEL" "$TEXT" --backend "$be" --chunk 512 --chunks 16 --kv "$kv"
    done
  done
fi

echo "done: $OUT" >&2
