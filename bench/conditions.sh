# conditions.sh: measurement conditions shared by the benchmark scripts.
# Sourced, not run. Override for test runs with ALLOW_BATTERY=1 and
# ALLOW_GPU_PEERS=1.

on_ac() { pmset -g batt | head -1 | grep -q "AC Power"; }

# Other processes that run models on the GPU. They share the GPU and memory
# bandwidth with the engine under test, so their presence invalidates speed
# numbers.
gpu_peers() { pgrep -ilx 'ollama|llama-server|LM Studio|Embershard' | awk '{print $2}' | sort -u | paste -sd, -; }

swap_used_mib() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }

# check_conditions start|run OUT: refuse to start (exit 1), or stop mid-run
# (exit 2 on battery, 3 for GPU peers), when measurements would not be valid.
check_conditions() {
  local when="$1" out="${2:-}"
  if ! on_ac && [ -z "${ALLOW_BATTERY:-}" ]; then
    if [ "$when" = start ]; then
      echo "not on AC power: plug in the Mac (or set ALLOW_BATTERY=1 for a test run)" >&2; exit 1
    fi
    echo "switched to battery: stopping; results so far are in $out" >&2; exit 2
  fi
  if [ -n "$(gpu_peers)" ] && [ -z "${ALLOW_GPU_PEERS:-}" ]; then
    if [ "$when" = start ]; then
      echo "other model servers are running ($(gpu_peers)): stop them first (or set ALLOW_GPU_PEERS=1 for a test run)" >&2; exit 1
    fi
    echo "other model servers started ($(gpu_peers)): stopping; results so far are in $out" >&2; exit 3
  fi
}

# Run one bench_gx command (binary first) and append its JSON lines to OUT,
# each with the time it started, the swap in use and any GPU peers, plus any
# extra "key":value pairs given in EXTRA (for example ,"bin":"A").
measure() {   # OUT EXTRA BIN args...
  local out="$1" extra="$2" bin="$3"; shift 3
  local ts swap peers
  ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"; swap="$(swap_used_mib)"; peers="$(gpu_peers)"
  "$bin" "$@" 2>/dev/null \
    | sed -E "s/}\$/,\"ts\":\"$ts\",\"swap_used_mib\":$swap,\"gpu_peers\":\"$peers\"$extra}/" >> "$out"
}
