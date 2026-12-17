#!/usr/bin/env bash
# fetch-llama-cpp.sh: put llama.cpp in vendor/llama.cpp at the exact commit this
# repository records for it (the vendor/llama.cpp gitlink), so every build uses
# the same ggml kernels.
#
#   ./scripts/fetch-llama-cpp.sh
#
# Leaves an existing checkout alone: if it is at another commit, it says so and
# exits with an error instead of changing it.

set -euo pipefail
cd "$(dirname "$0")/.."

URL="https://github.com/ggml-org/llama.cpp.git"
DIR="vendor/llama.cpp"
SHA="$(git ls-tree HEAD "$DIR" | awk '$2 == "commit" { print $3 }')"
[ -n "$SHA" ] || { echo "no llama.cpp commit recorded at $DIR" >&2; exit 1; }

if [ -e "$DIR/.git" ]; then
    HAVE="$(git -C "$DIR" rev-parse HEAD)"
    if [ "$HAVE" = "$SHA" ]; then echo "llama.cpp already at $SHA"; exit 0; fi
    echo "$DIR is at $HAVE, expected $SHA; not touching it" >&2
    exit 1
fi
if [ -d "$DIR" ] && [ -n "$(ls -A "$DIR")" ]; then
    echo "$DIR exists and is not empty; not touching it" >&2
    exit 1
fi

mkdir -p "$DIR"
git -C "$DIR" init -q
git -C "$DIR" fetch -q --depth 1 "$URL" "$SHA"
git -C "$DIR" checkout -q FETCH_HEAD
echo "llama.cpp at $(git -C "$DIR" rev-parse HEAD)"
