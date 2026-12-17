#!/usr/bin/env bash
# fetch.sh: download the fixed models and the perplexity corpus used by the
# benchmarks, and verify every file against a pinned SHA-256.
#
# Files land in bench/data/ (git-ignored). Re-running skips verified files.
#
#   ./bench/fetch.sh            # corpus + all models
#   ./bench/fetch.sh corpus     # corpus only

set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
cd data

HF="https://huggingface.co"

# name | url | sha256
FILES=(
"wikitext-2-raw-v1.zip|$HF/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip|"
"qwen2.5-0.5b-instruct-q4_k_m.gguf|$HF/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf|74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
"qwen2.5-1.5b-instruct-q4_k_m.gguf|$HF/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf|6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
"Llama-3.2-3B-Instruct-Q4_K_M.gguf|$HF/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf|6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff"
)
# The corpus zip has no upstream hash to pin; we pin the extracted test split.
WIKI_TEST_SHA="173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"

verify() {   # file sha
    [ -z "$2" ] && return 0
    echo "$2  $1" | shasum -a 256 -c --status
}

for entry in "${FILES[@]}"; do
    IFS='|' read -r name url sha <<< "$entry"
    if [ "${1:-}" = "corpus" ] && [[ "$name" == *.gguf ]]; then continue; fi
    if [ -f "$name" ] && verify "$name" "$sha"; then echo "ok    $name"; continue; fi
    echo "fetch $name"
    curl -fL --retry 3 -o "$name.part" "$url"
    mv "$name.part" "$name"
    verify "$name" "$sha" || { echo "SHA-256 mismatch for $name" >&2; exit 1; }
done

if [ ! -f wiki.test.raw ]; then
    unzip -o -j -q wikitext-2-raw-v1.zip "wikitext-2-raw/wiki.test.raw" -d .
fi
if [ -n "$WIKI_TEST_SHA" ]; then
    verify wiki.test.raw "$WIKI_TEST_SHA" || { echo "SHA-256 mismatch for wiki.test.raw" >&2; exit 1; }
fi
echo "wiki.test.raw sha256: $(shasum -a 256 wiki.test.raw | cut -d' ' -f1)"
