# Benchmarks

Everything here measures es_gx against libllama (llama.cpp) on the same GGUF,
with the same prompts, the same token streams and the same protocol.

## Reproduce

```sh
cmake --build build --target bench_gx tok_test test_gx
./bench/fetch.sh                 # models + wikitext-2, checked against pinned SHA-256
./bench/run_baseline.sh my-run   # needs AC power; writes bench/results/my-run.*
python3 bench/summarize.py bench/results/my-run.jsonl
```

`run_baseline.sh` alternates the two engines in every round and flips their
order between rounds, so a machine whose load changes during the run affects
both engines alike. Use the es_gx / libllama ratios when the machine is shared;
absolute tok/s are only meaningful from a quiet machine on AC power. Set
`BIN=build-other/bench_gx` to measure another build, and `MODELS="a.gguf"` or
`ABLATION_MODEL=""` to run a subset.

## What is measured

- **speed**: prefill tok/s, time to first token, decode tok/s for 128 tokens,
  peak memory footprint. `--sampler greedy` decodes with argmax;
  `--sampler app` uses each engine's own sampler with the app's default
  settings and a fixed seed, and records a hash of the generated text.
- **ppl**: perplexity on 16 chunks of 512 tokens of the wikitext-2 test split,
  scoring the second half of each chunk. The output includes a hash of the
  token stream, so two runs can show they scored the same text.
- Every line also records the 1-minute load average and the power source.

Peak footprint is not comparable across engines: libllama maps the weights
with mmap, and those pages do not count in the footprint, while es_gx copies
them.

## Results

`bench/results/<date>-<name>.jsonl` holds one JSON object per measurement, and
`<date>-<name>.env.txt` the machine, commit, binary, model and corpus hashes.
Runs whose name says `blocks` or `battery` were made before the protocol above
was in place (engines in blocks, or on battery) and are kept for the record
only.

`tok_corpus.txt` is a small multilingual corpus for `tok_test`.
