#!/usr/bin/env python3
"""Summarise bench_gx JSON lines into Markdown tables (mean, sample std, n).

    python3 bench/summarize.py bench/results/<tag>.jsonl
"""
import json
import statistics
import sys
from collections import defaultdict


def fmt(values, digits=1):
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{statistics.mean(values):.{digits}f} ± {statistics.stdev(values):.{digits}f}"


def main(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    speed = defaultdict(list)
    ppl = {}
    for r in rows:
        if r["mode"] == "speed":
            speed[(r["model"], r["kv"], r.get("sampler", "greedy"), r["pp"], r["backend"])].append(r)
        else:
            ppl[(r["model"], r["kv"], r["backend"])] = r

    kv_name = {0: "F16", 1: "Q8_0", 2: "Q4_0"}
    print("## Speed (mean ± sample std over reps)\n")
    print("| model | KV | sampler | prompt | engine | prefill tok/s | TTFT ms | decode tok/s | peak MiB | n |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (model, kv, smp, pp, be), rs in sorted(speed.items()):
        print(f"| {model} | {kv_name[kv]} | {smp} | {pp} | {be} "
              f"| {fmt([r['prefill_tps'] for r in rs])} "
              f"| {fmt([r['ttft_ms'] for r in rs])} "
              f"| {fmt([r['decode_tps'] for r in rs])} "
              f"| {max(r['peak_footprint_mib'] for r in rs):.0f} | {len(rs)} |")

    print("\n## es_gx relative to libllama (ratio of means)\n")
    print("| model | KV | sampler | prompt | prefill | decode |")
    print("|---|---|---|---|---|---|")
    for (model, kv, smp, pp, be), rs in sorted(speed.items()):
        ref = speed.get((model, kv, smp, pp, "llama"))
        if be != "gx" or not ref:
            continue
        mean = lambda xs, k: statistics.mean(x[k] for x in xs)
        print(f"| {model} | {kv_name[kv]} | {smp} | {pp} "
              f"| {mean(rs, 'prefill_tps') / mean(ref, 'prefill_tps'):.2f} "
              f"| {mean(rs, 'decode_tps') / mean(ref, 'decode_tps'):.2f} |")

    print("\n## Perplexity (wikitext-2 test, 16 x 512-token chunks, second half scored)\n")
    print("| model | KV | engine | PPL | mean NLL | scored tokens | peak MiB |")
    print("|---|---|---|---|---|---|---|")
    for (model, kv, be), r in sorted(ppl.items()):
        print(f"| {model} | {kv_name[kv]} | {be} | {r['ppl']:.4f} | {r['nll']:.5f} "
              f"| {r['scored_tokens']} | {r['peak_footprint_mib']:.0f} |")

    # Perplexities are only comparable when both engines scored the same tokens.
    for (model, kv, be), r in sorted(ppl.items()):
        ref = ppl.get((model, kv, "llama"))
        if be == "gx" and ref and r["tokens_fnv"] != ref["tokens_fnv"]:
            print(f"\n**Not comparable:** {model} {kv_name[kv]}: es_gx tokenized the corpus into "
                  f"{r['corpus_tokens']} tokens, libllama into {ref['corpus_tokens']} "
                  f"(token hashes differ), so the two perplexities score different sequences.")

    # Conditions recorded per line by newer versions of run_baseline.sh.
    peers = sorted({r["gpu_peers"] for r in rows if r.get("gpu_peers")})
    swaps = [r["swap_used_mib"] for r in rows if "swap_used_mib" in r]
    if peers or swaps:
        print("\n## Conditions\n")
        if swaps:
            print(f"- swap in use: {min(swaps):.0f} to {max(swaps):.0f} MiB")
        print(f"- other model servers during the run: {', '.join(peers) if peers else 'none'}")


if __name__ == "__main__":
    main(sys.argv[1])
