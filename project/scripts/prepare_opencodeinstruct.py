#!/usr/bin/env python3
"""Prepare OpenCodeInstruct for Halo SFT: filter, dedup, decontaminate, map to messages.

Source: nvidia/OpenCodeInstruct (public, CC BY 4.0, 5M Python rows).
Fields on the card: id, input, output, domain, generation_algorithm,
llm_judgement, unit_tests, tests_execution_status, average_test_score.
There is NO `messages` field: Halo's SFT pipeline reads row[conversation_field]
(a list of {role, content} turns), so this script builds it:
  messages = [{"role": "user", "content": input},
              {"role": "assistant", "content": output}]

Steps, in order per streamed row:
  1. quality: non-empty input/output, length caps, average_test_score >= --min_test_score
  2. dedup: exact match on normalized input (lowercased, whitespace-collapsed)
  3. decontamination: drop any row whose normalized input shares a 13-gram
     with any HumanEval / MBPP prompt (the judges check exact + near duplicates
     against the eval; 13-gram word overlap is the near-dup filter)
  4. reservoir sampling: uniform --max_samples over the whole stream
     (the dataset order is unknown, so a plain prefix would skew the mix)

Output: a local parquet dataset dir with fields
  id, messages, unit_tests, domain, generation_algorithm, average_test_score
plus stats.json and a dataset README. Push to the Hub with --push_to_hub
<org-or-user>/<repo> (needs HF auth with repo.write; the local output is
usable without it, e.g. mounted into an HF Job with -v ./data:/data:ro).

Usage:
  python prepare_opencodeinstruct.py --max_samples 300000 --out_dir ./data/opencodeinstruct-sft
  python prepare_opencodeinstruct.py --max_samples 2000 --out_dir ./data/opencodeinstruct-smoke --limit_rows 20000
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import sys

NGRAM_N = 13


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def word_ngrams(text: str, n: int = NGRAM_N) -> set[str]:
    words = text.split()
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_eval_ngrams() -> tuple[set[str], set[str]]:
    """13-grams + exact normalized prompts of HumanEval and MBPP (both public, tiny)."""
    from datasets import load_dataset

    grams: set[str] = set()
    exact: set[str] = set()
    for repo, config, split, field in [
        ("openai/openai_humaneval", None, "test", "prompt"),
        ("google-research-datasets/mbpp", "full", "test", "text"),
    ]:
        ds = load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)
        for row in ds:
            norm = normalize(row[field])
            exact.add(norm)
            grams |= word_ngrams(norm)
    return grams, exact


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_samples", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--min_test_score", type=float, default=0.5)
    ap.add_argument("--max_input_chars", type=int, default=8000)
    ap.add_argument("--max_output_chars", type=int, default=12000)
    ap.add_argument("--limit_rows", type=int, default=0, help="debug cap on streamed rows (0 = no cap)")
    ap.add_argument("--no-decontam", action="store_true")
    ap.add_argument("--push_to_hub", default="", help="HF dataset repo id, e.g. my-user/opencodeinstruct-sft")
    args = ap.parse_args()

    from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset

    eval_grams: set[str] = set()
    eval_exact: set[str] = set()
    if not args.no_decontam:
        eval_grams, eval_exact = load_eval_ngrams()
        print(f"decontam: {len(eval_grams)} eval 13-grams, {len(eval_exact)} eval prompts", flush=True)

    rng = random.Random(args.seed)
    seen_inputs: set[str] = set()
    reservoir: list[dict] = []
    stats = {"streamed": 0, "quality_fail": 0, "dedup_drop": 0, "decontam_drop": 0, "kept": 0}

    stream = load_dataset("nvidia/OpenCodeInstruct", split="train", streaming=True)
    for row in stream:
        stats["streamed"] += 1
        if args.limit_rows and stats["streamed"] > args.limit_rows:
            break
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        # average_test_score arrives as a STRING on the card (not a float).
        try:
            score = float(row.get("average_test_score"))
        except (TypeError, ValueError):
            score = None
        if (
            not inp
            or not out
            or len(inp) > args.max_input_chars
            or len(out) > args.max_output_chars
            or (score is not None and score < args.min_test_score)
        ):
            stats["quality_fail"] += 1
            continue
        norm_inp = normalize(inp)
        key = hashlib.sha256(norm_inp.encode()).hexdigest()
        if key in seen_inputs:
            stats["dedup_drop"] += 1
            continue
        if not args.no_decontam:
            if norm_inp in eval_exact or (word_ngrams(norm_inp) & eval_grams):
                stats["decontam_drop"] += 1
                continue
        seen_inputs.add(key)
        rec = {
            "id": row.get("id"),
            "messages": [
                {"role": "user", "content": inp},
                {"role": "assistant", "content": out},
            ],
            "unit_tests": row.get("unit_tests"),
            "domain": row.get("domain"),
            "generation_algorithm": row.get("generation_algorithm"),
            "average_test_score": score,
        }
        # Reservoir sampling: uniform over the whole stream, unknown total.
        stats["kept"] += 1
        if len(reservoir) < args.max_samples:
            reservoir.append(rec)
        else:
            j = rng.randrange(stats["kept"])
            if j < args.max_samples:
                reservoir[j] = rec
        if stats["streamed"] % 200_000 == 0:
            print(f"... streamed {stats['streamed']} kept {stats['kept']} reservoir {len(reservoir)}", flush=True)

    print(f"DONE streamed={stats['streamed']} quality_fail={stats['quality_fail']} "
          f"dedup_drop={stats['dedup_drop']} decontam_drop={stats['decontam_drop']} "
          f"kept={stats['kept']} reservoir={len(reservoir)}", flush=True)

    # Free the dedup/decontam sets before the Arrow build: the save phase
    # OOM-killed the first full run (6 GB cell) with all three still alive.
    del seen_inputs, eval_grams, eval_exact
    gc.collect()
    os.makedirs(args.out_dir, exist_ok=True)
    # Build the Arrow table in chunks: a single from_list() on 300k rows
    # peaks over the cell limit (Python dicts + Arrow copy alive at once).
    # Pop each chunk off the reservoir front so its dicts free as they convert.
    parts = []
    while reservoir:
        chunk, reservoir = reservoir[:75_000], reservoir[75_000:]
        parts.append(Dataset.from_list(chunk))
        del chunk
        gc.collect()
    ds = concatenate_datasets(parts) if len(parts) > 1 else (parts[0] if parts else Dataset.from_list([]))
    ds_dict = DatasetDict({"train": ds})
    # Halo requires a `train` split (agent-docs/data/dataset-formats.md),
    # so save + push as a DatasetDict, not a bare Dataset.
    ds_dict.save_to_disk(args.out_dir)
    with open(os.path.join(args.out_dir, "stats.json"), "w") as f:
        json.dump({"args": vars(args), "stats": stats}, f, indent=2)
    print(f"wrote {len(ds)} rows to {args.out_dir}", flush=True)
    if args.push_to_hub:
        ds_dict.push_to_hub(args.push_to_hub)
        print(f"pushed to https://huggingface.co/datasets/{args.push_to_hub}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
