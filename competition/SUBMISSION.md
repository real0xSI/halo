# Skip the mask, fuse the filter: gpt-oss-20b data processing 2.24x faster on CPU

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gpt-oss-20b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @real0xSI
- Branch of the public fork that holds the final code: opt-cpu
- Base commit: 70cd62be9e925056afac9b8fa005bb72573079f8 (upstream competition tip; ancestor of branch `work` be88c2f9 and of this branch)

## What changed and why

Two changes to Halo's text data-preparation path, both in the code the
`gpt-oss-20b-data-processing-cpu16` reference row measures (whole 100k-row
FineWeb-Edu sample, text mode, packing BFD, 16 pinned CPUs):

- **L2 — skip `attention_mask` in the packed text map** (`halo/data/pipeline/text_rows.py`, `halo/data/preprocessed/tokenization.py`): packed text rows no longer build an `attention_mask` column. The packer drops it and the packed collator rebuilds it, so it was pure work. Non-packed text still builds a mask; rejection rows stay mask-free so the schema is uniform.
- **L3 — fuse the filter into the map** (same files): the rejected-row filter (`is_valid_example`: non-string / empty / empty ids) now runs inline in the batched tokenize map and drops invalid rows there, so the separate filter pass over the tokenized table disappears. Guard for all-dropped batches and `report_rejected_rows` are kept with the same meaning as before.

The tokenize step itself is unchanged (per-row tokenizer, no batch
tokenizer), so the output is the same data, not a different computation.

## Result

Reference row `gpt-oss-20b-data-processing-cpu16`, H200 (HF Jobs, GPU idle —
the row is CPU-only), 3 interleaved repeats per side plus one discarded
warm-up launch per side. Medians; the kit's own `compare.py report`:

| Side | Repeats (rows/s) | Median | Median seconds/launch |
|---|---|---|---|
| Base (`work` be88c2f9) | 1,591.47 / 3,215.23 / 2,336.78 | **2,336.8** | 65.9 |
| Head (`opt-cpu` 0a4c925f) | 4,707.43 / 5,437.44 / 5,223.30 | **5,223.3** | 38.8 |

**Gain 2.235 (+123.5%)**, outside noise by the kit's rule. All checks pass
on every repeat: `inputs`, `batch_digests`, `cold_launches`,
`whole_launch`. Warm-ups: base 2,807.49 rows/s, head 4,725.90 rows/s
(discarded, not counted).

Output identical on all 8 launches: **21,652 packed rows /
88,351,955 tokens**, columns `[input_ids, seq_lengths]`, batch digest
`aeed7cb1…` (full: `aeed7cb143e29f471ef3492b9010e191226e37217f7b7a1b68e18ee13740e306`)
— the same digest as the unoptimized baseline. The head saves a median
23.6 s in the clock and 27.1 s from launch to exit per launch.

Bake-stage medians (seconds): load 3.7 → 3.0, map 19.4 → 14.9, filter
4.2 → gone, packing 13.8 → 0.9, write 1.6 → 0.6. (Stage medians are
descriptive; the judged number is the rate above.)

## How to reproduce

```bash
python3 scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16 --root bench --out bench/measure
```

One command, from a clean checkout of this branch. It fetches the public
FineWeb-Edu sample and the public gpt-oss-20b tokenizer from the Hub, then
measures the whole sample. About 3 minutes on H200. Run it on the base
commit and on this branch to reproduce the comparison; the base side is
branch `work` be88c2f9, whose bake code (`halo/data`,
`scripts/benchmarks`, `scripts/before_training`) is byte-identical to
upstream `70cd62be`.

## What it builds on

- `whitecircle/halo` 1.3.0 (framework)
- `openai/gpt-oss-20b` (model + tokenizer, revision `6cee5e81e`)
- `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, file `sample/10BT/000_00000.parquet`, first 100,000 rows
- Writeup: https://huggingface.co/spaces/real0xSI/halo-opt-writeup

## Limits

CPU data-processing row only (whole 100k-row sample, max_length 4096,
packing BFD, 16 pinned CPUs); the tokenization row, SFT step-time, and
other models/GPU types were not measured. Single H200 machine type.

Base-side variance is large and reported honestly: base repeats span
1,591–3,215 rows/s; the slow repeat spent 33.5 s in the BFD packing stage
vs 6.8–13.8 s in the other two, while the head's packing stayed
0.70–1.00 s in all three measured launches. The 2.24x is a median over 3
repeats per side, not a single-launch number. The packing-stage variance
on the base side is not fully explained: the smaller Arrow table without
the mask column is the likely mechanism for the head's stable packing,
not a proven one.

## Acknowledgment

- Rules read and accepted by: @real0xSI, 2026-12-03
