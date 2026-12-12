# Skip the mask, fuse the filter: NVIDIA Nemotron-3.5-Lightning data processing 3.11x faster on CPU

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: baseten
- Team lead: @real0xSI
- Branch of the public fork that holds the final code: opt-nemotron
- Base commit: 70cd62be9e925056afac9b8fa005bb72573079f8 (upstream competition tip; ancestor of branch `work` be88c2f9 and of this branch)

## What changed and why

Two changes to Halo's text data-preparation path, both in the code the
`nemotron-3.5-lightning-data-processing-cpu16` reference row measures (whole 100k-row
FineWeb-Edu sample, text mode, packing BFD, 16 pinned CPUs). This is the
same L2+L3 recipe proven on gpt-oss in Gate 3 (2.235x) and on Mistral
Small 4 in Gate 5 (2.799x), transferred unchanged — the code is
tokenizer-agnostic (per-row tokenizer calls plus an EOS append; nothing
model-specific):

- **L2 — skip `attention_mask` in the packed text map** (`halo/data/pipeline/text_rows.py`, `halo/data/preprocessed/tokenization.py`): packed text rows no longer build an `attention_mask` column. The packer drops it and the packed collator rebuilds it, so it was pure work. Non-packed text still builds a mask; rejection rows stay mask-free so the schema is uniform.
- **L3 — fuse the filter into the map** (same files): the rejected-row filter (`is_valid_example`: non-string / empty / empty ids) now runs inline in the batched tokenize map and drops invalid rows there, so the separate filter pass over the tokenized table disappears. Guard for all-dropped batches and `report_rejected_rows` are kept with the same meaning as before.

The tokenize step itself is unchanged (per-row tokenizer, no batch
tokenizer), so the output is the same data, not a different computation.
Only the tokenizer files are read for this row — the 30B model weights
are never downloaded.

## Result

Reference row `nemotron-3.5-lightning-data-processing-cpu16`, H200 (HF Jobs, GPU idle —
the row is CPU-only), 3 interleaved repeats per side plus one discarded
warm-up launch per side. Medians; the kit's own `compare.py report`:

| Side | Repeats (rows/s) | Median | Median seconds/launch |
|---|---|---|---|
| Base (`work` be88c2f9) | 1,571.44 / 1,604.26 / 3,801.85 | **1,604.3** | 84.7 |
| Head (`opt-nemotron` 7f5304e5) | 5,013.54 / 4,995.25 / 3,149.80 | **4,995.3** | 42.6 |

**Gain 3.114 (+211.4%)**, outside noise by the kit's rule. All checks pass
on every repeat: `inputs`, `batch_digests`, `cold_launches`,
`whole_launch`. Warm-ups: base 3,144.56 rows/s, head 5,014.54 rows/s
(discarded, not counted).

Output identical on all 8 launches: **22,345 packed rows /
91,192,683 tokens**, columns `[input_ids, seq_lengths]`, batch digest
`1886f67c…` (full: `1886f67c7816a4b2c59c0b9a4d8ec9d408d0d742ffee60a6d7a32db85728d055`)
— the same digest as the unoptimized baseline. The head saves a median
42.3 s in the clock and 42.1 s from launch to exit per launch.

Bake-stage medians (seconds): load 3.1 → 2.7, map 17.1 → 15.9, filter
4.8 → gone, packing 35.5 → 0.9, write 1.8 → 0.5. (Stage medians are
descriptive; the judged number is the rate above.)

## How to reproduce

```bash
python3 scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16 --root bench --out bench/measure
```

One command, from a clean checkout of this branch. It fetches the public
FineWeb-Edu sample and the public Nemotron-3.5-Lightning tokenizer from
the Hub (revision `a9904d24`), then measures the whole sample. About 3 minutes on
H200. Run it on the base commit and on this branch to reproduce the
comparison; the base side is branch `work` be88c2f9, whose bake code
(`halo/data`, `scripts/benchmarks`, `scripts/before_training`) is
byte-identical to upstream `70cd62be`.

## What it builds on

- `whitecircle/halo` 1.3.0 (framework)
- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (tokenizer only for this row, revision `a9904d24`)
- `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, file `sample/10BT/000_00000.parquet`, first 100,000 rows
- Writeup: https://huggingface.co/spaces/real0xSI/halo-opt-nemotron-writeup

## Best use of Baseten

Baseten's hosted `openai/gpt-oss-120b` (fp4) judged 10 MBPP-style code
solutions (10/10 agreement with ground truth, $0.0013), then was re-run
unchanged on 10 real checkpoint-257 MBPP generations: 9/10 agreement
(9/9 on items that produced a verdict), re-run cost $0.0019. Data
generation (2026-12-12): the same Baseten Model API generated 8 synthetic
SFT code-instruction items (instruction + reference solution + 3 assert
tests each) in one completion (2,562 tokens); all 8 passed local
execution validation (24/24 tests). Small evidence set, not training
data the submitted model was trained on; no Baseten sandbox rollout
was run.

## Limits

CPU data-processing row only (whole 100k-row sample, max_length 4096,
packing BFD, 16 pinned CPUs); the tokenization row, SFT step-time, and
other models/GPU types were not measured. Single H200 machine type.

Base-side variance is large and reported honestly: base repeats span
1,571–3,802 rows/s; base-3 was the fast outlier (packing 4.22 s vs
35.51–36.13 s in base-1/base-2), while the head's packing stayed
0.91–0.94 s in head-1/head-2. Head-3 was the slow head outlier
(packing 10.89 s, 3,149.80 rows/s). The 3.11x is a median over 3
repeats per side, not a single-launch number. The packing-stage variance
on both sides is not fully explained: the smaller Arrow table without
the mask column is the likely mechanism for the head's stable packing,
not a proven one.

Note the kit's own baseline for this row (4,830 rows/s, one run) sits above the
measured base median — the kit number is a single earlier run, not an
interleaved comparison; the 3.114 gain is base-vs-head measured in the
same run.

## Acknowledgment

- Rules read and accepted by: @real0xSI, 2026-12-03
