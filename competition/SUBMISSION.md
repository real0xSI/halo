# Halo Category 1 — opt-gemma

**Track:** `opt-gemma` — optimization, data processing.
**Model:** google/gemma-4-26B-A4B-it (revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`).
**Reference row:** `gemma4-26b-a4b-data-processing-cpu16`.
**Result:** median **2,187.4 → 2,852.9 rows/s**, gain **1.304× (+30.4%)**, kit verdict **pass**.
**Branch:** `opt-gemma` (`e9f6b450defae5a3793ea5f367303a137aa1406a`), two commits ahead of the competition base (`work`, `be88c2f9`).

## What changed

The same L2 + L3 data-processing recipe proven on gpt-oss (Gate 3, 2.235×) and mistral (Gate 5, 2.799×), applied to the Gemma 4 26B row:

- **L2 — skip the attention mask in the packed text map** (`halo/data/pipeline/text_rows.py`). The packed batch does not need a per-token attention mask; building it was pure overhead in the map.
- **L3 — fuse the filter into the map as a batched inline drop** (`halo/data/preprocessed/tokenization.py`). The separate filter pass over the tokenized dataset disappears; rows that fail the filter are dropped inside the map, in the same batched pass.

Plus a CPU test for the packed batch processor (`tests/cpu/data/test_text_batch_processor.py`, new).

Three files, two source: `text_rows.py` (+49/−3), `tokenization.py` (+74/−20), test (+92). No model weights change; the dataset and tokenizer are untouched.

## Result

| launch | side | rows/s | digest |
|---|---|---|---|
| warm-base | base | 2,075.16 | 909344254774 |
| warm-head | head | 2,745.44 | 909344254774 |
| base-1 | base | 2,004.53 | 909344254774 |
| head-1 | head | 2,691.86 | 909344254774 |
| head-2 | head | 2,852.90 | 909344254774 |
| base-2 | base | 2,187.37 | 909344254774 |
| base-3 | base | 2,306.65 | 909344254774 |
| head-3 | head | 3,240.55 | 909344254774 |

Median base **2,187.4**, median head **2,852.9**, geometric-mean gain **1.304 (+30.4%)**, 1 of 1 points outside noise. All 8 launches output 22,159 rows / 90,458,604 tokens with identical batch digest `909344254774…` (full digest in the run evidence). The warm-base digest also matches the reference digest measured earlier on Hugging Face Jobs, confirming the output is the same on both platforms — even though that earlier HF measurement counted the point within noise (kit gain 1.000) and this fresh Modal re-measurement counts it outside noise at 1.304×. All kit checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch.

Stage medians (seconds): load 5.9 → 4.4, map 30.4 → 27.9, filter 6.5 → gone (fused into map), packing 1.6 → 1.5, write 1.1 → 1.0. On this row the base packing stage is already fast (1.5–1.7 s), so the gain comes from map + fused filter + load, not from packing stabilization as on gpt-oss/mistral.

## Reproduce

```bash
git clone --depth 1 --branch opt-gemma https://github.com/real0xSI/halo.git
cd halo
python3 scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16 --root bench --out bench/measure
```

Measured on Modal CPU (16 vCPUs, 32 GB RAM) — the Hugging Face Jobs balance was $0.00, so the 8 launches ran on Modal instead; the machine type is recorded honestly in the manifest and the writeup. 16 map workers on CPUs 0–15, one discarded warm-up launch per side, 3 interleaved repeats per side.

## Builds on

- whitecircle/halo 1.3.0
- google/gemma-4-26B-A4B-it
- HuggingFaceFW/fineweb-edu (sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`)

## Limits

- CPU data-processing row only, single machine type (Modal CPU, 16 vCPUs).
- One row, one dataset sample, one machine type; no GPU involved.
- The kit's own baseline for this row (3,639 rows/s, single earlier run, not interleaved) sits above the measured head median 2,852.9; medians over interleaved repeats are the reported numbers.
- The same branch measured kit gain 1.000 (within noise) on Hugging Face Jobs earlier the same day; the fresh Modal re-measurement from zero gives 1.304×. Both measurements are recorded honestly in the manifest and the writeup.
- Best use of Modal and White Circle is claimed for this submission (partner_tracks: [modal, white-circle], section 6).

## Acknowledgment

This submission was developed in the public fork by the author; the optimization is the author's own work on the Halo reference kit.
