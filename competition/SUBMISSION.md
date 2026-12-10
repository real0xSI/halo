# Halo Category 1 — opt-inkling

**Track:** `opt-inkling` — optimization, data processing.
**Model:** thinkingmachines/Inkling-2-Small (revision `885d78bfca61a7e9a498e33cfa7ad35850533b8c`).
**Reference row:** `inkling2-small-data-processing-cpu16`.
**Result:** median **2,421.6 → 4,037.1 rows/s**, gain **1.667× (+66.7%)**, kit verdict **pass**.
**Branch:** `opt-inkling` (`44557bd678c15ca3081c5f8cd1606e80581c9953`), two commits ahead of the competition base (`work`, `be88c2f9`).

## What changed

The same L2 + L3 data-processing recipe proven on gpt-oss (Gate 3, 2.235×) and mistral (Gate 5, 2.799×), applied to the Inkling 2 Small row:

- **L2 — skip the attention mask in the packed text map** (`halo/data/pipeline/text_rows.py`). The packed batch does not need a per-token attention mask; building it was pure overhead in the map.
- **L3 — fuse the filter into the map as a batched inline drop** (`halo/data/preprocessed/tokenization.py`). The separate filter pass over the tokenized dataset disappears; rows that fail the filter are dropped inside the map, in the same batched pass.

Plus a CPU test for the packed batch processor (`tests/cpu/data/test_text_batch_processor.py`, new).

Three files, two source: `text_rows.py` (+49/−3), `tokenization.py` (+74/−20), test (+92). No model weights change; the dataset and tokenizer are untouched.

## Result

| launch | side | rows/s | digest |
|---|---|---|---|
| warm-base | base | 2,533.76 | 2876d98e5532 |
| warm-head | head | 3,668.51 | 2876d98e5532 |
| base-1 | base | 2,421.60 | 2876d98e5532 |
| head-1 | head | 4,075.64 | 2876d98e5532 |
| head-2 | head | 4,037.14 | 2876d98e5532 |
| base-2 | base | 2,919.54 | 2876d98e5532 |
| base-3 | base | 2,410.51 | 2876d98e5532 |
| head-3 | head | 3,910.83 | 2876d98e5532 |

Median base **2,421.6**, median head **4,037.1**, geometric-mean gain **1.667 (+66.7%)**, 1 of 1 points outside noise. All 8 launches output 23,469 rows / 95,781,865 tokens with identical batch digest `2876d98e5532…` (full digest in the run evidence). The warm-base digest also matches the reference digest measured earlier on Hugging Face Jobs, confirming the output is the same on both platforms — even though that earlier HF measurement counted the point within noise (kit gain 1.000, raw median ratio 1.44) and this fresh Modal re-measurement counts it outside noise at 1.667×. All kit checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch.

Stage medians (seconds): load 5.5 → 3.7, map 24.0 → 18.3, filter 7.2 → gone (fused into map), packing 2.0 → 1.6, write 1.1 → 1.0. On this row the base packing stage is already fast (1.6–2.3 s), so the gain comes from map + fused filter + load, not from packing stabilization as on gpt-oss/mistral.

## Reproduce

```bash
git clone --depth 1 --branch opt-inkling https://github.com/real0xSI/halo.git
cd halo
python3 scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16 --root bench --out bench/measure
```

Measured on Modal CPU (16 vCPUs, 32 GB RAM) — the Hugging Face Jobs balance was $0.00, so the 8 launches ran on Modal instead; the machine type is recorded honestly in the manifest and the writeup. 16 map workers on CPUs 0–15, one discarded warm-up launch per side, 3 interleaved repeats per side.

## Builds on

- whitecircle/halo 1.3.0
- thinkingmachines/Inkling-2-Small
- HuggingFaceFW/fineweb-edu (sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`)

## Limits

- CPU data-processing row only, single machine type (Modal CPU, 16 vCPUs).
- One row, one dataset sample, one machine type; no GPU involved.
- The kit's own baseline for this row (4,409 rows/s, single earlier run, not interleaved) sits above the measured head median 4,037.1; medians over interleaved repeats are the reported numbers.
- The same branch measured kit gain 1.000 (within noise) on Hugging Face Jobs earlier the same day; the fresh Modal re-measurement from zero gives 1.667×. Both measurements are recorded honestly in the manifest and the writeup.
- Best use of Modal and Lovable is claimed for this submission (partner_tracks: [modal, lovable], section 6).

## Acknowledgment

This submission was developed in the public fork by the author; the optimization is the author's own work on the Halo reference kit.
