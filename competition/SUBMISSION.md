# Halo Category 1 — opt-meta

**Track:** `opt-meta` — optimization, data processing.
**Model:** meta-models/Muse-Glimmer-30B (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`).
**Reference row:** `muse-glimmer-30b-data-processing-cpu16`.
**Result:** median **2,867.1 → 4,019.6 rows/s**, gain **1.402× (+40.2%)**, kit verdict **pass**.
**Branch:** `opt-meta` (`c0fcfb43dff9901e3b383dd2718102f6a82e39b1`), two commits ahead of the competition base (`work`, `be88c2f9`).

## What changed

The same L2 + L3 data-processing recipe proven on gpt-oss (Gate 3, 2.235×) and mistral (Gate 5, 2.799×), applied to the Muse Glimmer 30B row:

- **L2 — skip the attention mask in the packed text map** (`halo/data/pipeline/text_rows.py`). The packed batch does not need a per-token attention mask; building it was pure overhead in the map.
- **L3 — fuse the filter into the map as a batched inline drop** (`halo/data/preprocessed/tokenization.py`). The separate filter pass over the tokenized dataset disappears; rows that fail the filter are dropped inside the map, in the same batched pass.

Plus a CPU test for the packed batch processor (`tests/cpu/data/test_text_batch_processor.py`, new).

Three files, two source: `text_rows.py` (+49/−3), `tokenization.py` (+74/−20), test (+92). No model weights change; the dataset and tokenizer are untouched.

## Result

| launch | side | rows/s | digest |
|---|---|---|---|
| warm-base | base | 2,731.64 | 4fbb7debba25 |
| warm-head | head | 3,639.01 | 4fbb7debba25 |
| base-1 | base | 2,711.06 | 4fbb7debba25 |
| head-1 | head | 3,888.33 | 4fbb7debba25 |
| head-2 | head | 4,019.62 | 4fbb7debba25 |
| base-2 | base | 2,867.05 | 4fbb7debba25 |
| base-3 | base | 2,930.23 | 4fbb7debba25 |
| head-3 | head | 4,229.58 | 4fbb7debba25 |

Median base **2,867.1**, median head **4,019.6**, geometric-mean gain **1.402 (+40.2%)**, 1 of 1 points outside noise. All 8 launches output 21,713 rows / 88,599,483 tokens with identical batch digest `4fbb7debba25ae51c0c5d9f2b4941abe477cfd6fdad78e35920e55b300e569d2`. All kit checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch.

Stage medians (seconds): load 6.0 → 4.7, map 19.8 → 17.0, filter 6.1 → gone (fused into map), packing 1.6 → 1.7, write 1.2 → 1.2. On this row the base packing stage is already fast (1.5–1.8 s), so the gain comes from map + fused filter + load, not from packing stabilization as on gpt-oss/mistral.

## Reproduce

```bash
git clone --depth 1 --branch opt-meta https://github.com/real0xSI/halo.git
cd halo
python3 scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-data-processing-cpu16 --root bench --out bench/measure
```

Measured on Modal CPU (16 vCPUs, 32 GB RAM) — the Hugging Face Jobs balance was $0.00, so the 8 launches ran on Modal instead; the machine type is recorded honestly in the manifest and the writeup. 16 map workers on CPUs 0–15, one discarded warm-up launch per side, 3 interleaved repeats per side.

## Builds on

- whitecircle/halo 1.3.0
- meta-models/Muse-Glimmer-30B
- HuggingFaceFW/fineweb-edu (sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`)

## Limits

- CPU data-processing row only, single machine type (Modal CPU, 16 vCPUs).
- One row, one dataset sample, one machine type; no GPU involved.
- The kit's own baseline for this row (4,298 rows/s, single earlier run, not interleaved) sits above the measured base median 2,867.1; medians over interleaved repeats are the reported numbers.
- Best use of Modal is claimed for this submission (partner_tracks: [modal], section 6).
- Meta Model API generated a 10-problem held-out eval set (10/10 valid, 50/50 tests) as an evaluation tool, not a best-use track; held-out pass@1 scoring was not run.

## Acknowledgment

This submission was developed in the public fork by the author; the optimization is the author's own work on the Halo reference kit.
