# Halo Category 1 — opt-hf

**Track:** `opt-hf` — optimization, data processing.
**Model:** Qwen/Qwen3-4B-Instruct-2507 (revision `cdbee75f17c01a7cc42f958dc650907174af0554`).
**Reference row:** `qwen3-4b-data-processing-cpu16`.
**Result:** median **2,450.6 → 3,222.0 rows/s**, gain **1.315× (+31.5%)**, kit verdict **pass**.
**Branch:** `opt-hf` (`dd32b6b87128659c4f499d256649af9958cae8f0`), two commits ahead of the competition base (`work`, `be88c2f9`).

## What changed

The same L2 + L3 data-processing recipe proven on gpt-oss (Gate 3, 2.235×) and mistral (Gate 5, 2.799×), applied to the Qwen3-4B row:

- **L2 — skip the attention mask in the packed text map** (`halo/data/pipeline/text_rows.py`). The packed batch does not need a per-token attention mask; building it was pure overhead in the map.
- **L3 — fuse the filter into the map as a batched inline drop** (`halo/data/preprocessed/tokenization.py`). The separate filter pass over the tokenized dataset disappears; rows that fail the filter are dropped inside the map, in the same batched pass.

Plus a CPU test for the packed batch processor (`tests/cpu/data/test_text_batch_processor.py`, new).

Three files, two source: `text_rows.py` (+49/−3), `tokenization.py` (+74/−20), test (+92). No model weights change; the dataset and tokenizer are untouched.

## Result

| launch | side | rows/s | digest |
|---|---|---|---|
| warm-base | base | 2,431.49 | 67589e2129ce |
| warm-head | head | 3,370.64 | 67589e2129ce |
| base-1 | base | 2,536.46 | 67589e2129ce |
| head-1 | head | 3,451.25 | 67589e2129ce |
| head-2 | head | 2,894.94 | 67589e2129ce |
| base-2 | base | 2,450.56 | 67589e2129ce |
| base-3 | base | 2,404.83 | 67589e2129ce |
| head-3 | head | 3,221.96 | 67589e2129ce |

Median base **2,450.6**, median head **3,222.0**, geometric-mean gain **1.315 (+31.5%)**, 1 of 1 points outside noise. All 8 launches output 22,199 rows / 90,590,358 tokens with identical batch digest `67589e2129ce…` (full digest in the run evidence). The warm-base digest also matches the reference digest from the round-1 Modal measurement, confirming the output is the same across both Modal runs. All kit checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch.

Stage medians (seconds): load 3.4 → 3.0, map 28.1 → 25.3, filter 6.2 → gone (fused into map), packing 1.7 → 1.6, write 1.3 → 1.1. On this row the base packing stage is already fast (1.6–1.7 s), so the gain comes from map + fused filter + load, not from packing stabilization as on gpt-oss/mistral.

This is the second fresh Modal measurement of this branch. Round 1 (2026-12-08) counted the point within noise (kit gain 1.000, systematic drift: base repeats rose 2,730.90 → 3,046.46 → 3,504.47). The fresh round-2 re-measurement from zero gives 1.315× with a stable base (2,404.83–2,536.46, ~5% spread). Both measurements are recorded honestly in the manifest and the writeup. A Hugging Face Jobs attempt of this branch never completed a measurement (it died at warm-base with an I/O error during the Gate 6 session's storage-full incident), so no HF number exists for this row.

## Reproduce

```bash
git clone --depth 1 --branch opt-hf https://github.com/real0xSI/halo.git
cd halo
python3 scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16 --root bench --out bench/measure
```

Measured on Modal CPU (16 vCPUs, 32 GB RAM) — the Hugging Face Jobs balance was $0.00, so the 8 launches ran on Modal instead; the machine type is recorded honestly in the manifest and the writeup. 16 map workers on CPUs 0–15, one discarded warm-up launch per side, 3 interleaved repeats per side.

## Builds on

- whitecircle/halo 1.3.0
- Qwen/Qwen3-4B-Instruct-2507
- HuggingFaceFW/fineweb-edu (sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`)

## Limits

- CPU data-processing row only, single machine type (Modal CPU, 16 vCPUs).
- One row, one dataset sample, one machine type; no GPU involved.
- The kit's own baseline for this row (3,936 rows/s, single earlier run, not interleaved) sits above the measured head median 3,222.0; medians over interleaved repeats are the reported numbers.
- The same branch measured kit gain 1.000 (within noise, systematic drift) on Modal round 1; the fresh round-2 re-measurement from zero gives 1.315×. Both measurements are recorded honestly in the manifest and the writeup.
- Best use of Modal is claimed for this submission (partner_tracks: [modal], section 6): all 8 measurement launches ran on Modal CPU — see the writeup's Platforms used section.

## Acknowledgment

This submission was developed in the public fork by the author; the optimization is the author's own work on the Halo reference kit.
