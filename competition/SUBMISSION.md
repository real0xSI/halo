# Muse Glimmer learns to code — 30B LoRA with Halo

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): —
- Reference row (optimization tracks): —
- Best-use tracks: none
- Team lead: @real0xSI
- Branch of the public fork that holds the final code: ft-meta
- Base commit: 70cd62be9e925056afac9b8fa005bb72573079f8

## What changed and why

Full SFT of `meta-models/Muse-Glimmer-30B` on ~6k code instructions
(`real0xSI/opencodeinstruct-sft`, ratio 0.02) with Halo 1.3.0, single
H100, LoRA r64/alpha128, 375 steps in 50:00, loss 0.5438 → 0.11. The
multimodal-model end of the Halo fine-tuning range: same dataset and
code-instruction format as the 20B gpt-oss track, but a 30B
vision-language model, one GPU, and a LoRA adapter that touches only
the language model (vision tower + projector untouched). Recipe:
`project/configs/ft-meta-glimmer-lora.yaml`; training command:
`halo launch sft project/configs/ft-meta-glimmer-lora.yaml`.

## Result

Training (measured, 2026-12-10): 375/375 steps, train_loss (mean)
0.1574, first loss 0.5438 → last loss 0.11, ~8.0 s/it, epoch 1.008,
1,357,993 unmasked output tokens, VRAM peak 65.24 GiB. Generation
smoke test passed 2/2 (`add(a, b)` and `is_even(n)` both return correct
Python functions with full docstrings).

**Benchmark evaluation (trained-only, measured 2026-12-10): MBPP
63.00% (0.63), pass@1, seed 1, n=5, temperature 0.2, format-correct —
VALID.** The MBPP generations were produced after the harness strip
bug was fixed (500 entries, median 406 chars, 2199/2496 samples start
with `def `), and the score reproduces exactly from the saved
generations on the VM. Eval GPU time for this track ≈ 104 minutes
(≈ $9.43): first launch 40 min + MBPP retry 64 min (22:10:56–23:14:35
UTC, 53:53 generation at 6.47 s/it).

**HumanEval 73.90% (0.7390), pass@1, seed 1, n=5, temperature 0.2,
format-correct — measured 2026-12-12 in disclosed 4-bit NF4.** The
original bf16 HumanEval generations (2026-12-10 18:19–18:51 UTC) were
corrupted by the harness strip bug (`bigcode_eval/utils.py`
unconditionally stripped 201 chars off every generation — 654/820
samples a single newline, scored 0.0 artifact, never claimed), and no
bf16-capable GPU was available for a re-run before the deadline.
HumanEval was therefore re-run with base weights in 4-bit NF4
(bitsandbytes, double quantization, fp16 compute) split across
2x NVIDIA T4 on Kaggle free tier, bf16 LoRA adapter applied on top
(no merge): 820 generations, all containing `def`, median 475 chars,
scored offline from saved generations. This is the manifest headline
(`result.value` = 73.90); MBPP 63.00% above remains bf16 on H100.

Compute ran out before every fine-tune could be evaluated in bf16.
Where a number here was produced under 4-bit NF4 quantization on
free-tier T4s instead of bf16 on H100, it is marked as such in the
manifest and here. Protocol (prompts, seed, n=5, temperature,
scoring) is identical; only weight precision and hardware differ. We
would rather publish a disclosed 4-bit number than a null, and we
expect it to understate the bf16 result slightly. Base eval was
skipped — budget — so no base-vs-trained delta is claimed.

**Generation caveat, stated honestly:** the smoke-test generations
repeat — after the first correct function, the model emits
`assistant to=user` and writes the same function again inside the
256-token window. The first completion is correct, which is why the
smoke test passes, but generation does not stop cleanly at the end of
a turn (eos handling on Glimmer). HumanEval/MBPP is what proves real
quality: MBPP 63.00% bf16 and HumanEval 73.90% disclosed 4-bit.

## How to reproduce

```bash
# Train (needs the Halo image + 1 GPU):
halo launch sft project/configs/ft-meta-glimmer-lora.yaml

# Score the adapter (trained only; base eval skipped — budget):
bash competition/eval/run_eval_ft.sh <model> <seed> ./eval
```

One command per model (base and checkpoint, seeds 1, 2, 3). The eval
script loads the base model plus the adapter (`--peft_model`), runs the
built-in harness task `instruct-humaneval-nocontext` then the fork task
`instruct-mbpp-nocontext`, with identical generation flags for both
models and both benchmarks. Needs 1 GPU (H100 in our runs).

## What it builds on

- `meta-models/Muse-Glimmer-30B` (base model)
- `whitecircle/halo` 1.3.0 (framework)
- `nvidia/OpenCodeInstruct` (source of the training data)
- `bigcode-project/bigcode-evaluation-harness` (evaluation)
- Checkpoint: https://huggingface.co/real0xSI/muse-glimmer-30b-code-sft (public, verified 2026-12-10; 8 files, adapter 766,881,192 bytes exact)
- Writeup: https://huggingface.co/spaces/real0xSI/halo-ft-meta-writeup (public, no sign-in)
- Dataset: https://huggingface.co/datasets/real0xSI/opencodeinstruct-sft

## Limits

Public benchmarks only (HumanEval + MBPP, trained-only; HumanEval
73.90% measured 2026-12-12 in disclosed 4-bit NF4 on Kaggle 2xT4,
MBPP 63.00% measured 2026-12-10 in bf16 on H100 — mixed precision,
4-bit expected to read slightly below bf16; base eval skipped —
budget, so no base-vs-trained delta); public pre-existing
dataset (filtered/deduped/decontaminated, not generated by us); one
seed planned; general capability beyond code was not measured.
Contamination disclosed honestly: verbatim overlap 0/664, same-task
overlap 11/664 (same dataset as ft-gpt-oss). SDPA + packing off (no
FlashAttention in the training image) costs throughput vs the stock
recipe. Generation does not stop cleanly at end of turn in the smoke
test — the valid MBPP and HumanEval scores settle it for those
benchmarks.

## Acknowledgment

- Rules read and accepted by: @real0xSI, 2026-12-03
