# gpt-oss-20b SFT for code — recipe and dataset preparation

This folder holds the training recipe and dataset script behind the
submission in `competition/submission.yaml` (track `ft-gpt-oss`).

## Files

- `configs/sft-gptoss-20b-code.yaml` — full SFT recipe, 1 node x 8 H200
  (EP8), `openai/gpt-oss-20b`, lr 5e-6 cosine, max length 8192, packing on,
  Harmony chat template. 257 steps, loss 2.246 → 0.133.
- `scripts/prepare_opencodeinstruct.py` — builds the training dataset from
  `nvidia/OpenCodeInstruct` (filter + dedup + 13-gram decontamination vs
  HumanEval/MBPP + map input/output to `messages`). Output is the public
  dataset `real0xSI/opencodeinstruct-sft` (300,000 rows).
- `scripts/push_dataset.py` — helper used to push the prepared dataset to
  the Hub (not required to reproduce; the dataset is already public).

## Reproduce

```bash
# 1. Training (inside a Halo container)
halo launch sft project/configs/sft-gptoss-20b-code.yaml -n 8

# 2. Evaluation (1 GPU, ~80 min for both benchmarks on one model)
bash competition/eval/run_eval.sh <model> <seed>
```

## Results

pass@1, seed 1, n=5, H200, format-correct Harmony prompts:
HumanEval 14.02% → **73.78%**, MBPP 3.20% → **62.36%**.

- Checkpoint: https://huggingface.co/real0xSI/gpt-oss-20b-code-sft
- Dataset: https://huggingface.co/datasets/real0xSI/opencodeinstruct-sft
- Writeup: https://huggingface.co/spaces/real0xSI/halo-writeup
