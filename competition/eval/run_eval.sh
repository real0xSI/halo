#!/bin/bash
# Score a model on BOTH benchmarks — HumanEval + MBPP, format-correct for gpt-oss.
#
# THE one eval command (submission.yaml run.command / finetune.eval_command):
#   bash competition/eval/run_eval.sh <model> [seed] [outdir]
#     model:  HF repo or local path, e.g. openai/gpt-oss-20b
#     seed:   default 1 (judges run 3 seeds: 1, 2, 3)
#     outdir: default ./eval (humaneval/ + mbpp/ subdirs land here)
#
# Runs competition/eval/run_humaneval.sh (built-in harness task
# instruct-humaneval-nocontext) then competition/eval/run_mbpp.sh (fork task
# instruct-mbpp-nocontext) with IDENTICAL generation flags for both models
# and both benchmarks: temperature 0.2, n_samples 5, batch_size 5,
# max_length_generation 512, bf16, the three Harmony --instruction_tokens,
# --prefix "". Generation on GPU, scoring offline (CPU) from the saved
# generations with --n_samples 5.
#
# Self-contained from a clean checkout of this fork. No bucket, no private
# mount. Prints both pass@1 values at the end.
set -euo pipefail

MODEL="${1:-}"
SEED="${2:-1}"
OUTDIR="${3:-./eval}"
[ -n "$MODEL" ] || { echo "usage: $0 <model> [seed] [outdir]"; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/run_humaneval.sh" "$MODEL" "$SEED" "$OUTDIR/humaneval"
bash "$SCRIPT_DIR/run_mbpp.sh" "$MODEL" "$SEED" "$OUTDIR/mbpp"

python3 - "$OUTDIR" "$SEED" <<'PYEOF'
import json, sys
outdir, seed = sys.argv[1], sys.argv[2]
he = json.load(open(f"{outdir}/humaneval/score-s{seed}-format-humaneval-full.json"))["instruct-humaneval-nocontext"]["pass@1"]
mb = json.load(open(f"{outdir}/mbpp/score-s{seed}-format-mbpp-full.json"))["instruct-mbpp-nocontext"]["pass@1"]
print(f"HumanEval pass@1: {he:.4f}")
print(f"MBPP pass@1:      {mb:.4f}")
PYEOF
