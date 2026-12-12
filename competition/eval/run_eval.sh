#!/bin/bash
# Score a model on HumanEval + MBPP (format-correct for gpt-oss).
# Usage: bash competition/eval/run_eval.sh <model> [seed=1] [outdir=./eval]
#   model: HF repo or local path; judges run seeds 1, 2, 3.
# Runs run_humaneval.sh then run_mbpp.sh with identical generation flags
# for both benchmarks; generation on GPU, scoring offline (CPU) with
# --n_samples 5 (required: scoring truncates to n_samples, default 1).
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
