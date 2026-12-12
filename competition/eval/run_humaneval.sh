#!/bin/bash
# Score a model on instruct-humaneval-nocontext (format-correct HumanEval).
# Usage: bash competition/eval/run_humaneval.sh <model> [seed=1] [outdir=./eval-humaneval]
#   model: HF repo or local path; judges run seeds 1, 2, 3.
# Generation flags are identical to run_mbpp.sh; generation on GPU,
# scoring offline (CPU, model not re-loaded) from saved generations.
# --n_samples 5 is required in scoring too: the evaluator truncates to
# n_samples, so the default 1 would score only the first sample per task.
set -euo pipefail

MODEL="${1:-}"
SEED="${2:-1}"
OUTDIR="${3:-./eval-humaneval}"
[ -n "$MODEL" ] || { echo "usage: $0 <model> [seed] [outdir]"; exit 1; }

GENSTEM="$OUTDIR/generations-s${SEED}-format-humaneval-full"
GENFILE="${GENSTEM}_instruct-humaneval-nocontext.json"
SCOREFILE="$OUTDIR/score-s${SEED}-format-humaneval-full.json"
INSTR_TOKENS='<|start|>user<|message|>,<|end|>,<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>'

mkdir -p "$OUTDIR"

HARNESS_DIR="$(mktemp -d)"
trap 'rm -rf "$HARNESS_DIR"' EXIT
git clone --depth 1 https://github.com/bigcode-project/bigcode-evaluation-harness.git "$HARNESS_DIR"
pip install -q -e "$HARNESS_DIR"

# Fail-fast: the built-in task file must reference its dataset.
grep -q "codeparrot/instructhumaneval" "$HARNESS_DIR/bigcode_eval/tasks/instruct_humaneval.py" \
  || { echo "FAIL: instruct_humaneval.py lacks expected dataset reference"; exit 1; }

# Registry check: the task must import and register WITHOUT loading a model.
cd "$HARNESS_DIR"
HF_DATASETS_OFFLINE=1 python3 -c \
  "from bigcode_eval.tasks import TASK_REGISTRY; assert 'instruct-humaneval-nocontext' in TASK_REGISTRY, sorted(TASK_REGISTRY); print('TASK-OK instruct-humaneval-nocontext ->', TASK_REGISTRY['instruct-humaneval-nocontext'].__name__)"

# 1. Generation (GPU).
accelerate launch --num_processes=1 main.py \
  --model "$MODEL" \
  --tasks instruct-humaneval-nocontext \
  --instruction_tokens "$INSTR_TOKENS" \
  --prefix "" \
  --temperature 0.2 --n_samples 5 --seed "$SEED" --batch_size 5 \
  --max_length_generation 512 --precision bf16 \
  --generation_only --save_generations \
  --save_generations_path "$GENSTEM.json"
test -s "$GENFILE" || { echo "FAIL: generations file missing/empty: $GENFILE"; exit 1; }
echo "GEN-OK $GENFILE"

# 2. Scoring (CPU, same harness checkout, model not re-loaded).
python3 main.py \
  --model "$MODEL" \
  --tasks instruct-humaneval-nocontext \
  --load_generations_path "$GENFILE" \
  --allow_code_execution \
  --n_samples 5 \
  --metric_output_path "$SCOREFILE"
test -s "$SCOREFILE" || { echo "FAIL: score file missing/empty: $SCOREFILE"; exit 1; }
echo "SCORE-OK $SCOREFILE"
python3 -c "import json; print('pass@1:', json.load(open('$SCOREFILE'))['instruct-humaneval-nocontext']['pass@1'])"
