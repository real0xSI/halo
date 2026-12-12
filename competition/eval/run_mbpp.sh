#!/bin/bash
# Score a model on instruct-mbpp-nocontext (format-correct MBPP).
# Usage: bash competition/eval/run_mbpp.sh <model> [seed=1] [outdir=./eval-mbpp]
#   model: HF repo or local path; judges run seeds 1, 2, 3.
# Generation flags are identical to run_humaneval.sh; clones the harness,
# copies instruct_mbpp_nocontext.py in and registers it, generation on
# GPU, scoring offline (CPU, model not re-loaded).
# --n_samples 5 is required in scoring too: the evaluator truncates to
# n_samples, so the default 1 would score only the first sample per task.
set -euo pipefail

MODEL="${1:-}"
SEED="${2:-1}"
OUTDIR="${3:-./eval-mbpp}"
[ -n "$MODEL" ] || { echo "usage: $0 <model> [seed] [outdir]"; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_FILE="$SCRIPT_DIR/instruct_mbpp_nocontext.py"
GENSTEM="$OUTDIR/generations-s${SEED}-format-mbpp-full"
GENFILE="${GENSTEM}_instruct-mbpp-nocontext.json"
SCOREFILE="$OUTDIR/score-s${SEED}-format-mbpp-full.json"
INSTR_TOKENS='<|start|>user<|message|>,<|end|>,<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>'

test -f "$TASK_FILE" || { echo "FAIL: task file missing: $TASK_FILE"; exit 1; }
mkdir -p "$OUTDIR"

HARNESS_DIR="$(mktemp -d)"
trap 'rm -rf "$HARNESS_DIR"' EXIT
git clone --depth 1 https://github.com/bigcode-project/bigcode-evaluation-harness.git "$HARNESS_DIR"
pip install -q -e "$HARNESS_DIR"

# Register the task the way the harness registers instruct_humaneval:
# copy the file into bigcode_eval/tasks/ and add it to the import list +
# TASK_REGISTRY in tasks/__init__.py. Fail-fast on missing anchors.
TASKS_DIR="$HARNESS_DIR/bigcode_eval/tasks"
INIT_PY="$TASKS_DIR/__init__.py"
cp "$TASK_FILE" "$TASKS_DIR/instruct_mbpp_nocontext.py"
grep -q 'DATASET_PATH = "google-research-datasets/mbpp"' "$TASKS_DIR/instruct_mbpp_nocontext.py" \
  || { echo "FAIL: copied task file lacks namespaced DATASET_PATH"; exit 1; }
python3 - "$INIT_PY" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
orig = src
if "instruct_mbpp_nocontext" not in src:
    src = src.replace("               studenteval, mercury)",
                      "               studenteval, mercury, instruct_mbpp_nocontext)",
                      1)
    src = src.replace("    **instruct_humaneval.create_all_tasks(),",
                      "    **instruct_humaneval.create_all_tasks(),\n    **instruct_mbpp_nocontext.create_all_tasks(),",
                      1)
    assert src != orig, "FAIL: tasks/__init__.py patch anchors not found"
    open(path, "w").write(src)
    print("patched tasks/__init__.py")
else:
    print("tasks/__init__.py already patched (idempotent no-op)")
PYEOF
grep -q "instruct_mbpp_nocontext" "$INIT_PY" \
  || { echo "FAIL: registry patch missing after inject"; exit 1; }

# Registry check: the task must import and register WITHOUT loading a model.
cd "$HARNESS_DIR"
HF_DATASETS_OFFLINE=1 python3 -c \
  "from bigcode_eval.tasks import TASK_REGISTRY; assert 'instruct-mbpp-nocontext' in TASK_REGISTRY, sorted(TASK_REGISTRY); print('TASK-OK instruct-mbpp-nocontext ->', TASK_REGISTRY['instruct-mbpp-nocontext'].__name__)"

# 1. Generation (GPU).
accelerate launch --num_processes=1 main.py \
  --model "$MODEL" \
  --tasks instruct-mbpp-nocontext \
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
  --tasks instruct-mbpp-nocontext \
  --load_generations_path "$GENFILE" \
  --allow_code_execution \
  --n_samples 5 \
  --metric_output_path "$SCOREFILE"
test -s "$SCOREFILE" || { echo "FAIL: score file missing/empty: $SCOREFILE"; exit 1; }
echo "SCORE-OK $SCOREFILE"
python3 -c "import json; print('pass@1:', json.load(open('$SCOREFILE'))['instruct-mbpp-nocontext']['pass@1'])"
