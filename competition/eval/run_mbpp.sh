#!/bin/bash
# Score a model on instruct-mbpp-nocontext — format-correct MBPP for gpt-oss.
#
# ONE command that scores a model (submission.yaml finetune.eval_command):
#   bash competition/eval/run_mbpp.sh <model> [seed] [outdir]
#     model:  HF repo or local path, e.g. openai/gpt-oss-20b
#     seed:   default 1 (judges run 3 seeds: 1, 2, 3)
#     outdir: default ./eval-mbpp (generations + score JSON land here)
#
# Self-contained from a clean checkout of this fork: it clones the upstream
# bigcode-evaluation-harness, drops in the task file shipped in THIS repo
# (competition/eval/instruct_mbpp_nocontext.py — the single home for the
# task), registers it in tasks/__init__.py the same way the harness
# registers its own instruct_humaneval, then runs generation + offline
# scoring. No bucket, no private mount, no second copy of the task.
#
# Generation flags are EXACTLY the validated ones (re-eval penuh
# format-correct, seed 1, n=5, batch 5): temperature 0.2, n_samples 5,
# batch_size 5, max_length_generation 512, bf16, generation_only, the three
# Harmony --instruction_tokens, --prefix "". Scoring reuses the same
# harness checkout in load mode (--load_generations_path): the model is NOT
# re-loaded for scoring (main.py: Evaluator(None, None)); --model is passed
# only so the score JSON names the right model. --n_samples 5 MUST be
# passed to scoring too — the evaluator truncates generations to n_samples,
# and the default 1 would score only the first sample per task.
#
# Run on the public Halo image (single node, 1 GPU, h200 in our runs).
# $0 GPU in this repo: generation needs a GPU; scoring is CPU-only.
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
