#!/bin/bash
# run_eval_ft.sh — score ONE model on HumanEval + MBPP, format-correct, for Halo ft tracks.
# Usage: bash run_eval_ft.sh <model> [seed] [outdir]
#   model: HF repo id or local path of a FULL model, OR of a PEFT adapter repo/dir.
#          Adapter auto-detected via adapter_config.json (base read from it).
#          The BASE model id selects the instruction tokens (F2-validated 2026-12-10:
#          prompt built by the harness == training-time chat-template render, byte for byte).
#   seed:  default 1. outdir: default ./eval  (humaneval/ + mbpp/ subdirs land here)
# Generation flags (Cat 2 proven): temp 0.2, n_samples 5, batch 5,
# max_length_generation 512, bf16. Generation on GPU, scoring CPU (same script).
# HARNESS_DIR env: use an existing harness checkout (instruct-mbpp-nocontext
# injected if missing); if unset, clone fresh + inject.
# LIMIT env: pass --limit N to generation (smoke test only, never for real scores).
# SCORE env: SCORE=0 skips the scoring step (score later on another machine
# from the saved generations file, e.g. to save GPU-instance wall time).
set -euo pipefail

MODEL="${1:-}"
SEED="${2:-1}"
OUTDIR="${3:-./eval}"
[ -n "$MODEL" ] || { echo "usage: $0 <model> [seed] [outdir]"; exit 1; }

VENV_PY="/home/ubuntu/halo-run/venv/bin/python"
ACCELERATE="/home/ubuntu/halo-run/venv/bin/accelerate"

# --- resolve model -> BASE (+ PEFT adapter if any) ---
RESOLVED="$("$VENV_PY" - "$MODEL" <<'PYEOF'
import json, os, sys
model = sys.argv[1]
base, peft = model, ""
local_cfg = os.path.join(model, "adapter_config.json")
if os.path.isfile(local_cfg):
    peft = model
    base = json.load(open(local_cfg))["base_model_name_or_path"]
else:
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id=model, filename="adapter_config.json")
        peft = model
        base = json.load(open(p))["base_model_name_or_path"]
    except Exception:
        pass
print(base + "\t" + peft)
PYEOF
)"
BASE="${RESOLVED%%$'\t'*}"
PEFT="${RESOLVED#*$'\t'}"
[ -n "$PEFT" ] && echo "ADAPTER detected: base=$BASE peft=$PEFT" || echo "FULL model: $BASE"

# --- instruction tokens by base model (F2-validated) ---
case "$BASE" in
  *Qwen3-4B*)
    PREFIX=""
    INSTR_TOKENS=$'<|im_start|>user\n,<|im_end|>\n,<|im_start|>assistant\n' ;;
  *Muse-Glimmer*)
    PREFIX=$'<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\nCurrent date: 2026-12-10.\n\nReasoning strength: high.\n\n# Valid recipients: "self", "user".<|eot|>'
    INSTR_TOKENS=$'<|start|>user<|message|>,<|eot|>,<|start|>assistant' ;;
  *Nemotron-3.5-Lightning*|*nemotron-3.5-lightning*)
    PREFIX=$'<|im_start|>system\n<|im_end|>\n'
    INSTR_TOKENS=$'<|im_start|>user\n,<|im_end|>\n,<|im_start|>assistant\n<think>\n' ;;
  *Inkling-2-Mini*)
    PREFIX=$'<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>'
    INSTR_TOKENS=$'<|message_user|><|content_text|>,<|end_message|>,'"''" ;;
  *gemma-4-26B*)
    PREFIX=$'<bos>'
    INSTR_TOKENS=$'<|turn>user\n,<turn|>\n,<|turn>model\n<|channel>thought\n<channel|>' ;;
  *) echo "FAIL: unknown base model for instruction tokens: $BASE"; exit 1 ;;
esac

# --- harness checkout ---
if [ -n "${HARNESS_DIR:-}" ]; then
  cd "$HARNESS_DIR"
else
  HARNESS_DIR="$(mktemp -d)"
  git clone --depth 1 https://github.com/bigcode-project/bigcode-evaluation-harness.git "$HARNESS_DIR"
  /home/ubuntu/halo-run/venv/bin/pip install -q -e "$HARNESS_DIR"
  cd "$HARNESS_DIR"
fi
# inject the custom MBPP instruct task if the registry lacks it
if ! HF_DATASETS_OFFLINE=1 "$VENV_PY" -c "from bigcode_eval.tasks import TASK_REGISTRY; assert 'instruct-mbpp-nocontext' in TASK_REGISTRY" 2>/dev/null; then
  bash /home/ubuntu/eval-tasks/inject_mbpp_task.sh "$HARNESS_DIR" /home/ubuntu/eval-tasks/instruct_mbpp_nocontext.py
fi
HF_DATASETS_OFFLINE=1 "$VENV_PY" -c "from bigcode_eval.tasks import TASK_REGISTRY; assert 'instruct-humaneval-nocontext' in TASK_REGISTRY and 'instruct-mbpp-nocontext' in TASK_REGISTRY; print('TASK-OK humaneval+mbpp')"

LIMIT_ARGS=()
[ -n "${LIMIT:-}" ] && LIMIT_ARGS=(--limit "$LIMIT")

GEN_ARGS=(--temperature 0.2 --n_samples 5 --seed "$SEED" --batch_size 5 --max_length_generation 512 --precision bf16)
[ -n "$PEFT" ] && GEN_ARGS+=(--peft_model "$PEFT")

run_one() {
  local TASK="$1" SUB="$2"
  local DIR="$OUTDIR/$SUB"
  mkdir -p "$DIR"
  local GENSTEM="$DIR/generations-s${SEED}-format-${SUB}-full"
  local GENFILE="${GENSTEM}_instruct-${SUB}-nocontext.json"
  local SCOREFILE="$DIR/score-s${SEED}-format-${SUB}-full.json"
  if [ ! -s "$GENFILE" ]; then
    "$ACCELERATE" launch --num_processes=1 main.py \
      --model "$BASE" "${GEN_ARGS[@]}" "${LIMIT_ARGS[@]}" \
      --tasks "instruct-${SUB}-nocontext" \
      --instruction_tokens "$INSTR_TOKENS" --prefix "$PREFIX" \
      --generation_only --save_generations \
      --save_generations_path "$GENSTEM.json"
    test -s "$GENFILE" || { echo "FAIL: generations file missing/empty: $GENFILE"; exit 1; }
    echo "GEN-OK $GENFILE"
  else
    echo "GEN-EXISTS (reuse) $GENFILE"
  fi
  if [ "${SCORE:-1}" = "0" ]; then
    echo "SCORE-SKIPPED (SCORE=0) $GENFILE"
    return 0
  fi
  "$VENV_PY" main.py \
    --model "$MODEL" \
    --tasks "instruct-${SUB}-nocontext" \
    --load_generations_path "$GENFILE" \
    --allow_code_execution \
    --n_samples 5 \
    --metric_output_path "$SCOREFILE"
  test -s "$SCOREFILE" || { echo "FAIL: score file missing/empty: $SCOREFILE"; exit 1; }
  echo "SCORE-OK $SCOREFILE"
  "$VENV_PY" -c "import json; print('pass@1:', json.load(open('$SCOREFILE'))['instruct-${SUB}-nocontext']['pass@1'])"
}

run_one humaneval humaneval
run_one mbpp mbpp

if [ "${SCORE:-1}" = "0" ]; then
  echo "DONE (generation only, scoring skipped — score from saved generations later)"
  exit 0
fi
"$VENV_PY" - "$OUTDIR" "$SEED" <<'PYEOF'
import json, sys
outdir, seed = sys.argv[1], sys.argv[2]
he = json.load(open(f"{outdir}/humaneval/score-s{seed}-format-humaneval-full.json"))["instruct-humaneval-nocontext"]["pass@1"]
mb = json.load(open(f"{outdir}/mbpp/score-s{seed}-format-mbpp-full.json"))["instruct-mbpp-nocontext"]["pass@1"]
print(f"HumanEval pass@1: {he:.4f}")
print(f"MBPP pass@1:      {mb:.4f}")
PYEOF
