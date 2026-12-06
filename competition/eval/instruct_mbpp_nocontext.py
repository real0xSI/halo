"""Instruct-MBPP without context — format-correct MBPP for chat/SFT models.

Mirrors ``InstructHumanEvalWithoutContext`` (``instruct_humaneval.py``) for
MBPP, following the pattern proven for HumanEval (VALIDATION-EVAL-FORMAT.md,
format-20 95% vs raw-20 0%):

* The model is given ONLY the instruction — no docstring prompt, no function
  signature, no imports. It must write the COMPLETE function itself.
* The prompt is built by ``_make_instruction_prompt`` (``utils.py``) from
  ``{"instruction": ..., "context": ""}`` with the same three Harmony
  ``--instruction_tokens`` as the HumanEval format run, so the rendered
  prompt is IDENTICAL char-for-char to the training render
  (``jinja-templates/gpt-oss/gpt-oss-multiturn.jinja``, messages=[{user}],
  ``add_generation_prompt=True``, no system message, empty analysis channel).
* Scoring stays canonical MBPP: ``get_reference`` returns
  ``"\\n".join(doc["test_list"])`` (exactly like raw ``mbpp.MBPP``) and
  ``process_results`` calls the same ``compute_code_eval``. Only the prompt
  format changes — same 500 tasks, same order, same 3 tests per task.

Instruction content
-------------------
``instruction = doc["text"] + "\\n" + doc["test_list"][0]`` — i.e. exactly the
information the raw MBPP prompt carries (task description + first test
example, which is how the function NAME reaches the model), re-framed from a
docstring into an instruction. The first test is NOT extra information: the
raw prompt (``mbpp.py:48-53``) contains it too. Without it the model could
not know the expected function name (``text`` alone never states it), and
every test would fail with NameError — a false FAILED verdict of the same
kind the WithContext HumanEval trap produced (VALIDATION-EVAL-FORMAT.md §1).

Postprocess — why it differs from HumanEval-nocontext
------------------------------------------------------
HumanEval-nocontext truncates to ``def <entry_point>`` and prepends the
imports from ``context``. That pattern CANNOT be copied blindly for MBPP:

* MBPP has no ``context``/imports field to prepend, and 89/500 canonical
  solutions have lines BEFORE the first ``def`` (imports, helper ``def``s,
  and one ``class Node:`` block, row 356). Stripping to ``def`` would break
  those rows. So the preamble is kept, but ONLY lines that are real top-level
  code (``import`` / ``from ... import`` / ``class`` / ``def`` / ``@``,
  plus their indented continuations); prose lines are dropped, otherwise the
  candidate would be a SyntaxError.
* The scan keeps the target function plus any other real top-level code
  around it, and drops prose: a non-empty column-0 line that is not a code
  construct ends the current block. All 500 canonical solutions end with a
  ``return``; truncation is by indentation, not by searching for ``return``,
  so it also works for functions whose last statement is not a return.
* Stop words are the canonical MBPP ones (same list as ``mbpp.MBPP``),
  applied in the same order as raw MBPP (fence-strip, then
  ``_stop_at_stop_token``). Known quirk, inherited unchanged from raw MBPP:
  the ``"\\nclass"`` stop word cuts a ``class`` definition that follows
  another line, so a class-based solution only survives when the class is
  the first thing emitted — exactly the raw-MBPP behaviour, equal footing
  for baseline and trained. Row 356's canonical solution starts with
  ``class Node:`` at offset 0, so it survives; row 331's canonical solution
  (``from heapq import ...`` THEN ``class Node:``) is cut by it in BOTH raw
  and format mode — a 1-row (0.2%) harness ceiling, proven in CPU
  validation, not a defect of this task.
* Code AFTER the target function is kept when it is real top-level code
  (``import`` / ``from`` / ``class`` / ``def`` / ``@`` / module-level
  assignment) — row 212's canonical solution defines its helper
  ``binary_search`` AFTER the tested function, and rows 7/111/385/405 put
  module-level constants (``MAX = 3000``, ``NO_OF_CHARS = 256``,
  ``regex = ...``) BEFORE it. Dropping either would fail canonical
  solutions that raw MBPP passes. Prose lines are still dropped, and
  comment-only / blank lines never end a block (row 53's canonical body
  has a column-0 comment line followed by 1-space-indented code).

``test_setup_code``
------------------
Only 1/500 rows (idx 356) has a non-empty ``test_setup_code`` (it builds
``root``/``root1``/``root2`` trees from ``Node``). Raw MBPP scoring does NOT
prepend it either (``compute_code_eval`` executes ``candidate + test`` only),
and row 356's canonical solution defines ``class Node`` itself, so the setup
is redundant when the candidate is complete. This task keeps the canonical
behaviour (no setup prepended) so format-MBPP stays apples-to-apples with
raw MBPP. If a model emits only ``def get_height(...)`` without the class,
row 356 fails in BOTH raw and format mode — a model failure, not a harness
one.

Registration: ``create_all_tasks()`` returns
``{"instruct-mbpp-nocontext": InstructMBPPWithoutContext}``. This file is
the single home for the task: it lives in the Halo fork under
``competition/eval/`` and is copied into a fresh bigcode-evaluation-harness
checkout by ``competition/eval/run_mbpp.sh``, which registers it in
``tasks/__init__.py`` the same way the harness registers
``instruct_humaneval``. No bucket copy, no second injector.
"""

import re

from bigcode_eval.base import Task
from bigcode_eval.tasks.custom_metrics.code_eval import compute_code_eval

# test_list[0] is always "assert <func_name>(...) ..." (verified: 500/500).
_FUNC_RE = re.compile(r"assert\s+([A-Za-z_]\w*)\s*\(")

# Top-level code constructs kept before/after the target def. Anything else
# at column 0 (prose, "Here is ...", explanations) is dropped. Assignments
# are included: canonical solutions put module-level constants before the
# function (rows 7/111/385/405: MAX, NO_OF_CHARS, regex).
_PREAMBLE_START_RE = re.compile(
    r"(import\s|from\s+\S+\s+import\s|class\s|def\s|@|[A-Za-z_]\w*\s*(?::[^=\n]*)?=(?!=))"
)


def create_all_tasks():
    """Creates a dictionary of tasks."""
    return {
        "instruct-mbpp-nocontext": InstructMBPPWithoutContext,
    }


class InstructMBPPWithoutContext(Task):
    """MBPP as instruction-to-code: instruction only, model writes the full
    function. Scoring is canonical MBPP."""

    # Namespaced ID on purpose: the GPU launch scripts otherwise have to sed
    # upstream's bare "mbpp" into this (see eval-genonly-launch.sh). This
    # file needs no sed.
    DATASET_PATH = "google-research-datasets/mbpp"

    def __init__(self):
        super().__init__(
            # Same stop words as raw mbpp.MBPP — canonical, unchanged.
            stop_words=["\nclass", "\nassert", '\n"""', "\nprint", "\nif", "\n<|/", "\n```"],
            requires_execution=True,
        )

    def get_dataset(self):
        """Returns dataset for the task or an iterable of any object, that get_prompt can handle"""
        dataset = self.dataset["test"]
        # the wrong split of mbpp can be loaded with old datasets cache
        assert (
            len(dataset) == 500
        ), "please ensure you have the latest version of MBPP dataset, try deleting its old cache"
        return dataset

    def get_prompt(self, doc):
        """Builds the prompt for the LM to generate from.

        instruction = task description + first test example (which carries
        the expected function name). context is empty: the model writes the
        complete function, imports included.
        """
        instruction = f"{doc['text']}\n{doc['test_list'][0]}"
        return {"instruction": instruction, "context": ""}

    def get_reference(self, doc):
        """Builds the reference solution for the doc (sample from the test dataset)."""
        return "\n".join(doc["test_list"])

    def _function_name(self, idx):
        """Function name the tests call, parsed from test_list[0]."""
        doc = self.get_dataset()[idx]
        match = _FUNC_RE.search(doc["test_list"][0])
        return match.group(1) if match else None

    def postprocess_generation(self, generation, idx):
        """Defines the postprocessing for a LM generation.
        :param generation: str
            code generation from LM (prompt already stripped by
            _parse_instruction in instruction mode)
        :param idx: int
            index of doc in the dataset to which the generation belongs
        """
        # 1. Strip a leading markdown fence, like InstructHumanEvalWithoutContext.
        sep_index = generation.find("```")
        if sep_index != -1:
            rest = generation[sep_index + len("```"):]
            if rest.startswith("python"):
                generation = rest[len("python"):]
            else:
                generation = rest

        # 2. Canonical MBPP stop-word cut (same order as raw MBPP).
        generation = self._stop_at_stop_token(generation, self.stop_words)

        func_name = self._function_name(idx)
        if func_name is None:
            return generation.strip()

        lines = generation.split("\n")

        # 3. Locate the target function definition.
        def_re = re.compile(rf"def\s+{re.escape(func_name)}\s*\(")
        def_idx = None
        for i, line in enumerate(lines):
            if def_re.match(line):
                def_idx = i
                break
        if def_idx is None:
            # No function with the tested name: return the stopped generation
            # as-is (stripped). Scoring will fail it honestly with NameError;
            # inventing a def here could only manufacture a false pass.
            return generation.strip()

        # 4-5. Unified scan over all lines. A line is kept when it is:
        #   - blank or comment-only (harmless; a column-0 comment must NOT
        #     end the function — row 53's canonical body has one),
        #   - part of an open kept block (indented continuation, or a
        #     multi-line signature while paren_depth > 0),
        #   - a column-0 top-level code construct (import / from / class /
        #     def / decorator / module-level assignment), which opens a block.
        # Anything else at column 0 (prose) is dropped and closes the block.
        # The target def is one such construct, so helpers defined AFTER it
        # (row 212: binary_search) and constants defined BEFORE it (rows
        # 7/111/385/405) are both kept, while trailing prose/asserts/prints
        # are dropped (asserts/prints are already cut by the stop words).
        kept = []
        in_block = False
        paren_depth = 0
        seen_def = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                if in_block or not seen_def:
                    # blank/comment lines are kept once a block is open; a
                    # leading blank/comment before any code is harmless too
                    kept.append(line)
                continue
            if paren_depth > 0:
                kept.append(line)
                paren_depth += line.count("(") - line.count(")")
                continue
            if line[0] in " \t":
                if in_block:
                    kept.append(line)
                    paren_depth += line.count("(") - line.count(")")
                # stray indented line with no open block: dropped
                continue
            # column-0, non-empty, non-comment line
            if _PREAMBLE_START_RE.match(stripped):
                kept.append(line)
                in_block = True
                paren_depth += line.count("(") - line.count(")")
                if i == def_idx:
                    seen_def = True
                continue
            in_block = False  # prose line: dropped, and it closes the block

        out = "\n".join(kept)
        # A trailing fence that survived the stop-word cut ends the code.
        fence = out.find("```")
        if fence != -1:
            out = out[:fence]
        return out.strip()

    def process_results(self, generations, references):
        """Takes the list of LM generations and evaluates them against ground truth references,
        returning the metric for the generations.
        :param generations: list(list(str))
            list of lists containing generations
        :param references: list(str)
            list of str containing references
        """
        results, _ = compute_code_eval(
            references=references,
            predictions=generations,
        )
        return results
