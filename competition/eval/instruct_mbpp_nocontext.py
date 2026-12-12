"""Instruct-MBPP without context — format-correct MBPP for chat/SFT models.

Mirrors InstructHumanEvalWithoutContext for MBPP: the model gets only the
instruction (no docstring, signature or imports) and writes the complete
function itself. Prompt via _make_instruction_prompt {"instruction": ...,
"context": ""} with the same three Harmony --instruction_tokens as
HumanEval, so it matches the training render char-for-char. Scoring stays
canonical MBPP (get_reference joins test_list, process_results calls
compute_code_eval); only the prompt format changes — same 500 tasks/order.

instruction = doc["text"] + "\\n" + doc["test_list"][0]: the same information
as raw MBPP (description + first test, which carries the function name),
reframed as an instruction; without it the name is unknown -> NameError.

Postprocess differs from HumanEval: MBPP has no context/imports to prepend
and 89/500 canonical solutions have lines before the first def, so the
preamble is kept — but only real top-level code (import/from/class/def/@/
assignment + indented continuations); prose is dropped, else SyntaxError.
Code after the target is kept likewise (helper row 212, constants rows
7/111/385/405); blank/comment lines never end a block (row 53).

Stop words are canonical MBPP, same order as raw. Quirk inherited:
"\\nclass" cuts a class following another line, so a class solution survives
only when the class comes first — row 356 (class Node at offset 0) survives,
row 331 (import, then class) is cut in both raw and format mode: a 1-row
harness ceiling, not a defect. test_setup_code (only row 356) is not
prepended, matching raw MBPP. run_mbpp.sh copies this file into a fresh
harness checkout and registers it via create_all_tasks().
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
