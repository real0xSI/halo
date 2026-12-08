"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
import logging
from collections.abc import Callable
from typing import Any

from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

logger = logging.getLogger(__name__)

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _finish_ids(ids: list[int], max_length: int, append_eos: bool, eos_id: int | None, truncate: bool) -> list[int]:
    """Truncate + append EOS, exactly as the stock row processor does. The
    native batch path shares this so the two encoders can only differ in
    how the raw ids are produced, never in the post-processing."""
    add_eos = append_eos and eos_id is not None
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    if truncate:
        cap = max_length - 1 if add_eos else max_length
        if len(ids) > cap:
            ids = ids[:cap]
    if add_eos:
        ids = ids + [eos_id]
    return ids


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    build_attention_mask: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it). ``build_attention_mask=False`` skips the all-ones mask: packed rows carry no mask
    (the packer drops it, no collator reads it, it is not in the digest), so building it is pure Arrow I/O overhead.
    The rejection row then carries ``input_ids`` alone, keeping the schema uniform."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            if build_attention_mask:
                return build_rejection_row()
            return {"input_ids": [0]}
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        ids = _finish_ids(ids, max_length, append_eos, eos_id, truncate)
        if build_attention_mask:
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return {"input_ids": ids}

    return process_row


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    build_attention_mask: bool = True,
    batch_encode: Callable[[list[str]], list[list[int]] | None] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Batched twin of :func:`build_text_row_processor` for a fused map+filter pass: it tokenizes one row at a time
    with the same single-row calls (so the ids are identical — no batch-tokenizer divergence) and drops invalid rows
    inline instead of emitting rejection rows for a later filter pass. The drop predicate is exactly the filter's
    (``is_valid_example`` with no mask to check): a non-string or empty text, or an empty id list. A batch that drops
    every row returns no rows for it; a first batch that is empty cannot infer features, so the caller must fail loud
    if the whole map keeps nothing.

    When ``batch_encode`` is given (a native bulk encoder), one call encodes the whole batch and the same
    truncate/EOS/filter logic is applied per row; the raw ids it returns must equal the HF single-row ids, which
    the wrapper proves with a parity probe before the map. A ``None`` result from it falls back to the per-row HF
    calls with a LOUD warning -- the output is unchanged, only slower."""
    row_processor = build_text_row_processor(
        tokenizer, max_length, text_field, append_eos, truncate, build_attention_mask
    )
    eos_id = tokenizer.eos_token_id

    def process_batch(batch: dict[str, Any]) -> dict[str, Any]:
        if batch_encode is not None:
            texts = batch[text_field]
            valid_texts = [t for t in texts if isinstance(t, str) and t]
            raw_lists = batch_encode(valid_texts) if valid_texts else []
            if raw_lists is not None and len(raw_lists) == len(valid_texts):
                out_ids: list[list[int]] = []
                out_mask: list[list[int]] = []
                for raw in raw_lists:
                    ids = _finish_ids(list(raw), max_length, append_eos, eos_id, truncate)
                    if not ids:
                        continue  # same predicate the filter applies (empty ids)
                    out_ids.append(ids)
                    if build_attention_mask:
                        out_mask.append([1] * len(ids))
                out: dict[str, Any] = {"input_ids": out_ids}
                if build_attention_mask:
                    out["attention_mask"] = out_mask
                return out
            logger.warning(
                "native BPE batch_encode failed for a batch of %d texts; falling back to per-row "
                "HF tokenization for this batch (output unchanged, slower)",
                len(valid_texts),
            )
        out_ids: list[list[int]] = []
        out_mask: list[list[int]] = []
        for text in batch[text_field]:
            if not isinstance(text, str) or not text:
                continue  # dropped inline; was the rejection row + filter pass
            row = row_processor({text_field: text})
            ids = row["input_ids"]
            if not ids:
                continue  # same predicate the filter applies (empty ids); unreachable for real text with EOS
            out_ids.append(ids)
            if build_attention_mask:
                out_mask.append(row["attention_mask"])
        out: dict[str, Any] = {"input_ids": out_ids}
        if build_attention_mask:
            out["attention_mask"] = out_mask
        return out

    return process_batch
