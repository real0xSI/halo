#!/usr/bin/env python3
"""The text row processor's mask knob (L2): packed rows skip the all-ones
``attention_mask`` the packer drops and the digest never sees; unpacked rows
keep it, and the rejection row stays schema-uniform either way."""

from unittest.mock import MagicMock

from halo.data.pipeline.text_rows import build_text_row_processor

EOS = 200002


def make_tokenizer() -> MagicMock:
    """Deterministic stand-in: ids are the characters' codes, so the test
    needs no model download."""
    tok = MagicMock()
    tok.eos_token_id = EOS
    tok.side_effect = lambda text, add_special_tokens=False, truncation=False: {
        "input_ids": [ord(c) % 1000 + 10 for c in text]
    }
    return tok


def test_text_row_processor_skips_mask_when_asked():
    """A packed row carries input_ids alone: no collator reads the mask, the
    packer drops it, and the digest never sees it."""
    processor = build_text_row_processor(make_tokenizer(), 4096, build_attention_mask=False)
    row = processor({"text": "hello"})
    assert set(row) == {"input_ids"}
    assert row["input_ids"][-1] == EOS


def test_text_row_processor_keeps_mask_by_default():
    """Unpacked rows are unchanged: the mask is there, all ones, same length
    as the ids."""
    processor = build_text_row_processor(make_tokenizer(), 4096)
    row = processor({"text": "hello"})
    assert set(row) == {"input_ids", "attention_mask"}
    assert row["attention_mask"] == [1] * len(row["input_ids"])


def test_text_rejection_row_stays_schema_uniform_without_mask():
    """Empty or non-string text is still the typed rejection row, now without
    the mask, so the packed column schema has no stray mask column."""
    processor = build_text_row_processor(make_tokenizer(), 4096, build_attention_mask=False)
    assert processor({"text": ""}) == {"input_ids": [0]}
    assert processor({"text": None}) == {"input_ids": [0]}


def test_text_rejection_row_keeps_mask_by_default():
    processor = build_text_row_processor(make_tokenizer(), 4096)
    assert processor({"text": ""}) == {"input_ids": [0], "attention_mask": [0]}
