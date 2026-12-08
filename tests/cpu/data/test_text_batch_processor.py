#!/usr/bin/env python3
"""The text row processor's mask knob (L2): packed rows skip the all-ones
``attention_mask`` the packer drops and the digest never sees; unpacked rows
keep it, and the rejection row stays schema-uniform either way."""

from datasets import Dataset

from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_row_processor

EOS = 200002


def make_tokenizer() -> "FakeTokenizer":
    """Deterministic stand-in: ids are the characters' codes, so the test
    needs no model download. A plain picklable class (not a MagicMock):
    ``Dataset.map`` fingerprints the processor with dill, and dill cannot
    pickle a MagicMock, so the map tests would fail on hashing instead of
    on the behaviour they pin."""
    return FakeTokenizer()


class FakeTokenizer:
    """Deterministic stand-in tokenizer: ids are the characters' codes."""

    eos_token_id = EOS

    def __call__(self, text, add_special_tokens=False, truncation=False):
        return {"input_ids": [ord(c) % 1000 + 10 for c in text]}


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


def test_text_batch_processor_drops_invalid_inline_and_keeps_order():
    """The fused map drops empty/non-string rows inline and keeps the rest in
    order, with ids identical to the per-row processor."""
    texts = ["hello world", "", "foo bar baz", None, "x" * 50, "  ", "last one"]
    ds = Dataset.from_dict({"id": list(range(len(texts))), "text": texts})
    batched = build_text_batch_processor(make_tokenizer(), 4096, build_attention_mask=False)
    out = ds.map(batched, batched=True, num_proc=1, remove_columns=["id", "text"])
    per_row = build_text_row_processor(make_tokenizer(), 4096, build_attention_mask=False)
    expected = [per_row({"text": t})["input_ids"] for t in texts if isinstance(t, str) and t]
    assert list(out["input_ids"]) == expected
    assert "attention_mask" not in out.column_names


def test_text_batch_processor_matches_per_row_map_plus_filter():
    """The fused map is exactly the old map+filter: same rows, same ids, same
    order — the filter's predicate is what the batch drops inline."""
    texts = ["hello world", "", "foo bar baz", None, "x" * 50, "  ", "last one"]
    ds = Dataset.from_dict({"id": list(range(len(texts))), "text": texts})
    per_row = build_text_row_processor(make_tokenizer(), 4096)
    old = ds.map(per_row, num_proc=1, remove_columns=["id", "text"])
    old_kept = old.filter(is_valid_example, num_proc=1)
    batched = build_text_batch_processor(make_tokenizer(), 4096)
    new = ds.map(batched, batched=True, num_proc=1, remove_columns=["id", "text"])
    assert list(new["input_ids"]) == list(old_kept["input_ids"])
    assert list(new["attention_mask"]) == list(old_kept["attention_mask"])


def test_text_batch_processor_all_invalid_first_batch_yields_nothing():
    """A first batch with nothing to keep yields an empty dataset — datasets
    does not raise here, so the caller's all-dropped raise in tokenize_dataset
    is the guard that fails loud."""
    ds = Dataset.from_dict({"id": [0, 1], "text": ["", None]})
    batched = build_text_batch_processor(make_tokenizer(), 4096, build_attention_mask=False)
    out = ds.map(batched, batched=True, num_proc=1, remove_columns=["id", "text"])
    assert len(out) == 0
