#!/usr/bin/env python3
"""The native BPE bulk encoder's hook: eligibility gates, the batched
processor's native branch, and the loud fallback to the per-row HF calls.

The real-engine parity (C encoder vs the HF backend on 2,000 real
documents, both tokenizers) is proven by the standalone script in
``cat1-gate7/impl/test_parity_standalone.py``; these CPU tests pin the
wiring that must hold for the parity to reach the bake: the gates accept
exactly the two supported lexers, the native branch applies the same
truncate/EOS/drop logic as the per-row path, and any native failure
falls back to the per-row calls with the output unchanged.
"""

import json

from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed.native_bpe import (
    O200K_REGEX,
    TEKKEN_REGEX,
    check_eligibility,
    resolve_lexer_id,
)

EOS = 200002


class FakeTokenizer:
    """Deterministic stand-in: ids are the characters' codes, so the test
    needs no model download. A plain picklable class (not a MagicMock):
    ``Dataset.map`` fingerprints the processor with dill, and dill cannot
    pickle a MagicMock."""

    eos_token_id = EOS

    def __call__(self, text, add_special_tokens=False, truncation=False):
        return {"input_ids": [ord(c) % 1000 + 10 for c in text]}


def make_tokenizer() -> FakeTokenizer:
    return FakeTokenizer()


def _pre_tokenizer(regex: str) -> dict:
    return {
        "type": "Sequence",
        "pretokenizers": [
            {"type": "Split", "behavior": "Isolated", "invert": False, "pattern": {"Regex": regex}},
            {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
        ],
    }


def _tok_json(**model_overrides) -> bytes:
    # The tokenizers library serializes the model object in a fixed
    # order: type, flags, affixes, vocab, merges. Affix overrides are
    # placed before vocab to match that order (the eligibility check
    # reads the header slice that ends at "vocab").
    model: dict = {
        "type": "BPE",
        "ignore_merges": True,
        "byte_fallback": False,
        "dropout": None,
    }
    for affix in ("continuing_subword_prefix", "end_of_word_suffix"):
        if affix in model_overrides:
            model[affix] = model_overrides.pop(affix)
    model["vocab"] = {}
    model["merges"] = []
    model.update(model_overrides)
    doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 0,
                "content": "<s>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        ],
        "normalizer": None,
        "pre_tokenizer": _pre_tokenizer(O200K_REGEX),
        "post_processor": None,
        "decoder": None,
        "model": model,
    }
    return json.dumps(doc).encode()


def test_resolve_lexer_id_accepts_tekken_and_o200k():
    assert resolve_lexer_id(_pre_tokenizer(TEKKEN_REGEX)) == 1
    assert resolve_lexer_id(_pre_tokenizer(O200K_REGEX)) == 2


def test_resolve_lexer_id_refuses_unknown_regex_and_shapes():
    assert resolve_lexer_id(_pre_tokenizer("a+")) is None
    assert resolve_lexer_id({"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}) is None
    assert resolve_lexer_id(None) is None
    assert resolve_lexer_id({"type": "Sequence", "pretokenizers": []}) is None


def test_check_eligibility_accepts_supported_tokenizer():
    result = check_eligibility(_tok_json())
    assert result["ok"] is True
    assert result["lexer_id"] == 2
    assert result["reasons"] == []


def test_check_eligibility_refuses_each_hard_gate():
    assert check_eligibility(_tok_json(type="Unigram"))["ok"] is False
    assert check_eligibility(_tok_json(byte_fallback=True))["ok"] is False
    assert check_eligibility(_tok_json(dropout=0.1))["ok"] is False
    assert check_eligibility(_tok_json(continuing_subword_prefix="##"))["ok"] is False
    bad_normalizer = json.loads(_tok_json())
    bad_normalizer["normalizer"] = {"type": "Lowercase"}
    assert check_eligibility(json.dumps(bad_normalizer).encode())["ok"] is False
    bad_added = json.loads(_tok_json())
    bad_added["added_tokens"] = [
        {"id": 0, "content": "", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False}
    ]
    assert check_eligibility(json.dumps(bad_added).encode())["ok"] is False
    bad_added["added_tokens"] = [
        {"id": 0, "content": "<x>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True}
    ]
    assert check_eligibility(json.dumps(bad_added).encode())["ok"] is False


def _fake_batch_encode(texts):
    """A stand-in native encoder: the same raw ids the mock tokenizer
    would produce per row, so the two paths must agree exactly."""
    return [[ord(c) % 1000 + 10 for c in t] for t in texts]


def test_batch_processor_native_branch_matches_row_processor():
    """The native branch applies the same truncate/EOS/drop logic: its
    output equals the per-row processor's on the same batch."""
    batch = {"text": ["hello", "", "world!", None, "a" * 5000]}
    native = build_text_batch_processor(make_tokenizer(), 4096, batch_encode=_fake_batch_encode)
    stock = build_text_batch_processor(make_tokenizer(), 4096)
    assert native(batch) == stock(batch)


def test_batch_processor_native_branch_is_actually_used():
    """A batch_encode that returns distinct ids shows up in the output
    (with EOS appended), proving the native branch is taken, not the
    per-row calls."""
    processor = build_text_batch_processor(make_tokenizer(), 4096, batch_encode=lambda texts: [[999]] * len(texts))
    out = processor({"text": ["hello", "world"]})
    assert out["input_ids"] == [[999, EOS], [999, EOS]]


def test_batch_processor_falls_back_when_batch_encode_fails():
    """A None result from batch_encode falls back to the per-row HF calls:
    the output is unchanged, only slower."""
    batch = {"text": ["hello", "", "world!"]}
    failing = build_text_batch_processor(make_tokenizer(), 4096, batch_encode=lambda texts: None)
    stock = build_text_batch_processor(make_tokenizer(), 4096)
    assert failing(batch) == stock(batch)


def test_batch_processor_falls_back_when_batch_encode_short():
    """A batch_encode result of the wrong length is a failure too: fall
    back rather than misaligning rows."""
    batch = {"text": ["hello", "world"]}
    short = build_text_batch_processor(make_tokenizer(), 4096, batch_encode=lambda texts: [[1]])
    stock = build_text_batch_processor(make_tokenizer(), 4096)
    assert short(batch) == stock(batch)


def test_batch_processor_native_branch_truncates_before_eos():
    """Long docs are truncated to max_length - 1 before EOS is appended,
    exactly as the per-row path does."""
    long_text = "x" * 5000
    native = build_text_batch_processor(make_tokenizer(), 16, batch_encode=_fake_batch_encode)
    stock = build_text_batch_processor(make_tokenizer(), 16)
    assert native({"text": [long_text]}) == stock({"text": [long_text]})
    assert len(native({"text": [long_text]})["input_ids"][0]) == 16
