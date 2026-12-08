"""Python wrapper for the native byte-level BPE engine (own implementation).

Method note: the approach -- a C99 byte-level BPE bulk encoder with a
parity probe against the HF backend and a clean fallback -- follows the
method published by Droptops / Manny (github.com/Droptops/halo, branch
opt-mistral, commit 1efd3e8d47aa), which is named in `builds_on`. The C
code and this wrapper are written from scratch.

Contract:
- The engine returns RAW token ids only (no EOS, no truncation). The bake
  applies its truncate/EOS/filter rules exactly as the stock path does, so
  a digest match reduces to: C encode(text) == HF encode(text) per doc.
- The wrapper FAILS LOUD: any refusal, compile failure, or probe mismatch
  logs a clear warning and returns None; the caller then uses the stock
  HF path. It never silently changes results.
- The C sources are compiled in the background (parallel with the
  tokenizer load) into an ephemeral TemporaryDirectory and unlinked
  after dlopen, so no kernel is compiled or loaded mid-run.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

logger = logging.getLogger(__name__)

LEXER_TEKKEN = 1
LEXER_O200K = 2

# Exact Split regexes (from the tokenizer files themselves). The C lexer
# implements exactly these two patterns; any other pattern is refused.
TEKKEN_REGEX = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
O200K_REGEX = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"

_REGEX_TO_LEXER = {TEKKEN_REGEX: LEXER_TEKKEN, O200K_REGEX: LEXER_O200K}

# Probe strings: cover the lexer corners (prefix, contractions, digit
# runs, symbol runs, whitespace lookahead, added tokens, Unicode).
PROBE_STRINGS = [
    "",
    " ",
    "hello world",
    "HELLO",
    "aB",
    "ABCdef",
    "don't",
    "I'll",
    "we're",
    "DON'T",
    "1234",
    "1234567",
    "hello <|endoftext|> world",
    "<|endoftext|>",
    "<s>",
    "a\n\nb",
    "a \n b",
    "   ",
    "  leading and trailing  ",
    "café",
    "日本語",
    "🎉🎊",
    "a/b/c",
    "http://example.com/path?q=1&r=2",
    "  ",
    "a  b",
    "word.",
    "!!!",
    "C++",
]

_C_DIR = Path(__file__).resolve().parent
_C_SOURCES = ["native_bpe_json.c", "native_bpe_encode.c"]

# ----------------------------------------------------------------------
# Eligibility (hard gates H1-H7; any fail -> refuse, use the HF path).
# ----------------------------------------------------------------------


def resolve_lexer_id(pre_tokenizer) -> int | None:
    """Lexer id for a pre_tokenizer spec, or None when unsupported.

    Own implementation of the same structure the published method uses:
    a Sequence of exactly [Split (Isolated), ByteLevel], with the Split
    pattern exactly one of the two regexes the C lexer implements.
    """
    if not isinstance(pre_tokenizer, dict):
        return None
    if pre_tokenizer.get("type") != "Sequence":
        return None
    steps = pre_tokenizer.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2:
        return None
    split_spec, byte_spec = steps
    if (
        not isinstance(split_spec, dict)
        or split_spec.get("type") != "Split"
        or split_spec.get("behavior") != "Isolated"
        or split_spec.get("invert", False)
    ):
        return None
    if (
        not isinstance(byte_spec, dict)
        or byte_spec.get("type") != "ByteLevel"
        or byte_spec.get("add_prefix_space", False)
        or byte_spec.get("use_regex", True)
    ):
        return None
    pattern = split_spec.get("pattern")
    if not isinstance(pattern, dict):
        return None
    regex = pattern.get("Regex")
    if not isinstance(regex, str):
        return None
    return _REGEX_TO_LEXER.get(regex)


def check_eligibility(tokenizer_bytes: bytes) -> dict:
    """Run hard gates H1-H7 over a tokenizer.json buffer.

    Returns {"ok": bool, "lexer_id": int|None, "reasons": [str]}. Only
    the header fields are read (by targeted search + raw_decode); the
    vocab/merges themselves are never parsed in Python -- the C engine
    reads them. The header slice ends before '"vocab"', so the model
    object's scalar fields are extracted one by one from the model
    region instead of decoding the (truncated) model object.
    """
    reasons: list[str] = []
    vocab_pos = tokenizer_bytes.find(b'"vocab"')
    if vocab_pos <= 0:
        return {"ok": False, "lexer_id": None, "reasons": ["no vocab marker in tokenizer.json"]}
    head = tokenizer_bytes[:vocab_pos].decode("utf-8", "replace")

    def _field(text: str, name: str):
        marker = f'"{name}":'
        pos = text.find(marker)
        if pos < 0:
            return None
        try:
            val, _ = json.JSONDecoder().raw_decode(text[pos + len(marker):].lstrip())
            return val
        except json.JSONDecodeError:
            return None

    # Top-level fields (complete in the header slice).
    normalizer = _field(head, "normalizer")
    pre_tokenizer = _field(head, "pre_tokenizer")
    added = _field(head, "added_tokens")

    # Model scalar fields (inside the model region, before "vocab").
    model_pos = head.find('"model":')
    model_region = head[model_pos:] if model_pos >= 0 else ""
    model_type = _field(model_region, "type")
    ignore_merges = _field(model_region, "ignore_merges")
    byte_fallback = _field(model_region, "byte_fallback")
    dropout = _field(model_region, "dropout")
    prefix = _field(model_region, "continuing_subword_prefix")
    suffix = _field(model_region, "end_of_word_suffix")

    if model_type != "BPE":
        reasons.append("H1: model.type is not BPE")
    if byte_fallback:
        reasons.append("H2: byte_fallback is true")
    if dropout is not None:
        reasons.append("H3: dropout is set")
    if prefix not in (None, ""):
        reasons.append(f"H4: continuing_subword_prefix={prefix!r}")
    if suffix not in (None, ""):
        reasons.append(f"H4: end_of_word_suffix={suffix!r}")
    if normalizer is not None:
        reasons.append(f"H5: normalizer is {normalizer!r}")
    lexer_id = resolve_lexer_id(pre_tokenizer)
    if lexer_id is None:
        reasons.append("H6: pre_tokenizer Split regex not supported")
    if not isinstance(added, list):
        reasons.append("H7: added_tokens is not a list")
    else:
        for e in added:
            if not isinstance(e, dict):
                reasons.append("H7: added_tokens entry is not an object")
                break
            if not str(e.get("content", "")):
                reasons.append(f"H7: added token {e.get('id')} has empty content")
                break
            if e.get("normalized", False):
                reasons.append(f"H7: added token {e.get('id')} has normalized=true")
                break
    return {"ok": not reasons, "lexer_id": lexer_id, "reasons": reasons}


# ----------------------------------------------------------------------
# Compile (background, ephemeral).
# ----------------------------------------------------------------------

_compile_lock = threading.Lock()
_compile_future: Future | None = None
_compile_tmpdir: tempfile.TemporaryDirectory | None = None


def _compile_so() -> str:
    """Compile the C sources into an ephemeral .so; return its path."""
    global _compile_tmpdir
    tmpdir = tempfile.TemporaryDirectory(prefix="native_bpe_")
    _compile_tmpdir = tmpdir  # keep alive for the process lifetime
    so_path = os.path.join(tmpdir.name, "libnative_bpe.so")
    cmd = [
        "gcc",
        "-O2",
        "-march=native",
        "-fPIC",
        "-shared",
        "-o",
        so_path,
        *[str(_C_DIR / src) for src in _C_SOURCES],
        "-lpthread",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"native BPE compile failed: {proc.stderr[:2000]}")
    return so_path


def start_native_compile() -> Future:
    """Start the background compile (idempotent); returns a Future[str]."""
    global _compile_future
    with _compile_lock:
        if _compile_future is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="native-bpe-compile")
            _compile_future = executor.submit(_compile_so)
        return _compile_future


class _NbBatchOut(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.POINTER(ctypes.c_int32)),
        ("offsets", ctypes.POINTER(ctypes.c_int32)),
        ("lens", ctypes.POINTER(ctypes.c_int32)),
        ("total", ctypes.c_int32),
        ("n", ctypes.c_int32),
    ]


def _load_lib(so_path: str):
    lib = ctypes.CDLL(so_path)
    lib.native_bpe_create.restype = ctypes.c_void_p
    lib.native_bpe_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
    lib.native_bpe_destroy.restype = None
    lib.native_bpe_destroy.argtypes = [ctypes.c_void_p]
    lib.native_bpe_encode_one.restype = ctypes.c_int32
    lib.native_bpe_encode_one.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    ]
    lib.native_bpe_encode_batch.restype = ctypes.c_void_p
    lib.native_bpe_encode_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.native_bpe_free_batch.restype = None
    lib.native_bpe_free_batch.argtypes = [ctypes.c_void_p]
    return lib


# ----------------------------------------------------------------------
# Engine handle.
# ----------------------------------------------------------------------


class NativeBpe:
    """A native BPE engine for one tokenizer, or None when refused.

    Use try_create(); it returns None (with a LOUD warning) on any
    refusal, compile failure, or probe mismatch. The caller then uses
    the stock HF path -- results never change silently.
    """

    def __init__(self, lib, engine, lexer_id: int):
        self._lib = lib
        self._engine = engine
        self.lexer_id = lexer_id
        self._closed = False

    @classmethod
    def try_create(cls, tokenizer_bytes: bytes, hf_tokenizer, sample_texts=None,
                   compile_timeout: float = 300.0):
        """Build + probe an engine; return None on any refusal/failure."""
        elig = check_eligibility(tokenizer_bytes)
        if not elig["ok"]:
            logger.warning(
                "native BPE REFUSED (eligibility): %s -- falling back to HF tokenizer",
                "; ".join(elig["reasons"]),
            )
            return None
        lexer_id = elig["lexer_id"]
        try:
            so_path = start_native_compile().result(timeout=compile_timeout)
        except Exception as exc:
            logger.warning("native BPE REFUSED (compile failed: %s) -- falling back to HF tokenizer", exc)
            return None
        try:
            lib = _load_lib(so_path)
            engine = lib.native_bpe_create(tokenizer_bytes, len(tokenizer_bytes), lexer_id)
        except Exception as exc:
            logger.warning("native BPE REFUSED (load failed: %s) -- falling back to HF tokenizer", exc)
            return None
        if not engine:
            logger.warning("native BPE REFUSED (engine create failed) -- falling back to HF tokenizer")
            return None
        handle = cls(lib, engine, lexer_id)
        probes = list(PROBE_STRINGS)
        if sample_texts:
            probes.extend(sample_texts[:32])
        for text in probes:
            want = hf_tokenizer.encode(text, add_special_tokens=False)
            if isinstance(want, list):
                want_ids = want
            else:
                want_ids = want.ids
            got = handle.encode_one(text)
            if got is None or got != list(want_ids):
                logger.warning(
                    "native BPE REFUSED (parity probe mismatch on %r) -- falling back to HF tokenizer",
                    text[:80],
                )
                handle.close()
                return None
        logger.info("native BPE engine ready (lexer %s, %d probe strings matched)", lexer_id, len(probes))
        return handle

    def encode_one(self, text: str) -> list[int] | None:
        if self._closed:
            return None
        raw = text.encode("utf-8")
        cap = max(len(raw) + 16, 16)
        out = (ctypes.c_int32 * cap)()
        n = self._lib.native_bpe_encode_one(self._engine, raw, len(raw), out, cap)
        if n < 0:
            return None
        return list(out[:n])

    def encode_batch(self, texts, num_threads: int = 1) -> list[list[int]] | None:
        """Encode a batch; None on any failure (caller falls back to HF)."""
        if self._closed or not texts:
            return [] if not texts else None
        bufs = [t.encode("utf-8") for t in texts]
        n = len(bufs)
        arr = (ctypes.c_char_p * n)(*bufs)
        lens = (ctypes.c_int32 * n)(*[len(b) for b in bufs])
        ptr = self._lib.native_bpe_encode_batch(self._engine, arr, lens, n, max(1, num_threads))
        if not ptr:
            return None
        try:
            out = ctypes.cast(ptr, ctypes.POINTER(_NbBatchOut)).contents
            return [list(out.ids[out.offsets[k]: out.offsets[k] + out.lens[k]]) for k in range(n)]
        finally:
            self._lib.native_bpe_free_batch(ptr)

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._lib.native_bpe_destroy(self._engine)
            except Exception:
                pass

    def __del__(self):
        self.close()
