# Native byte-level BPE in C99: gpt-oss-20b data processing 4.28x faster on CPU

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gpt-oss-20b-data-processing-cpu16
- Best-use tracks: firecrawl
- Team lead: @real0xSI
- Branch of the public fork that holds the final code: opt-cpu
- Base commit: 70cd62be9e925056afac9b8fa005bb72573079f8 (upstream competition tip; ancestor of branch `work` be88c2f9 and of this branch)

## What changed and why

A from-scratch C99 byte-level BPE bulk encoder replaces the per-row HF tokenizer calls in Halo's text data-preparation path, on top of the Gate 3 L2+L3 changes — all in the code the `gpt-oss-20b-data-processing-cpu16` reference row measures (whole 100k-row FineWeb-Edu sample, text mode, packing BFD, 16 pinned CPUs):

- **Native BPE engine** (`halo/data/preprocessed/native_bpe*.c/h/py`, new files): a hand-written Split-regex lexer for the O200K pre-tokenizer, a minimal JSON parser for `tokenizer.json` (vocab + merges + added tokens), and a merge-rank BPE loop. It returns RAW ids only; the Python caller applies the bake's truncate/EOS/filter rules exactly as the stock path does, so the output is the same data, not a different computation. Eligibility gates refuse any tokenizer the engine does not support (non-BPE, byte_fallback, dropout, affixes, non-None normalizer, unknown Split regex, non-simple added tokens), a parity probe against the HF backend runs before touching data, and any refusal or failure falls back to the stock HF path with a loud warning — never silently. The C code compiles in the background at tokenizer load, never mid-run. No Parquet decoder (stock load) and no hardening in this reduced reimplementation.
- **L2 — skip `attention_mask` in the packed text map** (`halo/data/pipeline/text_rows.py`, `halo/data/preprocessed/tokenization.py`): packed text rows no longer build an `attention_mask` column. The packer drops it and the packed collator rebuilds it, so it was pure work. Non-packed text still builds a mask; rejection rows stay mask-free so the schema is uniform.
- **L3 — fuse the filter into the map** (same files): the rejected-row filter (`is_valid_example`: non-string / empty / empty ids) now runs inline in the batched tokenize map and drops invalid rows there, so the separate filter pass over the tokenized table disappears. Guard for all-dropped batches and `report_rejected_rows` are kept with the same meaning as before.

The method follows the C99 hot-path approach published by Droptops/Manny for opt-mistral (named in `builds_on`); the code here is written from scratch, not copied, and the track is different (Manny does not enter opt-gpt-oss).

A real performance bug was found and fixed during this work: the first merge-table hash indexed only on the second symbol of each pair, so lookups degraded to O(n) and the engine ran 80x slower than the reference (first pilot: 706 rows/s, slower than the stock path). The splitmix64 fix made it 43x faster (second pilot: 12,350 rows/s).

## Result

Reference row `gpt-oss-20b-data-processing-cpu16`, H200 (HF Jobs, GPU idle — the row is CPU-only), 3 interleaved repeats per side plus one discarded warm-up launch per side. Medians; the kit's own `compare.py report`:

| Side | Repeats (rows/s) | Median | Median seconds/launch |
|---|---|---|---|
| Base (`work` be88c2f9) | 2,354.77 / 2,716.65 / 2,727.47 | **2,716.7** | 59.4 |
| Head (`opt-cpu`) | 11,622.50 / 10,476.69 / 12,919.90 | **11,622.5** | 28.0 |

**Gain 4.278 (+327.8%)**, outside noise by the kit's rule. All checks pass on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`. Warm-ups: base 1,583.88 rows/s, head 11,560.69 rows/s (discarded, not counted).

Output identical on all 8 launches (plus 2 pilot launches): **21,652 packed rows / 88,351,955 tokens**, columns `[input_ids, seq_lengths]`, batch digest `aeed7cb1…` (full: `aeed7cb143e29f471ef3492b9010e191226e37217f7b7a1b68e18ee13740e306`) — the same digest as the unoptimized baseline. The head saves a median 28.2 s in the clock and 31.4 s from launch to exit per launch.

Bake-stage medians (seconds): load 3.8 → 3.1, map 20.5 → 4.3, filter 4.3 → gone, packing 7.1 → 0.7, write 0.7 → 0.5. (Stage medians are descriptive; the judged number is the rate above.)

Correctness was proven before the full measure: the C encoder matches the HF backend on all 100,000 sample documents (0 mismatch), and a local bake of the native path equals a local bake of the stock path. One honest caveat: a local bake (native or stock) gives a different digest than HF for the same code, data, and tokenizer — an environment difference in the local VM, not a code bug — so the HF pilot + full measure are the validation that counts here, and both confirm the digest on HF.

## How to reproduce

```bash
python3 scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16 --root bench --out bench/measure
```

One command, from a clean checkout of this branch. It fetches the public FineWeb-Edu sample and the public gpt-oss-20b tokenizer from the Hub, then measures the whole sample. About 3 minutes on H200. Run it on the base commit and on this branch to reproduce the comparison; the base side is branch `work` be88c2f9, whose bake code (`halo/data`, `scripts/benchmarks`, `scripts/before_training`) is byte-identical to upstream `70cd62be`.

## What it builds on

- `whitecircle/halo` 1.3.0 (framework)
- `openai/gpt-oss-20b` (model + tokenizer, revision `6cee5e81e`)
- `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, file `sample/10BT/000_00000.parquet`, first 100,000 rows
- C99 hot-path method: Droptops/Manny, `github.com/Droptops/halo` branch `opt-mistral`, commit `1efd3e8d47aa` (method only; code reimplemented from scratch, different track)
- Writeup: https://huggingface.co/spaces/real0xSI/halo-opt-writeup

## Limits

CPU data-processing row only (whole 100k-row sample, max_length 4096, packing BFD, 16 pinned CPUs); the tokenization row, SFT step-time, and other models/GPU types were not measured. Single H200 machine type.

The 4.28x is a median over 3 repeats per side, not a single-launch number (base 2,355–2,727 rows/s, head 10,477–12,920 rows/s). The native engine covers the O200K and TEKKEN lexers only; other tokenizers fall back to the stock HF path with a loud warning. No Parquet decoder (stock load) and no hardening in this reduced reimplementation.

## Acknowledgment

- Rules read and accepted by: @real0xSI, 2026-12-03
