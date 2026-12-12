# Skip the mask, fuse the filter: Mistral Small 4 data processing 2.80x faster on CPU

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: nebius
- Team lead: @real0xSI
- Branch of the public fork that holds the final code: opt-mistral
- Base commit: 70cd62be9e925056afac9b8fa005bb72573079f8 (upstream competition tip; ancestor of branch `work` be88c2f9 and of this branch)

## What changed and why

Two changes to Halo's text data-preparation path, both in the code the
`mistral-small-4-data-processing-cpu16` reference row measures (whole 100k-row
FineWeb-Edu sample, text mode, packing BFD, 16 pinned CPUs). This is the
same L2+L3 recipe proven on gpt-oss in Gate 3 (2.235x), transferred
unchanged — the code is tokenizer-agnostic (per-row tokenizer calls plus
an EOS append; nothing gpt-oss-specific):

- **L2 — skip `attention_mask` in the packed text map** (`halo/data/pipeline/text_rows.py`, `halo/data/preprocessed/tokenization.py`): packed text rows no longer build an `attention_mask` column. The packer drops it and the packed collator rebuilds it, so it was pure work. Non-packed text still builds a mask; rejection rows stay mask-free so the schema is uniform.
- **L3 — fuse the filter into the map** (same files): the rejected-row filter (`is_valid_example`: non-string / empty / empty ids) now runs inline in the batched tokenize map and drops invalid rows there, so the separate filter pass over the tokenized table disappears. Guard for all-dropped batches and `report_rejected_rows` are kept with the same meaning as before.

The tokenize step itself is unchanged (per-row tokenizer, no batch
tokenizer), so the output is the same data, not a different computation.
Only the tokenizer files are read for this row — the 119B model weights
are never downloaded.

## Result

Reference row `mistral-small-4-data-processing-cpu16`, H200 (HF Jobs, GPU idle —
the row is CPU-only), 3 interleaved repeats per side plus one discarded
warm-up launch per side. Medians; the kit's own `compare.py report`:

| Side | Repeats (rows/s) | Median | Median seconds/launch |
|---|---|---|---|
| Base (`work` be88c2f9) | 1,703.72 / 3,759.12 / 1,719.39 | **1,719.4** | 81.8 |
| Head (`opt-mistral` 1b2e9a13) | 4,812.32 / 4,825.56 / 4,351.99 | **4,812.3** | 43.5 |

**Gain 2.799 (+179.9%)**, outside noise by the kit's rule. All checks pass
on every repeat: `inputs`, `batch_digests`, `cold_launches`,
`whole_launch`. Warm-ups: base 1,787.66 rows/s, head 5,121.11 rows/s
(discarded, not counted).

Output identical on all 8 launches: **22,345 packed rows /
91,192,682 tokens**, columns `[input_ids, seq_lengths]`, batch digest
`d3ff5e01…` (full: `d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae`)
— the same digest as the unoptimized baseline. The head saves a median
37.4 s in the clock and 38.3 s from launch to exit per launch.

Bake-stage medians (seconds): load 3.8 → 3.0, map 16.8 → 16.3, filter
4.5 → gone, packing 30.4 → 1.0, write 1.7 → 0.5. (Stage medians are
descriptive; the judged number is the rate above.)

## How to reproduce

```bash
python3 scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16 --root bench --out bench/measure
```

One command, from a clean checkout of this branch. It fetches the public
FineWeb-Edu sample and the public Mistral Small 4 tokenizer from the Hub
(revision `a11f36be`), then measures the whole sample. About 3 minutes on
H200. Run it on the base commit and on this branch to reproduce the
comparison; the base side is branch `work` be88c2f9, whose bake code
(`halo/data`, `scripts/benchmarks`, `scripts/before_training`) is
byte-identical to upstream `70cd62be`.

## What it builds on

- `whitecircle/halo` 1.3.0 (framework)
- `mistralai/Mistral-Small-4-119B-2603` (tokenizer only for this row, revision `a11f36be`)
- `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, file `sample/10BT/000_00000.parquet`, first 100,000 rows
- Writeup: https://huggingface.co/spaces/real0xSI/halo-opt-mistral-writeup

## Limits

CPU data-processing row only (whole 100k-row sample, max_length 4096,
packing BFD, 16 pinned CPUs); the tokenization row, SFT step-time, and
other models/GPU types were not measured. Single H200 machine type.

Base-side variance is large and reported honestly: base repeats span
1,704–3,759 rows/s; base-2 was the fast outlier (packing 0.98 s vs
30.36–31.96 s in base-1/base-3), while the head's packing stayed
0.97–2.12 s in all three measured launches. The 2.80x is a median over 3
repeats per side, not a single-launch number. The packing-stage variance
on the base side is not fully explained: the smaller Arrow table without
the mask column is the likely mechanism for the head's stable packing,
not a proven one.

Note the kit's own baseline for this row (4,996 rows/s) sits above the
measured base median — the kit number is a single earlier run, not an
interleaved comparison; the 2.799 gain is base-vs-head measured in the
same run.

## Best use of Token Factory and Tavily

We used the two partner tools in separate, auditable roles: Nebius Token Factory as
an independent LLM judge over model generations, and Tavily for grounding that
judging workflow in retrieved real-world facts instead of the models' own memory.
`partner_tracks: [nebius]` (Tavily has no separate enum value).

**Nebius Token Factory.** On 2026-12-08 we ran `openai/gpt-oss-120b` on Token Factory
as a blind code judge (JSON score/verdict/reason against hidden tests). On five
HumanEval-style problems with one correct and one subtly buggy candidate each, the
judge discriminated perfectly: 5/5 correct candidates 10/10 PASS, 5/5 buggy
candidates FAIL (scores 0, 8, 0, 7, 0), every planted bug named. Re-run unchanged on
10 real checkpoint-257 HumanEval generations, it agreed with executed test ground
truth 9/10 (9/9 on items that produced a verdict; one item exhausted its 512-token
budget with no verdict).

**Tavily.** On 2026-12-12 we ran six Tavily searches and one extract (two URLs)
through the Tavily API, spending roughly seven credits from our Researcher-plan
allowance (usage read live before the run: 32 of 1,000 credits). We used Tavily for
three concrete things:

1. **Verifying the track itself.** Extracting the official competition page
   (whitecircle.com/halo/competition.md) confirmed the intended split of labour:
   Token Factory for generating synthetic training data with open models, Tavily
   credits for web search and scraping for agents. Our workflow follows that split.
2. **Grounding the synthetic-data/judging method.** Tavily retrieval on synthetic-data
   practice supported the pipeline shape we used — anchor on a small high-quality
   real seed, expand with a teacher model, filter with a judge/rubric — rather than
   generating unfiltered synthetic data and trusting it.
3. **Building a grounded judge prompt set.** From the retrieved sources we built six
   factual prompts whose expected answers are copied from the retrieved snippets,
   each with its source URL (official Nobel Prize and Halo pages, Mistral AI
   reference facts, an AWS inference-optimization report, and one clearly-labelled
   third-party model-spec item). The set is designed to be run identically on the
   base and tuned models and scored by the Nebius judge, so factual grounding is
   checked against retrieved evidence, not against another model's recollection.

To be precise about scope: Tavily did not train the model and does not change the
opt-mistral optimization result. Its contribution is verification and grounding —
the facts our judging relies on are retrieved, sourced, and reproducible, and the
raw Tavily responses (queries, timestamps, request IDs, result URLs) are kept with
our submission evidence.

**Synthetic data with Token Factory + Tavily (2026-12-12).** The track is "Best use
of Token Factory and Tavily", so we also ran the data-generation side: a Tavily web
search on BPE merge-rank mechanics (5 results) grounded the prompt, and Nebius Token
Factory (`openai/gpt-oss-120b`, 6,035 tokens) generated 8 synthetic SFT items on BPE
mechanics (instruction + solution + 3 assert tests each). All 8 passed local
execution validation (24/24 tests). Small evidence set, not training data used for
this submission. `partner_tracks: [nebius]` (Tavily has no separate enum value).

**Mistral.** Mistral sponsor credits ($100 API + 2 months Pro) were redeemed and used
through the Mistral API on 2026-12-12: Codestral-2508 served as an independent code
judge over 10 candidates (5 correct, 5 buggy), matching ground truth 10/10, and
generated 4 synthetic Python SFT pairs, all 4 executing cleanly. This complements
the Nebius judge and Tavily grounded prompts already reported for this track; it is
verification/data-generation evidence, not a training run, and ft-mistral remains a
no-go.

## Acknowledgment

- Rules read and accepted by: @real0xSI, 2026-12-03
