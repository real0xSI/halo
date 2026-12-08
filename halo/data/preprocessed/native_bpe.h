/* Public API of the native byte-level BPE engine (my own implementation).
 * Method note: see native_bpe_common.h -- the method follows the published
 * approach of Droptops / Manny, named in `builds_on`; this code is written
 * from scratch.
 *
 * The engine returns RAW token ids only (no EOS, no truncation). The Python
 * caller applies the bake's truncate/EOS/filter rules exactly as the stock
 * path does, so digest equality reduces to encoder equality.
 */
#ifndef HALO_NATIVE_BPE_H
#define HALO_NATIVE_BPE_H

#include "native_bpe_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Build an engine from a tokenizer.json buffer. lexer_id is NB_LEXER_TEKKEN
 * (1) or NB_LEXER_O200K (2). Returns NULL on any parse/validation failure
 * (the caller then falls back to the HF backend). */
NativeBpeEngine *native_bpe_create(const uint8_t *json, size_t json_len, int lexer_id);
void native_bpe_destroy(NativeBpeEngine *e);

/* Vocab sizes: base (vocab entries), total (base + added tokens that are
 * not already in vocab), added (added-token count). */
void native_bpe_vocab_counts(const NativeBpeEngine *e, int32_t *base_out,
                             int32_t *total_out, int32_t *added_out);

/* Encode one text (raw UTF-8 bytes). Returns the id count, or -1 on error
 * (invalid UTF-8, output buffer too small, internal error). The caller
 * falls back to the HF backend on -1. No EOS, no truncation. */
int32_t native_bpe_encode_one(const NativeBpeEngine *e, const uint8_t *text,
                              int32_t text_len, int32_t *out_ids, int32_t out_cap);

typedef struct {
    int32_t *ids;     /* flat output ids */
    int32_t *offsets; /* per-text start offset into ids */
    int32_t *lens;    /* per-text id count */
    int32_t total;
    int32_t n;
} NbBatchOut;

/* Encode a batch of texts. num_threads==1 runs inline; >1 uses pthreads
 * (one scratch buffer per thread). Returns NULL on any error. Free the
 * result with native_bpe_free_batch. */
NbBatchOut *native_bpe_encode_batch(const NativeBpeEngine *e, const uint8_t **texts,
                                    const int32_t *lens, int32_t n, int32_t num_threads);
void native_bpe_free_batch(NbBatchOut *out);

#ifdef __cplusplus
}
#endif

#endif /* HALO_NATIVE_BPE_H */
