/* Native byte-level BPE engine (my own implementation, written for the Halo
 * opt-gpt-oss track). Method note: the approach -- a C99 byte-level BPE bulk
 * encoder with a parity probe against the HF backend and a clean fallback --
 * follows the method published by Droptops / Manny
 * (github.com/Droptops/halo, branch opt-mistral, commit 1efd3e8d47aa), which
 * is named in `builds_on`. The code below is written from scratch: different
 * structure, different API, different lexer/parser. It is NOT a copy.
 *
 * Design: the engine holds a tokenizer's vocab + merges + added tokens,
 * parsed from tokenizer.json. Encoding is two-phase per text: (1) split on
 * added tokens (LeftmostLongest, literal), (2) pre-tokenize each span with a
 * hand-written scanner for the Split regex, then BPE-merge each pre-token
 * by merge rank. The engine is config-independent: it returns RAW ids
 * (no EOS, no truncation) and the Python caller applies the bake's
 * truncate/EOS/filter rules exactly as the stock path does, so a digest
 * match reduces to: C encode(text) == HF encode(text) per document.
 */
#ifndef HALO_NATIVE_BPE_COMMON_H
#define HALO_NATIVE_BPE_COMMON_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Unicode category codes (must match native_bpe_gen_tables.py). */
#define NB_CAT_OTHER 0
#define NB_CAT_LU 1
#define NB_CAT_LT 2
#define NB_CAT_LM 3
#define NB_CAT_LO 4
#define NB_CAT_LL 5
#define NB_CAT_M 6
#define NB_CAT_N 7
#define NB_CAT_WS 8

/* Lexer ids (same numbering as the proof's resolve_lexer_id). */
#define NB_LEXER_TEKKEN 1
#define NB_LEXER_O200K 2

/* ---- overflow-checked allocation: NULL on failure, never wraps. ---- */
static inline void *nb_malloc(size_t n) {
    return malloc(n ? n : 1);
}

static inline void *nb_calloc(size_t n, size_t sz) {
    if (sz != 0 && n > ((size_t)-1) / sz) return NULL;
    return calloc(n ? n : 1, sz ? sz : 1);
}

static inline void *nb_realloc(void *p, size_t n) {
    return realloc(p, n ? n : 1);
}

static inline int nb_mul_overflow(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > ((size_t)-1) / a) return 1;
    *out = a * b;
    return 0;
}

/* ---- FNV-1a 64-bit hash over bytes. ---- */
static inline uint64_t nb_fnv1a(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* ---- 64-bit mix (splitmix64 finalizer): avalanches every input bit
 * into the low bits, so a table index taken from the low bits depends
 * on the whole key. The old merge hash (key * FNV_PRIME) was broken:
 * (a<<32)*prime is a multiple of 2^32, so the index depended only on
 * the second symbol b -- every merge pair sharing b clustered in one
 * bucket and lookups degraded to O(n) (measured ~80x slower than the
 * reference engine). ---- */
static inline uint64_t nb_hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint64_t nb_merge_hash(int32_t a, int32_t b) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    return nb_hash_u64(key);
}

/* ---- GPT-2 byte-level alphabet (byte <-> unicode code point). ----
 * The 256 bytes map to code points as: printable ASCII 33..126 and
 * 161..172, 174..255 map to themselves; the remaining 68 bytes map to
 * code points 256..323 in order. Computed here (no hardcoded table). */
static inline void nb_byte_encoder(uint32_t enc[256]) {
    uint8_t used[256];
    memset(used, 0, sizeof(used));
    int n = 0;
    for (int b = 33; b <= 126; b++) { enc[b] = (uint32_t)b; used[b] = 1; }
    for (int b = 161; b <= 172; b++) { enc[b] = (uint32_t)b; used[b] = 1; }
    for (int b = 174; b <= 255; b++) { enc[b] = (uint32_t)b; used[b] = 1; }
    for (int b = 0; b < 256; b++) {
        if (!used[b]) { enc[b] = (uint32_t)(256 + n); n++; }
    }
}

/* Inverse: code point -> byte, or -1 if the code point is not in the
 * byte-level alphabet. Only code points < 324 can occur. */
static inline void nb_byte_decoder_init(int32_t inv[324]) {
    uint32_t enc[256];
    nb_byte_encoder(enc);
    for (int i = 0; i < 324; i++) inv[i] = -1;
    for (int b = 0; b < 256; b++) inv[enc[b]] = b;
}

/* ---- hash-table slots. ---- */
typedef struct {
    uint64_t hash;
    const uint8_t *key; /* points into the engine arena */
    uint32_t key_len;
    int32_t id;
    uint8_t used;
} NbVocabSlot;

typedef struct {
    uint64_t key; /* ((uint64_t)(uint32_t)a << 32) | (uint32_t)b */
    uint32_t rank;
    int32_t merged_id;
    uint8_t used;
} NbMergeSlot;

typedef struct {
    uint8_t *text; /* added-token literal bytes (UTF-8) */
    uint32_t len;
    int32_t id;
} NbAddedToken;

typedef struct NativeBpeEngine {
    NbVocabSlot *vocab;
    uint32_t vocab_cap; /* power of two */
    uint32_t vocab_size;
    NbMergeSlot *merges;
    uint32_t merges_cap; /* power of two */
    uint32_t merges_size;
    int32_t byte_id[256]; /* single-byte token id, or -1 */
    NbAddedToken *added;  /* sorted by length desc (longest first) */
    uint32_t added_count;
    uint32_t *added_order; /* indices into added[], sorted by (first byte, length desc) */
    uint32_t added_first_off[257]; /* offsets into added_order per first byte */
    int lexer_id;
    int ignore_merges;
    int32_t base_vocab_size;
    uint8_t *arena; /* all vocab key bytes + added token bytes */
    size_t arena_len;
    size_t arena_cap;
} NativeBpeEngine;

/* Vocab lookup by raw bytes; -1 when absent. */
static inline int32_t nb_vocab_lookup(const NativeBpeEngine *e, const uint8_t *key, uint32_t key_len) {
    if (e->vocab_cap == 0) return -1;
    uint64_t h = nb_fnv1a(key, key_len);
    uint32_t mask = e->vocab_cap - 1;
    uint32_t idx = (uint32_t)(h & mask);
    while (1) {
        const NbVocabSlot *s = &e->vocab[idx];
        if (!s->used) return -1;
        if (s->hash == h && s->key_len == key_len && memcmp(s->key, key, key_len) == 0)
            return s->id;
        idx = (idx + 1) & mask;
    }
}

/* Merge lookup by the two symbol ids; 1 when found (rank + merged id out). */
static inline int nb_merge_lookup(const NativeBpeEngine *e, int32_t a, int32_t b,
                                  uint32_t *rank_out, int32_t *merged_out) {
    if (e->merges_cap == 0) return 0;
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint64_t h = nb_merge_hash(a, b);
    uint32_t mask = e->merges_cap - 1;
    uint32_t idx = (uint32_t)(h & mask);
    while (1) {
        const NbMergeSlot *s = &e->merges[idx];
        if (!s->used) return 0;
        if (s->key == key) {
            *rank_out = s->rank;
            *merged_out = s->merged_id;
            return 1;
        }
        idx = (idx + 1) & mask;
    }
}

#endif /* HALO_NATIVE_BPE_COMMON_H */
