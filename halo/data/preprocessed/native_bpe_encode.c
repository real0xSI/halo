/* Native byte-level BPE encoder (my own implementation, written for the
 * Halo opt-gpt-oss track). Method note: see native_bpe_common.h -- the
 * method follows the published approach of Droptops / Manny, named in
 * `builds_on`; this code is written from scratch.
 *
 * Pipeline per text: split on added tokens (LeftmostLongest, literal) ->
 * pre-tokenize each span with a hand-written scanner for the Split regex
 * (TEKKEN / O200K) -> BPE-merge each pre-token by merge rank. Returns RAW
 * ids only (no EOS, no truncation); the Python caller applies the bake's
 * rules, so digest equality reduces to encoder equality.
 */
#include "native_bpe_common.h"
#include "native_bpe_unicode.h"
#include "native_bpe.h"

#include <pthread.h>

/* ------------------------------------------------------------------ */
/* UTF-8 decode. Returns bytes consumed (1-4), or 0 on invalid input. */
/* ------------------------------------------------------------------ */
static int nb_utf8_decode(const uint8_t *s, size_t len, uint32_t *cp_out) {
    if (len == 0) return 0;
    uint8_t c = s[0];
    if (c < 0x80) { *cp_out = c; return 1; }
    if ((c & 0xE0) == 0xC0) {
        if (len < 2 || (s[1] & 0xC0) != 0x80) return 0;
        uint32_t cp = ((c & 0x1F) << 6) | (s[1] & 0x3F);
        if (cp < 0x80) return 0; /* overlong */
        *cp_out = cp;
        return 2;
    }
    if ((c & 0xF0) == 0xE0) {
        if (len < 3 || (s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80) return 0;
        uint32_t cp = ((c & 0x0F) << 12) | ((s[1] & 0x3F) << 6) | (s[2] & 0x3F);
        if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
        *cp_out = cp;
        return 3;
    }
    if ((c & 0xF8) == 0xF0) {
        if (len < 4 || (s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80) return 0;
        uint32_t cp = ((c & 0x07) << 18) | ((s[1] & 0x3F) << 12) | ((s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        if (cp < 0x10000 || cp > 0x10FFFF) return 0;
        *cp_out = cp;
        return 4;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Category predicates on the generated tables.                        */
/* ------------------------------------------------------------------ */
#define NB_IS_UPPER(cat) ((cat) == NB_CAT_LU || (cat) == NB_CAT_LT || (cat) == NB_CAT_LM || (cat) == NB_CAT_LO || (cat) == NB_CAT_M)
#define NB_IS_LOWER(cat) ((cat) == NB_CAT_LL || (cat) == NB_CAT_LM || (cat) == NB_CAT_LO || (cat) == NB_CAT_M)
#define NB_IS_LETTER(cat) ((cat) >= NB_CAT_LU && (cat) <= NB_CAT_LL)

static inline int nb_is_nl(uint32_t cp) { return cp == '\r' || cp == '\n'; }

/* ------------------------------------------------------------------ */
/* Pre-tokenizer scanner (Split regex, Isolated behavior).             */
/* Returns the end code-point index of the next pre-token, or pos when */
/* nothing matches (cannot happen for valid input: every char matches  */
/* one of the alternatives).                                           */
/* ------------------------------------------------------------------ */

/* Match the letter part UPPER* LOWER+ (Alt1: min_upper=0,min_lower=1) or
 * UPPER+ LOWER* (Alt2: min_upper=1,min_lower=0), starting at pos (after
 * the optional prefix). Greedy UPPER* with backtracking, exactly like the
 * regex engine: the longest UPPER* that still lets LOWER+ match wins. */
static uint32_t nb_match_letters(const uint32_t *cps, uint32_t n, uint32_t pos,
                                 uint32_t min_upper, uint32_t min_lower) {
    uint32_t u = 0;
    while (pos + u < n && NB_IS_UPPER(nb_uni_cat(cps[pos + u]))) u++;
    if (u < min_upper) return 0;
    for (uint32_t i = u;; i--) {
        uint32_t j = i;
        while (pos + j < n && NB_IS_LOWER(nb_uni_cat(cps[pos + j]))) j++;
        if (j - i >= min_lower) return pos + j;
        if (i == min_upper) break;
        if (i == 0) break;
    }
    return 0;
}

static inline uint32_t nb_lower_ascii(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? cp + 32 : cp;
}

/* Optional contraction suffix (?i:'s|'t|'re|'ve|'m|'ll|'d)? -- O200K only. */
static uint32_t nb_try_contraction(const uint32_t *cps, uint32_t n, uint32_t end) {
    if (end >= n || cps[end] != '\'') return end;
    if (end + 1 >= n) return end;
    uint32_t c1 = nb_lower_ascii(cps[end + 1]);
    switch (c1) {
        case 's': case 't': case 'm': case 'd':
            return end + 2;
        case 'r':
            if (end + 2 < n && nb_lower_ascii(cps[end + 2]) == 'e') return end + 3;
            break;
        case 'v':
            if (end + 2 < n && nb_lower_ascii(cps[end + 2]) == 'e') return end + 3;
            break;
        case 'l':
            if (end + 2 < n && nb_lower_ascii(cps[end + 2]) == 'l') return end + 3;
            break;
        default:
            break;
    }
    return end;
}

/* One letter alternative (Alt1 or Alt2), including the optional prefix
 * char [^\r\n\p{L}\p{N}]? and (O200K) the contraction suffix. */
static uint32_t nb_try_letter_alt(const NativeBpeEngine *e, const uint32_t *cps, uint32_t n,
                                  uint32_t pos, uint32_t min_upper, uint32_t min_lower) {
    uint32_t p = pos;
    if (p < n) {
        uint32_t cp = cps[p];
        uint8_t cat = nb_uni_cat(cp);
        if (!nb_is_nl(cp) && !NB_IS_LETTER(cat) && cat != NB_CAT_N) p++; /* optional prefix */
    }
    uint32_t end = nb_match_letters(cps, n, p, min_upper, min_lower);
    if (!end) return 0;
    if (e->lexer_id == NB_LEXER_O200K) end = nb_try_contraction(cps, n, end);
    return end;
}

static uint32_t nb_lex_next(const NativeBpeEngine *e, const uint32_t *cps, uint32_t n, uint32_t pos) {
    uint32_t end;
    /* 1. Letter alternatives (order matters: Alt1 then Alt2). */
    end = nb_try_letter_alt(e, cps, n, pos, 0, 1);
    if (end) return end;
    end = nb_try_letter_alt(e, cps, n, pos, 1, 0);
    if (end) return end;
    /* 2. Digits: \p{N}{1,3} (O200K) or \p{N} (TEKKEN). */
    if (pos < n && nb_uni_cat(cps[pos]) == NB_CAT_N) {
        uint32_t r = 0;
        uint32_t cap = (e->lexer_id == NB_LEXER_O200K) ? 3 : 1;
        while (pos + r < n && r < cap && nb_uni_cat(cps[pos + r]) == NB_CAT_N) r++;
        return pos + r;
    }
    /* 3. Symbol run: ' '? [^\s\p{L}\p{N}]+ [\r\n/]* */
    {
        uint32_t p = pos;
        if (p < n && cps[p] == ' ') p++;
        uint32_t q = p;
        while (q < n) {
            uint8_t cat = nb_uni_cat(cps[q]);
            if (cat == NB_CAT_WS || NB_IS_LETTER(cat) || cat == NB_CAT_N) break;
            q++;
        }
        if (q > p) {
            while (q < n && (nb_is_nl(cps[q]) || cps[q] == '/')) q++;
            return q;
        }
    }
    /* 4. Whitespace run containing a newline: \s*[\r\n]+ (match ends just
     * after the last \r or \n in the run). */
    if (pos < n && nb_uni_cat(cps[pos]) == NB_CAT_WS) {
        uint32_t q = pos;
        uint32_t last_nl = 0;
        int has_nl = 0;
        while (q < n && nb_uni_cat(cps[q]) == NB_CAT_WS) {
            if (nb_is_nl(cps[q])) { last_nl = q; has_nl = 1; }
            q++;
        }
        if (has_nl) return last_nl + 1;
        /* 5. Whitespace run with trailing-space lookahead: \s+(?!\S).
         * Greedy \s+ backtracks until the next char is whitespace or end
         * of text, so a run followed by a word matches all but its last
         * space (that space then joins the word via the letter prefix);
         * a run at end of text matches whole. A 1-char run followed by
         * a word cannot satisfy the lookahead and falls to \s+ below. */
        if (q >= n) return q;
        if (q - pos >= 2) return q - 1;
        /* 6. Plain whitespace run: \s+ */
        return q;
    }
    return pos; /* no progress: caller treats as an error */
}

/* ------------------------------------------------------------------ */
/* BPE merge of one pre-token's bytes.                                 */
/* ------------------------------------------------------------------ */
static int32_t nb_bpe_merge_piece(const NativeBpeEngine *e, const uint8_t *bytes, uint32_t len,
                                  int32_t *syms, uint32_t sym_cap) {
    if (len == 0) return 0;
    /* Whole-piece fast path (ignore_merges): the piece itself is a token. */
    if (e->ignore_merges) {
        int32_t vid = nb_vocab_lookup(e, bytes, len);
        if (vid >= 0) {
            if (sym_cap < 1) return -1;
            syms[0] = vid;
            return 1;
        }
    }
    if (len > sym_cap) return -1;
    for (uint32_t i = 0; i < len; i++) {
        int32_t id = e->byte_id[bytes[i]];
        if (id < 0) return -1;
        syms[i] = id;
    }
    uint32_t n = len;
    while (n >= 2) {
        uint32_t best_rank = 0xFFFFFFFFu;
        int32_t best_merged = -1;
        uint32_t best_i = 0;
        int found = 0;
        for (uint32_t i = 0; i + 1 < n; i++) {
            uint32_t rank;
            int32_t merged;
            if (nb_merge_lookup(e, syms[i], syms[i + 1], &rank, &merged)) {
                if (!found || rank < best_rank) {
                    best_rank = rank;
                    best_merged = merged;
                    best_i = i;
                    found = 1;
                }
            }
        }
        if (!found) break;
        /* Merge every non-overlapping occurrence of the best pair. */
        int32_t pa = syms[best_i], pb = syms[best_i + 1];
        uint32_t w = 0;
        for (uint32_t r = 0; r < n;) {
            if (r + 1 < n && syms[r] == pa && syms[r + 1] == pb) {
                syms[w++] = best_merged;
                r += 2;
            } else {
                syms[w++] = syms[r++];
            }
        }
        n = w;
    }
    return (int32_t)n;
}

/* ------------------------------------------------------------------ */
/* Added-token split (LeftmostLongest, literal).                       */
/* ------------------------------------------------------------------ */
/* Longest added token starting at byte position pos, or NULL. */
static const NbAddedToken *nb_added_match_at(const NativeBpeEngine *e, const uint8_t *text,
                                             size_t len, size_t pos) {
    if (pos >= len || e->added_count == 0) return NULL;
    uint8_t b0 = text[pos];
    uint32_t lo = e->added_first_off[b0];
    uint32_t hi = e->added_first_off[b0 + 1];
    for (uint32_t k = lo; k < hi; k++) {
        const NbAddedToken *t = &e->added[e->added_order[k]];
        if (t->len <= len - pos && memcmp(text + pos, t->text, t->len) == 0) return t;
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* Scratch buffers (per thread).                                       */
/* ------------------------------------------------------------------ */
typedef struct {
    uint32_t *cps;
    uint32_t *byte_off; /* byte offset per code point, plus sentinel */
    size_t cap;         /* code-point capacity */
    int32_t *syms;
    size_t syms_cap;
    int32_t *out; /* growable output id buffer */
    size_t out_len;
    size_t out_cap;
} NbScratch;

static int nb_scratch_ensure(NbScratch *s, size_t need_cps, size_t need_syms) {
    if (need_cps > s->cap) {
        size_t ncap = s->cap ? s->cap : 1024;
        while (ncap < need_cps) ncap *= 2;
        uint32_t *nc = (uint32_t *)nb_realloc(s->cps, ncap * sizeof(uint32_t));
        uint32_t *no = (uint32_t *)nb_realloc(s->byte_off, (ncap + 1) * sizeof(uint32_t));
        if (!nc || !no) return 0;
        s->cps = nc;
        s->byte_off = no;
        s->cap = ncap;
    }
    if (need_syms > s->syms_cap) {
        size_t ncap = s->syms_cap ? s->syms_cap : 1024;
        while (ncap < need_syms) ncap *= 2;
        int32_t *ns = (int32_t *)nb_realloc(s->syms, ncap * sizeof(int32_t));
        if (!ns) return 0;
        s->syms = ns;
        s->syms_cap = ncap;
    }
    return 1;
}

static int nb_scratch_out_push(NbScratch *s, const int32_t *ids, size_t n) {
    if (s->out_len + n > s->out_cap) {
        size_t ncap = s->out_cap ? s->out_cap : 1024;
        while (ncap < s->out_len + n) ncap *= 2;
        int32_t *no = (int32_t *)nb_realloc(s->out, ncap * sizeof(int32_t));
        if (!no) return 0;
        s->out = no;
        s->out_cap = ncap;
    }
    if (n) memcpy(s->out + s->out_len, ids, n * sizeof(int32_t));
    s->out_len += n;
    return 1;
}

static void nb_scratch_free(NbScratch *s) {
    free(s->cps);
    free(s->byte_off);
    free(s->syms);
    free(s->out);
    memset(s, 0, sizeof(*s));
}

/* Encode one text span [start, end) (raw bytes, no added tokens inside)
 * into the scratch output. Returns 0 on success, -1 on error. */
static int nb_encode_span(const NativeBpeEngine *e, NbScratch *s,
                          const uint8_t *text, size_t start, size_t end) {
    size_t span_len = end - start;
    /* Decode UTF-8 to code points (upper bound: one per byte). */
    if (!nb_scratch_ensure(s, span_len + 1, span_len + 1)) return -1;
    size_t n = 0;
    size_t i = start;
    while (i < end) {
        uint32_t cp;
        int adv = nb_utf8_decode(text + i, end - i, &cp);
        if (adv <= 0) return -1; /* invalid UTF-8: caller falls back */
        s->cps[n] = cp;
        s->byte_off[n] = (uint32_t)(i - start);
        n++;
        i += (size_t)adv;
    }
    s->byte_off[n] = (uint32_t)span_len;
    /* Lex + merge each pre-token. */
    uint32_t pos = 0;
    while (pos < n) {
        uint32_t pend = nb_lex_next(e, s->cps, (uint32_t)n, pos);
        if (pend <= pos) return -1; /* no progress: internal error */
        size_t b0 = s->byte_off[pos];
        size_t b1 = s->byte_off[pend];
        size_t plen = b1 - b0;
        if (!nb_scratch_ensure(s, 0, plen + 1)) return -1;
        int32_t cnt = nb_bpe_merge_piece(e, text + start + b0, (uint32_t)plen, s->syms, (uint32_t)s->syms_cap);
        if (cnt < 0) return -1;
        if (!nb_scratch_out_push(s, s->syms, (size_t)cnt)) return -1;
        pos = pend;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Public API.                                                         */
/* ------------------------------------------------------------------ */

/* Encode one text (raw UTF-8 bytes). Returns the id count, or -1. The
 * output buffer must hold at least out_cap ids. No EOS, no truncation. */
int32_t native_bpe_encode_one(const NativeBpeEngine *e, const uint8_t *text, int32_t text_len,
                              int32_t *out_ids, int32_t out_cap) {
    NbScratch s;
    memset(&s, 0, sizeof(s));
    int32_t total = -1;
    size_t len = (size_t)text_len;
    size_t span_start = 0;
    size_t i = 0;
    while (i < len) {
        const NbAddedToken *t = nb_added_match_at(e, text, len, i);
        if (t) {
            if (i > span_start) {
                if (nb_encode_span(e, &s, text, span_start, i) != 0) goto done;
            }
            if (!nb_scratch_out_push(&s, &t->id, 1)) goto done;
            i += t->len;
            span_start = i;
        } else {
            i++;
        }
    }
    if (len > span_start) {
        if (nb_encode_span(e, &s, text, span_start, len) != 0) goto done;
    }
    if (s.out_len > (size_t)out_cap) goto done;
    if (s.out_len) memcpy(out_ids, s.out, s.out_len * sizeof(int32_t));
    total = (int32_t)s.out_len;
done:
    nb_scratch_free(&s);
    return total;
}

void native_bpe_free_batch(NbBatchOut *out) {
    if (!out) return;
    free(out->ids);
    free(out->offsets);
    free(out->lens);
    free(out);
}

typedef struct {
    const NativeBpeEngine *e;
    const uint8_t **texts;
    const int32_t *lens;
    int32_t begin;
    int32_t end;
    NbBatchOut *partial; /* per-thread result */
    int failed;
} NbBatchTask;

static void *nb_batch_worker(void *arg) {
    NbBatchTask *t = (NbBatchTask *)arg;
    NbScratch s;
    memset(&s, 0, sizeof(s));
    NbBatchOut *out = (NbBatchOut *)nb_calloc(1, sizeof(NbBatchOut));
    if (!out) { t->failed = 1; return NULL; }
    int32_t m = t->end - t->begin;
    out->n = m;
    out->offsets = (int32_t *)nb_calloc((size_t)(m ? m : 1), sizeof(int32_t));
    out->lens = (int32_t *)nb_calloc((size_t)(m ? m : 1), sizeof(int32_t));
    if (!out->offsets || !out->lens) {
        t->failed = 1;
        nb_scratch_free(&s);
        native_bpe_free_batch(out);
        return NULL;
    }
    for (int32_t k = 0; k < m; k++) {
        const uint8_t *text = t->texts[t->begin + k];
        size_t len = (size_t)t->lens[t->begin + k];
        size_t span_start = 0;
        size_t i = 0;
        size_t base = s.out_len;
        int ok = 1;
        while (i < len) {
            const NbAddedToken *at = nb_added_match_at(t->e, text, len, i);
            if (at) {
                if (i > span_start && nb_encode_span(t->e, &s, text, span_start, i) != 0) { ok = 0; break; }
                if (!nb_scratch_out_push(&s, &at->id, 1)) { ok = 0; break; }
                i += at->len;
                span_start = i;
            } else {
                i++;
            }
        }
        if (ok && len > span_start && nb_encode_span(t->e, &s, text, span_start, len) != 0) ok = 0;
        if (!ok) { t->failed = 1; break; }
        out->offsets[k] = (int32_t)base; /* offset in this thread's buffer */
        out->lens[k] = (int32_t)(s.out_len - base);
    }
    if (t->failed) {
        nb_scratch_free(&s);
        native_bpe_free_batch(out);
        return NULL;
    }
    /* Move the scratch id buffer into out (do NOT free it here). */
    out->ids = s.out;
    out->total = (int32_t)s.out_len;
    free(s.cps);
    free(s.byte_off);
    free(s.syms);
    t->partial = out;
    return NULL;
}

NbBatchOut *native_bpe_encode_batch(const NativeBpeEngine *e, const uint8_t **texts,
                                    const int32_t *lens, int32_t n, int32_t num_threads) {
    if (n <= 0 || !texts || !lens) return NULL;
    if (num_threads < 1) num_threads = 1;
    if (num_threads > n) num_threads = n;
    if (num_threads > 64) num_threads = 64;

    NbBatchTask *tasks = (NbBatchTask *)nb_calloc((size_t)num_threads, sizeof(NbBatchTask));
    pthread_t *threads = (pthread_t *)nb_calloc((size_t)num_threads, sizeof(pthread_t));
    if (!tasks || !threads) { free(tasks); free(threads); return NULL; }

    int32_t per = n / num_threads;
    int32_t rem = n % num_threads;
    int32_t begin = 0;
    for (int32_t t = 0; t < num_threads; t++) {
        int32_t cnt = per + (t < rem ? 1 : 0);
        tasks[t].e = e;
        tasks[t].texts = texts;
        tasks[t].lens = lens;
        tasks[t].begin = begin;
        tasks[t].end = begin + cnt;
        begin += cnt;
    }
    int spawned = 0;
    if (num_threads == 1) {
        nb_batch_worker(&tasks[0]);
    } else {
        for (int32_t t = 0; t < num_threads; t++) {
            if (pthread_create(&threads[t], NULL, nb_batch_worker, &tasks[t]) != 0) break;
            spawned++;
        }
        for (int32_t t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
        /* A thread that failed to spawn: run its slice inline. */
        for (int32_t t = spawned; t < num_threads; t++) nb_batch_worker(&tasks[t]);
    }
    for (int32_t t = 0; t < num_threads; t++) {
        if (tasks[t].failed || !tasks[t].partial) {
            for (int32_t u = 0; u < num_threads; u++) native_bpe_free_batch(tasks[u].partial);
            free(tasks);
            free(threads);
            return NULL;
        }
    }
    /* Concatenate per-thread buffers into one flat output. */
    NbBatchOut *out = (NbBatchOut *)nb_calloc(1, sizeof(NbBatchOut));
    if (!out) goto fail;
    out->n = n;
    out->offsets = (int32_t *)nb_calloc((size_t)n, sizeof(int32_t));
    out->lens = (int32_t *)nb_calloc((size_t)n, sizeof(int32_t));
    if (!out->offsets || !out->lens) goto fail;
    int64_t total64 = 0;
    for (int32_t t = 0; t < num_threads; t++) total64 += tasks[t].partial->total;
    if (total64 > 0x7FFFFFFFLL) goto fail;
    out->total = (int32_t)total64;
    out->ids = (int32_t *)nb_malloc((size_t)(total64 ? total64 : 1) * sizeof(int32_t));
    if (!out->ids) goto fail;
    int32_t dst = 0;
    for (int32_t t = 0; t < num_threads; t++) {
        NbBatchOut *p = tasks[t].partial;
        if (p->total) memcpy(out->ids + dst, p->ids, (size_t)p->total * sizeof(int32_t));
        for (int32_t k = 0; k < p->n; k++) {
            out->offsets[tasks[t].begin + k] = dst + p->offsets[k];
            out->lens[tasks[t].begin + k] = p->lens[k];
        }
        dst += p->total;
        native_bpe_free_batch(p);
    }
    free(tasks);
    free(threads);
    return out;
fail:
    for (int32_t t = 0; t < num_threads; t++) native_bpe_free_batch(tasks[t].partial);
    native_bpe_free_batch(out);
    free(tasks);
    free(threads);
    return NULL;
}
