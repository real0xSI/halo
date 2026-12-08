/* Minimal JSON reader + NativeBpeEngine construction from tokenizer.json.
 * Written from scratch for this track. Only the fields the engine needs are
 * parsed (model.type / model.ignore_merges / model.vocab / model.merges /
 * top-level added_tokens); every other value is skipped, so a 27 MB file
 * loads without building a DOM.
 *
 * Vocab keys are stored as RAW BYTES: each key is a byte-level-alphabet
 * string, decoded back to bytes through the inverse byte_encoder. Merges are
 * resolved to (id, id) -> (rank, merged_id) at load time, so the hot merge
 * loop never touches strings.
 */
#include "native_bpe_common.h"
#include "native_bpe.h"

/* ------------------------------------------------------------------ */
/* JSON reader over a byte buffer.                                     */
/* ------------------------------------------------------------------ */
typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    int failed;
} NbJson;

static void nb_ws(NbJson *j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r'))
        j->p++;
}

static int nb_peek(NbJson *j) {
    nb_ws(j);
    return j->p < j->end ? *j->p : -1;
}

static int nb_expect(NbJson *j, uint8_t c) {
    if (nb_peek(j) != c) { j->failed = 1; return 0; }
    j->p++;
    return 1;
}

static int nb_lit(NbJson *j, const char *lit) {
    /* Pure try: do NOT set j->failed. nb_parse_bool tries "true" then
     * "false"; a failed "true" attempt on a `false` value is not an error
     * (it used to poison the sticky flag and fail engine creation). */
    size_t n = strlen(lit);
    if ((size_t)(j->end - j->p) < n || memcmp(j->p, lit, n) != 0) return 0;
    j->p += n;
    return 1;
}

/* Skip one JSON value (string / number / literal / array / object). */
static int nb_skip_value(NbJson *j, int depth) {
    if (depth > 64) { j->failed = 1; return 0; }
    int c = nb_peek(j);
    if (c < 0) { j->failed = 1; return 0; }
    if (c == '"') {
        j->p++;
        while (j->p < j->end) {
            uint8_t ch = *j->p++;
            if (ch == '\\') {
                if (j->p >= j->end) break;
                j->p++;
            } else if (ch == '"') {
                return 1;
            }
        }
        j->failed = 1;
        return 0;
    }
    if (c == '{') {
        j->p++;
        if (nb_peek(j) == '}') { j->p++; return 1; }
        while (1) {
            if (!nb_skip_value(j, depth + 1)) return 0; /* key */
            if (!nb_expect(j, ':')) return 0;
            if (!nb_skip_value(j, depth + 1)) return 0; /* value */
            int d = nb_peek(j);
            if (d == ',') { j->p++; continue; }
            if (d == '}') { j->p++; return 1; }
            j->failed = 1;
            return 0;
        }
    }
    if (c == '[') {
        j->p++;
        if (nb_peek(j) == ']') { j->p++; return 1; }
        while (1) {
            if (!nb_skip_value(j, depth + 1)) return 0;
            int d = nb_peek(j);
            if (d == ',') { j->p++; continue; }
            if (d == ']') { j->p++; return 1; }
            j->failed = 1;
            return 0;
        }
    }
    /* number / true / false / null: consume until a delimiter. */
    while (j->p < j->end) {
        uint8_t ch = *j->p;
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r')
            break;
        j->p++;
    }
    return 1;
}

/* Scratch buffer for one unescaped JSON string (UTF-8 out). */
typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
} NbStr;

static int nb_str_push(NbStr *s, uint8_t b) {
    if (s->len + 1 > s->cap) {
        size_t ncap = s->cap ? s->cap * 2 : 256;
        uint8_t *nb = (uint8_t *)nb_realloc(s->buf, ncap);
        if (!nb) return 0;
        s->buf = nb;
        s->cap = ncap;
    }
    s->buf[s->len++] = b;
    return 1;
}

static int nb_str_push_utf8(NbStr *s, uint32_t cp) {
    if (cp < 0x80) return nb_str_push(s, (uint8_t)cp);
    if (cp < 0x800) {
        return nb_str_push(s, (uint8_t)(0xC0 | (cp >> 6))) && nb_str_push(s, (uint8_t)(0x80 | (cp & 0x3F)));
    }
    if (cp < 0x10000) {
        return nb_str_push(s, (uint8_t)(0xE0 | (cp >> 12))) && nb_str_push(s, (uint8_t)(0x80 | ((cp >> 6) & 0x3F))) &&
               nb_str_push(s, (uint8_t)(0x80 | (cp & 0x3F)));
    }
    return nb_str_push(s, (uint8_t)(0xF0 | (cp >> 18))) && nb_str_push(s, (uint8_t)(0x80 | ((cp >> 12) & 0x3F))) &&
           nb_str_push(s, (uint8_t)(0x80 | ((cp >> 6) & 0x3F))) && nb_str_push(s, (uint8_t)(0x80 | (cp & 0x3F)));
}

static int nb_hex4(NbJson *j, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        if (j->p >= j->end) { j->failed = 1; return 0; }
        uint8_t c = *j->p++;
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else { j->failed = 1; return 0; }
    }
    *out = v;
    return 1;
}

/* Parse a JSON string into the scratch buffer (unescaped UTF-8). */
static int nb_parse_string(NbJson *j, NbStr *s) {
    s->len = 0;
    if (!nb_expect(j, '"')) return 0;
    while (j->p < j->end) {
        uint8_t c = *j->p++;
        if (c == '"') return 1;
        if (c == '\\') {
            if (j->p >= j->end) break;
            uint8_t e = *j->p++;
            switch (e) {
                case '"': if (!nb_str_push(s, '"')) return 0; break;
                case '\\': if (!nb_str_push(s, '\\')) return 0; break;
                case '/': if (!nb_str_push(s, '/')) return 0; break;
                case 'b': if (!nb_str_push(s, '\b')) return 0; break;
                case 'f': if (!nb_str_push(s, '\f')) return 0; break;
                case 'n': if (!nb_str_push(s, '\n')) return 0; break;
                case 'r': if (!nb_str_push(s, '\r')) return 0; break;
                case 't': if (!nb_str_push(s, '\t')) return 0; break;
                case 'u': {
                    uint32_t cp;
                    if (!nb_hex4(j, &cp)) return 0;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        /* High surrogate: expect \uDC00-\uDFFF next. */
                        if (j->p + 1 < j->end && j->p[0] == '\\' && j->p[1] == 'u') {
                            j->p += 2;
                            uint32_t lo;
                            if (!nb_hex4(j, &lo)) return 0;
                            if (lo < 0xDC00 || lo > 0xDFFF) { j->failed = 1; return 0; }
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else {
                            j->failed = 1;
                            return 0;
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        j->failed = 1; /* lone low surrogate */
                        return 0;
                    }
                    if (!nb_str_push_utf8(s, cp)) return 0;
                    break;
                }
                default: j->failed = 1; return 0;
            }
        } else {
            if (!nb_str_push(s, c)) return 0;
        }
    }
    j->failed = 1;
    return 0;
}

static int nb_parse_int(NbJson *j, int32_t *out) {
    nb_ws(j);
    int neg = 0;
    if (j->p < j->end && *j->p == '-') { neg = 1; j->p++; }
    if (j->p >= j->end || *j->p < '0' || *j->p > '9') { j->failed = 1; return 0; }
    int64_t v = 0;
    while (j->p < j->end && *j->p >= '0' && *j->p <= '9') {
        v = v * 10 + (*j->p - '0');
        if (v > 0x7FFFFFFFLL + 1) { j->failed = 1; return 0; }
        j->p++;
    }
    /* A fractional/exponent part means this is not an integer field. */
    if (j->p < j->end && (*j->p == '.' || *j->p == 'e' || *j->p == 'E')) { j->failed = 1; return 0; }
    *out = (int32_t)(neg ? -v : v);
    return 1;
}

static int nb_parse_bool(NbJson *j, int *out) {
    nb_ws(j);
    if (nb_lit(j, "true")) { *out = 1; return 1; }
    if (nb_lit(j, "false")) { *out = 0; return 1; }
    j->failed = 1;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Engine construction.                                                */
/* ------------------------------------------------------------------ */
static int nb_arena_reserve(NativeBpeEngine *e, size_t n, uint8_t **out) {
    /* The arena is pre-sized in native_bpe_create and must never move:
     * vocab slots and added tokens hold pointers into it. Fail loudly
     * instead of reallocating. */
    if (e->arena_len + n > e->arena_cap) return 0;
    *out = e->arena + e->arena_len;
    e->arena_len += n;
    return 1;
}

static int nb_vocab_grow(NativeBpeEngine *e) {
    uint32_t ncap = e->vocab_cap ? e->vocab_cap * 2 : 1024;
    NbVocabSlot *nt = (NbVocabSlot *)nb_calloc(ncap, sizeof(NbVocabSlot));
    if (!nt) return 0;
    uint32_t mask = ncap - 1;
    for (uint32_t i = 0; i < e->vocab_cap; i++) {
        NbVocabSlot *s = &e->vocab[i];
        if (!s->used) continue;
        uint32_t idx = (uint32_t)(s->hash & mask);
        while (nt[idx].used) idx = (idx + 1) & mask;
        nt[idx] = *s;
    }
    free(e->vocab);
    e->vocab = nt;
    e->vocab_cap = ncap;
    return 1;
}

static int nb_vocab_insert(NativeBpeEngine *e, const uint8_t *key, uint32_t key_len, int32_t id) {
    if ((e->vocab_size + 1) * 10 > e->vocab_cap * 7) {
        if (!nb_vocab_grow(e)) return 0;
    }
    uint64_t h = nb_fnv1a(key, key_len);
    uint32_t mask = e->vocab_cap - 1;
    uint32_t idx = (uint32_t)(h & mask);
    while (1) {
        NbVocabSlot *s = &e->vocab[idx];
        if (!s->used) {
            uint8_t *stored;
            if (!nb_arena_reserve(e, key_len ? key_len : 1, &stored)) return 0;
            if (key_len) memcpy(stored, key, key_len);
            s->hash = h;
            s->key = stored;
            s->key_len = key_len;
            s->id = id;
            s->used = 1;
            e->vocab_size++;
            return 1;
        }
        if (s->hash == h && s->key_len == key_len && memcmp(s->key, key, key_len) == 0) {
            return 0; /* duplicate key: malformed tokenizer */
        }
        idx = (idx + 1) & mask;
    }
}

static int nb_merge_grow(NativeBpeEngine *e) {
    uint32_t ncap = e->merges_cap ? e->merges_cap * 2 : 1024;
    NbMergeSlot *nt = (NbMergeSlot *)nb_calloc(ncap, sizeof(NbMergeSlot));
    if (!nt) return 0;
    uint32_t mask = ncap - 1;
    for (uint32_t i = 0; i < e->merges_cap; i++) {
        NbMergeSlot *s = &e->merges[i];
        if (!s->used) continue;
        uint64_t h = s->key * 1099511628211ULL ^ 14695981039346656037ULL;
        uint32_t idx = (uint32_t)(h & mask);
        while (nt[idx].used) idx = (idx + 1) & mask;
        nt[idx] = *s;
    }
    free(e->merges);
    e->merges = nt;
    e->merges_cap = ncap;
    return 1;
}

static int nb_merge_insert(NativeBpeEngine *e, int32_t a, int32_t b, uint32_t rank, int32_t merged_id) {
    if ((e->merges_size + 1) * 10 > e->merges_cap * 7) {
        if (!nb_merge_grow(e)) return 0;
    }
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint64_t h = key * 1099511628211ULL ^ 14695981039346656037ULL;
    uint32_t mask = e->merges_cap - 1;
    uint32_t idx = (uint32_t)(h & mask);
    while (1) {
        NbMergeSlot *s = &e->merges[idx];
        if (!s->used) {
            s->key = key;
            s->rank = rank;
            s->merged_id = merged_id;
            s->used = 1;
            e->merges_size++;
            return 1;
        }
        if (s->key == key) return 0; /* duplicate pair: malformed tokenizer */
        idx = (idx + 1) & mask;
    }
}

/* Decode a vocab key (byte-level-alphabet UTF-8) back to raw bytes.
 * Returns 0 when a code point is outside the byte-level alphabet. */
static int nb_key_to_bytes(const uint8_t *key, size_t key_len, const int32_t inv[324],
                           uint8_t *out, size_t *out_len) {
    size_t i = 0, o = 0;
    while (i < key_len) {
        uint8_t c = key[i];
        uint32_t cp;
        size_t adv;
        if (c < 0x80) { cp = c; adv = 1; }
        else if ((c & 0xE0) == 0xC0 && i + 1 < key_len) { cp = ((c & 0x1F) << 6) | (key[i + 1] & 0x3F); adv = 2; }
        else if ((c & 0xF0) == 0xE0 && i + 2 < key_len) {
            cp = ((c & 0x0F) << 12) | ((key[i + 1] & 0x3F) << 6) | (key[i + 2] & 0x3F);
            adv = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < key_len) {
            cp = ((c & 0x07) << 18) | ((key[i + 1] & 0x3F) << 12) | ((key[i + 2] & 0x3F) << 6) | (key[i + 3] & 0x3F);
            adv = 4;
        } else {
            return 0;
        }
        if (cp >= 324 || inv[cp] < 0) return 0;
        out[o++] = (uint8_t)inv[cp];
        i += adv;
    }
    *out_len = o;
    return 1;
}

static int cmp_added_len_desc(const void *pa, const void *pb) {
    uint32_t a = ((const NbAddedToken *)pa)->len;
    uint32_t b = ((const NbAddedToken *)pb)->len;
    return (a < b) - (a > b);
}

/* Parse model.vocab: object string -> int. */
static int nb_parse_vocab(NbJson *j, NativeBpeEngine *e, const int32_t inv[324]) {
    NbStr key = {0};
    uint8_t *raw = NULL;
    size_t raw_cap = 0;
    if (!nb_expect(j, '{')) goto fail;
    if (nb_peek(j) == '}') { j->p++; goto done; }
    while (1) {
        if (!nb_parse_string(j, &key)) goto fail;
        if (!nb_expect(j, ':')) goto fail;
        int32_t id;
        if (!nb_parse_int(j, &id)) goto fail;
        /* Decode the key to raw bytes and insert. */
        if (key.len + 1 > raw_cap) {
            size_t ncap = key.len + 1;
            uint8_t *nr = (uint8_t *)nb_realloc(raw, ncap);
            if (!nr) goto fail;
            raw = nr;
            raw_cap = ncap;
        }
        size_t raw_len = 0;
        if (!nb_key_to_bytes(key.buf, key.len, inv, raw, &raw_len)) goto fail;
        if (!nb_vocab_insert(e, raw, (uint32_t)raw_len, id)) goto fail;
        int d = nb_peek(j);
        if (d == ',') { j->p++; continue; }
        if (d == '}') { j->p++; break; }
        goto fail;
    }
done:
    free(key.buf);
    free(raw);
    return 1;
fail:
    free(key.buf);
    free(raw);
    return 0;
}

/* Parse model.merges: array of [string, string] pairs. */
static int nb_parse_merges(NbJson *j, NativeBpeEngine *e, const int32_t inv[324]) {
    NbStr a = {0}, b = {0};
    uint8_t *raw_a = NULL, *raw_b = NULL, *raw_ab = NULL;
    size_t cap_a = 0, cap_b = 0, cap_ab = 0;
    uint32_t rank = 0;
    if (!nb_expect(j, '[')) goto fail;
    if (nb_peek(j) == ']') { j->p++; goto done; }
    while (1) {
        if (!nb_expect(j, '[')) goto fail;
        if (!nb_parse_string(j, &a)) goto fail;
        if (!nb_expect(j, ',')) goto fail;
        if (!nb_parse_string(j, &b)) goto fail;
        if (!nb_expect(j, ']')) goto fail;
        /* Decode both sides to raw bytes. */
        if (a.len + 1 > cap_a) { uint8_t *nr = (uint8_t *)nb_realloc(raw_a, a.len + 1); if (!nr) goto fail; raw_a = nr; cap_a = a.len + 1; }
        if (b.len + 1 > cap_b) { uint8_t *nr = (uint8_t *)nb_realloc(raw_b, b.len + 1); if (!nr) goto fail; raw_b = nr; cap_b = b.len + 1; }
        size_t la = 0, lb = 0;
        if (!nb_key_to_bytes(a.buf, a.len, inv, raw_a, &la)) goto fail;
        if (!nb_key_to_bytes(b.buf, b.len, inv, raw_b, &lb)) goto fail;
        if (la + lb + 1 > cap_ab) { uint8_t *nr = (uint8_t *)nb_realloc(raw_ab, la + lb + 1); if (!nr) goto fail; raw_ab = nr; cap_ab = la + lb + 1; }
        memcpy(raw_ab, raw_a, la);
        memcpy(raw_ab + la, raw_b, lb);
        int32_t a_id = nb_vocab_lookup(e, raw_a, (uint32_t)la);
        int32_t b_id = nb_vocab_lookup(e, raw_b, (uint32_t)lb);
        int32_t m_id = nb_vocab_lookup(e, raw_ab, (uint32_t)(la + lb));
        if (a_id < 0 || b_id < 0 || m_id < 0) goto fail;
        if (!nb_merge_insert(e, a_id, b_id, rank, m_id)) goto fail;
        rank++;
        int d = nb_peek(j);
        if (d == ',') { j->p++; continue; }
        if (d == ']') { j->p++; break; }
        goto fail;
    }
done:
    free(a.buf); free(b.buf); free(raw_a); free(raw_b); free(raw_ab);
    return 1;
fail:
    free(a.buf); free(b.buf); free(raw_a); free(raw_b); free(raw_ab);
    return 0;
}

/* Parse one added_tokens entry: {"id": N, "content": "...", ...flags}. */
static int nb_parse_added_entry(NbJson *j, NativeBpeEngine *e, NbAddedToken *out) {
    NbStr key = {0};
    NbStr content = {0};
    int32_t id = -1;
    int has_id = 0, has_content = 0;
    int single_word = 0, lstrip = 0, rstrip = 0, normalized = 0;
    if (!nb_expect(j, '{')) goto fail;
    if (nb_peek(j) == '}') { j->p++; goto done; }
    while (1) {
        if (!nb_parse_string(j, &key)) goto fail;
        if (!nb_expect(j, ':')) goto fail;
        if (key.len == 2 && memcmp(key.buf, "id", 2) == 0) {
            if (!nb_parse_int(j, &id)) goto fail;
            has_id = 1;
        } else if (key.len == 7 && memcmp(key.buf, "content", 7) == 0) {
            if (!nb_parse_string(j, &content)) goto fail;
            has_content = 1;
        } else if (key.len == 11 && memcmp(key.buf, "single_word", 11) == 0) {
            if (!nb_parse_bool(j, &single_word)) goto fail;
        } else if (key.len == 6 && memcmp(key.buf, "lstrip", 6) == 0) {
            if (!nb_parse_bool(j, &lstrip)) goto fail;
        } else if (key.len == 6 && memcmp(key.buf, "rstrip", 6) == 0) {
            if (!nb_parse_bool(j, &rstrip)) goto fail;
        } else if (key.len == 10 && memcmp(key.buf, "normalized", 10) == 0) {
            if (!nb_parse_bool(j, &normalized)) goto fail;
        } else {
            if (!nb_skip_value(j, 0)) goto fail;
        }
        int d = nb_peek(j);
        if (d == ',') { j->p++; continue; }
        if (d == '}') { j->p++; break; }
        goto fail;
    }
done:
    if (!has_id || !has_content) goto fail;
    /* Refuse non-simple added tokens: the splitter below is literal-only. */
    if (single_word || lstrip || rstrip || normalized) goto fail;
    if (content.len == 0 || content.len > 0x7FFFFFFF) goto fail;
    {
        uint8_t *stored;
        if (!nb_arena_reserve(e, content.len, &stored)) goto fail;
        memcpy(stored, content.buf, content.len);
        out->text = stored;
        out->len = (uint32_t)content.len;
        out->id = id;
    }
    free(key.buf);
    free(content.buf);
    return 1;
fail:
    free(key.buf);
    free(content.buf);
    return 0;
}

/* Parse top-level added_tokens: array of entry objects. */
static int nb_parse_added(NbJson *j, NativeBpeEngine *e) {
    NbAddedToken *arr = NULL;
    size_t n = 0, cap = 0;
    if (!nb_expect(j, '[')) goto fail;
    if (nb_peek(j) == ']') { j->p++; goto done; }
    while (1) {
        if (n == cap) {
            size_t ncap = cap ? cap * 2 : 64;
            NbAddedToken *na = (NbAddedToken *)nb_realloc(arr, ncap * sizeof(NbAddedToken));
            if (!na) goto fail;
            arr = na;
            cap = ncap;
        }
        if (!nb_parse_added_entry(j, e, &arr[n])) goto fail;
        n++;
        int d = nb_peek(j);
        if (d == ',') { j->p++; continue; }
        if (d == ']') { j->p++; break; }
        goto fail;
    }
done:
    if (n > 1) qsort(arr, n, sizeof(NbAddedToken), cmp_added_len_desc);
    e->added = arr;
    e->added_count = (uint32_t)n;
    return 1;
fail:
    free(arr);
    return 0;
}

/* Parse the model object: type / ignore_merges / vocab / merges. */
static int nb_parse_model(NbJson *j, NativeBpeEngine *e, const int32_t inv[324],
                          int *got_vocab, int *got_merges) {
    NbStr key = {0};
    NbStr type = {0};
    if (!nb_expect(j, '{')) goto fail;
    if (nb_peek(j) == '}') { j->p++; goto done; }
    while (1) {
        if (!nb_parse_string(j, &key)) goto fail;
        if (!nb_expect(j, ':')) goto fail;
        if (key.len == 4 && memcmp(key.buf, "type", 4) == 0) {
            if (!nb_parse_string(j, &type)) goto fail;
            if (type.len != 3 || memcmp(type.buf, "BPE", 3) != 0) goto fail;
        } else if (key.len == 13 && memcmp(key.buf, "ignore_merges", 13) == 0) {
            if (!nb_parse_bool(j, &e->ignore_merges)) goto fail;
        } else if (key.len == 5 && memcmp(key.buf, "vocab", 5) == 0) {
            if (!nb_parse_vocab(j, e, inv)) goto fail;
            *got_vocab = 1;
        } else if (key.len == 6 && memcmp(key.buf, "merges", 6) == 0) {
            if (!nb_parse_merges(j, e, inv)) goto fail;
            *got_merges = 1;
        } else {
            if (!nb_skip_value(j, 0)) goto fail;
        }
        int d = nb_peek(j);
        if (d == ',') { j->p++; continue; }
        if (d == '}') { j->p++; break; }
        goto fail;
    }
done:
    free(key.buf);
    free(type.buf);
    return 1;
fail:
    free(key.buf);
    free(type.buf);
    return 0;
}

static int nb_build_added_index(NativeBpeEngine *e);

NativeBpeEngine *native_bpe_create(const uint8_t *json, size_t json_len, int lexer_id) {
    if (lexer_id != NB_LEXER_TEKKEN && lexer_id != NB_LEXER_O200K) return NULL;
    NativeBpeEngine *e = (NativeBpeEngine *)nb_calloc(1, sizeof(NativeBpeEngine));
    if (!e) return NULL;
    e->lexer_id = lexer_id;
    /* Pre-size the arena to the JSON size and NEVER move it afterwards.
     * Vocab keys + added-token texts are decoded from the file's string
     * content, so their total byte length is below json_len. Vocab slots
     * and added tokens hold pointers into the arena; a realloc would
     * dangle them (ASAN: heap-use-after-free in nb_parse_merges). If the
     * bound is ever exceeded, nb_arena_reserve fails loudly instead. */
    e->arena = (uint8_t *)nb_malloc(json_len ? json_len : 1);
    if (!e->arena) { free(e); return NULL; }
    e->arena_cap = json_len;
    e->arena_len = 0;
    int32_t inv[324];
    nb_byte_decoder_init(inv);
    for (int b = 0; b < 256; b++) e->byte_id[b] = -1;

    NbJson j = {json, json + json_len, 0};
    NbStr key = {0};
    int got_model = 0, got_vocab = 0, got_merges = 0, got_added = 0;
    if (!nb_expect(&j, '{')) goto fail;
    if (nb_peek(&j) == '}') goto fail;
    while (1) {
        if (!nb_parse_string(&j, &key)) goto fail;
        if (!nb_expect(&j, ':')) goto fail;
        if (key.len == 5 && memcmp(key.buf, "model", 5) == 0) {
            if (!nb_parse_model(&j, e, inv, &got_vocab, &got_merges)) goto fail;
            got_model = 1;
        } else if (key.len == 12 && memcmp(key.buf, "added_tokens", 12) == 0) {
            if (!nb_parse_added(&j, e)) goto fail;
            got_added = 1;
        } else {
            if (!nb_skip_value(&j, 0)) goto fail;
        }
        int d = nb_peek(&j);
        if (d == ',') { j.p++; continue; }
        if (d == '}') { j.p++; break; }
        goto fail;
    }
    free(key.buf);
    key.buf = NULL; /* fail label frees it again: keep it NULL, not dangling */
    if (j.failed || !got_model || !got_vocab || !got_merges || !got_added) goto fail;
    if (e->vocab_size == 0 || e->merges_size == 0) goto fail;
    e->base_vocab_size = (int32_t)e->vocab_size;

    /* Single-byte token ids. The vocab key for byte b is the byte-level
     * alphabet char enc[b]; decoded to raw bytes it is the single byte b
     * itself (the vocab stores raw bytes). So look the byte up directly --
     * NOT the UTF-8 encoding of enc[b], which is a different byte string
     * and misses for every non-ASCII byte. */
    for (int b = 0; b < 256; b++) {
        uint8_t one = (uint8_t)b;
        e->byte_id[b] = nb_vocab_lookup(e, &one, 1);
        if (e->byte_id[b] < 0) goto fail;
    }
    if (!nb_build_added_index(e)) goto fail;
    return e;
fail:
    free(key.buf);
    native_bpe_destroy(e);
    return NULL;
}

/* Build the added-token first-byte index: added_order lists the added
 * tokens sorted by (first byte, length desc), so the longest token
 * starting with a given byte is tried first (LeftmostLongest). */
static int nb_build_added_index(NativeBpeEngine *e) {
    if (e->added_count == 0) {
        e->added_order = NULL;
        memset(e->added_first_off, 0, sizeof(e->added_first_off));
        return 1;
    }
    uint32_t n = e->added_count;
    uint32_t *order = (uint32_t *)nb_malloc(n * sizeof(uint32_t));
    if (!order) return 0;
    for (uint32_t i = 0; i < n; i++) order[i] = i;
    /* Insertion sort by (first byte asc, length desc); n is small. */
    for (uint32_t i = 1; i < n; i++) {
        uint32_t key = order[i];
        uint8_t kb = e->added[key].text[0];
        uint32_t kl = e->added[key].len;
        int32_t j = (int32_t)i - 1;
        while (j >= 0) {
            uint32_t cur = order[j];
            uint8_t cb = e->added[cur].text[0];
            uint32_t cl = e->added[cur].len;
            if (cb > kb || (cb == kb && cl < kl)) {
                order[j + 1] = order[j];
                j--;
            } else {
                break;
            }
        }
        order[j + 1] = key;
    }
    uint32_t pos = 0;
    for (int b = 0; b < 256; b++) {
        e->added_first_off[b] = pos;
        while (pos < n && e->added[order[pos]].text[0] == (uint8_t)b) pos++;
    }
    e->added_first_off[256] = pos;
    e->added_order = order;
    return 1;
}

void native_bpe_destroy(NativeBpeEngine *e) {
    if (!e) return;
    free(e->vocab);
    free(e->merges);
    free(e->added);
    free(e->added_order);
    free(e->arena);
    free(e);
}

void native_bpe_vocab_counts(const NativeBpeEngine *e, int32_t *base_out, int32_t *total_out, int32_t *added_out) {
    int32_t extra = 0;
    for (uint32_t i = 0; i < e->added_count; i++) {
        if (nb_vocab_lookup(e, e->added[i].text, e->added[i].len) < 0) extra++;
    }
    *base_out = e->base_vocab_size;
    *total_out = e->base_vocab_size + extra;
    *added_out = (int32_t)e->added_count;
}
