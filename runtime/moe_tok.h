// Byte-fallback BPE tokeniser, the kind Llama and Mistral models use, reading the TTK1 table
// research/tinymoe/export.py packs from a Hugging Face tokenizer.json. Gives the same ids
// as tokenizers for that file (checked by host_verify/moe_verify.c), for UTF-8 input.
//
// Encoding: spaces become U+2581, which is also put in front unless the text starts with
// one; each character becomes its own piece, or its UTF-8 bytes (<0x00> ... <0xFF>) if it has
// none; then the pair with the lowest merge rank, leftmost first, is merged until none is
// left.
//
// TTK1, little endian: "TTK1", vocab, merges, characters, then offsets of the piece offsets
// (uint32 [vocab + 1]), the pieces (UTF-8, back to back), the merges (uint32 left << 16 |
// right, uint16 rank, uint16 result; sorted) and the characters (uint32 code point, uint32
// id; sorted), then the ids of <0x00>, <unk>, <s> and </s>, then flags: 1 means no U+2581 is
// put in front (byte-level vocabularies, research/cardmoe/board_export.py).
#pragma once
#include <stdint.h>
#include <string.h>

typedef struct {
  const uint8_t *base;
  int vocab, n_merges, n_chars, byte0, unk, bos, eos, flags;
  const uint8_t *offs, *pieces, *merges, *chars;
} MoeTok;

static inline uint32_t moe_tok_u32(const uint8_t *p) {
  return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static int moe_tok_load(MoeTok *t, const uint8_t *p) {
  if (memcmp(p, "TTK1", 4)) return -1;
  t->base = p;
  t->vocab = moe_tok_u32(p + 4);
  t->n_merges = moe_tok_u32(p + 8);
  t->n_chars = moe_tok_u32(p + 12);
  t->offs = p + moe_tok_u32(p + 16);
  t->pieces = p + moe_tok_u32(p + 20);
  t->merges = p + moe_tok_u32(p + 24);
  t->chars = p + moe_tok_u32(p + 28);
  t->byte0 = moe_tok_u32(p + 32);
  t->unk = moe_tok_u32(p + 36);
  t->bos = moe_tok_u32(p + 40);
  t->eos = moe_tok_u32(p + 44);
  t->flags = moe_tok_u32(p + 48);
  return 0;
}

// The piece's text: U+2581 already turned into a space, a byte token into its byte. Returns
// the length written (at most 64, not zero terminated).
static int moe_tok_piece(const MoeTok *t, int id, char *out) {
  if (id < 0 || id >= t->vocab) return 0;
  if (id >= t->byte0 && id < t->byte0 + 256) { out[0] = (char)(id - t->byte0); return 1; }
  if (id == t->unk || id == t->bos || id == t->eos) return 0;
  uint32_t a = moe_tok_u32(t->offs + 4 * id), b = moe_tok_u32(t->offs + 4 * id + 4);
  const uint8_t *s = t->pieces + a;
  int n = 0;
  for (uint32_t i = a; i < b && n < 64;) {
    if (b - i >= 3 && s[0] == 0xE2 && s[1] == 0x96 && s[2] == 0x81) { out[n++] = ' '; s += 3; i += 3; }
    else { out[n++] = (char)*s++; i++; }
  }
  return n;
}

static int moe_tok_char(const MoeTok *t, uint32_t cp) {
  int lo = 0, hi = t->n_chars - 1;
  while (lo <= hi) {
    int mid = (lo + hi) / 2;
    uint32_t c = moe_tok_u32(t->chars + 8 * mid);
    if (c == cp) return (int)moe_tok_u32(t->chars + 8 * mid + 4);
    if (c < cp) lo = mid + 1; else hi = mid - 1;
  }
  return -1;
}

// Rank of merging left and right, or -1; *result gets the merged id.
static int moe_tok_merge(const MoeTok *t, int left, int right, int *result) {
  uint32_t key = (uint32_t)left << 16 | (uint32_t)right;
  int lo = 0, hi = t->n_merges - 1;
  while (lo <= hi) {
    int mid = (lo + hi) / 2;
    const uint8_t *e = t->merges + 8 * mid;
    uint32_t k = moe_tok_u32(e);
    if (k == key) {
      *result = e[6] | e[7] << 8;
      return e[4] | e[5] << 8;
    }
    if (k < key) lo = mid + 1; else hi = mid - 1;
  }
  return -1;
}

// Encodes n bytes of UTF-8 into ids (no <s>); returns how many, or -1 if max is too few.
static int moe_tok_encode(const MoeTok *t, const char *text, int n, int *ids, int max) {
  int count = 0;
  if (n == 0) return 0;
  // U+2581 first, unless the text starts with a space or U+2581 already.
  int starts = text[0] == ' ' || (n >= 3 && (uint8_t)text[0] == 0xE2 && (uint8_t)text[1] == 0x96 &&
                                  (uint8_t)text[2] == 0x81);
  if (!starts && !(t->flags & 1)) {
    if (max < 1) return -1;
    ids[count++] = moe_tok_char(t, 0x2581);
  }
  for (int i = 0; i < n;) {
    const uint8_t *s = (const uint8_t *)text + i;
    int len = s[0] < 0x80 ? 1 : (s[0] >> 5) == 6 ? 2 : (s[0] >> 4) == 14 ? 3 : (s[0] >> 3) == 30 ? 4 : 1;
    if (i + len > n) len = 1;
    uint32_t cp = len == 1 ? s[0] : len == 2 ? (s[0] & 31u) << 6 | (s[1] & 63u)
                : len == 3 ? (s[0] & 15u) << 12 | (s[1] & 63u) << 6 | (s[2] & 63u)
                : (s[0] & 7u) << 18 | (s[1] & 63u) << 12 | (s[2] & 63u) << 6 | (s[3] & 63u);
    if (cp == ' ') cp = 0x2581;
    int id = moe_tok_char(t, cp);
    if (id >= 0) {
      if (count == max) return -1;
      ids[count++] = id;
    } else {
      if (count + len > max) return -1;
      for (int j = 0; j < len; j++) ids[count++] = t->byte0 + s[j];
    }
    i += len;
  }
  for (;;) {                       // merge the lowest-ranked pair, leftmost first
    int best = -1, best_rank = 1 << 30, best_id = 0;
    for (int i = 0; i + 1 < count; i++) {
      int r, rank = moe_tok_merge(t, ids[i], ids[i + 1], &r);
      if (rank >= 0 && rank < best_rank) { best_rank = rank; best = i; best_id = r; }
    }
    if (best < 0) break;
    ids[best] = best_id;
    memmove(ids + best + 1, ids + best + 2, (count - best - 2) * sizeof(int));
    count--;
  }
  return count;
}
