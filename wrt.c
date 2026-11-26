/* wrt: reversible word transform for edgezip (C port of lab/wrt.py; integer-only, deterministic, builds to WASM).
 *
 * enc: a static dictionary of frequent words is built from the input itself and stored in front of the output.
 *   - Capitalised word -> 0x01 + lowercase word; ALL-CAPS word (len > 1) -> 0x02 + lowercase word.
 *   - Dictionary word i -> 1 byte 0x80+i (i < 64); 2 bytes (0xC0 + j/256, j%256) for j = i-64 < 48*256;
 *     else 3 bytes (0xF0 + k/65536, (k/256)%256, k%256), k = i - 64 - 12288 (up to 16*65536 words).
 *   - Original bytes >= 0x80 and 0x01/0x02/0x03 in non-letter runs are escaped as 0x03 + byte.
 * layout: u32 dict length (LE), dict (words joined by '\n'), transformed bytes.
 * usage: wrt e in out [nwords] | wrt d in out
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t U8;
typedef uint32_t U32;
#define NB1 64
#define NB2 (48 * 256)
#define NMAX (NB1 + NB2 + 16 * 65536)
#define CAP 1
#define UPP 2
#define ESC 3

static int isal(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
static int isup(int c) { return c >= 'A' && c <= 'Z'; }
static int islo(int c) { return c >= 'a' && c <= 'z'; }
static int lower(int c) { return isup(c) ? c + 32 : c; }

/* normalise a letter run: returns flag (0, CAP, UPP); writes the form used for the dictionary into w */
static int norm(const U8 *s, U32 n, U8 *w) {
  int all_up = n > 1, cap = isup(s[0]);
  for (U32 i = 0; i < n; i++) { if (!isup(s[i])) all_up = 0; if (i > 0 && !islo(s[i])) cap = 0; }
  if (all_up) { for (U32 i = 0; i < n; i++) w[i] = (U8)lower(s[i]); return UPP; }
  if (cap) { for (U32 i = 0; i < n; i++) w[i] = (U8)lower(s[i]); return CAP; }
  memcpy(w, s, n); return 0;
}

/* ---------- word table: open addressing, words stored in an arena ---------- */
typedef struct { U32 off, len, cnt, first, code; } Ent;
static Ent *T; static U32 tcap, tn; static U8 *arena; static U32 an, acap;
static U32 hsh(const U8 *w, U32 n) { U32 h = 2166136261u; for (U32 i = 0; i < n; i++) h = (h ^ w[i]) * 16777619u; return h; }
static Ent *find(const U8 *w, U32 n, int add, U32 order) {
  U32 i = hsh(w, n) & (tcap - 1);
  for (;;) {
    Ent *e = &T[i];
    if (!e->len) {
      if (!add) return 0;
      if (an + n > acap) { acap = acap * 2 + n; arena = (U8 *)realloc(arena, acap); }
      memcpy(arena + an, w, n); e->off = an; e->len = n; e->cnt = 0; e->first = order; e->code = 0; an += n; tn++;
      return e;
    }
    if (e->len == n && !memcmp(arena + e->off, w, n)) return e;
    i = (i + 1) & (tcap - 1);
  }
}

static Ent **cand; static U32 nc;
static int by_score(const void *a, const void *b) {  /* score = cnt * (2*len - 3); ties by first occurrence */
  const Ent *x = *(Ent *const *)a, *y = *(Ent *const *)b;
  long long sx = (long long)x->cnt * (2 * (long long)x->len - 3), sy = (long long)y->cnt * (2 * (long long)y->len - 3);
  if (sx != sy) return sx > sy ? -1 : 1;
  return x->first < y->first ? -1 : x->first > y->first;
}
static int by_count(const void *a, const void *b) {
  const Ent *x = *(Ent *const *)a, *y = *(Ent *const *)b;
  if (x->cnt != y->cnt) return x->cnt > y->cnt ? -1 : 1;
  return x->first < y->first ? -1 : x->first > y->first;
}

/* optional reordering of the words INSIDE each code-length tier (env WRT_ORDER): 0 = by count (default),
   1 = by reversed spelling (2-byte codes that share a first byte share a suffix), 2 = alphabetical (share a prefix),
   3 = alphabetical including the 1-byte tier.
   The dictionary is stored in code order, so the decoder needs no change. */
static int cmp_rev(const void *a, const void *b) {
  const Ent *x = *(Ent *const *)a, *y = *(Ent *const *)b;
  const U8 *p = arena + x->off, *q = arena + y->off; int i = (int)x->len - 1, j = (int)y->len - 1;
  for (; i >= 0 && j >= 0; i--, j--) if (p[i] != q[j]) return p[i] < q[j] ? -1 : 1;
  if (i != j) return i < j ? -1 : 1;
  return x->first < y->first ? -1 : x->first > y->first;
}
static int cmp_alpha(const void *a, const void *b) {
  const Ent *x = *(Ent *const *)a, *y = *(Ent *const *)b;
  U32 m = x->len < y->len ? x->len : y->len; int c = memcmp(arena + x->off, arena + y->off, m);
  if (c) return c;
  if (x->len != y->len) return x->len < y->len ? -1 : 1;
  return x->first < y->first ? -1 : x->first > y->first;
}
static void tier_reorder(U32 nc) {
  const char *e = getenv("WRT_ORDER"); int mode = e ? atoi(e) : 0;
  if (!mode) return;
  int (*cmp)(const void *, const void *) = mode == 1 ? cmp_rev : cmp_alpha;
  U32 lo[3] = {NB1, NB1 + NB2, 0}, hi[3] = {NB1 + NB2, NMAX, NB1};
  if (mode == 3 && nc) qsort(cand, nc < NB1 ? nc : NB1, sizeof(Ent *), cmp_alpha);  /* 3 = 2 plus the 1-byte tier */
  for (int t = 0; t < 2; t++) {
    if (nc <= lo[t]) break;
    U32 h = nc < hi[t] ? nc : hi[t];
    qsort(cand + lo[t], h - lo[t], sizeof(Ent *), cmp);
  }
}

static size_t enc(const U8 *s, size_t n, U8 *out, U32 nwords) {
  tcap = 1u << 22; T = (Ent *)calloc(tcap, sizeof(Ent)); acap = 1u << 24; arena = (U8 *)malloc(acap); an = tn = 0;
  U8 w[4096]; U32 order = 0;
  for (size_t i = 0; i < n;) {   /* pass 1: count normalised words */
    if (!isal(s[i])) { i++; continue; }
    size_t j = i; while (j < n && isal(s[j])) j++;
    if (j - i < sizeof w) { norm(s + i, (U32)(j - i), w); Ent *e = find(w, (U32)(j - i), 1, order++); e->cnt++; }
    i = j;
  }
  cand = (Ent **)malloc(sizeof(Ent *) * (tn + 1)); nc = 0;
  for (U32 i = 0; i < tcap; i++) if (T[i].len >= 2 && T[i].cnt >= 4) cand[nc++] = &T[i];
  qsort(cand, nc, sizeof(Ent *), by_score);
  if (nc > nwords) nc = nwords;
  if (nc > NMAX) nc = NMAX;
  qsort(cand, nc, sizeof(Ent *), by_count);
  tier_reorder(nc);
  size_t o = 4;
  for (U32 i = 0; i < nc; i++) {
    cand[i]->code = i + 1;
    if (i) out[o++] = '\n';
    memcpy(out + o, arena + cand[i]->off, cand[i]->len); o += cand[i]->len;
  }
  U32 dl = (U32)(o - 4); out[0] = (U8)dl; out[1] = (U8)(dl >> 8); out[2] = (U8)(dl >> 16); out[3] = (U8)(dl >> 24);
  for (size_t i = 0; i < n;) {   /* pass 2: transform */
    if (!isal(s[i])) {
      U8 b = s[i++];
      if (b >= 0x80 || b == CAP || b == UPP || b == ESC) out[o++] = ESC;
      out[o++] = b; continue;
    }
    size_t j = i; while (j < n && isal(s[j])) j++;
    U32 L = (U32)(j - i);
    int f = 0; Ent *e = 0;
    if (L < sizeof w) { f = norm(s + i, L, w); e = find(w, L, 0, 0); }
    if (f) out[o++] = (U8)f;
    if (e && e->code) {
      U32 c = e->code - 1;
      if (c < NB1) out[o++] = (U8)(0x80 + c);
      else if (c < NB1 + NB2) { c -= NB1; out[o++] = (U8)(0xC0 + c / 256); out[o++] = (U8)(c % 256); }
      else { c -= NB1 + NB2; out[o++] = (U8)(0xF0 + c / 65536); out[o++] = (U8)((c / 256) % 256); out[o++] = (U8)(c % 256); }
    } else if (f) { memcpy(out + o, w, L); o += L; }
    else { memcpy(out + o, s + i, L); o += L; }
    i = j;
  }
  return o;
}

static size_t dec(const U8 *s, size_t n, U8 *out) {
  U32 dl = s[0] | (s[1] << 8) | (s[2] << 16) | ((U32)s[3] << 24);
  const U8 *d = s + 4; U32 nw = 0;
  const U8 **wp = (const U8 **)malloc(sizeof(U8 *) * (NMAX + 1)); U32 *wl = (U32 *)malloc(sizeof(U32) * (NMAX + 1));
  if (dl) { U32 st = 0; for (U32 i = 0; i <= dl; i++) if (i == dl || d[i] == '\n') { wp[nw] = d + st; wl[nw] = i - st; nw++; st = i + 1; } }
  size_t o = 0, i = 4 + (size_t)dl; int flag = 0;
  while (i < n) {
    U8 b = s[i];
    if (b == ESC) { out[o++] = s[i + 1]; i += 2; continue; }
    if (b == CAP || b == UPP) { flag = b; i++; continue; }
    const U8 *w; U32 L;
    if (b >= 0x80) {
      U32 c;
      if (b < 0xC0) { c = (U32)(b - 0x80); i += 1; }
      else if (b < 0xF0) { c = NB1 + (U32)(b - 0xC0) * 256 + s[i + 1]; i += 2; }
      else { c = NB1 + NB2 + (U32)(b - 0xF0) * 65536 + (U32)s[i + 1] * 256 + s[i + 2]; i += 3; }
      w = wp[c]; L = wl[c];
    } else {
      size_t j = i; while (j < n && isal(s[j])) j++;
      if (j == i) { out[o++] = b; i++; continue; }
      w = s + i; L = (U32)(j - i); i = j;
    }
    memcpy(out + o, w, L);
    if (flag == CAP) { if (islo(out[o])) out[o] -= 32; }
    else if (flag == UPP) { for (U32 k = 0; k < L; k++) if (islo(out[o + k])) out[o + k] -= 32; }
    flag = 0; o += L;
  }
  return o;
}

int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: wrt e|d in out [nwords]\n"); return 1; }
  FILE *f = fopen(argv[2], "rb"); if (!f) { perror(argv[2]); return 1; }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  U8 *in = (U8 *)malloc((size_t)n + 1); if (fread(in, 1, (size_t)n, f) != (size_t)n) return 1; fclose(f);
  U8 *out; size_t m;
  if (argv[1][0] == 'e') { out = (U8 *)malloc((size_t)n * 2 + (1u << 20)); m = enc(in, (size_t)n, out, argc > 4 ? (U32)atoi(argv[4]) : 4000); }
  else { out = (U8 *)malloc((size_t)n * 8 + 1024); m = dec(in, (size_t)n, out); }
  FILE *g = fopen(argv[3], "wb"); fwrite(out, 1, m, g); fclose(g);
  fprintf(stderr, "%ld -> %zu bytes\n", n, m);
  return 0;
}
