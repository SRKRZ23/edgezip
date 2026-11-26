/* edgezip: a portable, integer-only, online-learning compressor.
 *
 * Every number is an integer (no floats anywhere), so the same archive decodes to the same bytes on any CPU, phone or
 * browser (WebAssembly). Prediction: hashed context counters (orders 0-6, words) + a long-range match model, mixed by
 * a small online neural network (logistic mixing, integer weights) and refined by two APM stages, driving a binary
 * arithmetic coder. Design family: PAQ/lpaq context mixing (Mahoney); code written from scratch.
 *
* usage: edgezip c|d in out [maxdist] [table_bits]   (maxdist limits the match model's look-back in bytes; 0 = off; default all)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint8_t U8;
typedef uint16_t U16;
typedef uint32_t U32;
typedef int32_t I32;
typedef int64_t I64;

#define HB_DEFAULT 22 /* log2 slots per context table (stored in the archive header) */
static int hb = HB_DEFAULT;
#ifndef EXTRA
#define EXTRA 1
#endif
#ifndef NEWCTX
#define NEWCTX 0
#endif
#ifndef MIX3
#define MIX3 0
#endif
#ifndef APM3
#define APM3 0
#endif
#ifndef LRDECAY
#define LRDECAY 0
#endif
#ifndef XCTX
#define XCTX 0 /* 4 more contexts: two indirect (what followed this byte / byte pair last time), sparse bytes 3-4, wiki markup state + word */
#endif
#define NCTX (8 + 3 * EXTRA + 3 * NEWCTX + 14 * XCTX)
#ifndef HIST
#define HIST 0 /* indirect bit-history model: per slot a small state (n0, n1, last bit) -> learned probability */
#endif
#ifndef LR
#define LR 1
#endif
#ifndef ESH
#define ESH 11
#endif
#ifndef LIMHI
#define LIMHI 12
#endif
#ifndef IN2
#define IN2 0
#endif
#ifndef CHK
#define CHK 0 /* needs NIB=1 and DUAL=1 */
#endif
#ifndef LSTM
#define LSTM 0 /* float prototype, measurement only: byte-level LSTM as one more mixer input */
#endif
#ifndef MM2
#define MM2 0 /* second match model for long repeats: hash of the last MINLEN2 bytes */
#endif
#ifndef MINLEN2
#define MINLEN2 24
#endif
#define NIN (NCTX * (1 + IN2 + DUAL + HIST) + 2 + 2 * LSTM + MM2) /* contexts (+ linear inputs) + match + bias */
#define MHB 22         /* match hash table bits */
#ifndef MINLEN
#define MINLEN 6
#endif

/* ---------- squash / stretch (logistic in 12-bit fixed point) ---------- */
static int squash(int d) { /* d in stretch domain (-2047..2047) -> probability 1..4095 */
  static const int t[33] = {1,    2,    3,    6,    10,   16,   27,   45,   73,   120,  194,
                            310,  488,  747,  1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785,
                            3901, 3975, 4024, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
  if (d > 2047) return 4095;
  if (d < -2047) return 1;
  int x = d + 2048, i = x >> 7, w = x & 127; /* x in 1..4095: no negative shifts */
  return (t[i] * (128 - w) + t[i + 1] * w + 64) >> 7;
}
static short stretch_t[4096];
static void init_stretch(void) {
  int pi = 0;
  for (int x = -2047; x <= 2047; x++) {
    int v = squash(x);
    for (int i = pi; i <= v; i++) stretch_t[i] = (short)x;
    pi = v + 1;
  }
  for (int i = pi; i < 4096; i++) stretch_t[i] = 2047;
}
#define STRETCH(p) (stretch_t[(p)])

/* ---------- adaptive probability slot: 22-bit p + 10-bit count ---------- */
static int dt[1024];
static void init_dt(void) {
  for (int i = 0; i < 1024; i++) dt[i] = 16384 / (i + i + 3);
}
static inline int slot_p(U32 s) { return (int)(s >> 20); } /* 12-bit */
#ifndef DUAL
#define DUAL 1
#endif
#ifndef FR
#define FR 4 /* fast counter rate shift */
#endif
#if DUAL
#define SLOT_INIT ((32768u << 16) | (2048u << 4))
static inline int slot_pf(U32 s) { return (int)((s >> 4) & 4095); }
static inline void slot_update2(U32 *s, int y, int limit) {
  U32 n = *s & 15, ps = *s >> 16, pf = (*s >> 4) & 4095;
  if ((int)n < limit && n < 15) n++;
  I32 ts = y ? 65535 : 0, tf = y ? 4095 : 0;
#ifndef ECX
#define ECX 0 /* nonlinear count: after 8 updates the effective count grows geometrically (slower final rate) */
#endif
#if ECX
  static const U8 ec[16] = {0, 1, 2, 3, 4, 5, 6, 7, 9, 12, 16, 22, 30, 42, 60, ECX};
  I32 nps = (I32)ps + (((ts - (I32)ps) * dt[ec[n]]) >> 13);
#else
  I32 nps = (I32)ps + (((ts - (I32)ps) * dt[n]) >> 13); /* |diff| < 2^16, dt < 2^13: fits in 32 bits */
#endif
  I32 npf = (I32)pf + ((tf - (I32)pf) >> FR);
  if (nps < 0) nps = 0; if (nps > 65535) nps = 65535;
  if (npf < 1) npf = 1; if (npf > 4095) npf = 4095;
  *s = ((U32)nps << 16) | ((U32)npf << 4) | n;
}
#endif
static inline void slot_update(U32 *s, int y, int limit) {
  U32 n = *s & 1023, p = *s >> 10;
  if ((int)n < limit) n++;
  I32 target = y ? (1 << 22) - 1 : 0;
  I32 diff = target - (I32)p;
  I32 step = (I32)(((I64)diff * dt[n]) >> 13);
  I32 np = (I32)p + step;
  if (np < 0) np = 0;
  if (np > (1 << 22) - 1) np = (1 << 22) - 1;
  *s = ((U32)np << 10) | n;
}

/* ---------- model state ---------- */
static U32 *T[NCTX];      /* context tables */
static U32 H[NCTX];       /* per-byte context hashes */
static U32 idx[NCTX];     /* current slot per context */
#ifndef NIB
#define NIB 1             /* nibble buckets: one 64-byte block of 16 slots per context per half byte */
#endif
static U32 base[NCTX];
static U16 *HS[NCTX];         /* bit-history state per slot (HIST) */
static U32 HSM[NCTX * 1024];  /* state -> probability, per context */
static int hsi[NCTX];
/* state: bits 0-3 n0 (0..15), bits 4-7 n1 (0..15), bit 8 last bit, bit 9 seen */
static inline U16 hist_next(U16 st, int y) {
  int n0 = st & 15, n1 = (st >> 4) & 15;
  if (y) { if (n1 < 15) n1++; if (n0 > 2) n0 = (n0 >> 1) + 1; }
  else   { if (n0 < 15) n0++; if (n1 > 2) n1 = (n1 >> 1) + 1; }
  return (U16)(n0 | (n1 << 4) | (y << 8) | 512);
}
static U32 c0 = 1;        /* partial byte with leading 1 */
static U32 c4 = 0;        /* last 4 bytes */
static U32 c8 = 0;        /* bytes 5..8 back */
static U32 word0 = 0, word1 = 0, word2 = 0, numctx = 0, wordlen = 0, wordcase = 0;
static int bitpos = 0;
static U32 spec = 0, linestart = 0, prevline = 0, lpref = 0, lcount = 0, vcount = 0;
static U16 IND1[256];
static U32 IND2[65536];
static U32 wstate = 0;
static U32 lastpunc = 0;
static U16 WIND[65536]; /* indirect: last bytes seen after this word-prefix hash */
static U16 NFLD[65536]; /* indirect: last digit seen at (field-name hash, digit position) */

static U8 *buf;           /* whole history for the match model */
static U32 pos = 0, bufsize = 0;
#ifndef BUFBITS
#define BUFBITS 0 /* 0: history = whole input; else a ring buffer of 2^BUFBITS bytes (match window 2^BUFBITS - 512) */
#endif
#if BUFBITS
#define BI(i) ((i) & ((1u << BUFBITS) - 1))
#define WIN ((1u << BUFBITS) - 512)
#else
#define BI(i) (i)
#define WIN 0xffffffffu
#endif
static U32 *MT;           /* hash of last MINLEN bytes -> position */
static U32 mptr = 0, mlen = 0;
static U32 maxdist = 0xffffffffu;
static int expected_byte = -1;
static U32 MSM[64 * 16 * 2];   /* match statemap: len bucket x dist bucket x predicted bit */
static int msm_i = -1;
static U32 *MT2; static U32 mptr2 = 0, mlen2 = 0; static int expected2 = -1, msm2_i = -1; static U32 MSM2[64 * 16 * 2];

static I32 W[4096 * NIN]; /* mixer weights, 4096 weight sets */
#ifndef MIX2
#define MIX2 1
#endif
#ifndef W2C0
#define W2C0 0 /* second mixer: weight set per (previous byte, partial current byte) instead of previous byte only */
#endif
#define NW2 ((W2C0 ? 65536 : 256) * 4)
static I32 W2[NW2 * NIN];
#ifndef MIXLR
#define MIXLR 0 /* per weight set learning-rate boost while the set is young: x4 (<32 updates), x2 (<256), x1 */
#endif
#define NW3 1024
static U16 WN1[4096], WN2[NW2], WN3[NW3], WFN2[4096];
static inline int setlr(U16 *n) { int m = !MIXLR ? 1 : *n < 32 ? 4 : *n < 256 ? 2 : 1; if (*n < 65535) (*n)++; return m; }
static int wsel2 = 0, pmix1 = 2048, pmix2 = 2048;
static I32 W3[NW3 * NIN];
static int wsel3 = 0, pmix3 = 2048;
#ifndef MIXF
#define MIXF 0 /* learned final mixer over the 3 mixers (2-layer mixing), weight set per partial byte */
#endif
#ifndef ESHF
#define ESHF 14
#endif
static I32 WF[512 * 4 * 256 * 5];
static U16 WFN[512 * 4 * 256];
static int XF[5], wself = 0;
static U16 A3[65536 * 33];
#ifndef APMR
#define APMR 7
#endif
#ifndef APM4
#define APM4 0 /* APM on match state: expected bit, match length bucket, partial byte */
#endif
#ifndef FINW
#define FINW 0 /* 0: linear average of pmix and APMs; 1: average in the stretch domain */
#endif
static U16 A4[129 * 256 * 33];
static int a4i, a4w, mctx4 = 0;
#ifndef APM5
#define APM5 0 /* APM keyed by the current word hash and the partial byte; blended into the final probability */
#endif
static U16 A5[65536 * 33];
static int a5i, a5w;
static U8 CA1[256 * 33];
static U8 CA2[65536 * 33];
static U8 CA3[65536 * 33];
static U8 CA4[129 * 256 * 33];
static U8 CA5[65536 * 33];
#define NINF2 (6 + APM3 + APM5) /* pmix, pmix1, pmix2, pa1, pa2, [pa3], [pa5], bias */
static I32 WF2[4096 * NINF2];
static int XF2[NINF2], wself2 = 0, pfin = 2048;
static int a3i, a3w;
static int X[NIN];        /* mixer inputs */
static int Xlr[NIN];      /* per-input learning-rate multiplier (confidence-based) */
static int wsel = 0, pmix = 2048;
static U16 A1[256 * 33], A2[65536 * 33];
static int a1i, a2i, a1w, a2w, pa1, pa2;

static U32 x1 = 0, x2 = 0xffffffffu, xv = 0; /* arithmetic coder state */

static inline U32 hash32(U32 a, U32 b) {
  U32 h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
  h ^= h >> 15;
  h *= 0xC2B2AE3Du;
  return h ^ (h >> 13);
}

static void apm_init(U16 *t, int n) {
  for (int c = 0; c < n; c++)
    for (int j = 0; j < 33; j++) t[c * 33 + j] = (U16)(squash((j - 16) * 128) * 16);
}
static inline int apm_p(U16 *t, int ctx, int p, int *ii, int *ww) {
  int s = STRETCH(p) + 2048, lo = s >> 7, w = s & 127;
  *ii = ctx * 33 + lo;
  *ww = w;
  return ((int)t[*ii] * (128 - w) + (int)t[*ii + 1] * w) >> 11;
}
static inline void apm_update(U16 *t, U8 *cnt, int i, int w, int y, int rate_cap) {
  int j = (w < 64) ? i : i + 1;
  int c = cnt[j];
  if (c < 255) cnt[j] = (U8)(c + 1);
  int r = 2;
  while (r < rate_cap && (1 << r) <= c) r++;
  int g = (y << 16) + (y << r) - y - y;
  if (w < 64) t[i] = (U16)(t[i] + ((g - (int)t[i]) >> r));
  else t[i + 1] = (U16)(t[i + 1] + ((g - (int)t[i + 1]) >> r));
}

#if LSTM
static void lstm_init(void);
static void lstm_forward(int t, int x);
#endif
static void model_init(U32 n) {
  init_stretch();
  init_dt();
  /* full reset, so the model can run many times in one process (browser page) */
  for (int i = 0; i < NCTX; i++) { free(T[i]); T[i] = 0; H[i] = 0; idx[i] = 0; base[i] = 0; }
  free(MT); free(buf); free(MT2); MT2 = 0; mptr2 = mlen2 = 0; expected2 = -1; msm2_i = -1;
  c0 = 1; c4 = c8 = word0 = word1 = word2 = numctx = wordlen = wordcase = 0; bitpos = 0; spec = linestart = prevline = 0;
  lpref = lcount = vcount = 0;
  memset(IND1, 0, sizeof IND1); memset(IND2, 0, sizeof IND2); wstate = 0; lastpunc = 0; memset(WIND, 0, sizeof WIND);
  memset(NFLD, 0, sizeof NFLD);
  pos = 0; mptr = mlen = 0; expected_byte = -1; msm_i = -1;
  wsel = wsel2 = 0; pmix = pmix1 = pmix2 = 2048;
  x1 = 0; x2 = 0xffffffffu; xv = 0;
  for (int i = 0; i < NCTX; i++) {
    T[i] = (U32 *)malloc(sizeof(U32) << hb);
#if DUAL
    for (U32 j = 0; j < (1u << hb); j++) T[i][j] = SLOT_INIT;
#else
    for (U32 j = 0; j < (1u << hb); j++) T[i][j] = (2048u << 20);
#endif
  }
#if HIST
  for (int i = 0; i < NCTX; i++) { free(HS[i]); HS[i] = (U16 *)calloc(1u << hb, sizeof(U16)); }
  for (int i = 0; i < NCTX * 1024; i++) HSM[i] = (2048u << 20);
#endif
  MT = (U32 *)calloc(1u << (MHB + 2), sizeof(U32));
#if BUFBITS
  bufsize = 1u << BUFBITS; (void)n;
#else
  bufsize = n + 8;
#endif
  buf = (U8 *)calloc(bufsize, 1);
  for (int i = 0; i < 64 * 16 * 2; i++) MSM[i] = (2048u << 20);
#if MM2
  MT2 = (U32 *)calloc(1u << (MHB + 2), sizeof(U32));
  for (int i = 0; i < 64 * 16 * 2; i++) MSM2[i] = (2048u << 20);
#endif
  for (int i = 0; i < 4096 * NIN; i++) W[i] = (1 << 16) / 4;
  for (int i = 0; i < NW2 * NIN; i++) W2[i] = (1 << 16) / 4;
  memset(WN1, 0, sizeof WN1); memset(WN2, 0, sizeof WN2); memset(WN3, 0, sizeof WN3);
  for (int i = 0; i < NW3 * NIN; i++) W3[i] = (1 << 16) / 4;
  for (int i = 0; i < 512 * 4 * 256; i++) {
    WF[i * 5] = WF[i * 5 + 1] = WF[i * 5 + 2] = WF[i * 5 + 3] = 16384;
    WF[i * 5 + 4] = 0;
  }
  memset(WFN, 0, sizeof WFN); memset(WFN2, 0, sizeof WFN2);
  for (int i = 0; i < 4096; i++) {
    int b = i * NINF2, kk = 0;
    WF2[b + kk++] = 18432; /* pmix */
    WF2[b + kk++] = 2048;  /* pmix1 */
    WF2[b + kk++] = 2048;  /* pmix2 */
    WF2[b + kk++] = 6144;  /* pa1 */
    WF2[b + kk++] = 12288; /* pa2 */
#if APM3
    WF2[b + kk++] = 12288; /* pa3 */
#endif
#if APM5
    WF2[b + kk++] = 16384; /* pa5 */
#endif
    WF2[b + kk++] = 0;     /* bias */
  }
  apm_init(A3, 65536);
  memset(CA3, 0, sizeof CA3);
  apm_init(A4, 129 * 256);
  memset(CA4, 0, sizeof CA4);
#if APM5
  apm_init(A5, 65536);
  memset(CA5, 0, sizeof CA5);
#endif
  apm_init(A1, 256);
  memset(CA1, 0, sizeof CA1);
  apm_init(A2, 65536);
  memset(CA2, 0, sizeof CA2);
#if LSTM
  lstm_init();
  lstm_forward(0, 0);
#endif
}


#if LSTM
#include <math.h>
#ifndef LH
#define LH 32
#endif
#ifndef LT
#define LT 10
#endif
#ifndef LLR
#define LLR 0.01f
#endif
#define LG (4 * LH)
typedef struct { float w, m, v; } Prm;
static Prm Lwx[LG * 256], Lwh[LG * LH], Lb[LG], Lwy[256 * LH], Lby[256];
static float Lh[LT + 1][LH], Lc[LT + 1][LH], Li[LT][LH], Lf[LT][LH], Lo[LT][LH], Lgg[LT][LH], Lp[LT][256];
static int Lx[LT], Ly[LT], Lt = 0, Lstep = 0;
static float Lprob[256];
static U32 lrng = 12345;
static float lrand(void) { lrng = lrng * 1664525u + 1013904223u; return ((lrng >> 8) / 16777216.0f - 0.5f) * 0.2f; }
static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static void lstm_init(void) {
  lrng = 12345; Lt = 0; Lstep = 0;
  for (int i = 0; i < LG * 256; i++) Lwx[i] = (Prm){lrand(), 0, 0};
  for (int i = 0; i < LG * LH; i++) Lwh[i] = (Prm){lrand(), 0, 0};
  for (int i = 0; i < LG; i++) Lb[i] = (Prm){(i >= LH && i < 2 * LH) ? 1.0f : 0.0f, 0, 0};
  for (int i = 0; i < 256 * LH; i++) Lwy[i] = (Prm){lrand(), 0, 0};
  for (int i = 0; i < 256; i++) { Lby[i] = (Prm){0, 0, 0}; Lprob[i] = 1.0f / 256; }
  memset(Lh, 0, sizeof Lh); memset(Lc, 0, sizeof Lc);
}
static void lstm_forward(int t, int x) { /* step t: input byte x, state from slot t -> slot t+1 */
  Lx[t] = x;
  for (int j = 0; j < LH; j++) {
    float z[4];
    for (int q = 0; q < 4; q++) {
      int r = q * LH + j;
      float a = Lb[r].w + Lwx[r * 256 + x].w;
      for (int k = 0; k < LH; k++) a += Lwh[r * LH + k].w * Lh[t][k];
      z[q] = a;
    }
    Li[t][j] = sigm(z[0]); Lf[t][j] = sigm(z[1]); Lo[t][j] = sigm(z[2]); Lgg[t][j] = tanhf(z[3]);
    Lc[t + 1][j] = Lf[t][j] * Lc[t][j] + Li[t][j] * Lgg[t][j];
    Lh[t + 1][j] = Lo[t][j] * tanhf(Lc[t + 1][j]);
  }
  float mx = -1e30f;
  for (int b = 0; b < 256; b++) {
    float a = Lby[b].w;
    for (int k = 0; k < LH; k++) a += Lwy[b * LH + k].w * Lh[t + 1][k];
    Lp[t][b] = a; if (a > mx) mx = a;
  }
  float sum = 0;
  for (int b = 0; b < 256; b++) { Lp[t][b] = expf(Lp[t][b] - mx); sum += Lp[t][b]; }
  for (int b = 0; b < 256; b++) { Lp[t][b] /= sum; Lprob[b] = Lp[t][b]; }
}
#ifndef LSGD
#define LSGD 0 /* 1 = SGD with momentum (integer-friendly), 0 = Adam */
#endif
static void adam(Prm *p, float g) {
#if LSGD == 2
  { /* Lion: sign of interpolated momentum -> every step is +-LLR, trivially integer */
    float u = 0.9f * p->m + 0.1f * g;
    p->w -= LLR * (u > 0 ? 1.0f : u < 0 ? -1.0f : 0.0f);
    p->m = 0.99f * p->m + 0.01f * g;
  }
#elif LSGD
  if (g > 1.0f) g = 1.0f; else if (g < -1.0f) g = -1.0f;   /* clip, as a fixed-point version would */
  p->m = 0.9f * p->m + g;
  p->w -= LLR * p->m;
#else
  p->m = 0.9f * p->m + 0.1f * g; p->v = 0.999f * p->v + 0.001f * g * g;
  p->w -= LLR * p->m / (sqrtf(p->v) + 1e-6f);
#endif
}
static float gwx[LG * 256], gwh[LG * LH], gb[LG], gwy[256 * LH], gby[256];
static void lstm_train(int T) {
  memset(gwx, 0, sizeof gwx); memset(gwh, 0, sizeof gwh); memset(gb, 0, sizeof gb);
  memset(gwy, 0, sizeof gwy); memset(gby, 0, sizeof gby);
  float dhn[LH] = {0}, dcn[LH] = {0};
  for (int t = T - 1; t >= 0; t--) {
    float dh[LH];
    for (int k = 0; k < LH; k++) dh[k] = dhn[k];
    for (int b = 0; b < 256; b++) {
      float d = Lp[t][b] - (b == Ly[t]);
      gby[b] += d;
      for (int k = 0; k < LH; k++) { gwy[b * LH + k] += d * Lh[t + 1][k]; dh[k] += d * Lwy[b * LH + k].w; }
    }
    float dz[LG];
    for (int j = 0; j < LH; j++) {
      float tc = tanhf(Lc[t + 1][j]);
      float dc = dh[j] * Lo[t][j] * (1 - tc * tc) + dcn[j];
      dz[2 * LH + j] = dh[j] * tc * Lo[t][j] * (1 - Lo[t][j]);
      dz[j] = dc * Lgg[t][j] * Li[t][j] * (1 - Li[t][j]);
      dz[LH + j] = dc * Lc[t][j] * Lf[t][j] * (1 - Lf[t][j]);
      dz[3 * LH + j] = dc * Li[t][j] * (1 - Lgg[t][j] * Lgg[t][j]);
      dcn[j] = dc * Lf[t][j];
    }
    for (int k = 0; k < LH; k++) dhn[k] = 0;
    for (int r = 0; r < LG; r++) {
      gb[r] += dz[r]; gwx[r * 256 + Lx[t]] += dz[r];
      for (int k = 0; k < LH; k++) { gwh[r * LH + k] += dz[r] * Lh[t][k]; dhn[k] += dz[r] * Lwh[r * LH + k].w; }
    }
  }
  for (int i = 0; i < LG * LH; i++) adam(&Lwh[i], gwh[i]);
  for (int i = 0; i < LG; i++) adam(&Lb[i], gb[i]);
  for (int t = 0; t < T; t++) for (int r = 0; r < LG; r++) { int i = r * 256 + Lx[t]; if (gwx[i] != 0) { adam(&Lwx[i], gwx[i]); gwx[i] = 0; } }
  for (int i = 0; i < 256 * LH; i++) adam(&Lwy[i], gwy[i]);
  for (int i = 0; i < 256; i++) adam(&Lby[i], gby[i]);
}
static void lstm_byte(int c) { /* the byte that step Lt predicted has arrived */
  Ly[Lt] = c; Lt++;
  if (Lt == LT) {
    lstm_train(LT);
    memcpy(Lh[0], Lh[LT], sizeof Lh[0]); memcpy(Lc[0], Lc[LT], sizeof Lc[0]);
    Lt = 0;
  }
  lstm_forward(Lt, c);
}
static int lstm_p1(void) { /* P(next bit = 1 | bits of this byte so far) from the byte distribution, 12-bit */
  int lo = (int)(c0 << (8 - bitpos)) & 255, width = 1 << (8 - bitpos), half = width >> 1;
  float num = 0, den = 1e-9f;
  for (int b = lo; b < lo + width; b++) { den += Lprob[b]; if (b >= lo + half) num += Lprob[b]; }
  int p = (int)(4096.0f * num / den);
  return p < 1 ? 1 : p > 4095 ? 4095 : p;
}
#endif

#ifndef WRTA
#define WRTA 0 /* word-transformed input: dictionary codes (>= 0x80) count as word bytes */
#endif
static inline int is_alpha(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (WRTA && c >= 0x80); }

static void byte_update(int c) {
  /* history + match model */
  buf[BI(pos)] = (U8)c; pos++;
#if LSTM
  lstm_byte(c);
#endif
#if XCTX
  IND1[c4 & 0xff] = (U16)((IND1[c4 & 0xff] << 8) | (U32)c);
  IND2[c4 & 0xffff] = ((IND2[c4 & 0xffff] << 8) | (U32)c) & 0xffffffu;
  if (word0) { U32 widx = word0 & 0xffff; WIND[widx] = (U16)((WIND[widx] << 8) | (U32)c); }
#endif
  c8 = (c8 << 8) | (c4 >> 24);
  c4 = (c4 << 8) | (U32)c;
#if XCTX
  { U32 two = c4 & 0xffff;
    if (two == 0x5b5bu) { wstate |= 1; vcount = 0; } else if (two == 0x5d5du) { wstate &= ~1u; wstate &= ~0x2000u; } /* [[ */
    if (two == 0x7b7bu) { wstate |= 2; vcount = 0; } else if (two == 0x7d7du) { wstate &= ~2u; wstate &= ~0x2000u; } /* {{ */
    if (c == '<') wstate = (wstate & ~0x1704u) | 4; else if (c == '>') wstate &= ~4u; /* <tag */
    else if (wstate & 4) {
      if (is_alpha(c) && !(wstate & 0x1000u)) wstate = (wstate & ~0x700u) | ((((wstate >> 8) * 33 + (U32)(c | 32)) & 7) << 8);
      else if (c > 0 && c <= 32) wstate |= 0x1000u;
    }
    if (c == '\n') wstate &= 0x5f07u; else if (two == 0x0a3du) wstate |= 8; /* \n= heading */
    if (two == 0x2727u) wstate ^= 16; if (c == '"') wstate ^= 32; /* '' " toggles */
    if (c == '(') { if ((wstate & 0xC0u) != 0xC0u) wstate += 64; }
    else if (c == ')') { if ((wstate & 0xC0u) != 0) wstate -= 64; } /* () nesting */
    if (c == '|' && (wstate & 0x4003u)) wstate |= 0x2000u; /* | separator in [[ {{ {| */
    if (two == 0x7b7cu && (pos < 3 || buf[BI(pos - 3)] == '\n')) { wstate |= 0x4000u; vcount = 0; } /* \n{| table */
    if (two == 0x7c7du && (pos < 3 || buf[BI(pos - 3)] == '\n')) wstate &= ~0x4000u; /* \n|} */
  }
  if (c == '.' || c == ',' || c == ';' || c == ':' || c == '!' || c == '?') lastpunc = (U32)c;
#endif
  if (is_alpha(c)) { word0 = hash32(word0 + 1, (U32)(c | 32)); wordlen = wordlen < 15 ? wordlen + 1 : 15; wordcase = (wordcase << 1) | (U32)(c < 'a'); }
  else { if (word0) { word2 = word1; word1 = word0; word0 = 0; } wordlen = 0; wordcase = 0; }
  if (c >= '0' && c <= '9') {
    U32 dpos = numctx & 0xffu;
    U32 fk = hash32(word1 + 1, dpos) & 0xffffu;
    NFLD[fk] = (U16)((NFLD[fk] << 8) | (U32)c);
    numctx++;
  } else {
    U32 d = numctx & 0xffu;
    if (d > 0) numctx = hash32(numctx >> 8, d) << 8;
    if (!is_alpha(c)) numctx = hash32(numctx >> 8, (U32)c) << 8;
    if (c <= 32) numctx = 0;
  }
  if (mlen > 0 && expected_byte == c) {
    mlen++;
    mptr++;
  } else {
    mlen = 0;
  }
  if (pos >= MINLEN) {
    U32 h = hash32(c4, (c8 & 0xffff) ^ 0x51ED27u) >> (32 - MHB);
    if (mlen == 0 && maxdist) {
      for (int i = 0; i < 4; i++) {
        U32 cand = MT[(h << 2) + i];
        if (cand > 0 && pos - cand <= maxdist && pos - cand < WIN) {
          U32 l = 0;
          while (l < 400 && l < cand && buf[BI(cand - 1 - l)] == buf[BI(pos - 1 - l)]) l++;
          if (l >= MINLEN && l > mlen) { mlen = l; mptr = cand; }
        }
      }
    }
    MT[(h << 2) + 3] = MT[(h << 2) + 2]; MT[(h << 2) + 2] = MT[(h << 2) + 1];
    MT[(h << 2) + 1] = MT[(h << 2) + 0]; MT[(h << 2) + 0] = pos;
  }
  if (mlen > 0 && (pos - mptr > maxdist || pos - mptr >= WIN)) mlen = 0;
  expected_byte = mlen > 0 ? buf[BI(mptr)] : -1;
#if MM2
  if (mlen2 > 0 && expected2 == c) { mlen2++; mptr2++; } else mlen2 = 0;
  if (pos >= MINLEN2) {
    U32 h2 = 0x2545F491u;
    for (U32 q = 1; q <= MINLEN2; q++) h2 = (h2 ^ buf[BI(pos - q)]) * 0x01000193u;
    h2 = hash32(h2, 0x77u) >> (32 - MHB);
    if (mlen2 == 0) {
      for (int i = 0; i < 4; i++) {
        U32 cand = MT2[(h2 << 2) + i];
        if (cand > 0 && pos - cand < WIN) {
          U32 l = 0;
          while (l < 400 && l < cand && buf[BI(cand - 1 - l)] == buf[BI(pos - 1 - l)]) l++;
          if (l >= MINLEN2 && l > mlen2) { mlen2 = l; mptr2 = cand; }
        }
      }
    }
    MT2[(h2 << 2) + 3] = MT2[(h2 << 2) + 2]; MT2[(h2 << 2) + 2] = MT2[(h2 << 2) + 1];
    MT2[(h2 << 2) + 1] = MT2[(h2 << 2) + 0]; MT2[(h2 << 2) + 0] = pos;
  }
  if (mlen2 > 0 && pos - mptr2 >= WIN) mlen2 = 0;
  expected2 = mlen2 > 0 ? buf[BI(mptr2)] : -1;
#endif
  /* context hashes for the next byte */
  H[0] = 0;
  H[1] = hash32(1, c4 & 0xff);
  H[2] = hash32(2, c4 & 0xffff);
  H[3] = hash32(3, c4 & 0xffffff);
  H[4] = hash32(4, c4);
  H[5] = hash32(hash32(5, c4), c8 & 0xffff);
  H[6] = hash32(6, word0 ^ (c4 & 0xff) * 0x10001u);
  H[7] = hash32(hash32(7, word0), word1);
#if EXTRA
  if (c == '[' || c == ']' || c == '{' || c == '}' || c == '|' || c == '<' || c == '>' || c == '=' || c == '\'' || c == '\n')
    spec = (spec << 8) | (U32)c;
  if (c == '\n') { prevline = linestart; linestart = pos; lpref = lcount = vcount = 0; }
  else {
    if (c > 32 && lcount < 4) { lpref = hash32(lpref, (U32)c); lcount++; }
    if (c == '|' || c == '\t') vcount++;
  }
  U32 col = pos - linestart, above = 0;
  if (prevline + col < linestart) above = buf[BI(prevline + col)];
  H[8] = hash32(8, c4 & 0xffff00u);
  H[9] = hash32(hash32(9, spec & 0xffff), c4 & 0xffff);
  H[10] = hash32(hash32(10, above), (c4 & 0xff) | ((col > 31 ? 31 : col) << 8));
#endif
#if NEWCTX
  H[8 + 3 * EXTRA] = hash32(hash32(hash32(11, word0), word1), word2);
  H[9 + 3 * EXTRA] = hash32(hash32(12, c4), c8 & 0xffffff);
  H[10 + 3 * EXTRA] = hash32(hash32(13, numctx), c4 & 0xffff);
#endif
#if XCTX
  { int o = 8 + 3 * EXTRA + 3 * NEWCTX;
    H[o] = hash32(hash32(14, c4 & 0xff), IND1[c4 & 0xff]);
    H[o + 1] = hash32(hash32(15, c4 & 0xffff), IND2[c4 & 0xffff]);
    H[o + 2] = hash32(16, (c4 >> 16) & 0xffff);
    H[o + 3] = hash32(hash32(17, wstate), word0 ^ (c4 & 0xff));
    H[o + 4] = hash32(hash32(18, word0), WIND[word0 & 0xffff]);
    H[o + 5] = hash32(hash32(19, word1), numctx ^ wstate);
    H[o + 6] = hash32(hash32(hash32(20, numctx), col > 63 ? 63 : col), wstate);
    H[o + 7] = hash32(hash32(21, lastpunc), word0);
    H[o + 8] = hash32(hash32(22, word1), NFLD[hash32(word1 + 1, numctx & 0xffu) & 0xffffu]);
    H[o + 9] = hash32(hash32(23, word0), wordcase);
    H[o + 10] = hash32(hash32(24, word0), word2);
    H[o + 11] = hash32(hash32(25, lpref), col > 127 ? 127 : col);
    H[o + 12] = hash32(hash32(26, lpref), word0);
    H[o + 13] = hash32(hash32(27, lpref), vcount); }
#endif
}

static int predict(void) {
  int k = 0;
  for (int qi = 0; qi < NIN; qi++) Xlr[qi] = 1;
#if NIB
  if ((bitpos & 3) == 0) {
    for (int i = 0; i < NCTX; i++) {
#if CHK
      { /* checksum in slot 0 of each 16-slot block; 2-way choice, replace the less-used block */
        U32 h = hash32(H[i], bitpos ? c0 : 0), chk = (hash32(h, 0x5bd1e995u) & 0xffffu) | 1u;
        U32 b0 = (h >> (32 - hb)) & ~15u, b1 = b0 ^ 16u;
        if (T[i][b0] == chk) base[i] = b0;
        else if (T[i][b1] == chk) base[i] = b1;
        else {
          U32 r = (T[i][b0 + 1] & 15) <= (T[i][b1 + 1] & 15) ? b0 : b1;
          for (U32 j = 1; j < 16; j++) T[i][r + j] = SLOT_INIT;
#if HIST
          memset(&HS[i][r], 0, 16 * sizeof(U16));
#endif
          T[i][r] = chk;
          base[i] = r;
        }
      }
#else
      base[i] = (hash32(H[i], bitpos ? c0 : 0) >> (32 - hb)) & ~15u;
#endif
#if defined(__GNUC__) || defined(__clang__)
      __builtin_prefetch(&T[i][base[i]]);
#endif
    }
  }
  U32 kb = (U32)(bitpos & 3), part = (1u << kb) | (c0 & ((1u << kb) - 1));
#endif
  for (int i = 0; i < NCTX; i++) {
#if NIB
    idx[i] = base[i] + part;
#else
    idx[i] = hash32(H[i], c0) >> (32 - hb);
#endif
#if DUAL
    int pp = (int)(T[i][idx[i]] >> 20);
    X[k++] = STRETCH(pp);
    X[k++] = STRETCH(slot_pf(T[i][idx[i]]));
    { U32 nci = T[i][idx[i]] & 15; int lrmi = nci < 6 ? 2 : 1; Xlr[k - 1] = lrmi; Xlr[k - 2] = lrmi; }
#else
    int pp = slot_p(T[i][idx[i]]);
    X[k++] = STRETCH(pp);
#endif
#if IN2
    X[k++] = (pp - 2048) >> 2;
#endif
#if HIST
    hsi[i] = i * 1024 + HS[i][idx[i]];
    X[k++] = STRETCH(slot_p(HSM[hsi[i]]));
#if DUAL
    Xlr[k - 1] = Xlr[k - 2];
#endif
#endif
  }
  /* match model: predicted bit if the current byte still agrees with the expected byte */
  int mstate = 0, matchX = 0;
  msm_i = -1;
  if (expected_byte >= 0 && ((U32)(expected_byte | 256) >> (8 - bitpos)) == c0) {
    int pbit = (expected_byte >> (7 - bitpos)) & 1;
    int lb = mlen > 63 ? 63 : (int)mlen;
    U32 dist = pos - mptr; int dlog = 0;
    while (dist > 31 && dlog < 15) { dist >>= 1; dlog++; }
    msm_i = (lb * 16 + dlog) * 2 + pbit;
    matchX = STRETCH(slot_p(MSM[msm_i]));
    X[k++] = matchX;
    mstate = lb < 16 ? 1 : (lb < 32 ? 2 : 3);
    mctx4 = 1 + lb * 2 + pbit; /* 1..128, table has 129 rows */
  } else {
    X[k++] = 0;
    mctx4 = 0;
  }
#if LSTM
  { int lp = lstm_p1(); X[k++] = STRETCH(lp); X[k++] = (lp - 2048) >> 2; }
#endif
#if MM2
  msm2_i = -1;
  if (expected2 >= 0 && ((U32)(expected2 | 256) >> (8 - bitpos)) == c0) {
    int lb2 = mlen2 >= 16 * 63 ? 63 : (int)(mlen2 >> 4);
    U32 dist2 = pos - mptr2; int dlog2 = 0;
    while (dist2 > 31 && dlog2 < 15) { dist2 >>= 1; dlog2++; }
    msm2_i = (lb2 * 16 + dlog2) * 2 + ((expected2 >> (7 - bitpos)) & 1);
    X[k++] = STRETCH(slot_p(MSM2[msm2_i]));
  } else X[k++] = 0;
#endif
  X[k++] = 256; /* bias */
  mstate = (mstate << 2) | (((numctx & 0xff) > 0) << 1) | (word0 != 0);
  wsel = (mstate * 256 + (int)c0) * NIN;
  I64 dot = 0;
  for (int i = 0; i < NIN; i++) dot += (I64)W[wsel + i] * X[i];
  int d = (int)(dot >> 16);
#if MIX2
  { int wl2 = (int)(wordlen > 3 ? 3 : wordlen);
    wsel2 = ((W2C0 ? (int)(((c4 & 255) << 8) | c0) : (int)(c4 & 255)) * 4 + wl2) * NIN; }
  I64 dot2 = 0;
  for (int i = 0; i < NIN; i++) dot2 += (I64)W2[wsel2 + i] * X[i];
  int d2 = (int)(dot2 >> 16);
  if (d > 2047) d = 2047; if (d < -2047) d = -2047;
  if (d2 > 2047) d2 = 2047; if (d2 < -2047) d2 = -2047;
  pmix1 = squash(d); pmix2 = squash(d2);
#if MIX3
  { /* confidence of the long contexts: how many of orders 2..6 have seen this slot before */
    int conf = 0;
    for (int i = 2; i <= 5; i++) conf += (T[i][idx[i]] & 15) > 1;
    /* specialize W3 for wiki structure (wstate: link, template, tag, heading) */
    wsel3 = (((wstate & 15) * 64) + (conf * 8) + bitpos) * NIN;
  }
  I64 dot3 = 0;
  for (int i = 0; i < NIN; i++) dot3 += (I64)W3[wsel3 + i] * X[i];
  int d3 = (int)(dot3 >> 16);
  if (d3 > 2047) d3 = 2047; if (d3 < -2047) d3 = -2047;
  pmix3 = squash(d3);
#if MIXF
  XF[0] = d; XF[1] = d2; XF[2] = d3; XF[3] = matchX; XF[4] = 256;
  { int wl2 = (int)(wordlen > 3 ? 3 : wordlen);
    wself = ((((wstate & 63) | ((wstate >> 2) & 0x1c0)) * 4 + wl2) * 256 + (int)c0) * 5; }
  { I64 df = 0; for (int i = 0; i < 5; i++) df += (I64)WF[wself + i] * XF[i];
    int dd = (int)(df >> 16); if (dd > 2047) dd = 2047; if (dd < -2047) dd = -2047; pmix = squash(dd); }
#else
  pmix = squash((d + d2 + d3) / 3);
#endif
#else
  pmix = squash((d + d2) >> 1);
#endif
#else
  pmix = squash(d);
  pmix1 = pmix;
#endif
  pa1 = apm_p(A1, (int)c0, pmix, &a1i, &a1w);
  pa2 = apm_p(A2, (int)(c0 | ((c4 & 0xff) << 8)), pmix, &a2i, &a2w);
  { int kf = 0;
    XF2[kf++] = STRETCH(pmix);
    XF2[kf++] = STRETCH(pmix1);
    XF2[kf++] = STRETCH(pmix2);
    XF2[kf++] = STRETCH(pa1);
    XF2[kf++] = STRETCH(pa2);
#if APM3
    { int pa3 = apm_p(A3, (int)(hash32(c4 & 0xffff, c0) >> 16), pmix, &a3i, &a3w);
      XF2[kf++] = STRETCH(pa3); }
#endif
#if APM5
    { int pa5 = apm_p(A5, (int)(hash32(word0 + 0x9u, c0) >> 16), pmix, &a5i, &a5w);
      XF2[kf++] = STRETCH(pa5); }
#endif
    XF2[kf++] = 256;
  }
  wself2 = (wsel / NIN) * NINF2;
  { I64 df2 = 0; for (int i = 0; i < NINF2; i++) df2 += (I64)WF2[wself2 + i] * XF2[i];
    int dd2 = (int)(df2 >> 16); if (dd2 > 2047) dd2 = 2047; if (dd2 < -2047) dd2 = -2047;
    pfin = squash(dd2); }
  int p = pfin;
  if (p < 1) p = 1;
  if (p > 4095) p = 4095;
  return p;
}

static void update(int y) {
#if DUAL
  for (int i = 0; i < NCTX; i++) slot_update2(&T[i][idx[i]], y, i < 2 ? 15 : LIMHI);
#else
  for (int i = 0; i < NCTX; i++) slot_update(&T[i][idx[i]], y, i < 2 ? 1023 : LIMHI);
#endif
  if (msm_i >= 0) slot_update(&MSM[msm_i], y, 1023);
#if MM2
  if (msm2_i >= 0) slot_update(&MSM2[msm2_i], y, 1023);
#endif
#if HIST
  for (int i = 0; i < NCTX; i++) {
    slot_update(&HSM[hsi[i]], y, 1023);
    HS[i][idx[i]] = hist_next(HS[i][idx[i]], y);
  }
#endif
#if LRDECAY
  int lrm = pos < (1u << 18) ? 4 : pos < (1u << 20) ? 3 : pos < (1u << 22) ? 2 : 1;
#else
  int lrm = 1;
#endif
  int err = ((y << 12) - pmix1) * LR * lrm * setlr(&WN1[wsel / NIN]);
  for (int i = 0; i < NIN; i++) {
    I32 w = W[wsel + i] + (I32)(((I64)X[i] * err * Xlr[i] + (1 << (ESH - 1))) >> ESH);
    if (w > (1 << 24)) w = 1 << 24;
    if (w < -(1 << 24)) w = -(1 << 24);
    W[wsel + i] = w;
  }
#if MIX2
  int err2 = ((y << 12) - pmix2) * LR * lrm * setlr(&WN2[wsel2 / NIN]);
  for (int i = 0; i < NIN; i++) {
    I32 w = W2[wsel2 + i] + (I32)(((I64)X[i] * err2 + (1 << (ESH - 1))) >> ESH);
    if (w > (1 << 24)) w = 1 << 24;
    if (w < -(1 << 24)) w = -(1 << 24);
    W2[wsel2 + i] = w;
  }
#endif
#if MIX3
  int err3 = ((y << 12) - pmix3) * LR * lrm * setlr(&WN3[wsel3 / NIN]);
  for (int i = 0; i < NIN; i++) {
    I32 w = W3[wsel3 + i] + (I32)(((I64)X[i] * err3 + (1 << (ESH - 1))) >> ESH);
    if (w > (1 << 24)) w = 1 << 24;
    if (w < -(1 << 24)) w = -(1 << 24);
    W3[wsel3 + i] = w;
  }
#endif
#if MIXF
  { int ef = ((y << 12) - pmix) * setlr(&WFN[wself / 5]);
    for (int i = 0; i < 5; i++) {
      I32 w = WF[wself + i] + (I32)(((I64)XF[i] * ef + (1 << (ESHF - 1))) >> ESHF);
      if (w > (1 << 20)) w = 1 << 20; if (w < -(1 << 20)) w = -(1 << 20);
      WF[wself + i] = w; } }
#endif
  { int ef2 = ((y << 12) - pfin) * setlr(&WFN2[wsel / NIN]);
    for (int i = 0; i < NINF2; i++) {
      I32 w = WF2[wself2 + i] + (I32)(((I64)XF2[i] * ef2 + (1 << (ESHF - 1))) >> ESHF);
      if (w > (1 << 20)) w = 1 << 20; if (w < -(1 << 20)) w = -(1 << 20);
      WF2[wself2 + i] = w; } }
#if APM3
  apm_update(A3, CA3, a3i, a3w, y, APMR);
#if APM5
  apm_update(A5, CA5, a5i, a5w, y, APMR);
#endif
#if APM4
  apm_update(A4, CA4, a4i, a4w, y, APMR);
#endif
#endif
  apm_update(A1, CA1, a1i, a1w, y, APMR);
  apm_update(A2, CA2, a2i, a2w, y, APMR);
  c0 = (c0 << 1) | (U32)y;
  bitpos++;
  if (bitpos == 8) {
    byte_update((int)(c0 & 255));
    c0 = 1;
    bitpos = 0;
  }
}

/* ---------- binary arithmetic coder (32-bit, carry-less) ---------- */

#ifdef COSTDUMP
#include <math.h>
static float *costs; /* measurement build only: bits spent per input byte */
#endif
#ifndef EZ_LIB
/* streaming encoder for the CLI: same bitstream as encode_all, but O(1) I/O memory */
static size_t encode_stream(FILE *fi, U32 n, FILE *fo) {
  size_t o = 0;
  for (U32 i = 0; i < n; i++) {
    int ch = getc(fi); if (ch < 0) ch = 0;
    for (int b = 7; b >= 0; b--) {
      int y = (ch >> b) & 1, p = predict();
      U32 r = x2 - x1, xm = x1 + (r >> 12) * (U32)p + (((r & 0xfff) * (U32)p) >> 12);
      if (y) x2 = xm; else x1 = xm + 1;
      update(y);
      while (((x1 ^ x2) & 0xff000000u) == 0) { putc((int)(x2 >> 24), fo); o++; x1 <<= 8; x2 = (x2 << 8) | 255; }
    }
  }
  for (int k = 24; k >= 0; k -= 8) { putc((int)((x1 >> k) & 255), fo); o++; }
  return o;
}
static void decode_stream(const U8 *in, size_t m, FILE *fo, U32 n) {
  size_t ip = 0;
  for (int i = 0; i < 4; i++) xv = (xv << 8) | (ip < m ? in[ip++] : 0);
  for (U32 i = 0; i < n; i++) {
    int c = 0;
    for (int b = 0; b < 8; b++) {
      int p = predict();
      U32 r = x2 - x1, xm = x1 + (r >> 12) * (U32)p + (((r & 0xfff) * (U32)p) >> 12);
      int y = xv <= xm;
      if (y) x2 = xm; else x1 = xm + 1;
      update(y);
      c = (c << 1) | y;
      while (((x1 ^ x2) & 0xff000000u) == 0) { x1 <<= 8; x2 = (x2 << 8) | 255; xv = (xv << 8) | (ip < m ? in[ip++] : 0); }
    }
    putc(c, fo);
  }
}
#endif
static size_t encode_all(const U8 *in, U32 n, U8 *out) {
  size_t o = 0;
#ifdef COSTDUMP
  costs = (float *)calloc(n, sizeof(float));
#endif
  for (U32 i = 0; i < n; i++) {
    for (int b = 7; b >= 0; b--) {
      int y = (in[i] >> b) & 1, p = predict();
#ifdef COSTDUMP
      costs[i] += (float)-log2((y ? p : 4096 - p) / 4096.0);
#endif
      U32 r = x2 - x1, xm = x1 + (r >> 12) * (U32)p + (((r & 0xfff) * (U32)p) >> 12);
      if (y) x2 = xm; else x1 = xm + 1;
      update(y);
      while (((x1 ^ x2) & 0xff000000u) == 0) {
        out[o++] = (U8)(x2 >> 24);
        x1 <<= 8;
        x2 = (x2 << 8) | 255;
      }
    }
  }
  out[o++] = (U8)(x1 >> 24);
  out[o++] = (U8)(x1 >> 16);
  out[o++] = (U8)(x1 >> 8);
  out[o++] = (U8)x1;
  return o;
}

static void decode_all(const U8 *in, size_t m, U8 *out, U32 n) {
  size_t ip = 0;
  for (int i = 0; i < 4; i++) xv = (xv << 8) | (ip < m ? in[ip++] : 0);
  for (U32 i = 0; i < n; i++) {
    int c = 0;
    for (int b = 0; b < 8; b++) {
      int p = predict();
      U32 r = x2 - x1, xm = x1 + (r >> 12) * (U32)p + (((r & 0xfff) * (U32)p) >> 12);
      int y = xv <= xm;
      if (y) x2 = xm; else x1 = xm + 1;
      update(y);
      c = (c << 1) | y;
      while (((x1 ^ x2) & 0xff000000u) == 0) {
        x1 <<= 8;
        x2 = (x2 << 8) | 255;
        xv = (xv << 8) | (ip < m ? in[ip++] : 0);
      }
    }
    out[i] = (U8)c;
  }
}

/* ---------- API shared by the CLI and the WebAssembly build ---------- */
/* archive: "EZ1" + flags byte + u32 length + u32 maxdist + coded bytes */
size_t ez_compress(const U8 *in, U32 n, U8 *out, U32 md, int table_bits) {
  maxdist = md;
  hb = (table_bits >= 16 && table_bits <= 27) ? table_bits : HB_DEFAULT;
  model_init(n);
  out[0] = 'E'; out[1] = 'Z'; out[2] = '1'; out[3] = (U8)hb;
  for (int i = 0; i < 4; i++) out[4 + i] = (U8)(n >> (8 * i));
  for (int i = 0; i < 4; i++) out[8 + i] = (U8)(md >> (8 * i));
  return 12 + encode_all(in, n, out + 12);
}
U32 ez_length(const U8 *a) { return a[4] | (a[5] << 8) | (a[6] << 16) | ((U32)a[7] << 24); }
int ez_decompress(const U8 *a, size_t m, U8 *out) {
  if (m < 12 || a[0] != 'E' || a[1] != 'Z' || a[2] != '1') return -1;
  U32 n = ez_length(a);
  maxdist = a[8] | (a[9] << 8) | (a[10] << 16) | ((U32)a[11] << 24);
  if (a[3] < 16 || a[3] > 24) return -1;
  hb = a[3];
  model_init(n);
  decode_all(a + 12, m - 12, out, n);
  return 0;
}

#ifndef EZ_LIB
int main(int argc, char **argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: edgezip c|d in out [maxdist] [table_bits 16-27]\n");
    return 1;
  }
  FILE *f = fopen(argv[2], "rb");
  if (!f) { perror(argv[2]); return 1; }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  clock_t t0 = clock();
  FILE *g = fopen(argv[3], "wb");
  if (!g) { perror(argv[3]); return 1; }
  if (argv[1][0] == 'c') { /* streaming: input read byte by byte, output written as produced */
    U32 md = argc > 4 ? (U32)strtoul(argv[4], 0, 10) : 0xffffffffu;
    int tb = argc > 5 ? atoi(argv[5]) : HB_DEFAULT;
    maxdist = md;
    hb = (tb >= 16 && tb <= 27) ? tb : HB_DEFAULT;
    model_init((U32)n);
    U8 hd[12] = {'E', 'Z', '1', (U8)hb};
    for (int i = 0; i < 4; i++) hd[4 + i] = (U8)((U32)n >> (8 * i));
    for (int i = 0; i < 4; i++) hd[8 + i] = (U8)(md >> (8 * i));
    fwrite(hd, 1, 12, g);
    size_t m = 12 + encode_stream(f, (U32)n, g);
    double s = (double)(clock() - t0) / CLOCKS_PER_SEC;
    fprintf(stderr, "%ld -> %zu bytes, %.4f bpc, %.2f s, %.2f MB/s\n", n, m, 8.0 * m / n, s, n / 1e6 / s);
  } else {
    U8 *in = (U8 *)malloc((size_t)n + 1);
    if (fread(in, 1, (size_t)n, f) != (size_t)n) { perror("read"); return 1; }
    if (n < 12 || in[0] != 'E' || in[1] != 'Z' || in[2] != '1' || in[3] < 16 || in[3] > 27) { fprintf(stderr, "bad archive\n"); return 1; }
    U32 len = ez_length(in);
    maxdist = in[8] | (in[9] << 8) | (in[10] << 16) | ((U32)in[11] << 24);
    hb = in[3];
    model_init(len);
    decode_stream(in + 12, (size_t)n - 12, g, len);
    double s = (double)(clock() - t0) / CLOCKS_PER_SEC;
    fprintf(stderr, "decoded %u bytes, %.2f s, %.2f MB/s\n", len, s, len / 1e6 / s);
  }
  fclose(f);
  fclose(g);
  return 0;
}
#endif
