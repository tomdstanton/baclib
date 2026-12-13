/*******************************************************************************
    PRODIGAL (PROkaryotic DynamIc Programming Genefinding ALgorithm)
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle

    Code Author:  Doug Hyatt

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#ifndef PRODIGAL_SEQ_H_
#define PRODIGAL_SEQ_H_

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "bitmap.h"
#include "training.h"

#define WINDOW 120
#define MASK_SIZE 50
#define ATG 0
#define GTG 1
#define TTG 2
#define STOP 3

typedef struct _mask {
  int begin;
  int end;
} mask;

void rcom_seq(const unsigned char *seq, unsigned char *rseq,
              const unsigned char *useq, int len);

/* Fast 2-bit base extraction (requires >= 4 zero-padded tail bytes in seq) */
static inline unsigned int prodigal_base2(const unsigned char *seq, int n) {
  return ((unsigned int)seq[n >> 2] >> ((n & 3) * 2)) & 3u;
}

static inline int is_a(const unsigned char *seq, int n) {
  return prodigal_base2(seq, n) == 0u;
}

static inline int is_g(const unsigned char *seq, int n) {
  return prodigal_base2(seq, n) == 1u;
}

static inline int is_c(const unsigned char *seq, int n) {
  return prodigal_base2(seq, n) == 2u;
}

static inline int is_t(const unsigned char *seq, int n) {
  return prodigal_base2(seq, n) == 3u;
}

static inline int is_n(const unsigned char *useq, int n) {
  return test(useq, n) != 0;
}

static inline int is_gc(const unsigned char *seq, int n) {
  unsigned int v = prodigal_base2(seq, n);
  return (int)((v ^ (v >> 1)) & 1u);
}

static inline int mer_ndx(int len, const unsigned char *seq, int pos) {
#if (defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)) || \
    defined(__aarch64__) || defined(__x86_64__) || defined(_M_ARM64) || defined(_M_X64)
  uint32_t w;
  memcpy(&w, &seq[pos >> 2], sizeof(w));
  return (int)((w >> ((pos & 3) * 2)) & ((1u << (2 * len)) - 1u));
#else
  int i, ndx = 0;
  for (i = 0; i < 2 * len; i++) ndx |= (int)(test(seq, pos * 2 + i) << i);
  return ndx;
#endif
}

static inline int is_atg(const unsigned char *seq, int n) {
  return mer_ndx(3, seq, n) == 28;
}

static inline int is_gtg(const unsigned char *seq, int n) {
  return mer_ndx(3, seq, n) == 29;
}

static inline int is_ttg(const unsigned char *seq, int n) {
  return mer_ndx(3, seq, n) == 31;
}

static inline int is_stop(const unsigned char *seq, int n,
                          const struct _training *tinf) {
  int cod = mer_ndx(3, seq, n);
  int tt = tinf->trans_table;
  if (tt == 11 || tt == 1) {
    return (cod == 3 || cod == 7 || cod == 19) ? 1 : 0;
  }
  /* TAG (19) */
  if (cod == 19) {
    return (tt == 6 || tt == 15 || tt == 16 || tt == 22) ? 0 : 1;
  }
  /* TGA (7) */
  if (cod == 7) {
    if ((tt >= 2 && tt <= 5) || tt == 9 || tt == 10 || tt == 13 || tt == 14 ||
        tt == 21 || tt == 25)
      return 0;
    return 1;
  }
  /* TAA (3) */
  if (cod == 3) {
    return (tt == 6 || tt == 14) ? 0 : 1;
  }
  /* Code 2: AGA (4) / AGG (20) */
  if (tt == 2 && (cod == 4 || cod == 20)) return 1;
  /* Code 22: TCA (11) */
  if (tt == 22 && cod == 11) return 1;
  /* Code 23: TTA (15) */
  if (tt == 23 && cod == 15) return 1;
  return 0;
}

static inline int is_start(const unsigned char *seq, int n,
                           const struct _training *tinf) {
  int cod = mer_ndx(3, seq, n);
  int tt = tinf->trans_table;
  if (tt == 11 || tt == 4) {
    return (cod == 28 || cod == 29 || cod == 31) ? 1 : 0;
  }
  if (cod == 28) return 1; /* ATG */
  if (tt == 1 || tt == 3 || tt == 6 || tt == 10 || tt == 12 || tt == 14 ||
      tt == 15 || tt == 16 || tt == 22)
    return 0;
  if (cod == 29) return 1; /* GTG */
  if (cod == 31) {         /* TTG */
    if (tt < 4 || tt == 9 || (tt >= 21 && tt < 25)) return 0;
    return 1;
  }
  return 0;
}

static inline int imin(int x, int y) { return (x < y) ? x : y; }

static inline int max_fr(int n1, int n2, int n3) {
  if (n1 > n2) return (n1 > n3) ? 0 : 2;
  return (n2 > n3) ? 1 : 2;
}

double gc_content(const unsigned char *seq, int a, int b);
int rframe(int fr, int slen);
int *calc_most_gc_frame(const unsigned char *seq, int slen);
int calc_mer_bg(int len, const unsigned char *seq, const unsigned char *rseq,
                int slen, double *bg);
int shine_dalgarno_exact(const unsigned char *seq, int pos, int start,
                         const double *rwt);
int shine_dalgarno_mm(const unsigned char *seq, int pos, int start,
                      const double *rwt);

#endif
