/*******************************************************************************
    PRODIGAL (PROkaryotic DynamIc Programming Genefinding ALgorithm)
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle

    Code Author:  Doug Hyatt

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#include "sequence.h"

void rcom_seq(const unsigned char *seq, unsigned char *rseq,
              const unsigned char *useq, int len) {
  int i, slen = len * 2;
  for (i = 0; i < slen; i++) {
    if (test(seq, i) == 0) set(rseq, slen - i - 1 + (i % 2 == 0 ? -1 : 1));
  }
  for (i = 0; i < len; i++) {
    if (test(useq, i) == 1) {
      toggle(rseq, slen - 1 - i * 2);
      toggle(rseq, slen - 2 - i * 2);
    }
  }
}

double gc_content(const unsigned char *seq, int a, int b) {
  double sum = 0.0, gc = 0.0;
  int i;
  for (i = a; i <= b; i++) {
    if (is_gc(seq, i) == 1) gc++;
    sum++;
  }
  return sum > 0.0 ? (gc / sum) : 0.0;
}

int rframe(int fr, int slen) {
  int md = slen % 3 - 1;
  if (md == 0) md = 3;
  return md - fr;
}

int *calc_most_gc_frame(const unsigned char *seq, int slen) {
  int i, j, *fwd, *bwd, *tot, *gp;
  int win;

  if (slen <= 0) return NULL;
  gp = (int *)malloc((size_t)slen * sizeof(int));
  fwd = (int *)malloc((size_t)slen * sizeof(int));
  bwd = (int *)malloc((size_t)slen * sizeof(int));
  tot = (int *)malloc((size_t)slen * sizeof(int));
  if (fwd == NULL || bwd == NULL || gp == NULL || tot == NULL) {
    free(gp);
    free(fwd);
    free(bwd);
    free(tot);
    return NULL;
  }
  for (i = 0; i < slen; i++) {
    fwd[i] = 0;
    bwd[i] = 0;
    tot[i] = 0;
    gp[i] = -1;
  }

  for (i = 0; i < 3; i++) {
    for (j = i; j < slen; j++) {
      if (j < 3) fwd[j] = is_gc(seq, j);
      else fwd[j] = fwd[j - 3] + is_gc(seq, j);
      if (j < 3) bwd[slen - j - 1] = is_gc(seq, slen - j - 1);
      else bwd[slen - j - 1] = bwd[slen - j + 2] + is_gc(seq, slen - j - 1);
    }
  }
  for (i = 0; i < slen; i++) {
    tot[i] = fwd[i] + bwd[i] - is_gc(seq, i);
    if (i - WINDOW / 2 >= 0) tot[i] -= fwd[i - WINDOW / 2];
    if (i + WINDOW / 2 < slen) tot[i] -= bwd[i + WINDOW / 2];
  }
  free(fwd);
  free(bwd);
  for (i = 0; i < slen - 2; i += 3) {
    win = max_fr(tot[i], tot[i + 1], tot[i + 2]);
    for (j = 0; j < 3; j++) gp[i + j] = win;
  }
  free(tot);
  return gp;
}

int calc_mer_bg(int len, const unsigned char *seq, const unsigned char *rseq,
                int slen, double *bg) {
  int i, glob = 0, size = 1;
  int *counts;

  for (i = 1; i <= len; i++) size *= 4;
  if (slen < len) {
    for (i = 0; i < size; i++) bg[i] = 0.0;
    return 0;
  }
  counts = (int *)calloc((size_t)size, sizeof(int));
  if (counts == NULL) return -1;
  for (i = 0; i < slen - len + 1; i++) {
    counts[mer_ndx(len, seq, i)]++;
    counts[mer_ndx(len, rseq, i)]++;
    glob += 2;
  }
  if (glob > 0) {
    for (i = 0; i < size; i++) bg[i] = (double)(counts[i] * 1.0) / (glob * 1.0);
  } else {
    for (i = 0; i < size; i++) bg[i] = 0.0;
  }
  free(counts);
  return 0;
}

int shine_dalgarno_exact(const unsigned char *seq, int pos, int start,
                         const double *rwt) {
  int i, j, k, mism, rdis, limit, max_val, cur_val = 0;
  double match[6], cur_ctr, dis_flag;

  limit = imin(6, start - 4 - pos);
  for (i = limit; i < 6; i++) match[i] = -10.0;

  for (i = 0; i < limit; i++) {
    if (pos + i < 0) {
      match[i] = -10.0;
      continue;
    }
    if (i % 3 == 0 && is_a(seq, pos + i) == 1) match[i] = 2.0;
    else if (i % 3 != 0 && is_g(seq, pos + i) == 1) match[i] = 3.0;
    else match[i] = -10.0;
  }

  max_val = 0;
  for (i = limit; i >= 3; i--) {
    for (j = 0; j <= limit - i; j++) {
      cur_ctr = -2.0;
      mism = 0;
      for (k = j; k < j + i; k++) {
        cur_ctr += match[k];
        if (match[k] < 0.0) mism++;
      }
      if (mism > 0) continue;
      rdis = start - (pos + j + i);
      if (rdis < 5 && i < 5) dis_flag = 2;
      else if (rdis < 5 && i >= 5) dis_flag = 1;
      else if (rdis > 10 && rdis <= 12 && i < 5) dis_flag = 1;
      else if (rdis > 10 && rdis <= 12 && i >= 5) dis_flag = 2;
      else if (rdis >= 13) dis_flag = 3;
      else dis_flag = 0;
      if (rdis > 15 || cur_ctr < 6.0) continue;

      if (cur_ctr < 6.0) cur_val = 0;
      else if (cur_ctr == 6.0 && dis_flag == 2) cur_val = 1;
      else if (cur_ctr == 6.0 && dis_flag == 3) cur_val = 2;
      else if (cur_ctr == 8.0 && dis_flag == 3) cur_val = 3;
      else if (cur_ctr == 9.0 && dis_flag == 3) cur_val = 3;
      else if (cur_ctr == 6.0 && dis_flag == 1) cur_val = 6;
      else if (cur_ctr == 11.0 && dis_flag == 3) cur_val = 10;
      else if (cur_ctr == 12.0 && dis_flag == 3) cur_val = 10;
      else if (cur_ctr == 14.0 && dis_flag == 3) cur_val = 10;
      else if (cur_ctr == 8.0 && dis_flag == 2) cur_val = 11;
      else if (cur_ctr == 9.0 && dis_flag == 2) cur_val = 11;
      else if (cur_ctr == 8.0 && dis_flag == 1) cur_val = 12;
      else if (cur_ctr == 9.0 && dis_flag == 1) cur_val = 12;
      else if (cur_ctr == 6.0 && dis_flag == 0) cur_val = 13;
      else if (cur_ctr == 8.0 && dis_flag == 0) cur_val = 15;
      else if (cur_ctr == 9.0 && dis_flag == 0) cur_val = 16;
      else if (cur_ctr == 11.0 && dis_flag == 2) cur_val = 20;
      else if (cur_ctr == 11.0 && dis_flag == 1) cur_val = 21;
      else if (cur_ctr == 11.0 && dis_flag == 0) cur_val = 22;
      else if (cur_ctr == 12.0 && dis_flag == 2) cur_val = 20;
      else if (cur_ctr == 12.0 && dis_flag == 1) cur_val = 23;
      else if (cur_ctr == 12.0 && dis_flag == 0) cur_val = 24;
      else if (cur_ctr == 14.0 && dis_flag == 2) cur_val = 25;
      else if (cur_ctr == 14.0 && dis_flag == 1) cur_val = 26;
      else if (cur_ctr == 14.0 && dis_flag == 0) cur_val = 27;

      if (rwt[cur_val] < rwt[max_val]) continue;
      if (rwt[cur_val] == rwt[max_val] && cur_val < max_val) continue;
      max_val = cur_val;
    }
  }

  return max_val;
}

int shine_dalgarno_mm(const unsigned char *seq, int pos, int start,
                      const double *rwt) {
  int i, j, k, mism, rdis, limit, max_val, cur_val = 0;
  double match[6], cur_ctr, dis_flag;

  limit = imin(6, start - 4 - pos);
  for (i = limit; i < 6; i++) match[i] = -10.0;

  for (i = 0; i < limit; i++) {
    if (pos + i < 0) {
      match[i] = -10.0;
      continue;
    }
    if (i % 3 == 0) {
      if (is_a(seq, pos + i) == 1) match[i] = 2.0;
      else match[i] = -3.0;
    } else {
      if (is_g(seq, pos + i) == 1) match[i] = 3.0;
      else match[i] = -2.0;
    }
  }

  max_val = 0;
  for (i = limit; i >= 5; i--) {
    for (j = 0; j <= limit - i; j++) {
      cur_ctr = -2.0;
      mism = 0;
      for (k = j; k < j + i; k++) {
        cur_ctr += match[k];
        if (match[k] < 0.0) mism++;
        if (match[k] < 0.0 && (k <= j + 1 || k >= j + i - 2)) cur_ctr -= 10.0;
      }
      if (mism != 1) continue;
      rdis = start - (pos + j + i);
      if (rdis < 5) dis_flag = 1;
      else if (rdis > 10 && rdis <= 12) dis_flag = 2;
      else if (rdis >= 13) dis_flag = 3;
      else dis_flag = 0;
      if (rdis > 15 || cur_ctr < 6.0) continue;

      if (cur_ctr < 6.0) cur_val = 0;
      else if (cur_ctr == 6.0 && dis_flag == 3) cur_val = 2;
      else if (cur_ctr == 7.0 && dis_flag == 3) cur_val = 2;
      else if (cur_ctr == 9.0 && dis_flag == 3) cur_val = 3;
      else if (cur_ctr == 6.0 && dis_flag == 2) cur_val = 4;
      else if (cur_ctr == 6.0 && dis_flag == 1) cur_val = 5;
      else if (cur_ctr == 6.0 && dis_flag == 0) cur_val = 9;
      else if (cur_ctr == 7.0 && dis_flag == 2) cur_val = 7;
      else if (cur_ctr == 7.0 && dis_flag == 1) cur_val = 8;
      else if (cur_ctr == 7.0 && dis_flag == 0) cur_val = 14;
      else if (cur_ctr == 9.0 && dis_flag == 2) cur_val = 17;
      else if (cur_ctr == 9.0 && dis_flag == 1) cur_val = 18;
      else if (cur_ctr == 9.0 && dis_flag == 0) cur_val = 19;

      if (rwt[cur_val] < rwt[max_val]) continue;
      if (rwt[cur_val] == rwt[max_val] && cur_val < max_val) continue;
      max_val = cur_val;
    }
  }

  return max_val;
}
