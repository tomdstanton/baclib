/*******************************************************************************
    SIMD Node-Connection Skip Filter for Prodigal v2.6.3
    Copyright (C) 2020-2025 Martin Larralde <martin.larralde@embl.de>
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle (Doug Hyatt)

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#include <stdlib.h>
#include "prodigal_simd.h"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

int prodigal_dp_buf_ensure(struct _prodigal_dp_buf *buf, int nn) {
  int need = nn + 64;
  uint8_t *s, *t, *f, *sk;
  if (need <= buf->cap) return 0;
  int new_cap = (buf->cap > 0) ? buf->cap : 1024;
  while (new_cap < need) {
    if (new_cap > 1073741823) return -1;
    new_cap *= 2;
  }
  s = (uint8_t *)realloc(buf->strands, (size_t)new_cap);
  if (s == NULL) return -1;
  buf->strands = s;
  t = (uint8_t *)realloc(buf->types, (size_t)new_cap);
  if (t == NULL) return -1;
  buf->types = t;
  f = (uint8_t *)realloc(buf->frames, (size_t)new_cap);
  if (f == NULL) return -1;
  buf->frames = f;
  sk = (uint8_t *)realloc(buf->skip, (size_t)new_cap);
  if (sk == NULL) return -1;
  buf->skip = sk;
  buf->cap = new_cap;
  return 0;
}

void prodigal_dp_buf_free(struct _prodigal_dp_buf *buf) {
  free(buf->strands);
  free(buf->types);
  free(buf->frames);
  free(buf->skip);
  buf->strands = NULL;
  buf->types = NULL;
  buf->frames = NULL;
  buf->skip = NULL;
  buf->cap = 0;
}

void prodigal_dp_buf_index(struct _prodigal_dp_buf *buf,
                           const struct _node *nod, int nn) {
  int k;
  for (k = 0; k < nn; k++) {
    buf->strands[k] = (nod[k].strand == 1) ? 1 : 0;
    buf->types[k] = (uint8_t)nod[k].type;
    buf->frames[k] = (uint8_t)(nod[k].ndx % 3);
  }
}

void prodigal_skippable_generic(const uint8_t *PRODIGAL_RESTRICT strands,
                                const uint8_t *PRODIGAL_RESTRICT types,
                                const uint8_t *PRODIGAL_RESTRICT frames,
                                int min, int i,
                                uint8_t *PRODIGAL_RESTRICT skip) {
  int j;
  for (j = min; j < i; j++) {
    prodigal_skippable_single(strands, types, frames, j, i, skip);
  }
}

#if defined(__aarch64__) || defined(_M_ARM64)
void prodigal_skippable_neon(const uint8_t *PRODIGAL_RESTRICT strands,
                             const uint8_t *PRODIGAL_RESTRICT types,
                             const uint8_t *PRODIGAL_RESTRICT frames,
                             int min, int i,
                             uint8_t *PRODIGAL_RESTRICT skip) {
  const uint8x16_t all_stops = vdupq_n_u8(STOP);
  const uint8x16_t all_fwd   = vdupq_n_u8(1);
  const uint8x16_t n2_fwd    = vceqq_u8(vdupq_n_u8(strands[i]), all_fwd);
  const uint8x16_t n2_types  = vdupq_n_u8(types[i]);
  const uint8x16_t n2_frames = vdupq_n_u8(frames[i]);
  const uint8x16_t n2_is_stop = vceqq_u8(n2_types, all_stops);

  int j = min;
  for (; j + 16 <= i; j += 16) {
    uint8x16_t n1_fwd    = vceqq_u8(vld1q_u8(&strands[j]), all_fwd);
    uint8x16_t n1_types  = vld1q_u8(&types[j]);
    uint8x16_t n1_frames = vld1q_u8(&frames[j]);
    uint8x16_t n1_is_stop = vceqq_u8(n1_types, all_stops);
    uint8x16_t same_strand = vceqq_u8(n1_fwd, n2_fwd);
    uint8x16_t same_frame  = vceqq_u8(n1_frames, n2_frames);

    uint8x16_t x0 = vbicq_u8(vbicq_u8(same_strand, n2_is_stop), n1_is_stop);
    uint8x16_t x1 = vbicq_u8(vbicq_u8(n1_fwd, n2_fwd), n1_is_stop);
    uint8x16_t x2 = vandq_u8(vbicq_u8(n1_is_stop, n1_fwd), n2_fwd);
    uint8x16_t x3 = vandq_u8(vbicq_u8(vbicq_u8(n2_is_stop, n1_is_stop), n1_fwd),
                             n2_fwd);
    uint8x16_t diff_frame_same = vbicq_u8(same_strand, same_frame);
    uint8x16_t x4 = vandq_u8(vbicq_u8(vandq_u8(diff_frame_same, n1_fwd),
                                      n1_is_stop),
                             n2_is_stop);
    uint8x16_t x5 = vbicq_u8(vandq_u8(vbicq_u8(diff_frame_same, n1_fwd),
                                      n1_is_stop),
                             n2_is_stop);

    uint8x16_t s = vorrq_u8(vorrq_u8(vorrq_u8(x0, x1), vorrq_u8(x2, x3)),
                            vorrq_u8(x4, x5));
    vst1q_u8(&skip[j], s);
  }
  for (; j < i; j++) {
    prodigal_skippable_single(strands, types, frames, j, i, skip);
  }
}
#endif

void prodigal_compute_skippable(const struct _prodigal_dp_buf *buf,
                                int min, int i) {
#if defined(__aarch64__) || defined(_M_ARM64)
  if (buf->simd_mode == PRODIGAL_SIMD_NEON) {
    prodigal_skippable_neon(buf->strands, buf->types, buf->frames, min, i,
                            buf->skip);
    return;
  }
#endif
#if defined(__x86_64__) || defined(_M_X64)
  if (buf->simd_mode == PRODIGAL_SIMD_AVX2) {
    prodigal_skippable_avx2(buf->strands, buf->types, buf->frames, min, i,
                            buf->skip);
    return;
  }
#endif
  prodigal_skippable_generic(buf->strands, buf->types, buf->frames, min, i,
                             buf->skip);
}
