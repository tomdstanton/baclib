/*******************************************************************************
    SIMD Node-Connection Skip Filter for Prodigal v2.6.3
    Copyright (C) 2020-2025 Martin Larralde <martin.larralde@embl.de>
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle (Doug Hyatt)

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#ifndef PRODIGAL_SIMD_H_
#define PRODIGAL_SIMD_H_

#include <stdint.h>
#include "node.h"

#ifdef _MSC_VER
#define PRODIGAL_RESTRICT __restrict
#else
#define PRODIGAL_RESTRICT restrict
#endif

/* SIMD backend IDs passed from Rust CPU feature detection */
#define PRODIGAL_SIMD_GENERIC 0
#define PRODIGAL_SIMD_NEON    1
#define PRODIGAL_SIMD_AVX2    2

struct _prodigal_dp_buf {
  uint8_t *strands;
  uint8_t *types;
  uint8_t *frames;
  uint8_t *skip;
  int cap;
  int simd_mode;
};

int prodigal_dp_buf_ensure(struct _prodigal_dp_buf *buf, int nn);
void prodigal_dp_buf_free(struct _prodigal_dp_buf *buf);
void prodigal_dp_buf_index(struct _prodigal_dp_buf *buf,
                           const struct _node *nod, int nn);

static inline void prodigal_skippable_single(
    const uint8_t *PRODIGAL_RESTRICT strands,
    const uint8_t *PRODIGAL_RESTRICT types,
    const uint8_t *PRODIGAL_RESTRICT frames,
    int j, int i, uint8_t *PRODIGAL_RESTRICT skip) {
  uint_fast8_t n1_strand = strands[j];
  uint_fast8_t n1_frame  = frames[j];
  uint_fast8_t n1_type   = types[j];

  uint_fast8_t n2_strand = strands[i];
  uint_fast8_t n2_frame  = frames[i];
  uint_fast8_t n2_type   = types[i];

  skip[j] = (uint8_t)(
      (n1_type != STOP && n2_type != STOP && n1_strand == n2_strand) |
      (n1_strand == 1 && n1_type != STOP && n2_strand != 1) |
      (n1_strand != 1 && n1_type == STOP && n2_strand == 1) |
      (n1_strand != 1 && n1_type != STOP && n2_strand == 1 && n2_type == STOP) |
      (n1_strand == n2_strand && n1_strand == 1 && n1_type != STOP &&
       n2_type == STOP && n1_frame != n2_frame) |
      (n1_strand == n2_strand && n1_strand != 1 && n1_type == STOP &&
       n2_type != STOP && n1_frame != n2_frame));
}

void prodigal_skippable_generic(const uint8_t *PRODIGAL_RESTRICT strands,
                                const uint8_t *PRODIGAL_RESTRICT types,
                                const uint8_t *PRODIGAL_RESTRICT frames,
                                int min, int i,
                                uint8_t *PRODIGAL_RESTRICT skip);

#if defined(__aarch64__) || defined(_M_ARM64)
void prodigal_skippable_neon(const uint8_t *PRODIGAL_RESTRICT strands,
                             const uint8_t *PRODIGAL_RESTRICT types,
                             const uint8_t *PRODIGAL_RESTRICT frames,
                             int min, int i,
                             uint8_t *PRODIGAL_RESTRICT skip);
#endif

#if defined(__x86_64__) || defined(_M_X64)
void prodigal_skippable_avx2(const uint8_t *PRODIGAL_RESTRICT strands,
                             const uint8_t *PRODIGAL_RESTRICT types,
                             const uint8_t *PRODIGAL_RESTRICT frames,
                             int min, int i,
                             uint8_t *PRODIGAL_RESTRICT skip);
#endif

void prodigal_compute_skippable(const struct _prodigal_dp_buf *buf,
                                int min, int i);

#endif
