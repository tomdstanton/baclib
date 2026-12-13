/*******************************************************************************
    AVX2 SIMD Node-Connection Skip Filter for Prodigal v2.6.3
    Copyright (C) 2020-2025 Martin Larralde <martin.larralde@embl.de>
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle (Doug Hyatt)

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#include "prodigal_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

void prodigal_skippable_avx2(const uint8_t *PRODIGAL_RESTRICT strands,
                             const uint8_t *PRODIGAL_RESTRICT types,
                             const uint8_t *PRODIGAL_RESTRICT frames,
                             int min, int i,
                             uint8_t *PRODIGAL_RESTRICT skip) {
  const __m256i all_stops = _mm256_set1_epi8(STOP);
  const __m256i all_fwd   = _mm256_set1_epi8(1);
  const __m256i n2_fwd    = _mm256_cmpeq_epi8(_mm256_set1_epi8((char)strands[i]),
                                              all_fwd);
  const __m256i n2_types  = _mm256_set1_epi8((char)types[i]);
  const __m256i n2_frames = _mm256_set1_epi8((char)frames[i]);
  const __m256i n2_is_stop = _mm256_cmpeq_epi8(n2_types, all_stops);

  int j = min;
  for (; j + 32 <= i; j += 32) {
    __m256i n1_fwd =
        _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)&strands[j]),
                          all_fwd);
    __m256i n1_types  = _mm256_loadu_si256((const __m256i *)&types[j]);
    __m256i n1_frames = _mm256_loadu_si256((const __m256i *)&frames[j]);
    __m256i n1_is_stop  = _mm256_cmpeq_epi8(n1_types, all_stops);
    __m256i same_strand = _mm256_cmpeq_epi8(n1_fwd, n2_fwd);
    __m256i same_frame  = _mm256_cmpeq_epi8(n1_frames, n2_frames);

    /* _mm256_andnot_si256(a, b) computes (~a) & b */
    __m256i x0 = _mm256_andnot_si256(n1_is_stop,
                                     _mm256_andnot_si256(n2_is_stop, same_strand));
    __m256i x1 = _mm256_andnot_si256(n1_is_stop,
                                     _mm256_andnot_si256(n2_fwd, n1_fwd));
    __m256i x2 = _mm256_and_si256(_mm256_andnot_si256(n1_fwd, n1_is_stop),
                                  n2_fwd);
    __m256i x3 = _mm256_and_si256(
        _mm256_andnot_si256(n1_fwd,
                            _mm256_andnot_si256(n1_is_stop, n2_is_stop)),
        n2_fwd);
    __m256i diff_frame_same = _mm256_andnot_si256(same_frame, same_strand);
    __m256i x4 = _mm256_and_si256(
        _mm256_andnot_si256(n1_is_stop, _mm256_and_si256(diff_frame_same, n1_fwd)),
        n2_is_stop);
    __m256i x5 = _mm256_andnot_si256(
        n2_is_stop,
        _mm256_and_si256(_mm256_andnot_si256(n1_fwd, diff_frame_same),
                         n1_is_stop));

    __m256i s = _mm256_or_si256(
        _mm256_or_si256(_mm256_or_si256(x0, x1), _mm256_or_si256(x2, x3)),
        _mm256_or_si256(x4, x5));
    _mm256_storeu_si256((__m256i *)&skip[j], s);
  }
  for (; j < i; j++) {
    prodigal_skippable_single(strands, types, frames, j, i, skip);
  }
}
#else
int prodigal_avx2_unused_tu(void) { return 0; }
#endif
