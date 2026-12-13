//! Zero-transpose 4x4 dinucleotide `SimdLut16` / `SimdLut32` + IC-early-exit motif orientation compiler & scanner.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
use crate::soa::simd::neon_movemask_nibble;
use crate::soa::simd::{SimdLut16, SimdLut32};

use super::pvalue::{PreparedPssm, TailCdfTable};

// 2. Zero-Transpose 4x4 Dinucleotide `SimdLut16` / `SimdLut32` + IC-Early-Exit Scanner --------------------------------

#[derive(Copy, Clone)]
struct DnaPairStep {
    c0: usize,
    c1: usize, // `usize::MAX` when single odd trailing column
    lut: SimdLut16,
    q_max: u8,
}

#[derive(Copy, Clone)]
struct GenColStep {
    col: usize,
    lut: SimdLut32,
    q_max: u8,
}

enum Stage1Filter {
    DnaPairs {
        steps: Vec<DnaPairStep>,
        core_steps: usize,
        core_thresh: u8,
        q_thresh: u8,
    },
    GeneralCols {
        steps: Vec<GenColStep>,
        core_steps: usize,
        core_thresh: u8,
        q_thresh: u8,
    },
}

pub(super) struct CompiledOrientation {
    pub(super) motif_idx: u32,
    pub(super) strand: i8,
    pub(super) len: usize,
    thresh_tol: f64,
    pub(super) impossible: bool,
    ascii_f32: Vec<[f32; 256]>,
    eval_order: Vec<usize>,
    suffix_max: Vec<f32>,
    filter: Stage1Filter,
    tail_cdf: TailCdfTable,
}

#[derive(Copy, Clone)]
pub(super) struct RawHit {
    pub(super) seq_idx: u32,
    pub(super) motif_idx: u32,
    pub(super) start: i32,
    pub(super) end: i32,
    pub(super) strand: i8,
    pub(super) score: f32,
    pub(super) pvalue: f32,
}

/// Resolve IUPAC nucleotide mask over `symbols` (`b"ACGT"` or `b"ACGU"`).
fn iupac_mask_for_byte(b: u8, symbols: &[u8]) -> u32 {
    if symbols.len() != 4 {
        return 0;
    }
    let up = b.to_ascii_uppercase();
    let mut mask = 0u32;
    let matches_base = |target: u8| {
        for (idx, &sym) in symbols.iter().enumerate() {
            let su = sym.to_ascii_uppercase();
            if su == target || (target == b'T' && su == b'U') || (target == b'U' && su == b'T') {
                return 1u32 << idx;
            }
        }
        0
    };
    match up {
        b'A' => mask |= matches_base(b'A'),
        b'C' => mask |= matches_base(b'C'),
        b'G' => mask |= matches_base(b'G'),
        b'T' | b'U' => mask |= matches_base(b'T'),
        b'R' => mask |= matches_base(b'A') | matches_base(b'G'),
        b'Y' => mask |= matches_base(b'C') | matches_base(b'T'),
        b'S' => mask |= matches_base(b'C') | matches_base(b'G'),
        b'W' => mask |= matches_base(b'A') | matches_base(b'T'),
        b'K' => mask |= matches_base(b'G') | matches_base(b'T'),
        b'M' => mask |= matches_base(b'A') | matches_base(b'C'),
        b'B' => mask |= matches_base(b'C') | matches_base(b'G') | matches_base(b'T'),
        b'D' => mask |= matches_base(b'A') | matches_base(b'G') | matches_base(b'T'),
        b'H' => mask |= matches_base(b'A') | matches_base(b'C') | matches_base(b'T'),
        b'V' => mask |= matches_base(b'A') | matches_base(b'C') | matches_base(b'G'),
        b'N' => mask = 0xF,
        _ => {}
    }
    mask
}

impl CompiledOrientation {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compile(
        motif_idx: u32,
        strand: i8,
        probs: &[f32],
        log_odds: &[f32],
        len: usize,
        k: usize,
        symbols: &[u8],
        bg: &[f32],
        thresh: f64,
        is_dna4: bool,
    ) -> Self {
        let prep = PreparedPssm::new(log_odds, len, k, bg);
        let thresh_tol = thresh - 1e-5;
        if len == 0 || thresh_tol > prep.max_score {
            return Self {
                motif_idx,
                strand,
                len,
                thresh_tol,
                impossible: true,
                ascii_f32: Vec::new(),
                eval_order: Vec::new(),
                suffix_max: Vec::new(),
                filter: Stage1Filter::GeneralCols {
                    steps: Vec::new(),
                    core_steps: 0,
                    core_thresh: 255,
                    q_thresh: 255,
                },
                tail_cdf: TailCdfTable {
                    base_q: 0,
                    delta: 0.0,
                    inv_g: 1e4,
                    cdf: Vec::new(),
                },
            };
        }

        // Build per-column 256-entry exact `f32` ASCII lookup table (with FIMO IUPAC log-odds)
        let bg_norm = &prep.bg;

        let mut ascii_f32 = vec![[0.0f32; 256]; len];
        let mut col_ic = vec![0.0f64; len];
        for i in 0..len {
            let p_row = &probs[i * k..(i + 1) * k];
            let lo_row = &log_odds[i * k..(i + 1) * k];
            let mut ic = 0.0f64;
            for a in 0..k {
                let pa = f64::from(p_row[a]).max(0.0);
                if pa > 0.0 && bg_norm[a] > 0.0 {
                    ic += pa * f64::from(lo_row[a]);
                }
            }
            col_ic[i] = ic.max(0.0);

            for b in 0usize..256usize {
                let bu = b as u8;
                // Direct exact symbol match (case-insensitive)
                let mut matched_a = None;
                for (a, &sym) in symbols.iter().enumerate() {
                    if bu.eq_ignore_ascii_case(&sym)
                        || (is_dna4
                            && ((bu.eq_ignore_ascii_case(&b'U')
                                && sym.eq_ignore_ascii_case(&b'T'))
                                || (bu.eq_ignore_ascii_case(&b'T')
                                    && sym.eq_ignore_ascii_case(&b'U'))))
                    {
                        matched_a = Some(a);
                        break;
                    }
                }
                if let Some(a) = matched_a {
                    ascii_f32[i][b] = lo_row[a];
                } else if is_dna4 {
                    let mask = iupac_mask_for_byte(bu, symbols);
                    if mask == 0 || mask == 0xF {
                        ascii_f32[i][b] = 0.0;
                    } else {
                        let mut p_sum = 0.0f64;
                        let mut f_sum = 0.0f64;
                        for a in 0..4 {
                            if (mask & (1 << a)) != 0 {
                                p_sum += f64::from(p_row[a]).max(0.0);
                                f_sum += bg_norm[a];
                            }
                        }
                        ascii_f32[i][b] = if p_sum > 0.0 && f_sum > 0.0 {
                            (p_sum / f_sum).ln() as f32
                        } else {
                            lo_row.iter().copied().fold(f32::INFINITY, f32::min)
                        };
                    }
                } else {
                    ascii_f32[i][b] = 0.0;
                }
            }
        }

        // Order columns by descending KL information content for both Stage 1 & Stage 2
        let mut order: Vec<usize> = (0..len).collect();
        order.sort_unstable_by(|&a, &b| col_ic[b].total_cmp(&col_ic[a]));

        let mut suffix_max = vec![0.0f32; len + 1];
        for idx in (0..len).rev() {
            let col = order[idx];
            // Upper bound across all 256 possible ASCII bytes (including `N` -> 0.0!)
            let c_max = ascii_f32[col]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            suffix_max[idx] = suffix_max[idx + 1] + c_max;
        }

        // Stage-1 conservative floor-quantized `u8` SIMD filter
        let filter = if is_dna4 {
            let mut raw_pairs: Vec<(usize, usize, [f64; 16], f64, f64)> = Vec::new();
            let mut idx = 0usize;
            while idx < len {
                let c0 = order[idx];
                let c1 = if idx + 1 < len {
                    order[idx + 1]
                } else {
                    usize::MAX
                };
                let mut tab = [0.0f64; 16];
                let mut gmin = f64::INFINITY;
                // Ambiguous/unknown nucleotides (`code >= 4`) could yield up to `c_ambig_max`
                let max0 = ascii_f32[c0]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max) as f64;
                let max1 = if c1 != usize::MAX {
                    ascii_f32[c1]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max) as f64
                } else {
                    0.0
                };
                let gmax = max0 + max1;
                for a0 in 0..4usize {
                    let s0 = f64::from(log_odds[c0 * 4 + a0]);
                    for a1 in 0..4usize {
                        let s1 = if c1 != usize::MAX {
                            f64::from(log_odds[c1 * 4 + a1])
                        } else {
                            0.0
                        };
                        let s = s0 + s1;
                        tab[(a0 << 2) | a1] = s;
                        if s < gmin {
                            gmin = s;
                        }
                    }
                }
                gmin = gmin.min(gmax);
                raw_pairs.push((c0, c1, tab, gmin, gmax));
                idx += 2;
            }
            let sum_min: f64 = raw_pairs.iter().map(|p| p.3).sum();
            let span_tot: f64 = raw_pairs.iter().map(|p| p.4 - p.3).sum();
            let scale = if span_tot > 1e-6 {
                248.0 / span_tot
            } else {
                1.0
            };
            let mut steps = Vec::with_capacity(raw_pairs.len());
            for &(c0, c1, ref tab, gmin, gmax) in &raw_pairs {
                let mut u_tab = [0u8; 16];
                let q_max = ((gmax - gmin) * scale).ceil().clamp(0.0, 255.0) as u8;
                for d in 0..16 {
                    u_tab[d] = ((tab[d] - gmin) * scale).ceil().clamp(0.0, 255.0) as u8;
                }
                steps.push(DnaPairStep {
                    c0,
                    c1,
                    lut: SimdLut16::new(u_tab),
                    q_max: q_max.max(*u_tab.iter().max().unwrap()),
                });
            }
            let q_thresh = ((thresh_tol - sum_min) * scale - 1e-3)
                .floor()
                .clamp(0.0, 255.0) as u8;
            let core_steps = steps.len().min(4);
            let rem_max: u16 = steps[core_steps..].iter().map(|s| u16::from(s.q_max)).sum();
            let core_thresh = (u16::from(q_thresh).saturating_sub(rem_max)) as u8;
            Stage1Filter::DnaPairs {
                steps,
                core_steps,
                core_thresh,
                q_thresh,
            }
        } else {
            let mut raw_cols: Vec<(usize, Vec<f64>, f64, f64)> = Vec::with_capacity(len);
            for &col in &order {
                let mut scores_k = vec![0.0f64; k.min(31)];
                let mut gmin = 0.0f64; // unknown code -> 0.0
                let mut gmax = ascii_f32[col]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max) as f64;
                for a in 0..scores_k.len() {
                    let s = f64::from(log_odds[col * k + a]);
                    scores_k[a] = s;
                    gmin = gmin.min(s);
                    gmax = gmax.max(s);
                }
                raw_cols.push((col, scores_k, gmin, gmax));
            }
            let sum_min: f64 = raw_cols.iter().map(|c| c.2).sum();
            let span_tot: f64 = raw_cols.iter().map(|c| c.3 - c.2).sum();
            let scale = if span_tot > 1e-6 {
                248.0 / span_tot
            } else {
                1.0
            };
            let mut steps = Vec::with_capacity(len);
            for (col, scores_k, gmin, gmax) in raw_cols {
                let q_max = ((gmax - gmin) * scale).ceil().clamp(0.0, 255.0) as u8;
                let mut u_scores = vec![q_max; 32];
                for (a, &s) in scores_k.iter().enumerate() {
                    u_scores[a] = ((s - gmin) * scale).ceil().clamp(0.0, 255.0) as u8;
                }
                // Unknown symbol code (`k`) gets conservative `q_max`
                steps.push(GenColStep {
                    col,
                    lut: SimdLut32::from_u8_slice(&u_scores, q_max),
                    q_max,
                });
            }
            let q_thresh = ((thresh_tol - sum_min) * scale - 1e-3)
                .floor()
                .clamp(0.0, 255.0) as u8;
            let core_steps = steps.len().min(6);
            let rem_max: u16 = steps[core_steps..].iter().map(|s| u16::from(s.q_max)).sum();
            let core_thresh = (u16::from(q_thresh).saturating_sub(rem_max)) as u8;
            Stage1Filter::GeneralCols {
                steps,
                core_steps,
                core_thresh,
                q_thresh,
            }
        };

        let tail_cdf = prep.build_tail_cdf_table(thresh_tol);

        Self {
            motif_idx,
            strand,
            len,
            thresh_tol,
            impossible: false,
            ascii_f32,
            eval_order: order,
            suffix_max,
            filter,
            tail_cdf,
        }
    }

    #[inline(always)]
    fn verify_and_push(&self, seq_idx: u32, raw_seq: &[u8], pos: usize, hits: &mut Vec<RawHit>) {
        let mut sc = 0.0f32;
        for (ord_i, &col) in self.eval_order.iter().enumerate() {
            let b = unsafe { *raw_seq.get_unchecked(pos + col) } as usize;
            sc += unsafe { *self.ascii_f32.get_unchecked(col).get_unchecked(b) };
            if sc + unsafe { *self.suffix_max.get_unchecked(ord_i + 1) } < (self.thresh_tol as f32)
            {
                return;
            }
        }
        if f64::from(sc) >= self.thresh_tol {
            let pv = self.tail_cdf.lookup_pvalue(f64::from(sc));
            hits.push(RawHit {
                seq_idx,
                motif_idx: self.motif_idx,
                start: pos as i32,
                end: (pos + self.len) as i32,
                strand: self.strand,
                score: sc,
                pvalue: pv,
            });
        }
    }

    pub(super) fn scan_tile(
        &self,
        seq_idx: u32,
        raw_seq: &[u8],
        codes: &[u8],
        win_start: usize,
        win_end: usize,
        hits: &mut Vec<RawHit>,
    ) {
        if self.impossible || win_start >= win_end {
            return;
        }
        match self.filter {
            Stage1Filter::DnaPairs {
                ref steps,
                core_steps,
                core_thresh,
                q_thresh,
            } => {
                #[cfg(target_arch = "aarch64")]
                let mut p = unsafe {
                    self.scan_dna_neon(
                        seq_idx,
                        raw_seq,
                        codes,
                        win_start,
                        win_end,
                        steps,
                        core_steps,
                        core_thresh,
                        q_thresh,
                        hits,
                    )
                };
                #[cfg(not(target_arch = "aarch64"))]
                let mut p = win_start;
                #[cfg(target_arch = "x86_64")]
                {
                    if std::is_x86_feature_detected!("avx2") {
                        p = unsafe {
                            self.scan_dna_avx2(
                                seq_idx,
                                raw_seq,
                                codes,
                                win_start,
                                win_end,
                                steps,
                                core_steps,
                                core_thresh,
                                q_thresh,
                                hits,
                            )
                        };
                    }
                }
                while p < win_end {
                    self.verify_and_push(seq_idx, raw_seq, p, hits);
                    p += 1;
                }
            }
            Stage1Filter::GeneralCols {
                ref steps,
                core_steps,
                core_thresh,
                q_thresh,
            } => {
                #[cfg(target_arch = "aarch64")]
                let mut p = unsafe {
                    self.scan_gen_neon(
                        seq_idx,
                        raw_seq,
                        codes,
                        win_start,
                        win_end,
                        steps,
                        core_steps,
                        core_thresh,
                        q_thresh,
                        hits,
                    )
                };
                #[cfg(not(target_arch = "aarch64"))]
                let mut p = win_start;
                #[cfg(target_arch = "x86_64")]
                {
                    if std::is_x86_feature_detected!("avx2") {
                        p = unsafe {
                            self.scan_gen_avx2(
                                seq_idx,
                                raw_seq,
                                codes,
                                win_start,
                                win_end,
                                steps,
                                core_steps,
                                core_thresh,
                                q_thresh,
                                hits,
                            )
                        };
                    }
                }
                while p < win_end {
                    self.verify_and_push(seq_idx, raw_seq, p, hits);
                    p += 1;
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn accum_dna_steps_neon(
        cp: *const u8,
        rel: usize,
        steps: &[DnaPairStep],
        v_3: uint8x16_t,
        acc0: &mut uint8x16_t,
        acc1: &mut uint8x16_t,
    ) {
        for st in steps {
            let tbl = unsafe { vld1q_u8(st.lut.table.as_ptr()) };
            let vmax = unsafe { vdupq_n_u8(st.q_max) };
            let a0 = unsafe { vld1q_u8(cp.add(rel + st.c0)) };
            let a1 = unsafe { vld1q_u8(cp.add(rel + 16 + st.c0)) };
            if st.c1 != usize::MAX {
                let b0 = unsafe { vld1q_u8(cp.add(rel + st.c1)) };
                let b1 = unsafe { vld1q_u8(cp.add(rel + 16 + st.c1)) };
                let amb0 = unsafe { vcgtq_u8(vorrq_u8(a0, b0), v_3) };
                let amb1 = unsafe { vcgtq_u8(vorrq_u8(a1, b1), v_3) };
                let idx0 = unsafe { vorrq_u8(vshlq_n_u8(a0, 2), b0) };
                let idx1 = unsafe { vorrq_u8(vshlq_n_u8(a1, 2), b1) };
                *acc0 = unsafe { vqaddq_u8(*acc0, vbslq_u8(amb0, vmax, vqtbl1q_u8(tbl, idx0))) };
                *acc1 = unsafe { vqaddq_u8(*acc1, vbslq_u8(amb1, vmax, vqtbl1q_u8(tbl, idx1))) };
            } else {
                let amb0 = unsafe { vcgtq_u8(a0, v_3) };
                let amb1 = unsafe { vcgtq_u8(a1, v_3) };
                *acc0 = unsafe {
                    vqaddq_u8(
                        *acc0,
                        vbslq_u8(amb0, vmax, vqtbl1q_u8(tbl, vshlq_n_u8(a0, 2))),
                    )
                };
                *acc1 = unsafe {
                    vqaddq_u8(
                        *acc1,
                        vbslq_u8(amb1, vmax, vqtbl1q_u8(tbl, vshlq_n_u8(a1, 2))),
                    )
                };
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn scan_dna_neon(
        &self,
        seq_idx: u32,
        raw_seq: &[u8],
        codes: &[u8],
        win_start: usize,
        win_end: usize,
        steps: &[DnaPairStep],
        core_steps: usize,
        core_thresh: u8,
        q_thresh: u8,
        hits: &mut Vec<RawHit>,
    ) -> usize {
        let cp = codes.as_ptr();
        let v_3 = unsafe { vdupq_n_u8(3) };
        let v_core = unsafe { vdupq_n_u8(core_thresh) };
        let v_qt = unsafe { vdupq_n_u8(q_thresh) };
        let mut p = win_start;

        // 2x-unrolled 32-position superblock with 4x4 dinucleotide shuffles & IC core early-exit
        while p + 32 <= win_end {
            let rel = p - win_start;
            let mut acc0 = unsafe { vdupq_n_u8(0) };
            let mut acc1 = unsafe { vdupq_n_u8(0) };
            unsafe {
                Self::accum_dna_steps_neon(
                    cp,
                    rel,
                    &steps[..core_steps],
                    v_3,
                    &mut acc0,
                    &mut acc1,
                );
            }

            if core_steps < steps.len() {
                let pass_core = unsafe { vorrq_u8(vcgeq_u8(acc0, v_core), vcgeq_u8(acc1, v_core)) };
                if unsafe { vmaxvq_u8(pass_core) } == 0 {
                    p += 32;
                    continue;
                }
                unsafe {
                    Self::accum_dna_steps_neon(
                        cp,
                        rel,
                        &steps[core_steps..],
                        v_3,
                        &mut acc0,
                        &mut acc1,
                    );
                }
            }

            let c0 = unsafe { vcgeq_u8(acc0, v_qt) };
            let c1 = unsafe { vcgeq_u8(acc1, v_qt) };
            if unsafe { vmaxvq_u8(vorrq_u8(c0, c1)) } != 0 {
                let mut m0 = unsafe { neon_movemask_nibble(c0) };
                while m0 != 0 {
                    let lane = (m0.trailing_zeros() as usize) >> 2;
                    self.verify_and_push(seq_idx, raw_seq, p + lane, hits);
                    m0 &= !(0xFu64 << (lane * 4));
                }
                let mut m1 = unsafe { neon_movemask_nibble(c1) };
                while m1 != 0 {
                    let lane = (m1.trailing_zeros() as usize) >> 2;
                    self.verify_and_push(seq_idx, raw_seq, p + 16 + lane, hits);
                    m1 &= !(0xFu64 << (lane * 4));
                }
            }
            p += 32;
        }
        p
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn accum_dna_steps_avx2(
        cp: *const u8,
        rel: usize,
        steps: &[DnaPairStep],
        v_fc: __m256i,
        vz: __m256i,
        mut acc: __m256i,
    ) -> __m256i {
        for st in steps {
            let tbl = _mm256_broadcastsi128_si256(unsafe {
                _mm_loadu_si128(st.lut.table.as_ptr() as *const __m128i)
            });
            let vmax = _mm256_set1_epi8(st.q_max as i8);
            let a = unsafe { _mm256_loadu_si256(cp.add(rel + st.c0) as *const __m256i) };
            let (valid, idx) = if st.c1 != usize::MAX {
                let b = unsafe { _mm256_loadu_si256(cp.add(rel + st.c1) as *const __m256i) };
                (
                    _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_or_si256(a, b), v_fc), vz),
                    _mm256_or_si256(_mm256_slli_epi16(_mm256_andnot_si256(v_fc, a), 2), b),
                )
            } else {
                (
                    _mm256_cmpeq_epi8(_mm256_and_si256(a, v_fc), vz),
                    _mm256_slli_epi16(_mm256_andnot_si256(v_fc, a), 2),
                )
            };
            acc = _mm256_adds_epu8(
                acc,
                _mm256_blendv_epi8(vmax, _mm256_shuffle_epi8(tbl, idx), valid),
            );
        }
        acc
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn scan_dna_avx2(
        &self,
        seq_idx: u32,
        raw_seq: &[u8],
        codes: &[u8],
        win_start: usize,
        win_end: usize,
        steps: &[DnaPairStep],
        core_steps: usize,
        core_thresh: u8,
        q_thresh: u8,
        hits: &mut Vec<RawHit>,
    ) -> usize {
        let cp = codes.as_ptr();
        let v_fc = _mm256_set1_epi8(!3i8);
        let vz = _mm256_setzero_si256();
        let v_core_m1 = _mm256_set1_epi8(core_thresh.saturating_sub(1) as i8);
        let v_qt_m1 = _mm256_set1_epi8(q_thresh.saturating_sub(1) as i8);
        let mut p = win_start;

        while p + 32 <= win_end {
            let rel = p - win_start;
            let mut acc =
                unsafe { Self::accum_dna_steps_avx2(cp, rel, &steps[..core_steps], v_fc, vz, vz) };

            if core_steps < steps.len() {
                if core_thresh > 0 {
                    let rem_above = _mm256_subs_epu8(acc, v_core_m1);
                    if _mm256_movemask_epi8(_mm256_cmpeq_epi8(rem_above, vz)) == -1i32 {
                        p += 32;
                        continue;
                    }
                }
                acc = unsafe {
                    Self::accum_dna_steps_avx2(cp, rel, &steps[core_steps..], v_fc, vz, acc)
                };
            }

            let mut mask = if q_thresh == 0 {
                u32::MAX
            } else {
                !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_subs_epu8(acc, v_qt_m1), vz))
                    as u32)
            };
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                self.verify_and_push(seq_idx, raw_seq, p + lane, hits);
                mask &= mask - 1;
            }
            p += 32;
        }
        p
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn accum_gen_steps_neon(
        cp: *const u8,
        rel: usize,
        steps: &[GenColStep],
        v_32: uint8x16_t,
        mut acc: uint8x16_t,
    ) -> uint8x16_t {
        for st in steps {
            let tbl =
                unsafe { uint8x16x2_t(vld1q_u8(st.lut.lo.as_ptr()), vld1q_u8(st.lut.hi.as_ptr())) };
            let c = unsafe { vld1q_u8(cp.add(rel + st.col)) };
            let s =
                unsafe { vbslq_u8(vcgeq_u8(c, v_32), vdupq_n_u8(st.q_max), vqtbl2q_u8(tbl, c)) };
            acc = unsafe { vqaddq_u8(acc, s) };
        }
        acc
    }

    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn scan_gen_neon(
        &self,
        seq_idx: u32,
        raw_seq: &[u8],
        codes: &[u8],
        win_start: usize,
        win_end: usize,
        steps: &[GenColStep],
        core_steps: usize,
        core_thresh: u8,
        q_thresh: u8,
        hits: &mut Vec<RawHit>,
    ) -> usize {
        let cp = codes.as_ptr();
        let v_32 = unsafe { vdupq_n_u8(32) };
        let v_core = unsafe { vdupq_n_u8(core_thresh) };
        let v_qt = unsafe { vdupq_n_u8(q_thresh) };
        let mut p = win_start;

        while p + 16 <= win_end {
            let rel = p - win_start;
            let mut acc = unsafe {
                Self::accum_gen_steps_neon(cp, rel, &steps[..core_steps], v_32, vdupq_n_u8(0))
            };
            if core_steps < steps.len() {
                if unsafe { vmaxvq_u8(vcgeq_u8(acc, v_core)) } == 0 {
                    p += 16;
                    continue;
                }
                acc =
                    unsafe { Self::accum_gen_steps_neon(cp, rel, &steps[core_steps..], v_32, acc) };
            }
            let cmp = unsafe { vcgeq_u8(acc, v_qt) };
            if unsafe { vmaxvq_u8(cmp) } != 0 {
                let mut m = unsafe { neon_movemask_nibble(cmp) };
                while m != 0 {
                    let lane = (m.trailing_zeros() as usize) >> 2;
                    self.verify_and_push(seq_idx, raw_seq, p + lane, hits);
                    m &= !(0xFu64 << (lane * 4));
                }
            }
            p += 16;
        }
        p
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn accum_gen_steps_avx2(
        cp: *const u8,
        rel: usize,
        steps: &[GenColStep],
        v_0f: __m256i,
        v_1f: __m256i,
        vz: __m256i,
        mut acc: __m256i,
    ) -> __m256i {
        for st in steps {
            let t_lo = _mm256_broadcastsi128_si256(unsafe {
                _mm_loadu_si128(st.lut.lo.as_ptr() as *const __m128i)
            });
            let t_hi = _mm256_broadcastsi128_si256(unsafe {
                _mm_loadu_si128(st.lut.hi.as_ptr() as *const __m128i)
            });
            let c = unsafe { _mm256_loadu_si256(cp.add(rel + st.col) as *const __m256i) };
            let ok = _mm256_cmpeq_epi8(_mm256_andnot_si256(v_1f, c), vz);
            let nib = _mm256_and_si256(c, v_0f);
            let looked = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(t_lo, nib),
                _mm256_shuffle_epi8(t_hi, nib),
                _mm256_slli_epi16(c, 3),
            );
            acc = _mm256_adds_epu8(
                acc,
                _mm256_blendv_epi8(_mm256_set1_epi8(st.q_max as i8), looked, ok),
            );
        }
        acc
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn scan_gen_avx2(
        &self,
        seq_idx: u32,
        raw_seq: &[u8],
        codes: &[u8],
        win_start: usize,
        win_end: usize,
        steps: &[GenColStep],
        core_steps: usize,
        core_thresh: u8,
        q_thresh: u8,
        hits: &mut Vec<RawHit>,
    ) -> usize {
        let cp = codes.as_ptr();
        let v_0f = _mm256_set1_epi8(0x0F);
        let v_1f = _mm256_set1_epi8(0x1F);
        let vz = _mm256_setzero_si256();
        let v_core_m1 = _mm256_set1_epi8(core_thresh.saturating_sub(1) as i8);
        let v_qt_m1 = _mm256_set1_epi8(q_thresh.saturating_sub(1) as i8);
        let mut p = win_start;

        while p + 32 <= win_end {
            let rel = p - win_start;
            let mut acc = unsafe {
                Self::accum_gen_steps_avx2(cp, rel, &steps[..core_steps], v_0f, v_1f, vz, vz)
            };
            if core_steps < steps.len() {
                if core_thresh > 0 {
                    let rem = _mm256_subs_epu8(acc, v_core_m1);
                    if _mm256_movemask_epi8(_mm256_cmpeq_epi8(rem, vz)) == -1i32 {
                        p += 32;
                        continue;
                    }
                }
                acc = unsafe {
                    Self::accum_gen_steps_avx2(cp, rel, &steps[core_steps..], v_0f, v_1f, vz, acc)
                };
            }
            let mut mask = if q_thresh == 0 {
                u32::MAX
            } else {
                !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_subs_epu8(acc, v_qt_m1), vz))
                    as u32)
            };
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                self.verify_and_push(seq_idx, raw_seq, p + lane, hits);
                mask &= mask - 1;
            }
            p += 32;
        }
        p
    }
}
