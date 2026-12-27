//! Parallel `Reads` quality extraction, SIMD Phred QC statistics, and window/tail quality trimming.

pub mod error;
pub mod simulate;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::ptr;

use crate::soa::buf::{BlBuf, BlSeqsView, alloc_vec_with, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::reverse_bytes_simd;

pub(crate) const READ_MATE_MASK: u32 = 0x3;
pub(crate) const READ_MATE_R1: u32 = 1;
pub(crate) const READ_MATE_R2: u32 = 2;
pub(crate) const READ_ORIENT_SHIFT: u32 = 2;
pub(crate) const READ_ORIENT_MASK: u32 = 0x3;
pub(crate) const READ_ORIENT_FR: u32 = 1;
pub(crate) const READ_ORIENT_RF: u32 = 2;
pub(crate) const READ_ORIENT_FF: u32 = 3;
pub(crate) const READ_CHEM_SHIFT: u32 = 4;
pub(crate) const READ_CHEM_MASK: u32 = 0xF;
pub(crate) const READ_IS_LONG_SHIFT: u32 = 8;
pub(crate) const READ_RUN_ID_SHIFT: u32 = 9;
pub(crate) const READ_RUN_ID_MASK: u32 = 0x7F;
pub(crate) const READ_PAIR_TAG_SHIFT: u32 = 16;

/// If `(infos[idx], infos[idx + 1])` is an intact `(R1, R2)` mate pair sharing a non-zero
/// `pair_tag`, return its orientation code (defaulting `0` to `READ_ORIENT_FR`).
#[inline]
pub(crate) fn intact_pair_orient(infos: &[u32], idx: usize) -> Option<u32> {
    if idx + 1 >= infos.len() {
        return None;
    }
    let a = unsafe { *infos.get_unchecked(idx) };
    let b = unsafe { *infos.get_unchecked(idx + 1) };
    let tag_a = a >> READ_PAIR_TAG_SHIFT;
    if tag_a != 0
        && (a & READ_MATE_MASK) == READ_MATE_R1
        && (b & READ_MATE_MASK) == READ_MATE_R2
        && tag_a == (b >> READ_PAIR_TAG_SHIFT)
    {
        let orient = (a >> READ_ORIENT_SHIFT) & READ_ORIENT_MASK;
        Some(if orient == 0 { READ_ORIENT_FR } else { orient })
    } else {
        None
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_reads_extract_quals(
    quals_ptr: *const u8,
    quals_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n_seqs: usize,
    indices_ptr: *const i32,
    starts_ptr: *const i32,
    ends_ptr: *const i32,
    strands_ptr: *const i8,
    n_out: usize,
    out_offs_ptr: *const i32,
    out_lens_ptr: *const i32,
) -> BlBuf {
    if n_out == 0
        || indices_ptr.is_null()
        || starts_ptr.is_null()
        || ends_ptr.is_null()
        || strands_ptr.is_null()
        || out_offs_ptr.is_null()
        || out_lens_ptr.is_null()
    {
        return BlBuf::empty::<u8>();
    }
    let quals = unsafe { slice_or_empty(quals_ptr, quals_len) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_seqs) };
    let parent_lens = unsafe { slice_or_empty(lengths_ptr, n_seqs) };
    let indices = unsafe { slice_or_empty(indices_ptr, n_out) };
    let starts = unsafe { slice_or_empty(starts_ptr, n_out) };
    let ends = unsafe { slice_or_empty(ends_ptr, n_out) };
    let strands = unsafe { slice_or_empty(strands_ptr, n_out) };
    let out_offs = unsafe { slice_or_empty(out_offs_ptr, n_out) };
    let out_lens = unsafe { slice_or_empty(out_lens_ptr, n_out) };

    let mut total_len = 0usize;
    for i in 0..n_out {
        let ln = out_lens[i].max(0) as usize;
        if ln > 0 && out_offs[i] >= 0 {
            total_len = total_len.max((out_offs[i] as usize).saturating_add(ln));
        }
    }
    let mut out_q = vec![0u8; total_len];
    if total_len > 0 {
        let dq = SendMutPtr(out_q.as_mut_ptr());
        parallel_for(n_out, 256, |is, ie| {
            for i in is..ie {
                unsafe {
                    let ln_i = *out_lens.get_unchecked(i);
                    let off_i = *out_offs.get_unchecked(i);
                    if ln_i <= 0 || off_i < 0 {
                        continue;
                    }
                    let ln = ln_i as usize;
                    let dst_off = off_i as usize;
                    if dst_off.saturating_add(ln) > total_len {
                        continue;
                    }
                    let tid_i = *indices.get_unchecked(i);
                    if tid_i < 0 || (tid_i as usize) >= n_seqs {
                        continue;
                    }
                    let t_idx = tid_i as usize;
                    let base_off = (*offsets.get_unchecked(t_idx)).max(0) as usize;
                    let p_len = (*parent_lens.get_unchecked(t_idx)).max(0) as usize;
                    let p_end = base_off.saturating_add(p_len).min(quals.len());
                    if base_off >= p_end {
                        continue;
                    }
                    let parent = &quals[base_off..p_end];
                    let eff_plen = parent.len();
                    let st = (*starts.get_unchecked(i)).max(0) as usize;
                    let req_end = (*ends.get_unchecked(i)).max(0) as usize;
                    if req_end <= st || st >= eff_plen {
                        continue;
                    }
                    let dst_p = dq.ptr().add(dst_off);
                    if st + ln <= eff_plen {
                        if *strands.get_unchecked(i) >= 0 {
                            ptr::copy_nonoverlapping(parent.as_ptr().add(st), dst_p, ln);
                        } else {
                            let dst = std::slice::from_raw_parts_mut(dst_p, ln);
                            reverse_bytes_simd(&parent[st..st + ln], dst);
                        }
                    } else {
                        let mut written = 0usize;
                        let mut cur = st;
                        while written < ln {
                            let chunk = (eff_plen - cur).min(ln - written);
                            ptr::copy_nonoverlapping(
                                parent.as_ptr().add(cur),
                                dst_p.add(written),
                                chunk,
                            );
                            written += chunk;
                            cur = 0;
                        }
                        if *strands.get_unchecked(i) < 0 {
                            std::slice::from_raw_parts_mut(dst_p, ln).reverse();
                        }
                    }
                }
            }
        });
    }

    BlBuf::from_vec(out_q)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reads_qc_avx2_prefix(qs: &[u8], err_f32: &[f32; 256]) -> (usize, f64, usize) {
    let n = qs.len();
    let qp = qs.as_ptr();
    let ep = err_f32.as_ptr();
    let vz = _mm256_setzero_si256();
    let mut q_sum = 0usize;
    let mut ee_acc = _mm256_setzero_pd();
    let mut j = 0usize;
    while j + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(qp.add(j) as *const __m256i) };
        let sad = _mm256_sad_epu8(v, vz);
        q_sum += (_mm256_extract_epi64(sad, 0)
            + _mm256_extract_epi64(sad, 1)
            + _mm256_extract_epi64(sad, 2)
            + _mm256_extract_epi64(sad, 3)) as usize;
        for blk in 0..4 {
            let sub8 = unsafe { _mm_loadl_epi64(qp.add(j + blk * 8) as *const __m128i) };
            let idx8 = _mm256_cvtepu8_epi32(sub8);
            let ef = unsafe { _mm256_i32gather_ps::<4>(ep, idx8) };
            ee_acc = _mm256_add_pd(ee_acc, _mm256_cvtps_pd(_mm256_castps256_ps128(ef)));
            ee_acc = _mm256_add_pd(ee_acc, _mm256_cvtps_pd(_mm256_extractf128_ps(ef, 1)));
        }
        j += 32;
    }
    let mut arr = [0.0f64; 4];
    unsafe { _mm256_storeu_pd(arr.as_mut_ptr(), ee_acc) };
    (q_sum, (arr[0] + arr[1]) + (arr[2] + arr[3]), j)
}

pub const TRIM_MODE_NONE: u8 = 0;
pub const TRIM_MODE_MOTT: u8 = 1;
pub const TRIM_MODE_WINDOW: u8 = 2;
pub const TRIM_MODE_TAILS: u8 = 3;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlReadsTrimCfg {
    pub trim_qual: f64,
    pub min_mean_qual: f64,
    pub max_ee: f64,
    pub crop_front: usize,
    pub crop_tail: usize,
    pub max_crop_length: usize,
    pub window_size: usize,
    pub poly_g_min_len: usize,
    pub min_length: usize,
    pub max_length: usize,
    pub max_n_count: i64,
    pub mode: u8,
    pub cut_front: u8,
    pub cut_tail: u8,
    pub trim_n: u8,
    pub keep_orphans: u8,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlReadsTrimResult {
    pub status: u8,
    pub n_kept: usize,
    pub kept_indices: BlBuf,
    pub seqs: BlBuf,
    pub quals: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlReadsTrimResult {
    const fn empty(status: u8, n_kept: usize) -> Self {
        Self {
            status,
            n_kept,
            kept_indices: BlBuf::empty::<i32>(),
            seqs: BlBuf::empty::<u8>(),
            quals: BlBuf::empty::<u8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }
}

struct QcTables<'a> {
    err_lut: &'a [f64; 256],
    #[cfg(target_arch = "x86_64")]
    err_f32: [f32; 256],
    #[cfg(target_arch = "aarch64")]
    planes: [[u8; 64]; 4],
}

impl<'a> QcTables<'a> {
    fn new(err_lut: &'a [f64; 256]) -> Self {
        #[cfg(target_arch = "x86_64")]
        let err_f32 = {
            let mut arr = [0.0f32; 256];
            for q in 0..256 {
                arr[q] = err_lut[q] as f32;
            }
            arr
        };
        #[cfg(target_arch = "aarch64")]
        let planes = {
            let mut p = [[0u8; 64]; 4];
            for q in 0..64 {
                let b = (err_lut[q] as f32).to_ne_bytes();
                p[0][q] = b[0];
                p[1][q] = b[1];
                p[2][q] = b[2];
                p[3][q] = b[3];
            }
            p
        };
        Self {
            err_lut,
            #[cfg(target_arch = "x86_64")]
            err_f32,
            #[cfg(target_arch = "aarch64")]
            planes,
        }
    }
}

struct QcWorker<'a> {
    tables: &'a QcTables<'a>,
    #[cfg(target_arch = "aarch64")]
    neon: (uint8x16x4_t, uint8x16x4_t, uint8x16x4_t, uint8x16x4_t),
}

impl<'a> QcWorker<'a> {
    #[inline]
    fn new(tables: &'a QcTables<'a>) -> Self {
        #[cfg(target_arch = "aarch64")]
        let neon = unsafe {
            let load64 = |p: *const u8| {
                uint8x16x4_t(
                    vld1q_u8(p),
                    vld1q_u8(p.add(16)),
                    vld1q_u8(p.add(32)),
                    vld1q_u8(p.add(48)),
                )
            };
            (
                load64(tables.planes[0].as_ptr()),
                load64(tables.planes[1].as_ptr()),
                load64(tables.planes[2].as_ptr()),
                load64(tables.planes[3].as_ptr()),
            )
        };
        Self {
            tables,
            #[cfg(target_arch = "aarch64")]
            neon,
        }
    }

    #[inline]
    fn slice_stats(&self, qs: &[u8]) -> (usize, f64) {
        let mut q_sum = 0usize;
        let mut ee_sum = 0.0f64;
        let mut j = 0usize;
        let err_lut = self.tables.err_lut;

        #[cfg(target_arch = "aarch64")]
        unsafe {
            let (t_b0, t_b1, t_b2, t_b3) = self.neon;
            let qp = qs.as_ptr();
            let mut v_ee = vdupq_n_f32(0.0);
            while j + 16 <= qs.len() {
                let v = vld1q_u8(qp.add(j));
                q_sum += vaddlvq_u8(v) as usize;
                if vmaxvq_u8(v) < 64 {
                    let p0 = vqtbl4q_u8(t_b0, v);
                    let p1 = vqtbl4q_u8(t_b1, v);
                    let p2 = vqtbl4q_u8(t_b2, v);
                    let p3 = vqtbl4q_u8(t_b3, v);
                    let w01_lo = vzip1q_u8(p0, p1);
                    let w01_hi = vzip2q_u8(p0, p1);
                    let w23_lo = vzip1q_u8(p2, p3);
                    let w23_hi = vzip2q_u8(p2, p3);
                    let f0 = vreinterpretq_f32_u16(vzip1q_u16(
                        vreinterpretq_u16_u8(w01_lo),
                        vreinterpretq_u16_u8(w23_lo),
                    ));
                    let f1 = vreinterpretq_f32_u16(vzip2q_u16(
                        vreinterpretq_u16_u8(w01_lo),
                        vreinterpretq_u16_u8(w23_lo),
                    ));
                    let f2 = vreinterpretq_f32_u16(vzip1q_u16(
                        vreinterpretq_u16_u8(w01_hi),
                        vreinterpretq_u16_u8(w23_hi),
                    ));
                    let f3 = vreinterpretq_f32_u16(vzip2q_u16(
                        vreinterpretq_u16_u8(w01_hi),
                        vreinterpretq_u16_u8(w23_hi),
                    ));
                    v_ee = vaddq_f32(v_ee, vaddq_f32(vaddq_f32(f0, f1), vaddq_f32(f2, f3)));
                } else {
                    for k in 0..16 {
                        ee_sum += *err_lut.get_unchecked(*qp.add(j + k) as usize);
                    }
                }
                j += 16;
            }
            ee_sum += f64::from(vaddvq_f32(v_ee));
        }

        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                let (qs_a, ee_a, next_j) =
                    unsafe { reads_qc_avx2_prefix(qs, &self.tables.err_f32) };
                q_sum += qs_a;
                ee_sum += ee_a;
                j = next_j;
            }
        }

        while j < qs.len() {
            let qv = unsafe { *qs.get_unchecked(j) } as usize;
            q_sum += qv;
            ee_sum += unsafe { *err_lut.get_unchecked(qv) };
            j += 1;
        }
        (q_sum, ee_sum)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_reads_qc_stats(
    quals_ptr: *const u8,
    quals_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n_seqs: usize,
    err_lut_ptr: *const f64,
    out_means_ptr: *mut f32,
    out_ees_ptr: *mut f32,
) {
    if n_seqs == 0 || err_lut_ptr.is_null() {
        return;
    }
    let quals = unsafe { slice_or_empty(quals_ptr, quals_len) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_seqs) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_seqs) };
    let err_lut: &[f64; 256] = unsafe { &*(err_lut_ptr as *const [f64; 256]) };
    let tables = QcTables::new(err_lut);

    let p_m = SendMutPtr(out_means_ptr);
    let p_e = SendMutPtr(out_ees_ptr);

    parallel_for(n_seqs, 256, |is, ie| {
        let worker = QcWorker::new(&tables);
        for i in is..ie {
            let ln = unsafe { *lengths.get_unchecked(i) }.max(0) as usize;
            if ln == 0 {
                if !p_m.ptr().is_null() {
                    unsafe { *p_m.ptr().add(i) = 0.0 };
                }
                if !p_e.ptr().is_null() {
                    unsafe { *p_e.ptr().add(i) = 0.0 };
                }
                continue;
            }
            let off = unsafe { *offsets.get_unchecked(i) }.max(0) as usize;
            let end = (off + ln).min(quals.len());
            let qs = if off < end { &quals[off..end] } else { &[] };
            let (q_sum, ee_sum) = worker.slice_stats(qs);

            if !p_m.ptr().is_null() {
                unsafe { *p_m.ptr().add(i) = ((q_sum as f64) / (ln as f64)) as f32 };
            }
            if !p_e.ptr().is_null() {
                unsafe { *p_e.ptr().add(i) = ee_sum as f32 };
            }
        }
    });
}

#[inline]
fn compute_read_trim_bounds(
    raw_s: &[u8],
    raw_q: &[u8],
    cfg: &BlReadsTrimCfg,
    err_lut: &[f64; 256],
) -> (usize, usize) {
    let len = raw_s.len().min(raw_q.len());
    let mut a = cfg.crop_front.min(len);
    let mut b = len.saturating_sub(cfg.crop_tail).max(a);
    if cfg.max_crop_length > 0 && b - a > cfg.max_crop_length {
        b = a + cfg.max_crop_length;
    }

    // 2-color dark-cycle 3' poly-G tail stripping (maximum suffix score: +1 for G, -4 for non-G)
    if cfg.poly_g_min_len > 0 && b - a >= cfg.poly_g_min_len {
        let mut score = 0isize;
        let mut best_score = 0isize;
        let mut best_cut = b;
        let mut p = b;
        while p > a {
            p -= 1;
            let is_g = (raw_s[p] | 32) == b'g';
            score += if is_g { 1 } else { -4 };
            if score < -8 {
                break;
            }
            if is_g && score > best_score && (b - p) >= cfg.poly_g_min_len {
                best_score = score;
                best_cut = p;
            }
        }
        b = best_cut;
    }

    if cfg.trim_n != 0 {
        while a < b && (raw_s[a] | 32) == b'n' {
            a += 1;
        }
        while b > a && (raw_s[b - 1] | 32) == b'n' {
            b -= 1;
        }
    }

    if cfg.mode != TRIM_MODE_NONE && cfg.trim_qual > 0.0 && b > a {
        match cfg.mode {
            TRIM_MODE_MOTT => {
                let p_limit = 10f64.powf(-cfg.trim_qual / 10.0) + 1e-12;
                let mut cur_sum = 0.0f64;
                let mut cur_start = a;
                let mut best_sum = 0.0f64;
                let mut best_a = a;
                let mut best_b = a;
                for j in a..b {
                    let s = p_limit - unsafe { *err_lut.get_unchecked(raw_q[j] as usize) };
                    if cur_sum + s < 0.0 {
                        cur_sum = 0.0;
                        cur_start = j + 1;
                    } else {
                        cur_sum += s;
                        if cur_sum > best_sum {
                            best_sum = cur_sum;
                            best_a = cur_start;
                            best_b = j + 1;
                        }
                    }
                }
                a = best_a;
                b = best_b;
            }
            TRIM_MODE_WINDOW => {
                let w = cfg.window_size.max(1);
                let thresh = cfg.trim_qual;
                if cfg.cut_front != 0 && b > a {
                    if b - a < w {
                        let s: usize = raw_q[a..b].iter().map(|&q| q as usize).sum();
                        if (s as f64) < thresh * ((b - a) as f64) - 1e-9 {
                            a = b;
                        }
                    } else {
                        let min_wsum = thresh * (w as f64) - 1e-9;
                        let mut win_sum: usize = raw_q[a..a + w].iter().map(|&q| q as usize).sum();
                        let mut found = None;
                        let last_p = b - w;
                        for p in a..=last_p {
                            if (win_sum as f64) >= min_wsum {
                                found = Some(p);
                                break;
                            }
                            if p < last_p {
                                win_sum = win_sum + (raw_q[p + w] as usize) - (raw_q[p] as usize);
                            }
                        }
                        if let Some(mut p) = found {
                            while p < b && f64::from(raw_q[p]) < thresh - 1e-9 {
                                p += 1;
                            }
                            a = p;
                        } else {
                            a = b;
                        }
                    }
                }
                if cfg.cut_tail != 0 && b > a {
                    if b - a < w {
                        let s: usize = raw_q[a..b].iter().map(|&q| q as usize).sum();
                        if (s as f64) < thresh * ((b - a) as f64) - 1e-9 {
                            b = a;
                        }
                    } else {
                        let min_wsum = thresh * (w as f64) - 1e-9;
                        let mut win_sum: usize = raw_q[b - w..b].iter().map(|&q| q as usize).sum();
                        let mut found = None;
                        let first_p = a + w;
                        let mut p = b;
                        loop {
                            if (win_sum as f64) >= min_wsum {
                                found = Some(p);
                                break;
                            }
                            if p == first_p {
                                break;
                            }
                            p -= 1;
                            win_sum = win_sum + (raw_q[p - w] as usize) - (raw_q[p] as usize);
                        }
                        if let Some(mut p) = found {
                            while p > a && f64::from(raw_q[p - 1]) < thresh - 1e-9 {
                                p -= 1;
                            }
                            b = p;
                        } else {
                            b = a;
                        }
                    }
                }
            }
            TRIM_MODE_TAILS => {
                let thresh = cfg.trim_qual - 1e-9;
                if cfg.cut_front != 0 {
                    while a < b && f64::from(raw_q[a]) < thresh {
                        a += 1;
                    }
                }
                if cfg.cut_tail != 0 {
                    while b > a && f64::from(raw_q[b - 1]) < thresh {
                        b -= 1;
                    }
                }
            }
            _ => {}
        }
    }

    (a, b)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_reads_trim(
    seqs: BlSeqsView,
    quals_ptr: *const u8,
    quals_len: usize,
    infos_ptr: *const u32,
    infos_len: usize,
    err_lut_ptr: *const f64,
    cfg_ptr: *const BlReadsTrimCfg,
    out: *mut BlReadsTrimResult,
) {
    if out.is_null() {
        return;
    }
    let n = seqs.n_seqs;
    if n == 0 || cfg_ptr.is_null() || err_lut_ptr.is_null() {
        unsafe { *out = BlReadsTrimResult::empty(0, 0) };
        return;
    }
    let cfg = unsafe { *cfg_ptr };
    let quals = unsafe { slice_or_empty(quals_ptr, quals_len) };
    let infos = unsafe { slice_or_empty(infos_ptr, infos_len) };
    let err_lut: &[f64; 256] = unsafe { &*(err_lut_ptr as *const [f64; 256]) };
    let tables = QcTables::new(err_lut);

    let mut trim_starts = vec![0i32; n];
    let mut trim_ends = vec![0i32; n];
    let mut keep = vec![0u8; n];
    let ts_p = SendMutPtr(trim_starts.as_mut_ptr());
    let te_p = SendMutPtr(trim_ends.as_mut_ptr());
    let kp_p = SendMutPtr(keep.as_mut_ptr());
    let need_qc = cfg.min_mean_qual > 0.0 || cfg.max_ee >= 0.0;

    parallel_for(n, 256, |is, ie| {
        let worker = QcWorker::new(&tables);
        for i in is..ie {
            let raw_s = unsafe { seqs.seq_slice(i) };
            let off = unsafe { *seqs.offsets.add(i) }.max(0) as usize;
            let end = (off + raw_s.len()).min(quals.len());
            let raw_q = if off < end { &quals[off..end] } else { &[] };
            let (a, b) = compute_read_trim_bounds(raw_s, raw_q, &cfg, err_lut);
            let rem = b.saturating_sub(a);
            let mut ok = rem >= cfg.min_length && (cfg.max_length == 0 || rem <= cfg.max_length);
            if ok && need_qc && rem > 0 {
                let (q_sum, ee_sum) = worker.slice_stats(&raw_q[a..b]);
                if cfg.min_mean_qual > 0.0
                    && ((q_sum as f64) / (rem as f64)) + 1e-9 < cfg.min_mean_qual
                {
                    ok = false;
                }
                if ok && cfg.max_ee >= 0.0 && ee_sum > cfg.max_ee + 1e-9 {
                    ok = false;
                }
            }
            if ok && cfg.max_n_count >= 0 {
                let mut n_cnt = 0usize;
                for &ch in &raw_s[a..b] {
                    if (ch | 32) == b'n' {
                        n_cnt += 1;
                    }
                }
                if n_cnt > cfg.max_n_count as usize {
                    ok = false;
                }
            }
            unsafe {
                *ts_p.ptr().add(i) = a as i32;
                *te_p.ptr().add(i) = b as i32;
                *kp_p.ptr().add(i) = u8::from(ok);
            }
        }
    });

    if cfg.keep_orphans == 0 && infos.len() == n && n >= 2 {
        let mut idx = 0usize;
        while idx + 1 < n {
            if intact_pair_orient(infos, idx).is_some() {
                if keep[idx] == 0 || keep[idx + 1] == 0 {
                    keep[idx] = 0;
                    keep[idx + 1] = 0;
                }
                idx += 2;
            } else {
                idx += 1;
            }
        }
    }

    let mut all_unchanged = true;
    let mut n_kept = 0usize;
    let mut total_bases = 0usize;
    for i in 0..n {
        if keep[i] == 0 {
            all_unchanged = false;
            continue;
        }
        let orig_len = unsafe { *seqs.lengths.add(i) }.max(0);
        let a = trim_starts[i];
        let b = trim_ends[i];
        if a != 0 || b != orig_len {
            all_unchanged = false;
        }
        n_kept += 1;
        total_bases += (b - a).max(0) as usize;
    }

    if all_unchanged {
        unsafe { *out = BlReadsTrimResult::empty(1, n) };
        return;
    }
    if n_kept == 0 {
        unsafe { *out = BlReadsTrimResult::empty(0, 0) };
        return;
    }

    let mut kept_indices = Vec::<i32>::with_capacity(n_kept);
    let mut out_offsets = Vec::<i32>::with_capacity(n_kept);
    let mut out_lengths = Vec::<i32>::with_capacity(n_kept);
    let mut cur_off = 0usize;
    for i in 0..n {
        if keep[i] != 0 {
            let ln = (trim_ends[i] - trim_starts[i]).max(0) as usize;
            kept_indices.push(i as i32);
            out_offsets.push(cur_off as i32);
            out_lengths.push(ln as i32);
            cur_off += ln;
        }
    }

    let k_ref = &kept_indices;
    let ts_ref = &trim_starts;
    let oo_ref = &out_offsets;
    let ol_ref = &out_lengths;

    let mut out_quals = Vec::<u8>::new();
    let out_seqs = unsafe {
        alloc_vec_with::<u8>(total_bases, |raw_sp| {
            out_quals = alloc_vec_with::<u8>(total_bases, |raw_qp| {
                let ds = SendMutPtr(raw_sp);
                let dq = SendMutPtr(raw_qp);
                parallel_for(n_kept, 256, |ks, ke| {
                    for ki in ks..ke {
                        let ln = ol_ref[ki] as usize;
                        if ln == 0 {
                            continue;
                        }
                        let orig_i = k_ref[ki] as usize;
                        let a = ts_ref[orig_i] as usize;
                        let dst_off = oo_ref[ki] as usize;
                        let raw_s = seqs.seq_slice(orig_i);
                        let src_off = (*seqs.offsets.add(orig_i)).max(0) as usize;
                        ptr::copy_nonoverlapping(raw_s.as_ptr().add(a), ds.ptr().add(dst_off), ln);
                        ptr::copy_nonoverlapping(
                            quals.as_ptr().add(src_off + a),
                            dq.ptr().add(dst_off),
                            ln,
                        );
                    }
                });
            });
        })
    };

    unsafe {
        *out = BlReadsTrimResult {
            status: 0,
            n_kept,
            kept_indices: BlBuf::from_vec(kept_indices),
            seqs: BlBuf::from_vec(out_seqs),
            quals: BlBuf::from_vec(out_quals),
            offsets: BlBuf::from_vec(out_offsets),
            lengths: BlBuf::from_vec(out_lengths),
        };
    }
}
