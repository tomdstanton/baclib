//! SIMD `FASTA` batch parser (`bl_fasta_parse`) and parallel batch formatter (`bl_fasta_format_batch`).

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::ptr;

use crate::soa::ascii::decimal_digits_usize;
use crate::soa::buf::{BlBuf, alloc_vec_with, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::{
    copy_uppercase_simd_ptr, find_byte, find_newline, find_space_or_tab, trimmed_nul_span,
};

#[repr(C)]
pub struct BlFastaParseResult {
    pub n_records: usize,
    pub max_id: usize,
    pub ids: BlBuf,
    pub seqs: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlFastaParseResult {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            n_records: 0,
            max_id: 1,
            ids: BlBuf::empty::<u8>(),
            seqs: BlBuf::empty::<u8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }
}

const WS_NONE: u8 = 0;
const WS_LF_ONLY: u8 = 1;
const WS_CRLF_ONLY: u8 = 2;
const WS_SP_TB_LF: u8 = 3;
const WS_MIXED: u8 = 4;

#[derive(Copy, Clone)]
struct FastaRec {
    id_s: u32,
    id_l: u32,
    seq_s: u32,
    seq_e: u32,
    ws_kind: u8,
}

#[inline(always)]
fn is_fasta_ws(b: u8) -> bool {
    b == b'\n' || b == b'\r' || b == b' ' || b == b'\t'
}

/// Find next `\n>` boundary starting from `buf[start..]`, returning the index of `>` inside `buf`.
#[inline]
fn find_next_record_gt(buf: &[u8], start: usize) -> Option<usize> {
    let n = buf.len();
    let mut pos = start;
    while pos < n {
        let rel = find_newline(&buf[pos..])?;
        let nl = pos + rel;
        if nl + 1 < n && unsafe { *buf.get_unchecked(nl + 1) } == b'>' {
            return Some(nl + 1);
        }
        pos = nl + 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_ws_avx2_prefix(src: &[u8]) -> (usize, usize, bool, bool) {
    let n = src.len();
    let p = src.as_ptr();
    let v_nl = _mm256_set1_epi8(b'\n' as i8);
    let v_cr = _mm256_set1_epi8(b'\r' as i8);
    let v_sp = _mm256_set1_epi8(b' ' as i8);
    let v_tb = _mm256_set1_epi8(b'\t' as i8);
    let mut v_any_cr = _mm256_setzero_si256();
    let mut v_any_sptb = _mm256_setzero_si256();
    let mut i = 0usize;
    let mut ws_cnt = 0usize;
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(p.add(i) as *const __m256i) };
        let eq_cr = _mm256_cmpeq_epi8(v, v_cr);
        let c1 = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_nl), eq_cr);
        let c2 = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sp), _mm256_cmpeq_epi8(v, v_tb));
        v_any_cr = _mm256_or_si256(v_any_cr, eq_cr);
        v_any_sptb = _mm256_or_si256(v_any_sptb, c2);
        let mask = _mm256_movemask_epi8(_mm256_or_si256(c1, c2)) as u32;
        ws_cnt += mask.count_ones() as usize;
        i += 32;
    }
    let any_cr = _mm256_movemask_epi8(v_any_cr) != 0;
    let any_sptb = _mm256_movemask_epi8(v_any_sptb) != 0;
    (i, ws_cnt, any_cr, any_sptb)
}

#[inline]
fn count_non_ws_bytes(src: &[u8]) -> (usize, u8) {
    let n = src.len();
    let mut i = 0usize;
    let mut ws_cnt = 0usize;
    #[cfg(not(target_arch = "aarch64"))]
    let mut any_cr = false;
    #[cfg(not(target_arch = "aarch64"))]
    let mut any_sptb = false;

    #[cfg(target_arch = "aarch64")]
    let (mut any_cr, mut any_sptb) = unsafe {
        let p = src.as_ptr();
        let v_nl = vdupq_n_u8(b'\n');
        let v_cr = vdupq_n_u8(b'\r');
        let v_sp = vdupq_n_u8(b' ');
        let v_tb = vdupq_n_u8(b'\t');
        let v_one = vdupq_n_u8(1);
        let mut v_any_cr = vdupq_n_u8(0);
        let mut v_any_sptb = vdupq_n_u8(0);
        while i + 16 <= n {
            let v = vld1q_u8(p.add(i));
            let eq_cr = vceqq_u8(v, v_cr);
            let c1 = vorrq_u8(vceqq_u8(v, v_nl), eq_cr);
            let c2 = vorrq_u8(vceqq_u8(v, v_sp), vceqq_u8(v, v_tb));
            v_any_cr = vorrq_u8(v_any_cr, eq_cr);
            v_any_sptb = vorrq_u8(v_any_sptb, c2);
            let m = vandq_u8(vorrq_u8(c1, c2), v_one);
            ws_cnt += vaddvq_u8(m) as usize;
            i += 16;
        }
        (vmaxvq_u8(v_any_cr) != 0, vmaxvq_u8(v_any_sptb) != 0)
    };

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            let (ni, wc, acr, asp) = unsafe { count_ws_avx2_prefix(src) };
            i = ni;
            ws_cnt = wc;
            any_cr = acr;
            any_sptb = asp;
        }
    }

    while i < n {
        let b = unsafe { *src.get_unchecked(i) };
        if b == b'\n' {
            ws_cnt += 1;
        } else if b == b'\r' {
            ws_cnt += 1;
            any_cr = true;
        } else if b == b' ' || b == b'\t' {
            ws_cnt += 1;
            any_sptb = true;
        }
        i += 1;
    }

    let ws_kind = if ws_cnt == 0 {
        WS_NONE
    } else if !any_sptb {
        if any_cr { WS_CRLF_ONLY } else { WS_LF_ONLY }
    } else if !any_cr {
        WS_SP_TB_LF
    } else {
        WS_MIXED
    };
    (n - ws_cnt, ws_kind)
}

#[inline]
unsafe fn copy_seq_slice_ptr(src: &[u8], dst: *mut u8, uppercase: bool) {
    if uppercase {
        unsafe { copy_uppercase_simd_ptr(src, dst) };
    } else if !src.is_empty() {
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
    }
}

#[inline]
unsafe fn copy_strip_sp_tb(mut rem: &[u8], dst: *mut u8, wp: &mut usize, upper: bool) {
    while !rem.is_empty() {
        match find_space_or_tab(rem) {
            None => {
                let sl = rem.len();
                unsafe { copy_seq_slice_ptr(rem, dst.add(*wp), upper) };
                *wp += sl;
                break;
            }
            Some(p) => {
                if p > 0 {
                    unsafe { copy_seq_slice_ptr(&rem[..p], dst.add(*wp), upper) };
                    *wp += p;
                }
                let mut next = p + 1;
                while next < rem.len() && (rem[next] == b' ' || rem[next] == b'\t') {
                    next += 1;
                }
                rem = &rem[next..];
            }
        }
    }
}

#[inline]
unsafe fn copy_strip_cr(mut rem: &[u8], dst: *mut u8, wp: &mut usize, upper: bool) {
    while !rem.is_empty() {
        match find_byte(rem, b'\r') {
            None => {
                let sl = rem.len();
                unsafe { copy_seq_slice_ptr(rem, dst.add(*wp), upper) };
                *wp += sl;
                break;
            }
            Some(p) => {
                if p > 0 {
                    unsafe { copy_seq_slice_ptr(&rem[..p], dst.add(*wp), upper) };
                    *wp += p;
                }
                rem = &rem[p + 1..];
            }
        }
    }
}

unsafe fn copy_wrapped_fasta(raw_slice: &[u8], dst: *mut u8, ws_kind: u8, upper: bool) {
    let rn = raw_slice.len();
    let mut wp = 0usize;
    let mut cur = 0usize;

    match ws_kind {
        WS_LF_ONLY => {
            while cur < rn {
                let line_end = match find_byte(&raw_slice[cur..], b'\n') {
                    Some(rel) => cur + rel,
                    None => rn,
                };
                let sl = line_end - cur;
                if sl > 0 {
                    unsafe { copy_seq_slice_ptr(&raw_slice[cur..line_end], dst.add(wp), upper) };
                    wp += sl;
                }
                cur = line_end + 1;
            }
        }
        WS_CRLF_ONLY => {
            while cur < rn {
                let line_end = match find_byte(&raw_slice[cur..], b'\n') {
                    Some(rel) => cur + rel,
                    None => rn,
                };
                let le = if line_end > cur && raw_slice[line_end - 1] == b'\r' {
                    line_end - 1
                } else {
                    line_end
                };
                if cur < le {
                    unsafe { copy_strip_cr(&raw_slice[cur..le], dst, &mut wp, upper) };
                }
                cur = line_end + 1;
            }
        }
        WS_SP_TB_LF => {
            while cur < rn {
                let line_end = match find_byte(&raw_slice[cur..], b'\n') {
                    Some(rel) => cur + rel,
                    None => rn,
                };
                if cur < line_end {
                    unsafe { copy_strip_sp_tb(&raw_slice[cur..line_end], dst, &mut wp, upper) };
                }
                cur = line_end + 1;
            }
        }
        _ => {
            while cur < rn {
                let line_end = match find_byte(&raw_slice[cur..], b'\n') {
                    Some(rel) => cur + rel,
                    None => rn,
                };
                let mut le = line_end;
                while le > cur && is_fasta_ws(raw_slice[le - 1]) {
                    le -= 1;
                }
                let mut ls = cur;
                while ls < le && is_fasta_ws(raw_slice[ls]) {
                    ls += 1;
                }
                if ls < le {
                    let sub = &raw_slice[ls..le];
                    if find_byte(sub, b'\r').is_none() {
                        unsafe { copy_strip_sp_tb(sub, dst, &mut wp, upper) };
                    } else {
                        for &b in sub {
                            if !is_fasta_ws(b) {
                                let out_b = if upper && b.wrapping_sub(b'a') < 26 {
                                    b & !0x20
                                } else {
                                    b
                                };
                                unsafe { dst.add(wp).write(out_b) };
                                wp += 1;
                            }
                        }
                    }
                }
                cur = line_end + 1;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fasta_parse(
    buf_ptr: *const u8,
    buf_len: usize,
    truncate_id: u8,
    uppercase: u8,
    max_records: usize,
    out: *mut BlFastaParseResult,
) {
    if out.is_null() {
        return;
    }
    let buf = unsafe { slice_or_empty(buf_ptr, buf_len) };
    let n = buf.len();
    if n == 0 || n > (u32::MAX as usize) {
        unsafe { *out = BlFastaParseResult::empty() };
        return;
    }

    let first_gt = if buf[0] == b'>' {
        0usize
    } else if let Some(gt) = find_next_record_gt(buf, 0) {
        gt
    } else {
        unsafe { *out = BlFastaParseResult::empty() };
        return;
    };

    let trunc = truncate_id != 0;
    let upper = uppercase != 0;
    let est_cap = if max_records > 0 {
        max_records.min((n / 64) + 16)
    } else {
        (n / 256) + 16
    }
    .clamp(16, 1 << 22);

    let mut recs: Vec<FastaRec> = Vec::with_capacity(est_cap);
    let mut offsets: Vec<i32> = Vec::with_capacity(est_cap);
    let mut lengths: Vec<i32> = Vec::with_capacity(est_cap);
    let mut tot_bases = 0usize;
    let mut max_id = 1usize;

    let mut gt_pos = first_gt;
    while gt_pos < n {
        if max_records > 0 && recs.len() >= max_records {
            break;
        }
        let h_start = gt_pos + 1;
        let (h_raw_end, body_start) = match find_newline(&buf[h_start..]) {
            Some(rel_nl) => {
                let nl = h_start + rel_nl;
                let he = if nl > h_start && buf[nl - 1] == b'\r' {
                    nl - 1
                } else {
                    nl
                };
                (he, nl + 1)
            }
            None => (n, n),
        };

        let mut hs = h_start;
        while hs < h_raw_end && is_fasta_ws(buf[hs]) {
            hs += 1;
        }
        let he = if trunc {
            let sub_h = &buf[hs..h_raw_end];
            let ws_rel = find_space_or_tab(sub_h).unwrap_or(sub_h.len());
            let cr_rel = find_byte(&sub_h[..ws_rel], b'\r').unwrap_or(ws_rel);
            hs + cr_rel
        } else {
            let mut e = h_raw_end;
            while e > hs && is_fasta_ws(buf[e - 1]) {
                e -= 1;
            }
            e
        };
        let id_len = he - hs;
        if id_len > max_id {
            max_id = id_len;
        }

        let (seq_s, seq_e, s_len, ws_kind, next_gt) = if body_start >= n {
            (n, n, 0usize, WS_NONE, n)
        } else if buf[body_start] == b'>' {
            (body_start, body_start, 0usize, WS_NONE, body_start)
        } else {
            let body_end = find_next_record_gt(buf, body_start).unwrap_or(n);
            let raw_end = if body_end > body_start && body_end < n {
                let before_nl = body_end - 1;
                if before_nl > body_start && buf[before_nl - 1] == b'\r' {
                    before_nl - 1
                } else {
                    before_nl
                }
            } else {
                let mut e = body_end;
                while e > body_start && (buf[e - 1] == b'\n' || buf[e - 1] == b'\r') {
                    e -= 1;
                }
                e
            };
            let (cnt, wk) = count_non_ws_bytes(&buf[body_start..raw_end]);
            (body_start, raw_end, cnt, wk, body_end)
        };

        if tot_bases.saturating_add(s_len) > (i32::MAX as usize) {
            break;
        }
        recs.push(FastaRec {
            id_s: hs as u32,
            id_l: id_len as u32,
            seq_s: seq_s as u32,
            seq_e: seq_e as u32,
            ws_kind,
        });
        offsets.push(tot_bases as i32);
        lengths.push(s_len as i32);
        tot_bases += s_len;
        gt_pos = next_gt;
    }

    let n_recs = recs.len();
    if n_recs == 0 {
        unsafe { *out = BlFastaParseResult::empty() };
        return;
    }

    let mut ids_u8 = vec![0u8; n_recs * max_id];
    let ids_ptr = SendMutPtr(ids_u8.as_mut_ptr());
    let recs_ref = &recs;
    let offs_ref = &offsets;
    let lens_ref = &lengths;

    let seqs_u8 = unsafe {
        alloc_vec_with::<u8>(tot_bases, |raw_seqs_p| {
            let seqs_ptr = SendMutPtr(raw_seqs_p);
            parallel_for(n_recs, 256, |rs, re| {
                for r in rs..re {
                    let m = *recs_ref.get_unchecked(r);
                    let hl = m.id_l as usize;
                    if hl > 0 {
                        ptr::copy_nonoverlapping(
                            buf.as_ptr().add(m.id_s as usize),
                            ids_ptr.ptr().add(r * max_id),
                            hl,
                        );
                    }
                    let ln = *lens_ref.get_unchecked(r) as usize;
                    if ln == 0 {
                        continue;
                    }
                    let dst_off = *offs_ref.get_unchecked(r) as usize;
                    let dst = seqs_ptr.ptr().add(dst_off);
                    let raw_slice = &buf[m.seq_s as usize..m.seq_e as usize];
                    if m.ws_kind == WS_NONE {
                        copy_seq_slice_ptr(raw_slice, dst, upper);
                    } else {
                        copy_wrapped_fasta(raw_slice, dst, m.ws_kind, upper);
                    }
                }
            });
        })
    };

    unsafe {
        *out = BlFastaParseResult {
            n_records: n_recs,
            max_id,
            ids: BlBuf::from_vec(ids_u8),
            seqs: BlBuf::from_vec(seqs_u8),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fasta_format_batch(
    ids_ptr: *const u8,
    n_recs: usize,
    id_stride: usize,
    seqs_ptr: *const u8,
    seqs_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    use_indices: u8,
    base_index: usize,
) -> BlBuf {
    if n_recs == 0 {
        return BlBuf::empty::<u8>();
    }
    let ids = unsafe { slice_or_empty(ids_ptr, n_recs.saturating_mul(id_stride)) };
    let seqs = unsafe { slice_or_empty(seqs_ptr, seqs_len) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_recs) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_recs) };
    let use_idx = use_indices != 0;

    let mut id_lens = vec![0u32; n_recs];
    let mut rec_offs = vec![0usize; n_recs + 1];
    for i in 0..n_recs {
        let il = if use_idx {
            decimal_digits_usize(base_index + i)
        } else if id_stride == 0 {
            0
        } else {
            let base = i * id_stride;
            trimmed_nul_span(&ids[base..base + id_stride], false).1
        };
        id_lens[i] = il as u32;
        let sl = unsafe { *lengths.get_unchecked(i) }.max(0) as usize;
        rec_offs[i + 1] = rec_offs[i] + 3 + il + sl;
    }

    let total_bytes = rec_offs[n_recs];
    let out = unsafe {
        alloc_vec_with::<u8>(total_bytes, |raw_out_p| {
            let out_ptr = SendMutPtr(raw_out_p);
            parallel_for(n_recs, 512, |rs, re| {
                for i in rs..re {
                    let mut wp = *rec_offs.get_unchecked(i);
                    let il = *id_lens.get_unchecked(i) as usize;
                    let sl = (*lengths.get_unchecked(i)).max(0) as usize;
                    let src_off = (*offsets.get_unchecked(i)).max(0) as usize;
                    let base_p = out_ptr.ptr();
                    *base_p.add(wp) = b'>';
                    wp += 1;
                    if use_idx {
                        let mut v = base_index + i;
                        for d in (0..il).rev() {
                            *base_p.add(wp + d) = b'0' + ((v % 10) as u8);
                            v /= 10;
                        }
                    } else if il > 0 {
                        ptr::copy_nonoverlapping(
                            ids.as_ptr().add(i * id_stride),
                            base_p.add(wp),
                            il,
                        );
                    }
                    wp += il;
                    *base_p.add(wp) = b'\n';
                    wp += 1;
                    if sl > 0 {
                        ptr::copy_nonoverlapping(seqs.as_ptr().add(src_off), base_p.add(wp), sl);
                    }
                    wp += sl;
                    *base_p.add(wp) = b'\n';
                }
            });
        })
    };

    BlBuf::from_vec(out)
}
