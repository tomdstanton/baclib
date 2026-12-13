//! SIMD 4-line FASTQ batch/chunk parsers (`bl_fastq_parse_4line`, `bl_fastq_parse_4line_chunk`),
//! mate-ID verifier (`bl_fastq_verify_mate_ids`), and parallel batch formatter (`bl_fastq_format_batch`).

use core::ptr;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::soa::ascii::decimal_digits_usize;
use crate::soa::buf::{BlBuf, alloc_vec_with, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::{
    find_byte, find_newline, find_newline_no_ws, find_space_or_tab, format_qual_simd,
    pack_seq_qual_simd, trimmed_nul_span,
};

#[repr(C)]
pub struct BlFastqParseResult {
    pub ok: u8,
    pub n_records: usize,
    pub max_id: usize,
    pub ids: BlBuf,
    pub seqs: BlBuf,
    pub quals: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlFastqParseResult {
    #[inline]
    pub(crate) const fn fail() -> Self {
        Self {
            ok: 0,
            n_records: 0,
            max_id: 1,
            ids: BlBuf::empty::<u8>(),
            seqs: BlBuf::empty::<u8>(),
            quals: BlBuf::empty::<u8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }

    #[inline]
    pub(crate) const fn empty_ok() -> Self {
        Self {
            ok: 1,
            n_records: 0,
            max_id: 1,
            ids: BlBuf::empty::<u8>(),
            seqs: BlBuf::empty::<u8>(),
            quals: BlBuf::empty::<u8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }
}

#[derive(Copy, Clone)]
struct RecMeta {
    id_s: usize,
    id_l: usize,
    seq_s: usize,
    qual_s: usize,
}

fn parse_4line_core(
    buf: &[u8],
    truncate_id: bool,
    uppercase: bool,
    phred_offset: i32,
    max_records: usize,
    max_bases: usize,
    is_eof: bool,
) -> (BlFastqParseResult, usize) {
    let n = buf.len();
    if n == 0 {
        return (BlFastqParseResult::empty_ok(), 0);
    }

    let est_cap = if max_records > 0 {
        max_records.min((n / 64) + 16)
    } else {
        (n / 128) + 16
    }
    .clamp(64, 1 << 22);

    let mut metas: Vec<RecMeta> = Vec::with_capacity(est_cap);
    let mut offsets: Vec<i32> = Vec::with_capacity(est_cap);
    let mut lengths: Vec<i32> = Vec::with_capacity(est_cap);

    let mut pos = 0usize;
    let mut tot_bases = 0usize;
    let mut max_id = 1usize;

    while pos < n {
        if max_records > 0 && metas.len() >= max_records {
            break;
        }
        if max_bases > 0 && tot_bases >= max_bases {
            break;
        }

        let rec_start = pos;
        while pos < n && matches!(buf[pos], b'\n' | b'\r' | b' ' | b'\t') {
            pos += 1;
        }
        if pos >= n {
            break;
        }
        if buf[pos] != b'@' {
            return (BlFastqParseResult::fail(), 0);
        }

        // Line 0: @header
        let Some(rel_nl0) = find_newline(&buf[pos + 1..]) else {
            if is_eof {
                return (BlFastqParseResult::fail(), 0);
            }
            pos = rec_start;
            break;
        };
        let nl0 = pos + 1 + rel_nl0;
        let h_end = if nl0 > pos + 1 && buf[nl0 - 1] == b'\r' {
            nl0 - 1
        } else {
            nl0
        };
        let mut hs = pos + 1;
        while hs < h_end && (buf[hs] == b' ' || buf[hs] == b'\t') {
            hs += 1;
        }
        let he = if truncate_id {
            match find_space_or_tab(&buf[hs..h_end]) {
                Some(rel) => hs + rel,
                None => h_end,
            }
        } else {
            let mut e = h_end;
            while e > hs && (buf[e - 1] == b' ' || buf[e - 1] == b'\t') {
                e -= 1;
            }
            e
        };

        // Line 1: sequence (no spaces/tabs allowed on 4-line fast path)
        let l1_s = nl0 + 1;
        if l1_s >= n {
            if is_eof {
                return (BlFastqParseResult::fail(), 0);
            }
            pos = rec_start;
            break;
        }
        let Ok(rel_nl1) = find_newline_no_ws(&buf[l1_s..]) else {
            if !is_eof
                && find_newline(&buf[l1_s..]).is_none()
                && find_space_or_tab(&buf[l1_s..]).is_none()
            {
                pos = rec_start;
                break;
            }
            return (BlFastqParseResult::fail(), 0);
        };
        let nl1 = l1_s + rel_nl1;
        let s_end = if nl1 > l1_s && buf[nl1 - 1] == b'\r' {
            nl1 - 1
        } else {
            nl1
        };
        if find_byte(&buf[l1_s..s_end], b'\r').is_some() {
            return (BlFastqParseResult::fail(), 0);
        }
        let s_len = s_end - l1_s;

        // Line 2: +separator
        let l2_s = nl1 + 1;
        if l2_s >= n {
            if is_eof {
                return (BlFastqParseResult::fail(), 0);
            }
            pos = rec_start;
            break;
        }
        if buf[l2_s] != b'+' {
            return (BlFastqParseResult::fail(), 0);
        }
        let Some(rel_nl2) = find_newline(&buf[l2_s + 1..]) else {
            if is_eof {
                return (BlFastqParseResult::fail(), 0);
            }
            pos = rec_start;
            break;
        };
        let nl2 = l2_s + 1 + rel_nl2;

        // Line 3: quality (may reach EOF without trailing newline when `is_eof`)
        let l3_s = nl2 + 1;
        if l3_s > n || (!is_eof && l3_s == n) {
            if is_eof {
                return (BlFastqParseResult::fail(), 0);
            }
            pos = rec_start;
            break;
        }
        let nl3 = match find_newline_no_ws(&buf[l3_s..]) {
            Ok(rel_nl3) => l3_s + rel_nl3,
            Err(()) => {
                if find_space_or_tab(&buf[l3_s..]).is_some() {
                    return (BlFastqParseResult::fail(), 0);
                }
                let rem = &buf[l3_s..];
                let rem_clean = rem.strip_suffix(b"\r").unwrap_or(rem);
                if find_byte(rem_clean, b'\r').is_some() || rem_clean.len() > s_len {
                    return (BlFastqParseResult::fail(), 0);
                }
                if !is_eof {
                    pos = rec_start;
                    break;
                }
                if rem_clean.len() != s_len {
                    return (BlFastqParseResult::fail(), 0);
                }
                n
            }
        };
        let q_end = if nl3 > l3_s && buf[nl3 - 1] == b'\r' {
            nl3 - 1
        } else {
            nl3
        };
        if (q_end - l3_s) != s_len || find_byte(&buf[l3_s..q_end], b'\r').is_some() {
            return (BlFastqParseResult::fail(), 0);
        }
        if tot_bases.saturating_add(s_len) > (i32::MAX as usize) {
            if !is_eof && !metas.is_empty() {
                pos = rec_start;
                break;
            }
            return (BlFastqParseResult::fail(), 0);
        }

        let id_len = he - hs;
        if id_len > max_id {
            max_id = id_len;
        }
        metas.push(RecMeta {
            id_s: hs,
            id_l: id_len,
            seq_s: l1_s,
            qual_s: l3_s,
        });
        offsets.push(tot_bases as i32);
        lengths.push(s_len as i32);
        tot_bases += s_len;
        pos = (nl3 + 1).min(n);
    }

    let n_recs = metas.len();
    if n_recs == 0 {
        return (BlFastqParseResult::empty_ok(), pos);
    }

    let mut ids_u8 = vec![0u8; n_recs * max_id];
    let mut quals_u8: Vec<u8> = Vec::with_capacity(tot_bases);
    let ids_ptr = SendMutPtr(ids_u8.as_mut_ptr());
    let quals_ptr = SendMutPtr(quals_u8.spare_capacity_mut().as_mut_ptr() as *mut u8);
    let metas_ref = &metas;
    let offs_ref = &offsets;
    let lens_ref = &lengths;

    let seqs_u8 = unsafe {
        let s_vec = alloc_vec_with::<u8>(tot_bases, |raw_seqs_p| {
            let seqs_ptr = SendMutPtr(raw_seqs_p);
            parallel_for(n_recs, 512, |rs, re| {
                for r in rs..re {
                    let m = *metas_ref.get_unchecked(r);
                    if m.id_l > 0 {
                        ptr::copy_nonoverlapping(
                            buf.as_ptr().add(m.id_s),
                            ids_ptr.ptr().add(r * max_id),
                            m.id_l,
                        );
                    }
                    let ln = *lens_ref.get_unchecked(r) as usize;
                    if ln > 0 {
                        let dst = *offs_ref.get_unchecked(r) as usize;
                        let s_out = core::slice::from_raw_parts_mut(seqs_ptr.ptr().add(dst), ln);
                        let q_out = core::slice::from_raw_parts_mut(quals_ptr.ptr().add(dst), ln);
                        pack_seq_qual_simd(
                            &buf[m.seq_s..m.seq_s + ln],
                            &buf[m.qual_s..m.qual_s + ln],
                            s_out,
                            q_out,
                            uppercase,
                            phred_offset,
                        );
                    }
                }
            });
        });
        quals_u8.set_len(tot_bases);
        s_vec
    };

    (
        BlFastqParseResult {
            ok: 1,
            n_records: n_recs,
            max_id,
            ids: BlBuf::from_vec(ids_u8),
            seqs: BlBuf::from_vec(seqs_u8),
            quals: BlBuf::from_vec(quals_u8),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        },
        pos,
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_parse_4line(
    buf_ptr: *const u8,
    buf_len: usize,
    truncate_id: u8,
    uppercase: u8,
    phred_offset: i32,
    max_records: usize,
    out: *mut BlFastqParseResult,
) {
    if out.is_null() {
        return;
    }
    let buf = unsafe { slice_or_empty(buf_ptr, buf_len) };
    let (res, _) = parse_4line_core(
        buf,
        truncate_id != 0,
        uppercase != 0,
        phred_offset,
        max_records,
        0,
        true,
    );
    unsafe { *out = res };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_parse_4line_chunk(
    buf_ptr: *const u8,
    buf_len: usize,
    truncate_id: u8,
    uppercase: u8,
    phred_offset: i32,
    max_records: usize,
    max_bases: usize,
    is_eof: u8,
    out_consumed: *mut usize,
    out: *mut BlFastqParseResult,
) {
    if out.is_null() {
        if !out_consumed.is_null() {
            unsafe { *out_consumed = 0 };
        }
        return;
    }
    let buf = unsafe { slice_or_empty(buf_ptr, buf_len) };
    let (res, consumed) = parse_4line_core(
        buf,
        truncate_id != 0,
        uppercase != 0,
        phred_offset,
        max_records,
        max_bases,
        is_eof != 0,
    );
    if !out_consumed.is_null() {
        unsafe { *out_consumed = consumed };
    }
    unsafe { *out = res };
}

#[inline]
fn strip_slash_dot_mate(raw: &[u8], mate: u8) -> &[u8] {
    let n = raw.len();
    if n >= 2 && raw[n - 1] == mate && (raw[n - 2] == b'/' || raw[n - 2] == b'.') {
        &raw[..n - 2]
    } else {
        raw
    }
}

#[inline]
fn mate_ids_equal(id1: &[u8], id2: &[u8]) -> bool {
    if strip_slash_dot_mate(id1, b'1') == strip_slash_dot_mate(id2, b'2') {
        return true;
    }
    let n1 = id1.len();
    let n2 = id2.len();
    n1 >= 2
        && n1 == n2
        && id1[n1 - 2] == b'_'
        && id1[n1 - 1] == b'1'
        && id2[n2 - 2] == b'_'
        && id2[n2 - 1] == b'2'
        && id1[..n1 - 2] == id2[..n2 - 2]
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_verify_mate_ids(
    ids1_ptr: *const u8,
    stride1: usize,
    ids2_ptr: *const u8,
    stride2: usize,
    n_pairs: usize,
    out_bad_index: *mut isize,
) -> u8 {
    if n_pairs == 0 {
        if !out_bad_index.is_null() {
            unsafe { *out_bad_index = -1 };
        }
        return 1;
    }
    let ids1 = unsafe { slice_or_empty(ids1_ptr, n_pairs.saturating_mul(stride1)) };
    let ids2 = unsafe { slice_or_empty(ids2_ptr, n_pairs.saturating_mul(stride2)) };
    let min_bad = AtomicUsize::new(usize::MAX);

    parallel_for(n_pairs, 1024, |ps, pe| {
        if ps >= min_bad.load(Ordering::Relaxed) {
            return;
        }
        for i in ps..pe {
            let s1 = if stride1 == 0 {
                &[][..]
            } else {
                let r1 = &ids1[i * stride1..(i + 1) * stride1];
                let (a1, b1) = trimmed_nul_span(r1, true);
                &r1[a1..b1]
            };
            let s2 = if stride2 == 0 {
                &[][..]
            } else {
                let r2 = &ids2[i * stride2..(i + 1) * stride2];
                let (a2, b2) = trimmed_nul_span(r2, true);
                &r2[a2..b2]
            };
            if !mate_ids_equal(s1, s2) {
                min_bad.fetch_min(i, Ordering::Relaxed);
                break;
            }
        }
    });

    let bad = min_bad.load(Ordering::Relaxed);
    if bad == usize::MAX {
        if !out_bad_index.is_null() {
            unsafe { *out_bad_index = -1 };
        }
        1
    } else {
        if !out_bad_index.is_null() {
            unsafe { *out_bad_index = bad as isize };
        }
        0
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_format_batch(
    ids_ptr: *const u8,
    n_recs: usize,
    id_stride: usize,
    seqs_ptr: *const u8,
    seqs_len: usize,
    quals_ptr: *const u8,
    quals_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    use_indices: u8,
    base_index: usize,
    phred_offset: u8,
    has_quals: u8,
    default_q_ascii: u8,
) -> BlBuf {
    if n_recs == 0 {
        return BlBuf::empty::<u8>();
    }
    let ids = unsafe { slice_or_empty(ids_ptr, n_recs.saturating_mul(id_stride)) };
    let seqs = unsafe { slice_or_empty(seqs_ptr, seqs_len) };
    let quals = unsafe { slice_or_empty(quals_ptr, quals_len) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_recs) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_recs) };

    let use_idx = use_indices != 0;
    let has_q = has_quals != 0;
    let def_q = default_q_ascii.min(126);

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
        rec_offs[i + 1] = rec_offs[i] + 6 + il + 2 * sl;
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
                    *base_p.add(wp) = b'@';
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
                    *base_p.add(wp + 1) = b'+';
                    *base_p.add(wp + 2) = b'\n';
                    wp += 3;

                    if sl > 0 {
                        let q_dst = core::slice::from_raw_parts_mut(base_p.add(wp), sl);
                        if has_q {
                            format_qual_simd(&quals[src_off..src_off + sl], q_dst, phred_offset);
                        } else {
                            q_dst.fill(def_q);
                        }
                    }
                    wp += sl;
                    *base_p.add(wp) = b'\n';
                }
            });
        })
    };

    BlBuf::from_vec(out)
}
