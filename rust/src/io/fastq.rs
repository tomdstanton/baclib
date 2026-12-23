//! SIMD 4-line FASTQ batch/chunk/paired/file reader with optional `NtHash2` `BloomFilter` sieving
//! (`bl_fastq_read_*`) and parallel batch formatter (`bl_fastq_format_batch`).

mod gz;
pub mod read;

use core::ptr;

use crate::soa::ascii::decimal_digits_usize;
use crate::soa::buf::{BlBuf, alloc_vec_with, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::{
    find_byte, find_newline, find_newline_no_ws, find_space_or_tab, format_qual_simd,
    pack_seq_qual_simd, trimmed_nul_span,
};

pub const FASTQ_FALLBACK: u8 = 0;
pub const FASTQ_OK: u8 = 1;
pub const FASTQ_ERR_MATE: u8 = 2;

pub const FQ_TRUNC_ID: u8 = 1;
pub const FQ_UPPER: u8 = 2;
pub const FQ_INTERLEAVED: u8 = 4;
pub const FQ_VALIDATE_MATES: u8 = 8;
pub const FQ_REQUIRE_BOTH: u8 = 16;
pub const FQ_CANONICAL: u8 = 32;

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
        Self::with_status(FASTQ_FALLBACK)
    }

    #[inline]
    pub(crate) const fn empty_ok() -> Self {
        Self::with_status(FASTQ_OK)
    }

    #[inline]
    pub(crate) const fn mate_err() -> Self {
        Self::with_status(FASTQ_ERR_MATE)
    }

    #[inline]
    const fn with_status(ok: u8) -> Self {
        Self {
            ok,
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
pub(crate) struct RawRecSpan {
    pub(crate) hdr_s: usize,
    pub(crate) hdr_e: usize,
    pub(crate) seq_s: usize,
    pub(crate) seq_l: usize,
    pub(crate) qual_s: usize,
    pub(crate) rec_end: usize,
}

#[inline]
pub(crate) fn extract_header_token(buf: &[u8], hdr_s: usize, hdr_e: usize) -> &[u8] {
    let mut hs = hdr_s;
    while hs < hdr_e && matches!(buf[hs], b' ' | b'\t') {
        hs += 1;
    }
    let he = find_space_or_tab(&buf[hs..hdr_e]).map_or(hdr_e, |rel| hs + rel);
    &buf[hs..he]
}

#[inline]
pub(crate) fn extract_display_id(
    buf: &[u8],
    hdr_s: usize,
    hdr_e: usize,
    truncate_id: bool,
    strip_slash_mate: bool,
) -> (usize, usize) {
    let mut hs = hdr_s;
    while hs < hdr_e && matches!(buf[hs], b' ' | b'\t') {
        hs += 1;
    }
    let mut he = if truncate_id {
        find_space_or_tab(&buf[hs..hdr_e]).map_or(hdr_e, |rel| hs + rel)
    } else {
        let mut e = hdr_e;
        while e > hs && matches!(buf[e - 1], b' ' | b'\t') {
            e -= 1;
        }
        e
    };
    if truncate_id && strip_slash_mate && he >= hs + 3 {
        let last = buf[he - 1];
        if buf[he - 2] == b'/' && matches!(last, b'1' | b'2') {
            he -= 2;
        }
    }
    (hs, he - hs)
}

#[inline]
pub(crate) fn mates_match(
    buf1: &[u8],
    h1: (usize, usize),
    buf2: &[u8],
    h2: (usize, usize),
) -> bool {
    let t1 = extract_header_token(buf1, h1.0, h1.1);
    let t2 = extract_header_token(buf2, h2.0, h2.1);
    if t1 == t2 {
        return true;
    }
    if let (Some(s1), Some(s2)) = (t1.strip_suffix(b"/1"), t2.strip_suffix(b"/2"))
        && !s1.is_empty()
        && s1 == s2
    {
        return true;
    }
    if let (Some(s1), Some(s2)) = (t1.strip_suffix(b".1"), t2.strip_suffix(b".2"))
        && !s1.is_empty()
        && s1 == s2
    {
        return true;
    }
    false
}

/// Scan complete 4-line FASTQ record spans from `buf` without decoding sequence or header bytes.
pub(crate) fn scan_4line_spans(
    buf: &[u8],
    is_eof: bool,
    max_records: usize,
    max_bases: usize,
) -> (Vec<RawRecSpan>, usize, bool) {
    let n = buf.len();
    if n == 0 {
        return (Vec::new(), 0, true);
    }
    let est_cap = if max_records > 0 {
        max_records.min((n / 64) + 16)
    } else {
        (n / 128) + 16
    }
    .clamp(16, 1 << 22);
    let mut recs = Vec::with_capacity(est_cap);
    let mut pos = 0usize;
    let mut tot_bases = 0usize;

    let trim_cr = |s: usize, nl: usize| {
        if nl > s && buf[nl - 1] == b'\r' {
            nl - 1
        } else {
            nl
        }
    };

    while pos < n {
        if max_records > 0 && recs.len() >= max_records {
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
            return (recs, n, true);
        }
        if buf[pos] != b'@' {
            return (Vec::new(), 0, false);
        }

        let Some(rel_nl0) = find_newline(&buf[pos + 1..]) else {
            return if is_eof {
                (Vec::new(), 0, false)
            } else {
                (recs, rec_start, true)
            };
        };
        let nl0 = pos + 1 + rel_nl0;
        let h_end = trim_cr(pos + 1, nl0);

        let l1_s = nl0 + 1;
        if l1_s >= n {
            return if is_eof {
                (Vec::new(), 0, false)
            } else {
                (recs, rec_start, true)
            };
        }
        let Ok(rel_nl1) = find_newline_no_ws(&buf[l1_s..]) else {
            if !is_eof
                && find_newline(&buf[l1_s..]).is_none()
                && find_space_or_tab(&buf[l1_s..]).is_none()
            {
                return (recs, rec_start, true);
            }
            return (Vec::new(), 0, false);
        };
        let nl1 = l1_s + rel_nl1;
        let s_end = trim_cr(l1_s, nl1);
        if find_byte(&buf[l1_s..s_end], b'\r').is_some() {
            return (Vec::new(), 0, false);
        }
        let s_len = s_end - l1_s;

        let l2_s = nl1 + 1;
        if l2_s >= n {
            return if is_eof {
                (Vec::new(), 0, false)
            } else {
                (recs, rec_start, true)
            };
        }
        if buf[l2_s] != b'+' {
            return (Vec::new(), 0, false);
        }
        let Some(rel_nl2) = find_newline(&buf[l2_s + 1..]) else {
            return if is_eof {
                (Vec::new(), 0, false)
            } else {
                (recs, rec_start, true)
            };
        };
        let nl2 = l2_s + 1 + rel_nl2;

        let l3_s = nl2 + 1;
        if l3_s > n || (!is_eof && l3_s == n) {
            return if is_eof {
                (Vec::new(), 0, false)
            } else {
                (recs, rec_start, true)
            };
        }
        let nl3 = match find_newline_no_ws(&buf[l3_s..]) {
            Ok(rel_nl3) => l3_s + rel_nl3,
            Err(()) => {
                if find_space_or_tab(&buf[l3_s..]).is_some() {
                    return (Vec::new(), 0, false);
                }
                let rem = &buf[l3_s..];
                let rem_clean = rem.strip_suffix(b"\r").unwrap_or(rem);
                if find_byte(rem_clean, b'\r').is_some() || rem_clean.len() > s_len {
                    return (Vec::new(), 0, false);
                }
                if !is_eof {
                    return (recs, rec_start, true);
                }
                if rem_clean.len() != s_len {
                    return (Vec::new(), 0, false);
                }
                n
            }
        };
        let q_end = trim_cr(l3_s, nl3);
        if (q_end - l3_s) != s_len || find_byte(&buf[l3_s..q_end], b'\r').is_some() {
            return (Vec::new(), 0, false);
        }
        if tot_bases.saturating_add(s_len) > (i32::MAX as usize) {
            if !is_eof && !recs.is_empty() {
                return (recs, rec_start, true);
            }
            return (Vec::new(), 0, false);
        }

        let rec_end = (nl3 + 1).min(n);
        recs.push(RawRecSpan {
            hdr_s: pos + 1,
            hdr_e: h_end,
            seq_s: l1_s,
            seq_l: s_len,
            qual_s: l3_s,
            rec_end,
        });
        tot_bases += s_len;
        pos = rec_end;
    }

    (recs, pos, true)
}

pub(crate) fn pack_spans_with<'a, F>(
    n_out: usize,
    truncate_id: bool,
    strip_slash_mate: bool,
    uppercase: bool,
    phred_offset: i32,
    get_rec: F,
) -> BlFastqParseResult
where
    F: Fn(usize) -> (&'a [u8], RawRecSpan) + Sync,
{
    if n_out == 0 {
        return BlFastqParseResult::empty_ok();
    }

    let mut max_id = 1usize;
    let mut id_spans: Vec<(usize, usize)> = Vec::with_capacity(n_out);
    let mut offsets = Vec::with_capacity(n_out);
    let mut lengths = Vec::with_capacity(n_out);
    let mut tot_bases = 0usize;

    for out_i in 0..n_out {
        let (buf, sp) = get_rec(out_i);
        if tot_bases.saturating_add(sp.seq_l) > (i32::MAX as usize) {
            return BlFastqParseResult::fail();
        }
        let (id_s, id_l) =
            extract_display_id(buf, sp.hdr_s, sp.hdr_e, truncate_id, strip_slash_mate);
        if id_l > max_id {
            max_id = id_l;
        }
        id_spans.push((id_s, id_l));
        offsets.push(tot_bases as i32);
        lengths.push(sp.seq_l as i32);
        tot_bases += sp.seq_l;
    }

    let mut ids_u8 = vec![0u8; n_out * max_id];
    let mut quals_u8: Vec<u8> = Vec::with_capacity(tot_bases);
    let ids_ptr = SendMutPtr(ids_u8.as_mut_ptr());
    let quals_ptr = SendMutPtr(quals_u8.spare_capacity_mut().as_mut_ptr() as *mut u8);
    let id_spans_ref = &id_spans;
    let offs_ref = &offsets;

    let seqs_u8 = unsafe {
        let s_vec = alloc_vec_with::<u8>(tot_bases, |raw_seqs_p| {
            let seqs_ptr = SendMutPtr(raw_seqs_p);
            parallel_for(n_out, 256, |ks, ke| {
                for out_i in ks..ke {
                    let (buf, sp) = get_rec(out_i);
                    let (id_s, id_l) = id_spans_ref[out_i];
                    if id_l > 0 {
                        ptr::copy_nonoverlapping(
                            buf.as_ptr().add(id_s),
                            ids_ptr.ptr().add(out_i * max_id),
                            id_l,
                        );
                    }
                    if sp.seq_l > 0 {
                        let dst = offs_ref[out_i] as usize;
                        let s_out =
                            core::slice::from_raw_parts_mut(seqs_ptr.ptr().add(dst), sp.seq_l);
                        let q_out =
                            core::slice::from_raw_parts_mut(quals_ptr.ptr().add(dst), sp.seq_l);
                        pack_seq_qual_simd(
                            &buf[sp.seq_s..sp.seq_s + sp.seq_l],
                            &buf[sp.qual_s..sp.qual_s + sp.seq_l],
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

    BlFastqParseResult {
        ok: FASTQ_OK,
        n_records: n_out,
        max_id,
        ids: BlBuf::from_vec(ids_u8),
        seqs: BlBuf::from_vec(seqs_u8),
        quals: BlBuf::from_vec(quals_u8),
        offsets: BlBuf::from_vec(offsets),
        lengths: BlBuf::from_vec(lengths),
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
