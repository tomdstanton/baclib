//! Parallel BAM-packed `u32` CIGAR codec, span queries, RLE normalization, and soft-clipping.

use crate::soa::ascii::decimal_digits_u64;
use crate::soa::buf::{BlBuf, alloc_vec_with, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map_chunks};

pub mod normalize;

pub use normalize::*;

pub const OP_M: u32 = 0;
pub const OP_I: u32 = 1;
pub const OP_D: u32 = 2;
pub const OP_N: u32 = 3;
pub const OP_S: u32 = 4;
pub const OP_H: u32 = 5;
pub const OP_EQ: u32 = 7;
pub const OP_X: u32 = 8;

pub const MAX_CIGAR_LEN: u32 = 0x0FFF_FFFF;
pub(super) const OP_CHARS: [u8; 9] = *b"MIDNSHP=X";
pub(super) const CONSUMES_QUERY: [bool; 9] =
    [true, true, false, false, true, false, false, true, true];
pub(super) const CONSUMES_TARGET: [bool; 9] =
    [true, false, true, true, false, false, false, true, true];
pub(super) const CONSUMES_ALN: [bool; 9] =
    [true, true, true, false, false, false, false, true, true];
pub(super) const SWAP_INDEL: [u32; 9] = [0, 2, 1, 3, 4, 5, 6, 7, 8];

#[repr(C)]
pub struct BlCigarsResult {
    pub ops: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlCigarsResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            ops: BlBuf::empty::<u32>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }
}

const fn build_char_to_op() -> [u8; 256] {
    let mut lut = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 9 {
        let ch = OP_CHARS[i];
        lut[ch as usize] = i as u8;
        if ch >= b'A' && ch <= b'Z' {
            lut[(ch + 32) as usize] = i as u8;
        }
        i += 1;
    }
    lut
}

const CHAR_TO_OP: [u8; 256] = build_char_to_op();

#[inline(always)]
pub const fn pack_step(len: u32, op: u32) -> u32 {
    let clamped = if len > MAX_CIGAR_LEN {
        MAX_CIGAR_LEN
    } else {
        len
    };
    (clamped << 4) | (op & 0xF)
}

#[inline(always)]
pub const fn step_op(w: u32) -> u32 {
    w & 0xF
}

#[inline(always)]
pub const fn step_len(w: u32) -> u32 {
    w >> 4
}

#[inline(always)]
pub const fn step_len_usize(w: u32) -> usize {
    (w >> 4) as usize
}

#[inline]
pub fn push_coalesced(vec: &mut Vec<u32>, len: u32, op: u32) {
    if len == 0 {
        return;
    }
    let len = len.min(MAX_CIGAR_LEN);
    if let Some(last_mut) = vec.last_mut()
        && step_op(*last_mut) == op
    {
        let merged = step_len(*last_mut).saturating_add(len).min(MAX_CIGAR_LEN);
        *last_mut = pack_step(merged, op);
        return;
    }
    vec.push(pack_step(len, op));
}

#[inline]
pub fn push_cigar_usize(vec: &mut Vec<u32>, len: usize, op: u32) {
    if len == 0 {
        return;
    }
    let clamped = len.min(MAX_CIGAR_LEN as usize) as u32;
    push_coalesced(vec, clamped, op);
}

#[inline]
pub fn push_cigar_slice(
    buf: &mut [u32],
    base_off: usize,
    n_steps: usize,
    len: usize,
    op: u32,
) -> usize {
    if len == 0 {
        return n_steps;
    }
    let clamped = len.min(MAX_CIGAR_LEN as usize) as u32;
    if n_steps > 0
        && let Some(prev_slot) = base_off
            .checked_add(n_steps - 1)
            .and_then(|idx| buf.get_mut(idx))
        && step_op(*prev_slot) == op
    {
        let merged = step_len(*prev_slot)
            .saturating_add(clamped)
            .min(MAX_CIGAR_LEN);
        *prev_slot = pack_step(merged, op);
        return n_steps;
    }
    if let Some(slot) = base_off
        .checked_add(n_steps)
        .and_then(|idx| buf.get_mut(idx))
    {
        *slot = pack_step(clamped, op);
        return n_steps + 1;
    }
    n_steps
}

#[inline]
pub(crate) fn cigar_span<'a>(
    ops: &'a [u32],
    offsets: &[i32],
    lengths: &[i32],
    idx: usize,
) -> Option<&'a [u32]> {
    let &len_i = lengths.get(idx)?;
    if len_i <= 0 {
        return Some(&[]);
    }
    let &off_i = offsets.get(idx)?;
    if off_i < 0 {
        return None;
    }
    let off = off_i as usize;
    let cnt = len_i as usize;
    let end = off.checked_add(cnt)?;
    ops.get(off..end)
}

#[inline]
pub fn parse_cigar_slice(raw: &[u8], out: &mut Vec<u32>) -> bool {
    let mut s = 0usize;
    let mut e = raw.len();
    while s < e && matches!(raw[s], b' ' | b'\t' | b'\r') {
        s += 1;
    }
    while e > s && matches!(raw[e - 1], b' ' | b'\t' | b'\r') {
        e -= 1;
    }
    if s >= e || (e - s == 1 && raw[s] == b'*') {
        return true;
    }
    let mut has_dig = false;
    let mut cur_len: u64 = 0;
    for &ch in &raw[s..e] {
        if ch.is_ascii_digit() {
            has_dig = true;
            cur_len = cur_len * 10 + u64::from(ch - b'0');
            if cur_len > u64::from(MAX_CIGAR_LEN) {
                return false;
            }
        } else {
            let op_c = CHAR_TO_OP[ch as usize];
            if !has_dig || op_c == 0xFF {
                return false;
            }
            out.push(pack_step(cur_len as u32, u32::from(op_c)));
            has_dig = false;
            cur_len = 0;
        }
    }
    !has_dig
}

#[inline]
pub fn format_cigar_ops_into(ops: &[u32], out: &mut Vec<u8>) {
    if ops.is_empty() {
        out.push(b'*');
        return;
    }
    let mut digs = [0u8; 10];
    for &w in ops {
        let mut ln = step_len(w);
        let op_c = (step_op(w) as usize).min(8);
        if ln < 10 {
            out.push(b'0' + (ln as u8));
        } else {
            let mut k = 10usize;
            while ln > 0 {
                k -= 1;
                digs[k] = b'0' + ((ln % 10) as u8);
                ln /= 10;
            }
            out.extend_from_slice(&digs[k..]);
        }
        out.push(OP_CHARS[op_c]);
    }
}

pub(super) fn lengths_to_offsets(lengths: &[i32]) -> (Vec<i32>, usize) {
    let n = lengths.len();
    let mut offsets = vec![0i32; n];
    let mut acc = 0usize;
    for i in 0..n {
        offsets[i] = acc as i32;
        acc += lengths[i].max(0) as usize;
    }
    (offsets, acc)
}

pub(super) fn assemble_cigar_chunks(parts: Vec<(Vec<u32>, Vec<i32>)>, n: usize) -> BlCigarsResult {
    let tot_ops: usize = parts.iter().map(|(ops, _)| ops.len()).sum();
    let mut all_ops = Vec::with_capacity(tot_ops);
    let mut out_lens = Vec::with_capacity(n);
    let mut out_offs = Vec::with_capacity(n);
    let mut cur_off = 0i32;
    for (p_ops, p_lens) in parts {
        all_ops.extend_from_slice(&p_ops);
        for ln in p_lens {
            out_offs.push(cur_off);
            out_lens.push(ln);
            cur_off = cur_off.saturating_add(ln.max(0));
        }
    }
    BlCigarsResult {
        ops: BlBuf::from_vec(all_ops),
        offsets: BlBuf::from_vec(out_offs),
        lengths: BlBuf::from_vec(out_lens),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cigar_parse_spans(
    buf_ptr: *const u8,
    buf_len: usize,
    starts_ptr: *const i32,
    ends_ptr: *const i32,
    n: usize,
    out: *mut BlCigarsResult,
) -> u8 {
    if out.is_null() {
        return 0;
    }
    if n == 0 {
        unsafe {
            *out = BlCigarsResult::empty();
        }
        return 1;
    }
    let buf = unsafe { slice_or_empty(buf_ptr, buf_len) };
    let starts = unsafe { slice_or_empty(starts_ptr, n) };
    let ends = unsafe { slice_or_empty(ends_ptr, n) };

    let chunks = parallel_map_chunks(n, 256, |is, ie| {
        let mut l_ops: Vec<u32> = Vec::with_capacity((ie - is) * 2);
        let mut l_lens: Vec<i32> = Vec::with_capacity(ie - is);
        for i in is..ie {
            let s = starts[i].max(0) as usize;
            let e = (ends[i].max(0) as usize).min(buf.len());
            let span = if s < e { &buf[s..e] } else { &[] };
            let before = l_ops.len();
            if !parse_cigar_slice(span, &mut l_ops) {
                return (false, Vec::new(), Vec::new());
            }
            l_lens.push((l_ops.len() - before) as i32);
        }
        (true, l_ops, l_lens)
    });

    let mut parts = Vec::with_capacity(chunks.len());
    for (ok, p_ops, p_lens) in chunks {
        if !ok {
            unsafe {
                *out = BlCigarsResult::empty();
            }
            return 0;
        }
        parts.push((p_ops, p_lens));
    }

    unsafe {
        *out = assemble_cigar_chunks(parts, n);
    }
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cigar_format_bytes(
    ops_ptr: *const u32,
    ops_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n: usize,
    out_bytes: *mut BlBuf,
    out_offs: *mut BlBuf,
    out_lens: *mut BlBuf,
) {
    if out_bytes.is_null() || out_offs.is_null() || out_lens.is_null() {
        return;
    }
    if n == 0 {
        unsafe {
            *out_bytes = BlBuf::empty::<u8>();
            *out_offs = BlBuf::empty::<i32>();
            *out_lens = BlBuf::empty::<i32>();
        }
        return;
    }
    let ops = unsafe { slice_or_empty(ops_ptr, ops_len) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n) };

    let mut b_lens = vec![0i32; n];
    let bl_p = SendMutPtr(b_lens.as_mut_ptr());
    parallel_for(n, 512, |is, ie| {
        for i in is..ie {
            let span = cigar_span(ops, offsets, lengths, i).unwrap_or(&[]);
            if span.is_empty() {
                unsafe {
                    *bl_p.ptr().add(i) = 1;
                }
                continue;
            }
            let mut tot_b = 0usize;
            for &w in span {
                tot_b += decimal_digits_u64(u64::from(step_len(w))) + 1;
            }
            unsafe {
                *bl_p.ptr().add(i) = tot_b.max(1) as i32;
            }
        }
    });

    let (b_offs, tot_out) = lengths_to_offsets(&b_lens);
    let bo_ref = &b_offs;
    let raw_bytes = unsafe {
        alloc_vec_with::<u8>(tot_out, |raw_p| {
            let dst = SendMutPtr(raw_p);
            parallel_for(n, 512, |is, ie| {
                let mut digs = [0u8; 10];
                for i in is..ie {
                    let mut wp = bo_ref[i] as usize;
                    let span = cigar_span(ops, offsets, lengths, i).unwrap_or(&[]);
                    if span.is_empty() {
                        *dst.ptr().add(wp) = b'*';
                        continue;
                    }
                    for &w in span {
                        let mut ln = step_len(w);
                        let op_c = (step_op(w) as usize).min(8);
                        if ln < 10 {
                            *dst.ptr().add(wp) = b'0' + (ln as u8);
                            wp += 1;
                        } else {
                            let mut k = 10usize;
                            while ln > 0 {
                                k -= 1;
                                digs[k] = b'0' + ((ln % 10) as u8);
                                ln /= 10;
                            }
                            let nd = 10 - k;
                            core::ptr::copy_nonoverlapping(
                                digs.as_ptr().add(k),
                                dst.ptr().add(wp),
                                nd,
                            );
                            wp += nd;
                        }
                        *dst.ptr().add(wp) = OP_CHARS[op_c];
                        wp += 1;
                    }
                }
            });
        })
    };

    unsafe {
        *out_bytes = BlBuf::from_vec(raw_bytes);
        *out_offs = BlBuf::from_vec(b_offs);
        *out_lens = BlBuf::from_vec(b_lens);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cigar_span_lengths(
    ops_ptr: *const u32,
    ops_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n: usize,
    q_lens_ptr: *mut i32,
    t_lens_ptr: *mut i32,
    aln_lens_ptr: *mut i32,
    exact_ov_ptr: *mut i32,
) {
    if n == 0
        || (q_lens_ptr.is_null()
            && t_lens_ptr.is_null()
            && aln_lens_ptr.is_null()
            && exact_ov_ptr.is_null())
    {
        return;
    }
    let ops = unsafe { slice_or_empty(ops_ptr, ops_len) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n) };
    let qp = SendMutPtr(q_lens_ptr);
    let tp = SendMutPtr(t_lens_ptr);
    let ap = SendMutPtr(aln_lens_ptr);
    let ep = SendMutPtr(exact_ov_ptr);

    parallel_for(n, 512, |is, ie| {
        for i in is..ie {
            let span = cigar_span(ops, offsets, lengths, i).unwrap_or(&[]);
            if span.is_empty() {
                unsafe {
                    if !qp.ptr().is_null() {
                        *qp.ptr().add(i) = 0;
                    }
                    if !tp.ptr().is_null() {
                        *tp.ptr().add(i) = 0;
                    }
                    if !ap.ptr().is_null() {
                        *ap.ptr().add(i) = 0;
                    }
                    if !ep.ptr().is_null() {
                        *ep.ptr().add(i) = -1;
                    }
                }
                continue;
            }
            let mut ql = 0i32;
            let mut tl = 0i32;
            let mut al = 0i32;
            for &w in span {
                let ln = step_len(w) as i32;
                let op_c = (step_op(w) as usize).min(8);
                if CONSUMES_QUERY[op_c] {
                    ql += ln;
                }
                if CONSUMES_TARGET[op_c] {
                    tl += ln;
                }
                if CONSUMES_ALN[op_c] {
                    al += ln;
                }
            }
            let exact = if span.len() == 1 {
                let w0 = span[0];
                let op0 = step_op(w0);
                if op0 == OP_M || op0 == OP_EQ {
                    step_len(w0) as i32
                } else {
                    -1
                }
            } else {
                -1
            };
            unsafe {
                if !qp.ptr().is_null() {
                    *qp.ptr().add(i) = ql;
                }
                if !tp.ptr().is_null() {
                    *tp.ptr().add(i) = tl;
                }
                if !ap.ptr().is_null() {
                    *ap.ptr().add(i) = al;
                }
                if !ep.ptr().is_null() {
                    *ep.ptr().add(i) = exact;
                }
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cigar_op_stats(
    ops_ptr: *const u32,
    ops_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n: usize,
    counts_ptr: *mut i32,
    gap_opens_ptr: *mut i32,
) {
    if n == 0 || (counts_ptr.is_null() && gap_opens_ptr.is_null()) {
        return;
    }
    let ops = unsafe { slice_or_empty(ops_ptr, ops_len) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n) };
    let cp = SendMutPtr(counts_ptr);
    let gp = SendMutPtr(gap_opens_ptr);

    parallel_for(n, 512, |is, ie| {
        for i in is..ie {
            let mut row = [0i32; 9];
            let mut g_open = 0i32;
            let span = cigar_span(ops, offsets, lengths, i).unwrap_or(&[]);
            for &w in span {
                let ln = step_len(w) as i32;
                let op_c = step_op(w) as usize;
                if op_c < 9 {
                    row[op_c] += ln;
                    if ln > 0 && (op_c == OP_I as usize || op_c == OP_D as usize) {
                        g_open += 1;
                    }
                }
            }
            unsafe {
                if !cp.ptr().is_null() {
                    core::ptr::copy_nonoverlapping(row.as_ptr(), cp.ptr().add(i * 9), 9);
                }
                if !gp.ptr().is_null() {
                    *gp.ptr().add(i) = g_open;
                }
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cigar_reverse(
    ops_ptr: *const u32,
    ops_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n: usize,
    swap_indels: u8,
    out_ops: *mut BlBuf,
    out_offs: *mut BlBuf,
) {
    if out_ops.is_null() || out_offs.is_null() {
        return;
    }
    if n == 0 {
        unsafe {
            *out_ops = BlBuf::empty::<u32>();
            *out_offs = BlBuf::empty::<i32>();
        }
        return;
    }
    let ops = unsafe { slice_or_empty(ops_ptr, ops_len) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n) };
    let swap = swap_indels != 0;
    let (dst_offs, tot) = lengths_to_offsets(lengths);
    let do_ref = &dst_offs;

    let rev_ops = unsafe {
        alloc_vec_with::<u32>(tot, |raw_p| {
            let dst = SendMutPtr(raw_p);
            parallel_for(n, 512, |is, ie| {
                for i in is..ie {
                    let cnt = lengths[i].max(0) as usize;
                    if cnt == 0 {
                        continue;
                    }
                    let dst_o = do_ref[i] as usize;
                    match cigar_span(ops, offsets, lengths, i) {
                        Some(span) => {
                            for j in 0..span.len() {
                                let mut w = span[span.len() - 1 - j];
                                if swap {
                                    let op_c = (step_op(w) as usize).min(8);
                                    w = pack_step(step_len(w), SWAP_INDEL[op_c]);
                                }
                                *dst.ptr().add(dst_o + j) = w;
                            }
                        }
                        None => {
                            for j in 0..cnt {
                                *dst.ptr().add(dst_o + j) = 0;
                            }
                        }
                    }
                }
            });
        })
    };

    unsafe {
        *out_ops = BlBuf::from_vec(rev_ops);
        *out_offs = BlBuf::from_vec(dst_offs);
    }
}
