//! Shared ASCII decimal/integer parsers, fixed-stride ID slicers, and vectorized ID/float formatters.

use std::io::Write;

use crate::soa::buf::{BlBuf, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map_chunks};
use crate::soa::simd::trimmed_nul_span;

#[inline]
pub fn decimal_digits_u64(mut v: u64) -> usize {
    if v < 10 {
        return 1;
    }
    let mut n = 0usize;
    while v > 0 {
        v /= 10;
        n += 1;
    }
    n
}

#[inline]
pub fn decimal_digits_usize(v: usize) -> usize {
    decimal_digits_u64(v as u64)
}

#[inline]
pub fn write_u64_decimal(mut v: u64, out: &mut Vec<u8>) {
    if v < 10 {
        out.push(b'0' + (v as u8));
        return;
    }
    let mut digs = [0u8; 20];
    let mut k = 20usize;
    while v > 0 {
        k -= 1;
        digs[k] = b'0' + ((v % 10) as u8);
        v /= 10;
    }
    out.extend_from_slice(&digs[k..]);
}

#[inline]
pub fn write_u64_decimal_into(mut v: u64, dst: &mut [u8]) -> usize {
    if v < 10 {
        dst[0] = b'0' + (v as u8);
        return 1;
    }
    let mut digs = [0u8; 20];
    let mut k = 20usize;
    while v > 0 {
        k -= 1;
        digs[k] = b'0' + ((v % 10) as u8);
        v /= 10;
    }
    let len = 20 - k;
    dst[..len].copy_from_slice(&digs[k..]);
    len
}

#[inline]
pub fn parse_u64_digits(s: &[u8]) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    let mut acc = 0u64;
    for &b in s {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(u64::from(b - b'0'))?;
    }
    Some(acc)
}

#[inline]
pub fn parse_u32_digits(s: &[u8]) -> Option<u32> {
    u32::try_from(parse_u64_digits(s)?).ok()
}

#[inline]
pub fn parse_i64_ascii(s: &[u8]) -> Option<i64> {
    if s.is_empty() {
        return None;
    }
    let (neg, rest) = match s[0] {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let mag = parse_u64_digits(rest)?;
    if neg {
        if mag == (i64::MAX as u64) + 1 {
            Some(i64::MIN)
        } else {
            i64::try_from(mag).ok().map(|v| -v)
        }
    } else {
        i64::try_from(mag).ok()
    }
}

#[inline]
pub fn fixed_id_slice(ids: &[u8], idx: usize, stride: usize, trim_ws: bool) -> &[u8] {
    if stride == 0 {
        return &[];
    }
    let start = idx.saturating_mul(stride);
    let end = start.saturating_add(stride);
    if end > ids.len() {
        return &[];
    }
    let row = &ids[start..end];
    let (s, e) = trimmed_nul_span(row, trim_ws);
    &row[s..e]
}

/// Format `n` fixed-stride `|S{stride}` IDs `<prefix><0-padded index>` starting at `start_idx` in parallel.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_format_prefixed_ids(
    prefix_ptr: *const u8,
    prefix_len: usize,
    n: usize,
    pad_width: usize,
    start_idx: usize,
    out_fixed_bytes_ptr: *mut u8,
    stride: usize,
) {
    if n == 0 || stride == 0 || out_fixed_bytes_ptr.is_null() {
        return;
    }
    let Some(total_bytes) = n.checked_mul(stride) else {
        return;
    };
    let prefix = unsafe { slice_or_empty(prefix_ptr, prefix_len) };
    let copy_plen = prefix.len().min(stride);
    let out = unsafe { slice_mut_or_empty(out_fixed_bytes_ptr, total_bytes) };
    let p_out = SendMutPtr(out.as_mut_ptr());

    parallel_for(n, 1024, |s, e| {
        let mut digs = [0u8; 20];
        for i in s..e {
            let row =
                unsafe { std::slice::from_raw_parts_mut(p_out.ptr().add(i * stride), stride) };
            row[..copy_plen].copy_from_slice(&prefix[..copy_plen]);
            let mut v = start_idx.saturating_add(i) as u64;
            let mut k = 20usize;
            if v == 0 {
                k -= 1;
                digs[k] = b'0';
            } else {
                while v > 0 {
                    k -= 1;
                    digs[k] = b'0' + ((v % 10) as u8);
                    v /= 10;
                }
            }
            let raw_dlen = 20 - k;
            let pad = pad_width.saturating_sub(raw_dlen);
            let mut pos = copy_plen;
            let pad_end = pos.saturating_add(pad).min(stride);
            row[pos..pad_end].fill(b'0');
            pos = pad_end;
            let d_copy = raw_dlen.min(stride - pos);
            row[pos..pos + d_copy].copy_from_slice(&digs[k..k + d_copy]);
            pos += d_copy;
            if pos < stride {
                row[pos..].fill(0);
            }
        }
    });
}

/// Format `n` `f32` scalars to fixed decimal places (`decimals`) into ragged `(data, offsets, lengths)` buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_format_f32_fixed(
    vals_ptr: *const f32,
    n: usize,
    decimals: usize,
    out_buf: *mut BlBuf,
    out_offs: *mut BlBuf,
    out_lens: *mut BlBuf,
) {
    if out_buf.is_null() || out_offs.is_null() || out_lens.is_null() {
        return;
    }
    if n == 0 || vals_ptr.is_null() {
        unsafe {
            *out_buf = BlBuf::empty::<u8>();
            *out_offs = BlBuf::empty::<i32>();
            *out_lens = BlBuf::empty::<i32>();
        }
        return;
    }
    let vals = unsafe { slice_or_empty(vals_ptr, n) };
    let prec = decimals.min(12);
    let est_per_val = prec + 5;

    let chunks = parallel_map_chunks(n, 1024, |s, e| {
        let count = e - s;
        let mut buf = Vec::with_capacity(count * est_per_val);
        let mut lens = Vec::with_capacity(count);
        for &v in &vals[s..e] {
            let before = buf.len();
            let _ = write!(&mut buf, "{:.prec$}", f64::from(v), prec = prec);
            lens.push((buf.len() - before) as i32);
        }
        (buf, lens)
    });

    let total_bytes: usize = chunks.iter().map(|(b, _)| b.len()).sum();
    let mut data = Vec::with_capacity(total_bytes);
    let mut offsets = Vec::with_capacity(n);
    let mut lengths = Vec::with_capacity(n);
    let mut cur_off = 0i32;
    for (b, ls) in chunks {
        data.extend_from_slice(&b);
        for l in ls {
            offsets.push(cur_off);
            lengths.push(l);
            cur_off = cur_off.saturating_add(l);
        }
    }

    unsafe {
        *out_buf = BlBuf::from_vec(data);
        *out_offs = BlBuf::from_vec(offsets);
        *out_lens = BlBuf::from_vec(lengths);
    }
}
