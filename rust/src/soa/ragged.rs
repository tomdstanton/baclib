//! Generic byte-stride `RaggedBatch` gather/expand/bucket/compress/reduce kernels and `Arrow` binary codecs.

use crate::soa::buf::{BlBuf, alloc_vec_with, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::trimmed_nul_span;
use std::ptr;

pub const POOL_MEAN: i32 = 0;
pub const POOL_SUM: i32 = 1;
pub const POOL_MAX: i32 = 2;
pub const POOL_MIN: i32 = 3;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_ragged_expand_offsets_u32(
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n_recs: usize,
    total_len: usize,
    out_ptr: *mut u32,
) {
    if n_recs == 0 || total_len == 0 || out_ptr.is_null() {
        return;
    }
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_recs) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_recs) };
    let base_off = offsets[0] as isize;
    let p_out = SendMutPtr(out_ptr);

    if total_len < 16_384 || n_recs < 64 {
        let out = unsafe { slice_mut_or_empty(out_ptr, total_len) };
        for i in 0..n_recs {
            let ln = lengths[i].max(0) as usize;
            if ln == 0 {
                continue;
            }
            let start = (offsets[i] as isize - base_off).max(0) as usize;
            let end = (start + ln).min(total_len);
            out[start..end].fill(i as u32);
        }
        return;
    }

    parallel_for(n_recs, 64, |s, e| {
        for i in s..e {
            let ln = lengths[i].max(0) as usize;
            if ln == 0 {
                continue;
            }
            let start = (offsets[i] as isize - base_off).max(0) as usize;
            let end = (start + ln).min(total_len);
            if start < end {
                let sub =
                    unsafe { std::slice::from_raw_parts_mut(p_out.ptr().add(start), end - start) };
                sub.fill(i as u32);
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_ragged_expand_indices(
    offsets_ptr: *const i32,
    n_src_recs: usize,
    new_offsets_ptr: *const i32,
    new_lengths_ptr: *const i32,
    indices_ptr: *const i32,
    n_idx: usize,
    total_len: usize,
    out_ptr: *mut i32,
) {
    if n_idx == 0 || total_len == 0 || out_ptr.is_null() {
        return;
    }
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_src_recs) };
    let new_offsets = unsafe { slice_or_empty(new_offsets_ptr, n_idx) };
    let new_lengths = unsafe { slice_or_empty(new_lengths_ptr, n_idx) };
    let indices = unsafe { slice_or_empty(indices_ptr, n_idx) };
    let p_out = SendMutPtr(out_ptr);

    if total_len < 16_384 || n_idx < 64 {
        let out = unsafe { slice_mut_or_empty(out_ptr, total_len) };
        for i in 0..n_idx {
            let ln = new_lengths[i].max(0) as usize;
            if ln == 0 {
                continue;
            }
            let src_rec = indices[i] as usize;
            if src_rec >= n_src_recs {
                continue;
            }
            let src_off = offsets[src_rec];
            let dst_off = new_offsets[i].max(0) as usize;
            for c in 0..ln {
                if dst_off + c < total_len {
                    out[dst_off + c] = src_off + (c as i32);
                }
            }
        }
        return;
    }

    parallel_for(n_idx, 64, |s, e| {
        for i in s..e {
            let ln = new_lengths[i].max(0) as usize;
            if ln == 0 {
                continue;
            }
            let src_rec = indices[i] as usize;
            if src_rec >= n_src_recs {
                continue;
            }
            let src_off = offsets[src_rec];
            let dst_off = new_offsets[i].max(0) as usize;
            let cnt = ln.min(total_len.saturating_sub(dst_off));
            for c in 0..cnt {
                unsafe {
                    *p_out.ptr().add(dst_off + c) = src_off + (c as i32);
                }
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_ragged_gather_bytes(
    src_ptr: *const u8,
    src_elems: usize,
    elem_bytes: usize,
    offsets_ptr: *const i32,
    n_src_recs: usize,
    new_offsets_ptr: *const i32,
    new_lengths_ptr: *const i32,
    indices_ptr: *const i32,
    n_idx: usize,
    total_len: usize,
    dst_ptr: *mut u8,
) {
    if n_idx == 0 || total_len == 0 || elem_bytes == 0 || src_ptr.is_null() || dst_ptr.is_null() {
        return;
    }
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_src_recs) };
    let new_offsets = unsafe { slice_or_empty(new_offsets_ptr, n_idx) };
    let new_lengths = unsafe { slice_or_empty(new_lengths_ptr, n_idx) };
    let indices = unsafe { slice_or_empty(indices_ptr, n_idx) };
    let src_bytes = unsafe { slice_or_empty(src_ptr, src_elems.saturating_mul(elem_bytes)) };
    let p_dst = SendMutPtr(dst_ptr);
    let total_bytes = total_len.saturating_mul(elem_bytes);

    if total_bytes < 65_536 || n_idx < 64 {
        for i in 0..n_idx {
            let ln = new_lengths[i].max(0) as usize;
            if ln == 0 {
                continue;
            }
            let src_rec = indices[i] as usize;
            if src_rec >= n_src_recs {
                continue;
            }
            let src_off = offsets[src_rec].max(0) as usize;
            let dst_off = new_offsets[i].max(0) as usize;
            if src_off + ln <= src_elems && dst_off + ln <= total_len {
                let n_b = ln * elem_bytes;
                unsafe {
                    ptr::copy_nonoverlapping(
                        src_bytes.as_ptr().add(src_off * elem_bytes),
                        p_dst.ptr().add(dst_off * elem_bytes),
                        n_b,
                    );
                }
            }
        }
        return;
    }

    parallel_for(n_idx, 64, |s, e| {
        for i in s..e {
            let ln = new_lengths[i].max(0) as usize;
            if ln == 0 {
                continue;
            }
            let src_rec = indices[i] as usize;
            if src_rec >= n_src_recs {
                continue;
            }
            let src_off = offsets[src_rec].max(0) as usize;
            let dst_off = new_offsets[i].max(0) as usize;
            if src_off + ln <= src_elems && dst_off + ln <= total_len {
                let n_b = ln * elem_bytes;
                unsafe {
                    ptr::copy_nonoverlapping(
                        src_bytes.as_ptr().add(src_off * elem_bytes),
                        p_dst.ptr().add(dst_off * elem_bytes),
                        n_b,
                    );
                }
            }
        }
    });
}

/// $O(N + K)$ stable counting-sort bucketer mapping keys in `0..n_buckets` to `(indptr, order)`.
pub fn bucket_by_u32_core(keys: &[u32], n_buckets: usize) -> (Vec<i32>, Vec<u32>) {
    let mut indptr = vec![0i32; n_buckets + 1];
    if n_buckets == 0 || keys.is_empty() {
        return (indptr, Vec::new());
    }
    for &k in keys {
        let ku = k as usize;
        if ku < n_buckets {
            indptr[ku + 1] += 1;
        }
    }
    let mut total = 0i32;
    for slot in indptr.iter_mut().skip(1) {
        total += *slot;
        *slot = total;
    }
    let mut heads = indptr[..n_buckets].to_vec();
    let mut order = vec![0u32; total as usize];
    for (idx, &k) in keys.iter().enumerate() {
        let ku = k as usize;
        if ku < n_buckets {
            let pos = heads[ku] as usize;
            heads[ku] += 1;
            order[pos] = idx as u32;
        }
    }
    (indptr, order)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_bucket_by_u32(
    keys_ptr: *const u32,
    n: usize,
    n_buckets: usize,
    out_indptr: *mut BlBuf,
    out_order: *mut BlBuf,
) {
    if out_indptr.is_null() || out_order.is_null() {
        return;
    }
    let keys = unsafe { slice_or_empty(keys_ptr, n) };
    let (indptr, order) = bucket_by_u32_core(keys, n_buckets);
    unsafe {
        *out_indptr = BlBuf::from_vec(indptr);
        *out_order = BlBuf::from_vec(order);
    }
}

/// Segmented readout (`MEAN=0 | SUM=1 | MAX=2 | MIN=3`) over 2D `f64` `(total_rows, dim)` ragged spans.
pub fn ragged_reduce_f64_core(
    values: &[f64],
    total_rows: usize,
    dim: usize,
    offsets: &[i32],
    lengths: &[i32],
    mode: i32,
    out: &mut [f64],
) {
    let n_items = offsets.len().min(lengths.len());
    if n_items == 0 || dim == 0 {
        return;
    }
    let p_out = SendMutPtr(out.as_mut_ptr());

    parallel_for(n_items, 32, |is, ie| {
        for i in is..ie {
            let dst = unsafe { std::slice::from_raw_parts_mut(p_out.ptr().add(i * dim), dim) };
            let s = offsets[i].max(0) as usize;
            let ln = lengths[i].max(0) as usize;
            let e = (s + ln).min(total_rows);
            if e <= s {
                dst.fill(0.0);
                continue;
            }
            let count = e - s;
            match mode {
                POOL_MAX => {
                    dst.copy_from_slice(&values[s * dim..(s + 1) * dim]);
                    for r in (s + 1)..e {
                        let row = &values[r * dim..(r + 1) * dim];
                        for c in 0..dim {
                            if row[c] > dst[c] {
                                dst[c] = row[c];
                            }
                        }
                    }
                }
                POOL_MIN => {
                    dst.copy_from_slice(&values[s * dim..(s + 1) * dim]);
                    for r in (s + 1)..e {
                        let row = &values[r * dim..(r + 1) * dim];
                        for c in 0..dim {
                            if row[c] < dst[c] {
                                dst[c] = row[c];
                            }
                        }
                    }
                }
                _ => {
                    dst.fill(0.0);
                    for r in s..e {
                        let row = &values[r * dim..(r + 1) * dim];
                        for c in 0..dim {
                            dst[c] += row[c];
                        }
                    }
                    if mode == POOL_MEAN {
                        let inv = 1.0 / (count as f64);
                        for v in dst.iter_mut() {
                            *v *= inv;
                        }
                    }
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_ragged_reduce_f64(
    values_ptr: *const f64,
    total_rows: usize,
    dim: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n_items: usize,
    mode: i32,
    out_ptr: *mut f64,
) {
    if n_items == 0 || dim == 0 || out_ptr.is_null() {
        return;
    }
    let values = unsafe { slice_or_empty(values_ptr, total_rows.saturating_mul(dim)) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_items) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_items) };
    let out = unsafe { slice_mut_or_empty(out_ptr, n_items.saturating_mul(dim)) };
    ragged_reduce_f64_core(values, total_rows, dim, offsets, lengths, mode, out);
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_ragged_reduce_bwd_f64(
    values_ptr: *const f64,
    grad_out_ptr: *const f64,
    total_rows: usize,
    dim: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n_items: usize,
    mode: i32,
    grad_in_ptr: *mut f64,
) {
    if total_rows == 0 || dim == 0 || grad_in_ptr.is_null() {
        return;
    }
    let values = unsafe { slice_or_empty(values_ptr, total_rows.saturating_mul(dim)) };
    let grad_out = unsafe { slice_or_empty(grad_out_ptr, n_items.saturating_mul(dim)) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_items) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_items) };
    let grad_in = unsafe { slice_mut_or_empty(grad_in_ptr, total_rows.saturating_mul(dim)) };
    grad_in.fill(0.0);
    let p_gin = SendMutPtr(grad_in.as_mut_ptr());

    parallel_for(n_items, 32, |is, ie| {
        for i in is..ie {
            let s = offsets[i].max(0) as usize;
            let ln = lengths[i].max(0) as usize;
            let e = (s + ln).min(total_rows);
            if e <= s {
                continue;
            }
            let go = &grad_out[i * dim..(i + 1) * dim];
            match mode {
                POOL_MAX | POOL_MIN => {
                    let is_max = mode == POOL_MAX;
                    for c in 0..dim {
                        let mut best_r = s;
                        let mut best_v = values[s * dim + c];
                        for r in (s + 1)..e {
                            let v = values[r * dim + c];
                            if (is_max && v > best_v) || (!is_max && v < best_v) {
                                best_v = v;
                                best_r = r;
                            }
                        }
                        unsafe {
                            *p_gin.ptr().add(best_r * dim + c) = go[c];
                        }
                    }
                }
                _ => {
                    let scale = if mode == POOL_MEAN {
                        1.0 / ((e - s) as f64)
                    } else {
                        1.0
                    };
                    for r in s..e {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(p_gin.ptr().add(r * dim), dim)
                        };
                        for c in 0..dim {
                            dst[c] = go[c] * scale;
                        }
                    }
                }
            }
        }
    });
}

/// 1-pass boolean mask filter over active ragged elements (`mask.len() == sum(lengths)` or global tape).
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_ragged_compress_bytes(
    src_ptr: *const u8,
    src_elems: usize,
    elem_bytes: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n_items: usize,
    mask_ptr: *const u8,
    mask_len: usize,
    mask_is_compact: u8,
    out_data: *mut BlBuf,
    out_offsets: *mut BlBuf,
    out_lengths: *mut BlBuf,
) {
    if out_data.is_null() || out_offsets.is_null() || out_lengths.is_null() {
        return;
    }
    if n_items == 0 || elem_bytes == 0 {
        unsafe {
            *out_data = BlBuf::empty::<u8>();
            *out_offsets = BlBuf::empty::<i32>();
            *out_lengths = BlBuf::empty::<i32>();
        }
        return;
    }
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_items) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_items) };
    let mask = unsafe { slice_or_empty(mask_ptr, mask_len) };
    let src_bytes = unsafe { slice_or_empty(src_ptr, src_elems.saturating_mul(elem_bytes)) };

    let mut new_offs = vec![0i32; n_items];
    let mut new_lens = vec![0i32; n_items];
    let mut m_cur = 0usize;
    let mut kept_total = 0usize;
    let compact = mask_is_compact != 0;

    for i in 0..n_items {
        new_offs[i] = kept_total as i32;
        let s = offsets[i].max(0) as usize;
        let ln = lengths[i].max(0) as usize;
        let mut cnt = 0usize;
        if compact {
            for k in 0..ln {
                if m_cur + k < mask.len() && mask[m_cur + k] != 0 {
                    cnt += 1;
                }
            }
            m_cur += ln;
        } else {
            for k in 0..ln {
                if s + k < mask.len() && mask[s + k] != 0 {
                    cnt += 1;
                }
            }
        }
        new_lens[i] = cnt as i32;
        kept_total += cnt;
    }

    if kept_total == 0 || src_bytes.is_empty() {
        unsafe {
            *out_data = BlBuf::empty::<u8>();
            *out_offsets = BlBuf::from_vec(new_offs);
            *out_lengths = BlBuf::from_vec(new_lens);
        }
        return;
    }

    let mut dst_vec = vec![0u8; kept_total * elem_bytes];
    let mut m_pos = 0usize;
    for i in 0..n_items {
        let s = offsets[i].max(0) as usize;
        let ln = lengths[i].max(0) as usize;
        let mut wp = new_offs[i] as usize;
        for k in 0..ln {
            let keep = if compact {
                m_pos + k < mask.len() && mask[m_pos + k] != 0
            } else {
                s + k < mask.len() && mask[s + k] != 0
            };
            if keep && s + k < src_elems {
                let sb = (s + k) * elem_bytes;
                let db = wp * elem_bytes;
                dst_vec[db..db + elem_bytes].copy_from_slice(&src_bytes[sb..sb + elem_bytes]);
                wp += 1;
            }
        }
        if compact {
            m_pos += ln;
        }
    }

    unsafe {
        *out_data = BlBuf::from_vec(dst_vec);
        *out_offsets = BlBuf::from_vec(new_offs);
        *out_lengths = BlBuf::from_vec(new_lens);
    }
}

// Arrow Fixed-Bytes & BinaryView Codecs -------------------------------------------------------------------------------

/// Single-pass fixed-width byte packer (eliminates full-buffer double-write `memset` + short `memcpy`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_arrow_pack_fixed_bytes(
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n_rows: usize,
    data_ptr: *const u8,
    data_len: usize,
    width: usize,
    out_ptr: *mut u8,
) {
    if n_rows == 0 || width == 0 || out_ptr.is_null() {
        return;
    }
    let total_out = n_rows.saturating_mul(width);
    if data_len == 0 || data_ptr.is_null() {
        let out_all = unsafe { slice_mut_or_empty(out_ptr, total_out) };
        out_all.fill(0);
        return;
    }
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_rows) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_rows) };
    let data = unsafe { slice_or_empty(data_ptr, data_len) };
    let p_out = SendMutPtr(out_ptr);

    let pack_range = |s: usize, e: usize| {
        for i in s..e {
            let off = offsets[i].max(0) as usize;
            let ln = (lengths[i].max(0) as usize).min(width);
            let copy_ln = if off < data_len {
                ln.min(data_len - off)
            } else {
                0
            };
            unsafe {
                let dst = p_out.ptr().add(i * width);
                if copy_ln > 0 {
                    ptr::copy_nonoverlapping(data.as_ptr().add(off), dst, copy_ln);
                }
                if copy_ln < width {
                    ptr::write_bytes(dst.add(copy_ln), 0, width - copy_ln);
                }
            }
        }
    };

    if total_out < 65_536 || n_rows < 64 {
        pack_range(0, n_rows);
    } else {
        parallel_for(n_rows, 64, pack_range);
    }
}

/// Unpack a contiguous `|S{width}` byte matrix into `(offsets, lengths, data)` with SIMD NUL/whitespace trimming.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_arrow_unpack_fixed_bytes(
    raw_ptr: *const u8,
    n_rows: usize,
    width: usize,
    strip_ws: u8,
    out_offsets: *mut BlBuf,
    out_lengths: *mut BlBuf,
    out_data: *mut BlBuf,
) {
    if out_offsets.is_null() || out_lengths.is_null() || out_data.is_null() {
        return;
    }
    if n_rows == 0 {
        unsafe {
            *out_offsets = BlBuf::empty::<i32>();
            *out_lengths = BlBuf::empty::<i32>();
            *out_data = BlBuf::empty::<u8>();
        }
        return;
    }
    if width == 0 || raw_ptr.is_null() {
        unsafe {
            *out_offsets = BlBuf::from_vec(vec![0i32; n_rows]);
            *out_lengths = BlBuf::from_vec(vec![0i32; n_rows]);
            *out_data = BlBuf::empty::<u8>();
        }
        return;
    }

    let raw = unsafe { slice_or_empty(raw_ptr, n_rows.saturating_mul(width)) };
    let do_strip = strip_ws != 0;
    let mut starts = vec![0u32; n_rows];
    let mut lengths = vec![0i32; n_rows];
    let ps = SendMutPtr(starts.as_mut_ptr());
    let pl = SendMutPtr(lengths.as_mut_ptr());

    parallel_for(n_rows, 256, |is, ie| {
        for i in is..ie {
            let row = &raw[i * width..(i + 1) * width];
            let (st, en) = trimmed_nul_span(row, do_strip);
            unsafe {
                *ps.ptr().add(i) = st as u32;
                *pl.ptr().add(i) = (en - st) as i32;
            }
        }
    });

    let mut offsets = vec![0i32; n_rows];
    let mut total = 0usize;
    for i in 0..n_rows {
        offsets[i] = total as i32;
        total += lengths[i] as usize;
    }
    if total == 0 {
        unsafe {
            *out_offsets = BlBuf::from_vec(offsets);
            *out_lengths = BlBuf::from_vec(lengths);
            *out_data = BlBuf::empty::<u8>();
        }
        return;
    }

    let data = unsafe {
        alloc_vec_with::<u8>(total, |dp| {
            let p_dst = SendMutPtr(dp);
            parallel_for(n_rows, 256, |is, ie| {
                for i in is..ie {
                    let ln = lengths[i] as usize;
                    if ln > 0 {
                        let st = starts[i] as usize;
                        let dst_o = offsets[i] as usize;
                        ptr::copy_nonoverlapping(
                            raw.as_ptr().add(i * width + st),
                            p_dst.ptr().add(dst_o),
                            ln,
                        );
                    }
                }
            });
        })
    };

    unsafe {
        *out_offsets = BlBuf::from_vec(offsets);
        *out_lengths = BlBuf::from_vec(lengths);
        *out_data = BlBuf::from_vec(data);
    }
}

/// Decode Arrow 1.4 `BinaryView` / `Utf8View` 16-byte descriptors + variadic buffer pointers in parallel.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_arrow_decode_binary_view(
    views_ptr: *const u8,
    n_rows: usize,
    buf_ptrs_ptr: *const usize,
    n_bufs: usize,
    out_offsets: *mut BlBuf,
    out_lengths: *mut BlBuf,
    out_data: *mut BlBuf,
) {
    if out_offsets.is_null() || out_lengths.is_null() || out_data.is_null() {
        return;
    }
    if n_rows == 0 || views_ptr.is_null() {
        unsafe {
            *out_offsets = BlBuf::empty::<i32>();
            *out_lengths = BlBuf::empty::<i32>();
            *out_data = BlBuf::empty::<u8>();
        }
        return;
    }
    let views = unsafe { slice_or_empty(views_ptr, n_rows * 16) };
    let buf_ptrs = unsafe { slice_or_empty(buf_ptrs_ptr, n_bufs) };

    let mut lengths = vec![0i32; n_rows];
    let mut offsets = vec![0i32; n_rows];
    let mut total = 0usize;
    for i in 0..n_rows {
        let b = &views[i * 16..i * 16 + 4];
        let ln = i32::from_le_bytes([b[0], b[1], b[2], b[3]]).max(0);
        lengths[i] = ln;
        offsets[i] = total as i32;
        total += ln as usize;
    }
    if total == 0 {
        unsafe {
            *out_offsets = BlBuf::from_vec(offsets);
            *out_lengths = BlBuf::from_vec(lengths);
            *out_data = BlBuf::empty::<u8>();
        }
        return;
    }

    let data = unsafe {
        alloc_vec_with::<u8>(total, |dp| {
            let p_dst = SendMutPtr(dp);
            parallel_for(n_rows, 256, |is, ie| {
                for i in is..ie {
                    let ln = lengths[i] as usize;
                    if ln == 0 {
                        continue;
                    }
                    let dst_o = offsets[i] as usize;
                    let v = &views[i * 16..(i + 1) * 16];
                    if ln <= 12 {
                        ptr::copy_nonoverlapping(v.as_ptr().add(4), p_dst.ptr().add(dst_o), ln);
                    } else {
                        let bi = i32::from_le_bytes([v[8], v[9], v[10], v[11]]).max(0) as usize;
                        let bo = i32::from_le_bytes([v[12], v[13], v[14], v[15]]).max(0) as usize;
                        if bi < buf_ptrs.len() && buf_ptrs[bi] != 0 {
                            let src = (buf_ptrs[bi] as *const u8).add(bo);
                            ptr::copy_nonoverlapping(src, p_dst.ptr().add(dst_o), ln);
                        } else {
                            ptr::write_bytes(p_dst.ptr().add(dst_o), 0, ln);
                        }
                    }
                }
            });
        })
    };

    unsafe {
        *out_offsets = BlBuf::from_vec(offsets);
        *out_lengths = BlBuf::from_vec(lengths);
        *out_data = BlBuf::from_vec(data);
    }
}
