//! Sparse CSR elementwise algebra (`+`, `-`, Hadamard `*`), diagonal scaling,
//! fused similarity normalization, and parallel sorted-row overlap kernels.

use crate::math::sparse::ops::prune_sorted_row_in_place;
use crate::math::sparse::spmm::{BlCsrResult, CsrOut, TileChunk, merge_tile_chunks};
use crate::soa::buf::{BlCsrView, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, num_threads, parallel_for, parallel_map};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_scale(
    a: BlCsrView,
    has_row: u8,
    row_scales_ptr: *const f64,
    has_col: u8,
    col_scales_ptr: *const f64,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    let (n_rows, n_cols, nnz) = (a.n_rows, a.n_cols, a.nnz);
    if n_rows == 0 || n_cols == 0 || nnz == 0 {
        unsafe {
            *out = BlCsrResult::empty(n_rows, n_cols);
        }
        return;
    }
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let use_r = has_row != 0 && !row_scales_ptr.is_null();
    let use_c = has_col != 0 && !col_scales_ptr.is_null();
    let r_sc = if use_r {
        unsafe { slice_or_empty(row_scales_ptr, n_rows) }
    } else {
        &[]
    };
    let c_sc = if use_c {
        unsafe { slice_or_empty(col_scales_ptr, n_cols) }
    } else {
        &[]
    };

    let mut indptr = vec![0i32; n_rows + 1];
    let mut out_idx = Vec::with_capacity(nnz);
    let mut out_val = Vec::with_capacity(nnz);
    for i in 0..n_rows {
        let rs = if use_r { r_sc[i] } else { 1.0 };
        if rs != 0.0 {
            let s = ip[i].max(0) as usize;
            let e = ip[i + 1].max(0) as usize;
            for p in s..e {
                let c = ix[p];
                let cu = c as usize;
                let cs = if use_c && cu < n_cols { c_sc[cu] } else { 1.0 };
                let v = vl[p] * rs * cs;
                if v != 0.0 {
                    out_idx.push(c);
                    out_val.push(v);
                }
            }
        }
        indptr[i + 1] = out_idx.len() as i32;
    }
    unsafe {
        *out = BlCsrResult::from_out(
            n_rows,
            n_cols,
            CsrOut {
                indptr,
                indices: out_idx,
                values: out_val,
            },
        );
    }
}

#[inline(always)]
fn eval_similarity(s: f64, ri: f64, cj: f64, metric_id: i32) -> f64 {
    match metric_id {
        0 => {
            let d = (ri * cj).sqrt();
            if d > 0.0 { s / d } else { 0.0 }
        }
        1 => {
            let d = ri + cj - s;
            if d > 0.0 { s / d } else { 0.0 }
        }
        2 => {
            let d = ri + cj;
            if d > 0.0 { (2.0 * s) / d } else { 0.0 }
        }
        3 => {
            let d = ri.min(cj);
            if d > 0.0 { s / d } else { 0.0 }
        }
        4 => {
            let d = ri.max(cj);
            if d > 0.0 { s / d } else { 0.0 }
        }
        5 if ri > 0.0 => s / ri,
        _ => 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn normalize_similarity_rows(
    r_lo: usize,
    r_hi: usize,
    n_cols: usize,
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
    row_norms: &[f64],
    col_norms: &[f64],
    metric_id: i32,
    threshold: f64,
    max_keep: usize,
    drop_diag: bool,
) -> TileChunk {
    let mut row_lens = Vec::with_capacity(r_hi - r_lo);
    let mut out_idx = Vec::new();
    let mut out_val = Vec::new();
    let mut scratch = Vec::<f64>::new();
    for i in r_lo..r_hi {
        let row_start = out_idx.len();
        let ri = row_norms[i];
        let s = ip[i].max(0) as usize;
        let e = ip[i + 1].max(0) as usize;
        for p in s..e {
            let c = ix[p];
            let cu = c as usize;
            if cu >= n_cols {
                continue;
            }
            let val = eval_similarity(vl[p], ri, col_norms[cu], metric_id);
            if val != 0.0 {
                out_idx.push(c);
                out_val.push(val);
            }
        }
        prune_sorted_row_in_place(
            i as i32,
            &mut out_idx,
            &mut out_val,
            row_start,
            threshold,
            max_keep,
            drop_diag,
            false,
            &mut scratch,
        );
        row_lens.push((out_idx.len() - row_start) as i32);
    }
    TileChunk {
        row_lens,
        indices: out_idx,
        values: out_val,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_normalize_similarity(
    a: BlCsrView,
    row_norms_ptr: *const f64,
    col_norms_ptr: *const f64,
    metric_id: i32,
    threshold: f64,
    max_keep: usize,
    drop_diagonal: u8,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    let (n_rows, n_cols, nnz) = (a.n_rows, a.n_cols, a.nnz);
    if n_rows == 0 || n_cols == 0 || nnz == 0 || row_norms_ptr.is_null() || col_norms_ptr.is_null()
    {
        unsafe {
            *out = BlCsrResult::empty(n_rows, n_cols);
        }
        return;
    }
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let row_norms = unsafe { slice_or_empty(row_norms_ptr, n_rows) };
    let col_norms = unsafe { slice_or_empty(col_norms_ptr, n_cols) };
    let drop_diag = drop_diagonal != 0;

    let nt = num_threads();
    let res = if nnz < 8_192 || n_rows < 64 || nt <= 1 {
        let chunk = normalize_similarity_rows(
            0, n_rows, n_cols, ip, ix, vl, row_norms, col_norms, metric_id, threshold, max_keep,
            drop_diag,
        );
        let mut indptr = vec![0i32; n_rows + 1];
        for (i, &ln) in chunk.row_lens.iter().enumerate() {
            indptr[i + 1] = indptr[i] + ln;
        }
        CsrOut {
            indptr,
            indices: chunk.indices,
            values: chunk.values,
        }
    } else {
        let n_tiles = (nt * 4).min(n_rows).max(2);
        let step = n_rows.div_ceil(n_tiles);
        let tile_bounds: Vec<usize> = (0..=n_tiles).map(|t| (t * step).min(n_rows)).collect();
        let tiles = parallel_map(n_tiles, |t| {
            let r_lo = tile_bounds[t];
            let r_hi = tile_bounds[t + 1];
            if r_lo >= r_hi {
                return TileChunk {
                    row_lens: Vec::new(),
                    indices: Vec::new(),
                    values: Vec::new(),
                };
            }
            normalize_similarity_rows(
                r_lo, r_hi, n_cols, ip, ix, vl, row_norms, col_norms, metric_id, threshold,
                max_keep, drop_diag,
            )
        });
        merge_tile_chunks(n_rows, &tile_bounds, tiles)
    };
    unsafe {
        *out = BlCsrResult::from_out(n_rows, n_cols, res);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_row_pair_overlaps(
    a: BlCsrView,
    rows_a_ptr: *const i32,
    rows_b_ptr: *const i32,
    n_pairs: usize,
    weighted: u8,
    out_ptr: *mut f64,
) {
    if n_pairs == 0 || out_ptr.is_null() {
        return;
    }
    let out = unsafe { slice_mut_or_empty(out_ptr, n_pairs) };
    if a.n_rows == 0 || a.nnz == 0 || rows_a_ptr.is_null() || rows_b_ptr.is_null() {
        out.fill(0.0);
        return;
    }
    let n_rows = a.n_rows;
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let rows_a = unsafe { slice_or_empty(rows_a_ptr, n_pairs) };
    let rows_b = unsafe { slice_or_empty(rows_b_ptr, n_pairs) };
    let use_w = weighted != 0;

    let out_send = SendMutPtr(out.as_mut_ptr());
    let grain = if n_pairs >= 2_048 { 512 } else { n_pairs };
    parallel_for(n_pairs, grain, |p_lo, p_hi| {
        for p in p_lo..p_hi {
            let ra = rows_a[p];
            let rb = rows_b[p];
            let mut acc = 0.0f64;
            if ra >= 0 && rb >= 0 && (ra as usize) < n_rows && (rb as usize) < n_rows {
                let mut ia = ip[ra as usize].max(0) as usize;
                let ea = ip[ra as usize + 1].max(0) as usize;
                let mut ib = ip[rb as usize].max(0) as usize;
                let eb = ip[rb as usize + 1].max(0) as usize;
                while ia < ea && ib < eb {
                    let ca = ix[ia];
                    let cb = ix[ib];
                    match ca.cmp(&cb) {
                        std::cmp::Ordering::Less => ia += 1,
                        std::cmp::Ordering::Greater => ib += 1,
                        std::cmp::Ordering::Equal => {
                            let va = vl[ia];
                            let vb = vl[ib];
                            if va != 0.0 && vb != 0.0 {
                                acc += if use_w { va * vb } else { 1.0 };
                            }
                            ia += 1;
                            ib += 1;
                        }
                    }
                }
            }
            unsafe {
                *out_send.ptr().add(p) = acc;
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_ewise_add(
    a: BlCsrView,
    b: BlCsrView,
    alpha: f64,
    beta: f64,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    let (n_rows, n_cols) = (a.n_rows, a.n_cols);
    if n_rows == 0 || n_cols == 0 || (a.nnz == 0 && b.nnz == 0) || (alpha == 0.0 && beta == 0.0) {
        unsafe {
            *out = BlCsrResult::empty(n_rows, n_cols);
        }
        return;
    }
    let a_ip = unsafe { a.indptr_slice() };
    let a_ix = unsafe { a.indices_slice() };
    let a_vl = unsafe { a.values_slice() };
    let b_ip = unsafe { b.indptr_slice() };
    let b_ix = unsafe { b.indices_slice() };
    let b_vl = unsafe { b.values_slice() };
    let has_a = alpha != 0.0 && a.nnz > 0;
    let has_b = beta != 0.0 && b.nnz > 0 && b.n_rows == n_rows;

    let mut indptr = vec![0i32; n_rows + 1];
    let mut out_idx = Vec::with_capacity(a.nnz.max(b.nnz));
    let mut out_val = Vec::with_capacity(a.nnz.max(b.nnz));

    for i in 0..n_rows {
        let mut ia = if has_a { a_ip[i].max(0) as usize } else { 0 };
        let ea = if has_a {
            a_ip[i + 1].max(0) as usize
        } else {
            0
        };
        let mut ib = if has_b { b_ip[i].max(0) as usize } else { 0 };
        let eb = if has_b {
            b_ip[i + 1].max(0) as usize
        } else {
            0
        };
        while ia < ea && ib < eb {
            let ca = a_ix[ia];
            let cb = b_ix[ib];
            match ca.cmp(&cb) {
                std::cmp::Ordering::Less => {
                    let v = alpha * a_vl[ia];
                    if v != 0.0 {
                        out_idx.push(ca);
                        out_val.push(v);
                    }
                    ia += 1;
                }
                std::cmp::Ordering::Greater => {
                    let v = beta * b_vl[ib];
                    if v != 0.0 {
                        out_idx.push(cb);
                        out_val.push(v);
                    }
                    ib += 1;
                }
                std::cmp::Ordering::Equal => {
                    let v = alpha * a_vl[ia] + beta * b_vl[ib];
                    if v != 0.0 {
                        out_idx.push(ca);
                        out_val.push(v);
                    }
                    ia += 1;
                    ib += 1;
                }
            }
        }
        while ia < ea {
            let v = alpha * a_vl[ia];
            if v != 0.0 {
                out_idx.push(a_ix[ia]);
                out_val.push(v);
            }
            ia += 1;
        }
        while ib < eb {
            let v = beta * b_vl[ib];
            if v != 0.0 {
                out_idx.push(b_ix[ib]);
                out_val.push(v);
            }
            ib += 1;
        }
        indptr[i + 1] = out_idx.len() as i32;
    }
    unsafe {
        *out = BlCsrResult::from_out(
            n_rows,
            n_cols,
            CsrOut {
                indptr,
                indices: out_idx,
                values: out_val,
            },
        );
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_ewise_mul(a: BlCsrView, b: BlCsrView, out: *mut BlCsrResult) {
    if out.is_null() {
        return;
    }
    let (n_rows, n_cols) = (a.n_rows, a.n_cols);
    if n_rows == 0 || n_cols == 0 || a.nnz == 0 || b.nnz == 0 || b.n_rows != n_rows {
        unsafe {
            *out = BlCsrResult::empty(n_rows, n_cols);
        }
        return;
    }
    let a_ip = unsafe { a.indptr_slice() };
    let a_ix = unsafe { a.indices_slice() };
    let a_vl = unsafe { a.values_slice() };
    let b_ip = unsafe { b.indptr_slice() };
    let b_ix = unsafe { b.indices_slice() };
    let b_vl = unsafe { b.values_slice() };

    let mut indptr = vec![0i32; n_rows + 1];
    let mut out_idx = Vec::with_capacity(a.nnz.min(b.nnz));
    let mut out_val = Vec::with_capacity(a.nnz.min(b.nnz));

    for i in 0..n_rows {
        let mut ia = a_ip[i].max(0) as usize;
        let ea = a_ip[i + 1].max(0) as usize;
        let mut ib = b_ip[i].max(0) as usize;
        let eb = b_ip[i + 1].max(0) as usize;
        while ia < ea && ib < eb {
            let ca = a_ix[ia];
            let cb = b_ix[ib];
            match ca.cmp(&cb) {
                std::cmp::Ordering::Less => ia += 1,
                std::cmp::Ordering::Greater => ib += 1,
                std::cmp::Ordering::Equal => {
                    let v = a_vl[ia] * b_vl[ib];
                    if v != 0.0 {
                        out_idx.push(ca);
                        out_val.push(v);
                    }
                    ia += 1;
                    ib += 1;
                }
            }
        }
        indptr[i + 1] = out_idx.len() as i32;
    }
    unsafe {
        *out = BlCsrResult::from_out(
            n_rows,
            n_cols,
            CsrOut {
                indptr,
                indices: out_idx,
                values: out_val,
            },
        );
    }
}
