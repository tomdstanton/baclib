//! C-ABI CSR structural transforms, row normalization, pruning, and block matrices.

use crate::math::sparse::ops::*;
use crate::math::sparse::spmm::{BlCsrResult, CsrOut};
use crate::soa::buf::{BlCsrView, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

// C-ABI CSR Structural Entry Points -----------------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_from_coo(
    n_rows: usize,
    n_cols: usize,
    rows_ptr: *const i32,
    cols_ptr: *const i32,
    vals_ptr: *const f64,
    m: usize,
    sum_duplicates: u8,
    drop_diagonal: u8,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    if n_rows == 0 || n_cols == 0 || m == 0 {
        unsafe {
            *out = BlCsrResult::empty(n_rows, n_cols);
        }
        return;
    }
    let rows = unsafe { slice_or_empty(rows_ptr, m) };
    let cols = unsafe { slice_or_empty(cols_ptr, m) };
    let vals = unsafe { slice_or_empty(vals_ptr, m) };
    let csr = csr_from_coo_core(
        n_rows,
        n_cols,
        rows,
        cols,
        vals,
        sum_duplicates != 0,
        drop_diagonal != 0,
    );
    unsafe {
        *out = BlCsrResult::from_out(n_rows, n_cols, csr);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_transpose(a: BlCsrView, out: *mut BlCsrResult) {
    if out.is_null() {
        return;
    }
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let res = csr_transpose_core(a.n_rows, a.n_cols, ip, ix, vl);
    unsafe {
        *out = BlCsrResult::from_out(a.n_cols, a.n_rows, res);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_row_sums(a: BlCsrView, out_ptr: *mut f64) {
    if a.n_rows == 0 {
        return;
    }
    let ip = unsafe { a.indptr_slice() };
    let vl = unsafe { a.values_slice() };
    let out = unsafe { slice_mut_or_empty(out_ptr, a.n_rows) };
    csr_row_sums_into(a.n_rows, ip, vl, out);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_diagonal(a: BlCsrView, out_ptr: *mut f64) {
    let d = a.n_rows.min(a.n_cols);
    if d == 0 {
        return;
    }
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let out = unsafe { slice_mut_or_empty(out_ptr, d) };
    for i in 0..d {
        let p = find_col(ip, ix, i, i as i32);
        out[i] = if p >= 0 { vl[p as usize] } else { 0.0 };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_with_diagonal(
    a: BlCsrView,
    diag_ptr: *const f64,
    diag_len: usize,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    let (n_rows, n_cols, nnz) = (a.n_rows, a.n_cols, a.nnz);
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let diag = unsafe { slice_or_empty(diag_ptr, diag_len) };
    let d = n_rows.min(n_cols).min(diag_len);

    let mut indptr = vec![0i32; n_rows + 1];
    let mut out_idx = Vec::with_capacity(nnz + d);
    let mut out_val = Vec::with_capacity(nnz + d);
    for i in 0..n_rows {
        let s = ip[i].max(0) as usize;
        let e = ip[i + 1].max(0) as usize;
        let want_d = i < d && diag[i] != 0.0;
        let mut placed = false;
        let i_i32 = i as i32;
        for p in s..e {
            let c = ix[p];
            if c == i_i32 {
                continue;
            }
            if want_d && !placed && c > i_i32 {
                out_idx.push(i_i32);
                out_val.push(diag[i]);
                placed = true;
            }
            out_idx.push(c);
            out_val.push(vl[p]);
        }
        if want_d && !placed {
            out_idx.push(i_i32);
            out_val.push(diag[i]);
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
pub unsafe extern "C" fn bl_csr_prune(
    a: BlCsrView,
    threshold: f64,
    max_keep: usize,
    drop_diagonal: u8,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    let (n_rows, n_cols, nnz_in) = (a.n_rows, a.n_cols, a.nnz);
    if n_rows == 0 || nnz_in == 0 {
        unsafe {
            *out = BlCsrResult::empty(n_rows, n_cols);
        }
        return;
    }
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let drop_d = drop_diagonal != 0;

    let mut indptr = vec![0i32; n_rows + 1];
    let mut keep_idx = Vec::with_capacity(nnz_in);
    let mut keep_val = Vec::with_capacity(nnz_in);
    let mut scratch = Vec::<f64>::new();

    for i in 0..n_rows {
        let row_start = keep_idx.len();
        let s = ip[i].max(0) as usize;
        let e = ip[i + 1].max(0) as usize;
        keep_idx.extend_from_slice(&ix[s..e]);
        keep_val.extend_from_slice(&vl[s..e]);
        prune_sorted_row_in_place(
            i as i32,
            &mut keep_idx,
            &mut keep_val,
            row_start,
            threshold,
            max_keep,
            drop_d,
            false,
            &mut scratch,
        );
        indptr[i + 1] = keep_idx.len() as i32;
    }
    unsafe {
        *out = BlCsrResult::from_out(
            n_rows,
            n_cols,
            CsrOut {
                indptr,
                indices: keep_idx,
                values: keep_val,
            },
        );
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_connected_components(
    a: BlCsrView,
    min_weight: f64,
    labels_out_ptr: *mut i32,
) -> usize {
    if a.n_rows == 0 || labels_out_ptr.is_null() {
        return 0;
    }
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let labels = unsafe { slice_mut_or_empty(labels_out_ptr, a.n_rows) };
    csr_connected_components_weighted_core(a.n_rows, ip, ix, vl, min_weight, labels)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_bmat(
    block_rows: usize,
    block_cols: usize,
    blocks_ptr: *const BlCsrView,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    let n_blocks = block_rows.saturating_mul(block_cols);
    if block_rows == 0 || block_cols == 0 || n_blocks == 0 || blocks_ptr.is_null() {
        unsafe { *out = BlCsrResult::empty(0, 0) };
        return;
    }
    let blocks = unsafe { slice_or_empty(blocks_ptr, n_blocks) };
    let mut row_offsets = vec![0usize; block_rows + 1];
    let mut col_offsets = vec![0usize; block_cols + 1];
    for r in 0..block_rows {
        row_offsets[r + 1] = row_offsets[r] + blocks[r * block_cols].n_rows;
    }
    for c in 0..block_cols {
        col_offsets[c + 1] = col_offsets[c] + blocks[c].n_cols;
    }
    let total_rows = row_offsets[block_rows];
    let total_cols = col_offsets[block_cols];
    if total_rows == 0 || total_cols == 0 {
        unsafe { *out = BlCsrResult::empty(total_rows, total_cols) };
        return;
    }

    let mut indptr = vec![0i32; total_rows + 1];
    let mut total_nnz = 0usize;
    for r in 0..block_rows {
        let r_base = row_offsets[r];
        let r_len = row_offsets[r + 1] - r_base;
        for lr in 0..r_len {
            let mut deg = 0usize;
            for c in 0..block_cols {
                let blk = &blocks[r * block_cols + c];
                if blk.nnz > 0 {
                    let ip = unsafe { blk.indptr_slice() };
                    let s = ip[lr].max(0) as usize;
                    let e = ip[lr + 1].max(0) as usize;
                    deg += e.saturating_sub(s);
                }
            }
            total_nnz += deg;
            indptr[r_base + lr + 1] = total_nnz as i32;
        }
    }

    if total_nnz == 0 {
        unsafe {
            *out = BlCsrResult::from_out(
                total_rows,
                total_cols,
                CsrOut {
                    indptr,
                    indices: Vec::new(),
                    values: Vec::new(),
                },
            );
        }
        return;
    }

    let mut indices = vec![0i32; total_nnz];
    let mut values = vec![0.0f64; total_nnz];
    let idx_ptr = SendMutPtr(indices.as_mut_ptr());
    let val_ptr = SendMutPtr(values.as_mut_ptr());
    let ip_ref = &indptr;
    let ro_ref = &row_offsets;
    let co_ref = &col_offsets;

    parallel_for(total_rows, 256, |rs, re| {
        let mut br = ro_ref.partition_point(|&off| off <= rs).saturating_sub(1);
        for g_row in rs..re {
            while br + 1 < block_rows && g_row >= ro_ref[br + 1] {
                br += 1;
            }
            let lr = g_row - ro_ref[br];
            let mut dst = ip_ref[g_row] as usize;
            for c in 0..block_cols {
                let blk = &blocks[br * block_cols + c];
                if blk.nnz == 0 {
                    continue;
                }
                let bip = unsafe { blk.indptr_slice() };
                let s = bip[lr].max(0) as usize;
                let e = bip[lr + 1].max(0) as usize;
                if e <= s {
                    continue;
                }
                let bix = unsafe { blk.indices_slice() };
                let bvl = unsafe { blk.values_slice() };
                let c_off = co_ref[c] as i32;
                let len = e - s;
                unsafe {
                    let out_i = idx_ptr.ptr().add(dst);
                    let out_v = val_ptr.ptr().add(dst);
                    for k in 0..len {
                        *out_i.add(k) = bix[s + k] + c_off;
                    }
                    std::ptr::copy_nonoverlapping(bvl.as_ptr().add(s), out_v, len);
                }
                dst += len;
            }
        }
    });

    unsafe {
        *out = BlCsrResult::from_out(
            total_rows,
            total_cols,
            CsrOut {
                indptr,
                indices,
                values,
            },
        );
    }
}
