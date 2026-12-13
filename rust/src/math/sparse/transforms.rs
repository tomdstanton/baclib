//! C-ABI CSR structural transforms, row normalization, pruning, and `MaxPlus` DAG longest-path DP.

use crate::math::sparse::ops::*;
use crate::math::sparse::spmm::{BlCsrResult, CsrOut};
use crate::soa::buf::{BlBuf, slice_mut_or_empty, slice_or_empty};

// C-ABI CSR Structural Entry Points -----------------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_has_entry(
    n_rows: usize,
    ip_ptr: *const i32,
    ix_ptr: *const i32,
    nnz: usize,
    row: usize,
    col: i32,
) -> u8 {
    if row >= n_rows || nnz == 0 {
        return 0;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, n_rows + 1) };
    let ix = unsafe { slice_or_empty(ix_ptr, nnz) };
    let s = ip[row].max(0) as usize;
    let e = ip[row + 1].max(0) as usize;
    u8::from(s < e && e <= nnz && csr_has_entry(&ix[s..e], col))
}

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
pub unsafe extern "C" fn bl_csr_transpose(
    n_rows: usize,
    n_cols: usize,
    ip_ptr: *const i32,
    ix_ptr: *const i32,
    vl_ptr: *const f64,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, n_rows + 1) };
    let nnz = if n_rows > 0 && !ip.is_empty() {
        ip[n_rows].max(0) as usize
    } else {
        0
    };
    let ix = unsafe { slice_or_empty(ix_ptr, nnz) };
    let vl = unsafe { slice_or_empty(vl_ptr, nnz) };
    let res = csr_transpose_core(n_rows, n_cols, ip, ix, vl);
    unsafe {
        *out = BlCsrResult::from_out(n_cols, n_rows, res);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_row_sums(
    n_rows: usize,
    ip_ptr: *const i32,
    vl_ptr: *const f64,
    out_ptr: *mut f64,
) {
    if n_rows == 0 {
        return;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, n_rows + 1) };
    let nnz = ip[n_rows].max(0) as usize;
    let vl = unsafe { slice_or_empty(vl_ptr, nnz) };
    let out = unsafe { slice_mut_or_empty(out_ptr, n_rows) };
    csr_row_sums_into(n_rows, ip, vl, out);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_row_maxs(
    n_rows: usize,
    ip_ptr: *const i32,
    vl_ptr: *const f64,
    out_ptr: *mut f64,
) {
    if n_rows == 0 {
        return;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, n_rows + 1) };
    let nnz = ip[n_rows].max(0) as usize;
    let vl = unsafe { slice_or_empty(vl_ptr, nnz) };
    let out = unsafe { slice_mut_or_empty(out_ptr, n_rows) };
    for i in 0..n_rows {
        let s = ip[i].max(0) as usize;
        let e = ip[i + 1].max(0) as usize;
        if e > s {
            let mut mx = vl[s];
            for &v in &vl[s + 1..e] {
                if v > mx {
                    mx = v;
                }
            }
            out[i] = mx;
        } else {
            out[i] = 0.0;
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_diagonal(
    n_rows: usize,
    n_cols: usize,
    ip_ptr: *const i32,
    ix_ptr: *const i32,
    vl_ptr: *const f64,
    out_ptr: *mut f64,
) {
    let d = n_rows.min(n_cols);
    if d == 0 {
        return;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, n_rows + 1) };
    let nnz = ip[n_rows].max(0) as usize;
    let ix = unsafe { slice_or_empty(ix_ptr, nnz) };
    let vl = unsafe { slice_or_empty(vl_ptr, nnz) };
    let out = unsafe { slice_mut_or_empty(out_ptr, d) };
    for i in 0..d {
        let p = find_col(ip, ix, i, i as i32);
        out[i] = if p >= 0 { vl[p as usize] } else { 0.0 };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_with_diagonal(
    n_rows: usize,
    n_cols: usize,
    ip_ptr: *const i32,
    ix_ptr: *const i32,
    vl_ptr: *const f64,
    diag_ptr: *const f64,
    diag_len: usize,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, n_rows + 1) };
    let nnz = if n_rows > 0 && !ip.is_empty() {
        ip[n_rows].max(0) as usize
    } else {
        0
    };
    let ix = unsafe { slice_or_empty(ix_ptr, nnz) };
    let vl = unsafe { slice_or_empty(vl_ptr, nnz) };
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
pub unsafe extern "C" fn bl_csr_normalize_rows(
    n_rows: usize,
    ip_ptr: *const i32,
    vl_ptr: *const f64,
    out_vl_ptr: *mut f64,
) {
    if n_rows == 0 {
        return;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, n_rows + 1) };
    let nnz = ip[n_rows].max(0) as usize;
    let vl = unsafe { slice_or_empty(vl_ptr, nnz) };
    let out = unsafe { slice_mut_or_empty(out_vl_ptr, nnz) };
    out.fill(0.0);
    for i in 0..n_rows {
        let s = ip[i].max(0) as usize;
        let e = ip[i + 1].max(0) as usize;
        let mut tot = 0.0f64;
        for &v in &vl[s..e] {
            tot += v;
        }
        if tot != 0.0 {
            let inv = 1.0 / tot;
            for p in s..e {
                out[p] = vl[p] * inv;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_prune(
    n_rows: usize,
    n_cols: usize,
    ip_ptr: *const i32,
    ix_ptr: *const i32,
    vl_ptr: *const f64,
    threshold: f64,
    max_keep: usize,
    drop_diagonal: u8,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, n_rows + 1) };
    let nnz_in = if n_rows > 0 && !ip.is_empty() {
        ip[n_rows].max(0) as usize
    } else {
        0
    };
    if n_rows == 0 || nnz_in == 0 {
        unsafe {
            *out = BlCsrResult::empty(n_rows, n_cols);
        }
        return;
    }
    let ix = unsafe { slice_or_empty(ix_ptr, nnz_in) };
    let vl = unsafe { slice_or_empty(vl_ptr, nnz_in) };
    let drop_d = drop_diagonal != 0;

    let mut indptr = vec![0i32; n_rows + 1];
    let mut keep_idx = vec![0i32; nnz_in];
    let mut keep_val = vec![0.0f64; nnz_in];
    let mut scratch = Vec::<f64>::new();
    let mut write_pos = 0usize;

    for i in 0..n_rows {
        let row_start = write_pos;
        let s = ip[i].max(0) as usize;
        let e = ip[i + 1].max(0) as usize;
        let i_i32 = i as i32;
        for p in s..e {
            let c = ix[p];
            let v = vl[p];
            if drop_d && c == i_i32 {
                continue;
            }
            if (threshold > 0.0 && v.abs() >= threshold) || (threshold <= 0.0 && v != 0.0) {
                keep_idx[write_pos] = c;
                keep_val[write_pos] = v;
                write_pos += 1;
            }
        }
        let cnt = write_pos - row_start;
        if max_keep > 0 && cnt > max_keep {
            scratch.clear();
            scratch.extend(keep_val[row_start..write_pos].iter().copied().map(f64::abs));
            let cutoff = kth_largest_abs(&mut scratch, max_keep);
            let mut ties_left = max_keep as isize;
            for k in 0..cnt {
                if keep_val[row_start + k].abs() > cutoff {
                    ties_left -= 1;
                }
            }
            let mut dst = row_start;
            for k in 0..cnt {
                let v = keep_val[row_start + k];
                let av = v.abs();
                if av > cutoff || (av == cutoff && ties_left > 0) {
                    if av == cutoff {
                        ties_left -= 1;
                    }
                    keep_idx[dst] = keep_idx[row_start + k];
                    keep_val[dst] = v;
                    dst += 1;
                }
            }
            write_pos = dst;
        }
        indptr[i + 1] = write_pos as i32;
    }
    keep_idx.truncate(write_pos);
    keep_val.truncate(write_pos);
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
    n_rows: usize,
    ip_ptr: *const i32,
    ix_ptr: *const i32,
    vl_ptr: *const f64,
    min_weight: f64,
    labels_out_ptr: *mut i32,
) -> usize {
    if n_rows == 0 || labels_out_ptr.is_null() {
        return 0;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, n_rows + 1) };
    let nnz = ip[n_rows].max(0) as usize;
    let ix = unsafe { slice_or_empty(ix_ptr, nnz) };
    let vl = unsafe { slice_or_empty(vl_ptr, nnz) };
    let labels = unsafe { slice_mut_or_empty(labels_out_ptr, n_rows) };
    csr_connected_components_weighted_core(n_rows, ip, ix, vl, min_weight, labels)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_maxplus_dag_longest_path(
    n_rows: usize,
    ip_ptr: *const i32,
    ix_ptr: *const i32,
    vl_ptr: *const f64,
    node_weights_ptr: *const f64,
    nw_len: usize,
    source: i32,
    sink: i32,
    out_path_buf: *mut BlBuf,
    out_best: *mut f64,
) {
    if out_path_buf.is_null() || out_best.is_null() {
        return;
    }
    if n_rows == 0
        || source < 0
        || (source as usize) >= n_rows
        || sink < 0
        || (sink as usize) >= n_rows
        || nw_len < n_rows
    {
        unsafe {
            *out_path_buf = BlBuf::empty::<i32>();
            *out_best = f64::NEG_INFINITY;
        }
        return;
    }
    let nw = unsafe { slice_or_empty(node_weights_ptr, nw_len) };
    let src = source as usize;
    let snk = sink as usize;
    if src == snk {
        unsafe {
            *out_path_buf = BlBuf::from_vec(vec![source]);
            *out_best = nw[src];
        }
        return;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, n_rows + 1) };
    let nnz = ip[n_rows].max(0) as usize;
    let ix = unsafe { slice_or_empty(ix_ptr, nnz) };
    let vl = unsafe { slice_or_empty(vl_ptr, nnz) };

    let mut in_deg = vec![0i32; n_rows];
    for u in 0..n_rows {
        let s = ip[u].max(0) as usize;
        let e = ip[u + 1].max(0) as usize;
        for &v_i32 in &ix[s..e] {
            if v_i32 >= 0 && (v_i32 as usize) < n_rows {
                in_deg[v_i32 as usize] += 1;
            }
        }
    }
    let mut queue = Vec::with_capacity(n_rows);
    for (u, &d) in in_deg.iter().enumerate() {
        if d == 0 {
            queue.push(u as i32);
        }
    }
    let mut qh = 0usize;
    while qh < queue.len() {
        let u = queue[qh] as usize;
        qh += 1;
        let s = ip[u].max(0) as usize;
        let e = ip[u + 1].max(0) as usize;
        for &v_i32 in &ix[s..e] {
            if v_i32 >= 0 && (v_i32 as usize) < n_rows {
                let v = v_i32 as usize;
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    queue.push(v_i32);
                }
            }
        }
    }

    let order: Vec<i32> = if queue.len() == n_rows {
        queue
    } else {
        (0..n_rows as i32).collect()
    };

    let mut dist = vec![f64::NEG_INFINITY; n_rows];
    let mut parent = vec![-1i32; n_rows];
    dist[src] = nw[src];
    for &u_i32 in &order {
        let u = u_i32 as usize;
        let du = dist[u];
        if du == f64::NEG_INFINITY {
            continue;
        }
        let s = ip[u].max(0) as usize;
        let e = ip[u + 1].max(0) as usize;
        for p in s..e {
            let v_i32 = ix[p];
            if v_i32 >= 0 && (v_i32 as usize) < n_rows {
                let v = v_i32 as usize;
                let cand = du + vl[p] + nw[v];
                if cand > dist[v] {
                    dist[v] = cand;
                    parent[v] = u_i32;
                }
            }
        }
    }

    let best = dist[snk];
    if best == f64::NEG_INFINITY {
        unsafe {
            *out_path_buf = BlBuf::empty::<i32>();
            *out_best = f64::NEG_INFINITY;
        }
        return;
    }
    let mut rev = Vec::with_capacity(n_rows);
    let mut cur = sink;
    while cur >= 0 && rev.len() < n_rows {
        rev.push(cur);
        if cur == source {
            break;
        }
        cur = parent[cur as usize];
    }
    if rev.last().copied() != Some(source) {
        unsafe {
            *out_path_buf = BlBuf::empty::<i32>();
            *out_best = f64::NEG_INFINITY;
        }
        return;
    }
    rev.reverse();
    unsafe {
        *out_path_buf = BlBuf::from_vec(rev);
        *out_best = best;
    }
}
