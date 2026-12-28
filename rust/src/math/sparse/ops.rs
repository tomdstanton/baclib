//! Sparse CSR structural primitives and connected components.

use crate::math::sparse::spmm::CsrOut;

#[inline]
pub(super) fn find_col(indptr: &[i32], indices: &[i32], row: usize, col: i32) -> isize {
    let lo = indptr[row].max(0) as usize;
    let hi = indptr[row + 1].max(0) as usize;
    if lo >= hi {
        return -1;
    }
    match indices[lo..hi].binary_search(&col) {
        Ok(rel) => (lo + rel) as isize,
        Err(_) => -1,
    }
}

#[inline]
pub fn csr_row_sums_into(n: usize, indptr: &[i32], data: &[f64], out: &mut [f64]) {
    for i in 0..n {
        let s = indptr[i].max(0) as usize;
        let e = indptr[i + 1].max(0) as usize;
        let mut acc = 0.0f64;
        for &v in &data[s..e] {
            acc += v;
        }
        out[i] = acc;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_sorted_row_in_place(
    row_i: i32,
    out_idx: &mut Vec<i32>,
    out_val: &mut Vec<f64>,
    row_start: usize,
    threshold: f64,
    max_keep: usize,
    drop_diagonal: bool,
    allow_zero_val: bool,
    scratch: &mut Vec<f64>,
) {
    let end = out_idx.len();
    let mut write_pos = row_start;
    for p in row_start..end {
        let c = out_idx[p];
        let v = out_val[p];
        if (drop_diagonal && c == row_i) || v.is_nan() {
            continue;
        }
        let keep = if threshold > 0.0 {
            v.abs() >= threshold
        } else {
            allow_zero_val || v != 0.0
        };
        if keep {
            out_idx[write_pos] = c;
            out_val[write_pos] = v;
            write_pos += 1;
        }
    }
    let cnt = write_pos - row_start;
    if max_keep > 0 && cnt > max_keep {
        scratch.clear();
        scratch.extend(out_val[row_start..write_pos].iter().copied().map(f64::abs));
        let (_, nth, _) = scratch.select_nth_unstable_by(max_keep - 1, |a, b| b.total_cmp(a));
        let cutoff = *nth;
        let mut ties_left = max_keep as isize;
        for k in 0..cnt {
            if out_val[row_start + k].abs() > cutoff {
                ties_left -= 1;
            }
        }
        let mut dst = row_start;
        for k in 0..cnt {
            let v = out_val[row_start + k];
            let av = v.abs();
            if av > cutoff || (av == cutoff && ties_left > 0) {
                if av == cutoff {
                    ties_left -= 1;
                }
                out_idx[dst] = out_idx[row_start + k];
                out_val[dst] = v;
                dst += 1;
            }
        }
        write_pos = dst;
    }
    out_idx.truncate(write_pos);
    out_val.truncate(write_pos);
}

pub fn csr_from_coo_core(
    n_rows: usize,
    n_cols: usize,
    rows: &[i32],
    cols: &[i32],
    values: &[f64],
    sum_duplicates: bool,
    drop_diagonal: bool,
) -> CsrOut {
    let m = rows.len().min(cols.len()).min(values.len());
    if n_rows == 0 || n_cols == 0 || m == 0 {
        return CsrOut {
            indptr: vec![0i32; n_rows + 1],
            indices: Vec::new(),
            values: Vec::new(),
        };
    }
    let nr = n_rows as i32;
    let nc = n_cols as i32;
    let mut deg = vec![0i32; n_rows];
    for e in 0..m {
        let r = rows[e];
        let c = cols[e];
        if r >= 0 && r < nr && c >= 0 && c < nc && (!drop_diagonal || r != c) {
            deg[r as usize] += 1;
        }
    }
    let mut raw_ptr = vec![0usize; n_rows + 1];
    for r in 0..n_rows {
        raw_ptr[r + 1] = raw_ptr[r] + (deg[r] as usize);
    }
    let nnz_raw = raw_ptr[n_rows];
    if nnz_raw == 0 {
        return CsrOut {
            indptr: vec![0i32; n_rows + 1],
            indices: Vec::new(),
            values: Vec::new(),
        };
    }
    let mut raw_pairs: Vec<(i32, f64)> = vec![(0, 0.0); nnz_raw];
    let mut heads = raw_ptr[..n_rows].to_vec();
    for e in 0..m {
        let r = rows[e];
        let c = cols[e];
        if r >= 0 && r < nr && c >= 0 && c < nc && (!drop_diagonal || r != c) {
            let ru = r as usize;
            let p = heads[ru];
            raw_pairs[p] = (c, values[e]);
            heads[ru] = p + 1;
        }
    }

    let mut indptr = vec![0i32; n_rows + 1];
    let mut out_idx = Vec::with_capacity(nnz_raw);
    let mut out_val = Vec::with_capacity(nnz_raw);
    for r in 0..n_rows {
        let s = raw_ptr[r];
        let e = raw_ptr[r + 1];
        let cnt = e - s;
        if cnt == 0 {
            indptr[r + 1] = out_idx.len() as i32;
            continue;
        }
        if cnt == 1 {
            out_idx.push(raw_pairs[s].0);
            out_val.push(raw_pairs[s].1);
            indptr[r + 1] = out_idx.len() as i32;
            continue;
        }
        let slice = &mut raw_pairs[s..e];
        slice.sort_by_key(|&(c, _)| c);
        let mut cur_c = slice[0].0;
        let mut cur_v = slice[0].1;
        for &(c, v) in &slice[1..] {
            if c == cur_c {
                cur_v = if sum_duplicates {
                    cur_v + v
                } else if v > cur_v {
                    v
                } else {
                    cur_v
                };
            } else {
                out_idx.push(cur_c);
                out_val.push(cur_v);
                cur_c = c;
                cur_v = v;
            }
        }
        out_idx.push(cur_c);
        out_val.push(cur_v);
        indptr[r + 1] = out_idx.len() as i32;
    }

    CsrOut {
        indptr,
        indices: out_idx,
        values: out_val,
    }
}

pub fn csr_transpose_core(
    n_rows: usize,
    n_cols: usize,
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
) -> CsrOut {
    let nnz = vl.len();
    if nnz == 0 || n_rows == 0 || n_cols == 0 {
        return CsrOut {
            indptr: vec![0i32; n_cols + 1],
            indices: Vec::new(),
            values: Vec::new(),
        };
    }
    let mut t_ptr = vec![0i32; n_cols + 1];
    for i in 0..n_rows {
        let s = ip[i].max(0) as usize;
        let e = (ip[i + 1].max(0) as usize).min(ix.len()).min(vl.len());
        for &c in &ix[s.min(e)..e] {
            if c >= 0 && (c as usize) < n_cols {
                t_ptr[(c as usize) + 1] += 1;
            }
        }
    }
    for j in 0..n_cols {
        t_ptr[j + 1] += t_ptr[j];
    }
    let out_nnz = t_ptr[n_cols] as usize;
    let mut heads = t_ptr[..n_cols].to_vec();
    let mut t_idx = vec![0i32; out_nnz];
    let mut t_val = vec![0.0f64; out_nnz];
    for i in 0..n_rows {
        let s = ip[i].max(0) as usize;
        let e = (ip[i + 1].max(0) as usize).min(ix.len()).min(vl.len());
        for p in s.min(e)..e {
            let c = ix[p];
            if c < 0 || (c as usize) >= n_cols {
                continue;
            }
            let j = c as usize;
            let dst = heads[j] as usize;
            t_idx[dst] = i as i32;
            t_val[dst] = vl[p];
            heads[j] += 1;
        }
    }
    CsrOut {
        indptr: t_ptr,
        indices: t_idx,
        values: t_val,
    }
}

pub fn csr_connected_components_weighted_core(
    n: usize,
    indptr: &[i32],
    indices: &[i32],
    values: &[f64],
    min_weight: f64,
    labels_out: &mut [i32],
) -> usize {
    if n == 0 {
        return 0;
    }
    let mut parent: Vec<usize> = (0..n).collect();
    for u in 0..n {
        let s = indptr[u].max(0) as usize;
        let e = indptr[u + 1].max(0) as usize;
        for p in s..e {
            let v_i32 = indices[p];
            if v_i32 >= 0 {
                let v = v_i32 as usize;
                if v < n && v != u && values[p] > min_weight {
                    let mut ru = u;
                    while parent[ru] != ru {
                        parent[ru] = parent[parent[ru]];
                        ru = parent[ru];
                    }
                    let mut rv = v;
                    while parent[rv] != rv {
                        parent[rv] = parent[parent[rv]];
                        rv = parent[rv];
                    }
                    if ru != rv {
                        if ru < rv {
                            parent[rv] = ru;
                        } else {
                            parent[ru] = rv;
                        }
                    }
                }
            }
        }
    }
    let mut remap = vec![-1i32; n];
    let mut next_id = 0i32;
    for u in 0..n {
        let mut ru = u;
        while parent[ru] != ru {
            parent[ru] = parent[parent[ru]];
            ru = parent[ru];
        }
        let mut cid = remap[ru];
        if cid < 0 {
            cid = next_id;
            remap[ru] = cid;
            next_id += 1;
        }
        labels_out[u] = cid;
    }
    next_id as usize
}
