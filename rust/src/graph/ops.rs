//! Core CSR graph primitives, weighted CSR slicers, and batch BFS.

use crate::math::sparse::{BlCsrResult, CsrOut};
use crate::soa::buf::{BlGraphsView, slice_mut_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

#[inline(always)]
pub fn extract_edge_weight(et: u32, weight_shift: i32, weight_max: u32) -> u32 {
    if !(0..32).contains(&weight_shift) {
        return 1;
    }
    let w = (et >> (weight_shift as u32)) & weight_max;
    w.max(1)
}

#[inline(always)]
pub fn edge_is_directed(et: u32) -> bool {
    (et & 1) != 0
}

pub struct LocalTypedCsr {
    pub indptr: Vec<i32>,
    pub targets: Vec<i32>,
    pub etypes: Vec<u32>,
}

pub fn local_typed_csr(
    n_s: usize,
    n_e: usize,
    edge_indptr: &[u32],
    edge_targets: &[u32],
    edge_types: &[u32],
    expand_directed: bool,
) -> LocalTypedCsr {
    let n_v = n_e.saturating_sub(n_s);
    let mut deg = vec![0i32; n_v];
    for u in 0..n_v {
        let s = edge_indptr[n_s + u] as usize;
        let e = edge_indptr[n_s + u + 1] as usize;
        for k in s..e {
            let gv = edge_targets[k] as usize;
            if gv >= n_s && gv < n_e {
                let v = gv - n_s;
                if u != v {
                    deg[u] += 1;
                    if expand_directed && edge_is_directed(edge_types[k]) {
                        deg[v] += 1;
                    }
                }
            }
        }
    }
    let mut indptr = vec![0i32; n_v + 1];
    for u in 0..n_v {
        indptr[u + 1] = indptr[u] + deg[u];
    }
    let nnz = indptr[n_v] as usize;
    let mut targets = vec![0i32; nnz];
    let mut etypes = vec![0u32; nnz];
    let mut heads = indptr[..n_v].to_vec();
    for u in 0..n_v {
        let s = edge_indptr[n_s + u] as usize;
        let e = edge_indptr[n_s + u + 1] as usize;
        for k in s..e {
            let gv = edge_targets[k] as usize;
            if gv >= n_s && gv < n_e {
                let v = gv - n_s;
                if u != v {
                    let et = edge_types[k];
                    let pu = heads[u] as usize;
                    targets[pu] = v as i32;
                    etypes[pu] = et;
                    heads[u] += 1;
                    if expand_directed && edge_is_directed(et) {
                        let pv = heads[v] as usize;
                        targets[pv] = u as i32;
                        etypes[pv] = et;
                        heads[v] += 1;
                    }
                }
            }
        }
    }
    LocalTypedCsr {
        indptr,
        targets,
        etypes,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn slice_weighted_csr(
    n_s: usize,
    n_e: usize,
    edge_indptr: &[u32],
    edge_targets: &[u32],
    edge_types: &[u32],
    symmetrize: bool,
    sum_duplicates: bool,
    drop_self_loops: bool,
    weight_shift: i32,
    weight_max: u32,
) -> (CsrOut, Vec<f64>) {
    let n_v = n_e.saturating_sub(n_s);
    let mut self_loops = vec![0.0f64; n_v];
    if n_v == 0 {
        return (
            CsrOut {
                indptr: vec![0i32],
                indices: Vec::new(),
                values: Vec::new(),
            },
            self_loops,
        );
    }

    let mut deg = vec![0usize; n_v];
    let mut tot_cap = 0usize;
    for u in 0..n_v {
        let s = edge_indptr[n_s + u] as usize;
        let e = edge_indptr[n_s + u + 1] as usize;
        for k in s..e {
            let gv = edge_targets[k] as usize;
            if gv >= n_s && gv < n_e {
                let v = gv - n_s;
                let et = edge_types[k];
                let w = f64::from(extract_edge_weight(et, weight_shift, weight_max));
                let is_dir = edge_is_directed(et);
                if u == v {
                    self_loops[u] += if symmetrize && is_dir { 2.0 * w } else { w };
                    if !drop_self_loops {
                        deg[u] += 1;
                        tot_cap += 1;
                    }
                } else {
                    deg[u] += 1;
                    tot_cap += 1;
                    if symmetrize && is_dir {
                        deg[v] += 1;
                        tot_cap += 1;
                    }
                }
            }
        }
    }

    if tot_cap == 0 {
        return (
            CsrOut {
                indptr: vec![0i32; n_v + 1],
                indices: Vec::new(),
                values: Vec::new(),
            },
            self_loops,
        );
    }

    let mut raw_ptr = vec![0usize; n_v + 1];
    for u in 0..n_v {
        raw_ptr[u + 1] = raw_ptr[u] + deg[u];
    }
    let mut raw_pairs = vec![(0i32, 0.0f64); tot_cap];
    let mut heads = raw_ptr[..n_v].to_vec();

    for u in 0..n_v {
        let s = edge_indptr[n_s + u] as usize;
        let e = edge_indptr[n_s + u + 1] as usize;
        for k in s..e {
            let gv = edge_targets[k] as usize;
            if gv >= n_s && gv < n_e {
                let v = gv - n_s;
                if u != v || !drop_self_loops {
                    let et = edge_types[k];
                    let w = f64::from(extract_edge_weight(et, weight_shift, weight_max));
                    let pu = heads[u];
                    raw_pairs[pu] = (v as i32, w);
                    heads[u] = pu + 1;
                    if u != v && symmetrize && edge_is_directed(et) {
                        let pv = heads[v];
                        raw_pairs[pv] = (u as i32, w);
                        heads[v] = pv + 1;
                    }
                }
            }
        }
    }

    let mut indptr = Vec::with_capacity(n_v + 1);
    let mut out_idx = Vec::with_capacity(tot_cap);
    let mut out_val = Vec::with_capacity(tot_cap);
    indptr.push(0i32);

    for u in 0..n_v {
        let s = raw_ptr[u];
        let e = raw_ptr[u + 1];
        if e > s {
            let slice = &mut raw_pairs[s..e];
            if slice.len() > 1 {
                slice.sort_by_key(|x| x.0);
            }
            let mut cur_c = slice[0].0;
            let mut cur_v = slice[0].1;
            for &(c, v) in &slice[1..] {
                if c == cur_c {
                    cur_v = if sum_duplicates {
                        cur_v + v
                    } else {
                        cur_v.max(v)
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
        }
        indptr.push(out_idx.len() as i32);
    }

    (
        CsrOut {
            indptr,
            indices: out_idx,
            values: out_val,
        },
        self_loops,
    )
}

#[inline]
pub(crate) fn span_logical_edge_count(
    n_s: usize,
    n_e: usize,
    edge_indptr: &[u32],
    edge_targets: &[u32],
    edge_types: &[u32],
) -> usize {
    if n_e <= n_s || n_e >= edge_indptr.len() {
        return 0;
    }
    let mut cnt = 0usize;
    for gu in n_s..n_e {
        let s = edge_indptr[gu] as usize;
        let e = edge_indptr[gu + 1] as usize;
        for k in s..e {
            let gv = edge_targets[k] as usize;
            if gv >= n_s && gv < n_e && (edge_is_directed(edge_types[k]) || gu <= gv) {
                cnt += 1;
            }
        }
    }
    cnt
}

// C-ABI Exports -------------------------------------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_graphs_slice_csr(
    graphs: BlGraphsView,
    symmetrize: u8,
    sum_duplicates: u8,
    drop_self_loops: u8,
    weight_shift: i32,
    weight_max: u32,
    out_csr: *mut BlCsrResult,
) {
    if out_csr.is_null() {
        return;
    }
    if graphs.n_graphs == 0 || graphs.node_offsets.is_null() {
        unsafe {
            *out_csr = BlCsrResult::from_out(
                0,
                0,
                CsrOut {
                    indptr: vec![0i32],
                    indices: Vec::new(),
                    values: Vec::new(),
                },
            );
        }
        return;
    }
    let no = unsafe { graphs.node_offsets_slice() };
    let n_s = no[0] as usize;
    let n_e = no[graphs.n_graphs] as usize;
    let n_v = n_e.saturating_sub(n_s);
    let ip = unsafe { graphs.edge_indptr_slice() };
    let tg = unsafe { graphs.edge_targets_slice() };
    let et = unsafe { graphs.edge_types_slice() };
    if n_v == 0 || n_e >= ip.len() {
        unsafe {
            *out_csr = BlCsrResult::from_out(
                n_v,
                n_v,
                CsrOut {
                    indptr: vec![0i32; n_v + 1],
                    indices: Vec::new(),
                    values: Vec::new(),
                },
            );
        }
        return;
    }
    let (csr, _) = slice_weighted_csr(
        n_s,
        n_e,
        ip,
        tg,
        et,
        symmetrize != 0,
        sum_duplicates != 0,
        drop_self_loops != 0,
        weight_shift,
        weight_max,
    );
    unsafe {
        *out_csr = BlCsrResult::from_out(n_v, n_v, csr);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_graphs_logical_edge_lengths(graphs: BlGraphsView, out_ptr: *mut u32) {
    let n_graphs = graphs.n_graphs;
    if n_graphs == 0 || out_ptr.is_null() {
        return;
    }
    if graphs.node_offsets.is_null() {
        unsafe { slice_mut_or_empty(out_ptr, n_graphs) }.fill(0);
        return;
    }
    let no = unsafe { graphs.node_offsets_slice() };
    let ip = unsafe { graphs.edge_indptr_slice() };
    let tg = unsafe { graphs.edge_targets_slice() };
    let et = unsafe { graphs.edge_types_slice() };
    let p_out = SendMutPtr(out_ptr);

    if n_graphs < 32 {
        let out = unsafe { slice_mut_or_empty(out_ptr, n_graphs) };
        for g in 0..n_graphs {
            out[g] = span_logical_edge_count(no[g] as usize, no[g + 1] as usize, ip, tg, et) as u32;
        }
        return;
    }

    parallel_for(n_graphs, 16, |gs, ge| {
        for g in gs..ge {
            let cnt = span_logical_edge_count(no[g] as usize, no[g + 1] as usize, ip, tg, et);
            unsafe {
                *p_out.ptr().add(g) = cnt as u32;
            }
        }
    });
}
