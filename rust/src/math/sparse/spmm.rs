//! Pure-Rust parallel CSR `SpMM`, 1-pass Gustavson `SpGEMM`, and direct group coarsening (`P^T A P`).

use crate::math::prng::GOLDEN_GAMMA;
use crate::soa::buf::{BlBuf, BlCsrView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, num_threads, parallel_for, parallel_map_init};

pub struct CsrOut {
    pub indptr: Vec<i32>,
    pub indices: Vec<i32>,
    pub values: Vec<f64>,
}

#[repr(C)]
pub struct BlCsrResult {
    pub n_rows: usize,
    pub n_cols: usize,
    pub nnz: usize,
    pub indptr: BlBuf,
    pub indices: BlBuf,
    pub values: BlBuf,
}

impl BlCsrResult {
    #[inline]
    pub fn empty(n_rows: usize, n_cols: usize) -> Self {
        Self {
            n_rows,
            n_cols,
            nnz: 0,
            indptr: BlBuf::from_vec(vec![0i32; n_rows + 1]),
            indices: BlBuf::empty::<i32>(),
            values: BlBuf::empty::<f64>(),
        }
    }

    #[inline]
    pub fn from_out(n_rows: usize, n_cols: usize, out: CsrOut) -> Self {
        let nnz = out.indices.len();
        Self {
            n_rows,
            n_cols,
            nnz,
            indptr: BlBuf::from_vec(out.indptr),
            indices: BlBuf::from_vec(out.indices),
            values: BlBuf::from_vec(out.values),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn csr_spmm_rows(
    row_start: usize,
    row_end: usize,
    d: usize,
    n_cols: usize,
    indptr: &[i32],
    indices: &[i32],
    values: &[f64],
    b: &[f64],
    out_slice: &mut [f64],
) {
    out_slice.fill(0.0);
    for r in row_start..row_end {
        let s = indptr[r] as usize;
        let e = indptr[r + 1] as usize;
        if e <= s {
            continue;
        }
        let dst = &mut out_slice[(r - row_start) * d..(r - row_start + 1) * d];
        for p in s..e {
            let va = values[p];
            if va == 0.0 {
                continue;
            }
            let k = indices[p] as usize;
            if k >= n_cols {
                continue;
            }
            let b_row = &b[k * d..(k + 1) * d];
            for (o, &bv) in dst.iter_mut().zip(b_row.iter()) {
                *o += va * bv;
            }
        }
    }
}

pub fn csr_spmm_f64_core(
    n_rows: usize,
    d: usize,
    indptr: &[i32],
    indices: &[i32],
    values: &[f64],
    b: &[f64],
    n_cols: usize,
    out: &mut [f64],
) {
    if n_rows == 0 || d == 0 {
        return;
    }
    let nnz = if indptr.len() > n_rows {
        indptr[n_rows].max(0) as usize
    } else {
        0
    };
    if nnz == 0 || n_cols == 0 {
        out[..n_rows * d].fill(0.0);
        return;
    }
    if nnz < 8192 || n_rows < 128 {
        csr_spmm_rows(
            0,
            n_rows,
            d,
            n_cols,
            indptr,
            indices,
            values,
            b,
            &mut out[..n_rows * d],
        );
        return;
    }

    let p_out = SendMutPtr(out.as_mut_ptr());
    parallel_for(n_rows, 64, |start, end| {
        let sub_out = unsafe {
            std::slice::from_raw_parts_mut(p_out.ptr().add(start * d), (end - start) * d)
        };
        csr_spmm_rows(start, end, d, n_cols, indptr, indices, values, b, sub_out);
    });
}

pub(crate) enum Spa {
    Dense {
        mark: Vec<i32>,
        acc: Vec<f64>,
        cols: Vec<i32>,
    },
    Hash {
        h_col: Vec<i32>,
        h_val: Vec<f64>,
        used_slots: Vec<usize>,
        cols: Vec<i32>,
    },
}

impl Spa {
    pub(crate) fn new(n_cols: usize) -> Self {
        if n_cols <= 131_072 {
            Self::Dense {
                mark: vec![-1i32; n_cols],
                acc: vec![0.0f64; n_cols],
                cols: Vec::with_capacity(64),
            }
        } else {
            Self::Hash {
                h_col: vec![-1i32; 256],
                h_val: vec![0.0f64; 256],
                used_slots: Vec::with_capacity(64),
                cols: Vec::with_capacity(64),
            }
        }
    }

    #[inline]
    pub(crate) fn prepare_row(&mut self, max_entries: usize) {
        match self {
            Self::Dense { cols, .. } => cols.clear(),
            Self::Hash {
                h_col,
                h_val,
                used_slots,
                cols,
            } => {
                for &slot in used_slots.iter() {
                    h_col[slot] = -1;
                }
                used_slots.clear();
                cols.clear();
                let need = (max_entries.saturating_mul(2)).max(256).next_power_of_two();
                if need > h_col.len() {
                    h_col.resize(need, -1);
                    h_val.resize(need, 0.0);
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn add(&mut self, row_tag: i32, col: i32, val: f64) {
        match self {
            Self::Dense { mark, acc, cols } => {
                let ju = col as usize;
                unsafe {
                    if *mark.get_unchecked(ju) != row_tag {
                        *mark.get_unchecked_mut(ju) = row_tag;
                        *acc.get_unchecked_mut(ju) = val;
                        cols.push(col);
                    } else {
                        *acc.get_unchecked_mut(ju) += val;
                    }
                }
            }
            Self::Hash {
                h_col,
                h_val,
                used_slots,
                cols,
            } => {
                let mask = h_col.len() - 1;
                let mut slot = ((col as u64).wrapping_mul(GOLDEN_GAMMA) as usize) & mask;
                loop {
                    let cur = unsafe { *h_col.get_unchecked(slot) };
                    if cur == col {
                        unsafe {
                            *h_val.get_unchecked_mut(slot) += val;
                        }
                        break;
                    }
                    if cur < 0 {
                        unsafe {
                            *h_col.get_unchecked_mut(slot) = col;
                            *h_val.get_unchecked_mut(slot) = val;
                        }
                        used_slots.push(slot);
                        cols.push(col);
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
    }

    #[inline]
    pub(crate) fn flush_sorted(&mut self, out_idx: &mut Vec<i32>, out_val: &mut Vec<f64>) {
        match self {
            Self::Dense { acc, cols, .. } => {
                if cols.len() > 1 {
                    cols.sort_unstable();
                }
                for &c in cols.iter() {
                    let v = unsafe { *acc.get_unchecked(c as usize) };
                    if v != 0.0 {
                        out_idx.push(c);
                        out_val.push(v);
                    }
                }
            }
            Self::Hash {
                h_col, h_val, cols, ..
            } => {
                if cols.len() > 1 {
                    cols.sort_unstable();
                }
                let mask = h_col.len() - 1;
                for &c in cols.iter() {
                    let mut slot = ((c as u64).wrapping_mul(GOLDEN_GAMMA) as usize) & mask;
                    while unsafe { *h_col.get_unchecked(slot) } != c {
                        slot = (slot + 1) & mask;
                    }
                    let v = unsafe { *h_val.get_unchecked(slot) };
                    if v != 0.0 {
                        out_idx.push(c);
                        out_val.push(v);
                    }
                }
            }
        }
    }
}

pub(crate) fn build_flop_tiles(row_work: &[usize], n_tiles: usize) -> Vec<usize> {
    let n_rows = row_work.len();
    let tot: usize = row_work.iter().sum();
    if n_tiles <= 1 || n_rows == 0 || tot == 0 {
        return vec![0, n_rows];
    }
    let mut bounds = Vec::with_capacity(n_tiles + 1);
    bounds.push(0);
    let mut acc = 0usize;
    let mut next_t = 1usize;
    for (r, &w) in row_work.iter().enumerate() {
        acc += w;
        while next_t < n_tiles && acc * n_tiles >= tot * next_t {
            bounds.push((r + 1).min(n_rows));
            next_t += 1;
        }
    }
    while bounds.len() <= n_tiles {
        bounds.push(n_rows);
    }
    bounds[n_tiles] = n_rows;
    bounds
}

pub(crate) struct TileChunk {
    pub(crate) row_lens: Vec<i32>,
    pub(crate) indices: Vec<i32>,
    pub(crate) values: Vec<f64>,
}

pub(crate) fn merge_tile_chunks(
    n_rows: usize,
    tile_bounds: &[usize],
    chunks: Vec<TileChunk>,
) -> CsrOut {
    let n_tiles = chunks.len();
    let mut indptr = vec![0i32; n_rows + 1];
    let mut tile_nnz_offs = vec![0usize; n_tiles + 1];

    for (t, ch) in chunks.iter().enumerate() {
        let rs = tile_bounds[t];
        for (k, &ln) in ch.row_lens.iter().enumerate() {
            indptr[rs + k + 1] = ln;
        }
        tile_nnz_offs[t + 1] = tile_nnz_offs[t] + ch.indices.len();
    }
    for r in 0..n_rows {
        indptr[r + 1] += indptr[r];
    }
    let tot_nnz = tile_nnz_offs[n_tiles];
    if tot_nnz == 0 {
        return CsrOut {
            indptr,
            indices: Vec::new(),
            values: Vec::new(),
        };
    }

    let mut indices: Vec<i32> = Vec::with_capacity(tot_nnz);
    let mut values: Vec<f64> = Vec::with_capacity(tot_nnz);
    let ix_ptr = SendMutPtr(indices.spare_capacity_mut().as_mut_ptr() as *mut i32);
    let vl_ptr = SendMutPtr(values.spare_capacity_mut().as_mut_ptr() as *mut f64);
    let chunks_ref = &chunks;
    let offs_ref = &tile_nnz_offs;

    if tot_nnz >= 32_768 && n_tiles > 1 {
        parallel_for(n_tiles, 1, |ts, te| {
            for t in ts..te {
                let ch = &chunks_ref[t];
                let dst = offs_ref[t];
                let ln = ch.indices.len();
                if ln > 0 {
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            ch.indices.as_ptr(),
                            ix_ptr.ptr().add(dst),
                            ln,
                        );
                        core::ptr::copy_nonoverlapping(
                            ch.values.as_ptr(),
                            vl_ptr.ptr().add(dst),
                            ln,
                        );
                    }
                }
            }
        });
    } else {
        for (t, ch) in chunks.iter().enumerate() {
            let dst = offs_ref[t];
            let ln = ch.indices.len();
            if ln > 0 {
                unsafe {
                    core::ptr::copy_nonoverlapping(ch.indices.as_ptr(), ix_ptr.ptr().add(dst), ln);
                    core::ptr::copy_nonoverlapping(ch.values.as_ptr(), vl_ptr.ptr().add(dst), ln);
                }
            }
        }
    }
    unsafe {
        indices.set_len(tot_nnz);
        values.set_len(tot_nnz);
    }

    CsrOut {
        indptr,
        indices,
        values,
    }
}

pub fn csr_spgemm_f64_core(
    n_rows: usize,
    n_cols: usize,
    a_ip: &[i32],
    a_ix: &[i32],
    a_vl: &[f64],
    b_ip: &[i32],
    b_ix: &[i32],
    b_vl: &[f64],
) -> CsrOut {
    if n_rows == 0 || n_cols == 0 || a_vl.is_empty() || b_vl.is_empty() {
        return CsrOut {
            indptr: vec![0i32; n_rows + 1],
            indices: Vec::new(),
            values: Vec::new(),
        };
    }

    let b_rows = b_ip.len().saturating_sub(1);
    let mut row_work = vec![0usize; n_rows];
    let mut tot_flops = 0usize;
    for i in 0..n_rows {
        let sa = a_ip[i].max(0) as usize;
        let ea = a_ip[i + 1].max(0) as usize;
        let mut w = 0usize;
        for pa in sa..ea {
            if unsafe { *a_vl.get_unchecked(pa) } != 0.0 {
                let k = unsafe { *a_ix.get_unchecked(pa) } as usize;
                if k < b_rows {
                    w += (b_ip[k + 1] - b_ip[k]).max(0) as usize;
                }
            }
        }
        row_work[i] = w;
        tot_flops += w;
    }

    if tot_flops == 0 {
        return CsrOut {
            indptr: vec![0i32; n_rows + 1],
            indices: Vec::new(),
            values: Vec::new(),
        };
    }

    let nt = num_threads();
    if tot_flops < 8_192 || n_rows < 64 || nt <= 1 {
        let mut spa = Spa::new(n_cols);
        let cap_est = tot_flops.min(n_rows.saturating_mul(n_cols)).min(1 << 22);
        let mut indptr = Vec::with_capacity(n_rows + 1);
        let mut indices = Vec::with_capacity(cap_est);
        let mut values = Vec::with_capacity(cap_est);
        indptr.push(0);

        for i in 0..n_rows {
            let rw = row_work[i];
            if rw > 0 {
                spa.prepare_row(rw);
                let tag = i as i32;
                let sa = a_ip[i].max(0) as usize;
                let ea = a_ip[i + 1].max(0) as usize;
                for pa in sa..ea {
                    let va = unsafe { *a_vl.get_unchecked(pa) };
                    if va == 0.0 {
                        continue;
                    }
                    let k = unsafe { *a_ix.get_unchecked(pa) } as usize;
                    if k >= b_rows {
                        continue;
                    }
                    let sb = b_ip[k].max(0) as usize;
                    let eb = b_ip[k + 1].max(0) as usize;
                    for pb in sb..eb {
                        let vb = unsafe { *b_vl.get_unchecked(pb) };
                        if vb != 0.0 {
                            let j = unsafe { *b_ix.get_unchecked(pb) };
                            if j < 0 || (j as usize) >= n_cols {
                                continue;
                            }
                            spa.add(tag, j, va * vb);
                        }
                    }
                }
                spa.flush_sorted(&mut indices, &mut values);
            }
            indptr.push(indices.len() as i32);
        }
        return CsrOut {
            indptr,
            indices,
            values,
        };
    }

    let n_tiles = (nt * 4).min(n_rows).max(2);
    let tile_bounds = build_flop_tiles(&row_work, n_tiles);
    let tiles = parallel_map_init(
        n_tiles,
        || Spa::new(n_cols),
        |spa, t| {
            let r_lo = tile_bounds[t];
            let r_hi = tile_bounds[t + 1];
            if r_lo >= r_hi {
                return TileChunk {
                    row_lens: Vec::new(),
                    indices: Vec::new(),
                    values: Vec::new(),
                };
            }
            let tile_flops: usize = row_work[r_lo..r_hi].iter().sum();
            let cap_est = (tile_flops / 2).clamp(16, 1 << 20);
            let mut row_lens = Vec::with_capacity(r_hi - r_lo);
            let mut loc_idx = Vec::with_capacity(cap_est);
            let mut loc_val = Vec::with_capacity(cap_est);

            for i in r_lo..r_hi {
                let before = loc_idx.len();
                let rw = row_work[i];
                if rw > 0 {
                    spa.prepare_row(rw);
                    let tag = i as i32;
                    let sa = a_ip[i].max(0) as usize;
                    let ea = a_ip[i + 1].max(0) as usize;
                    for pa in sa..ea {
                        let va = unsafe { *a_vl.get_unchecked(pa) };
                        if va == 0.0 {
                            continue;
                        }
                        let k = unsafe { *a_ix.get_unchecked(pa) } as usize;
                        if k >= b_rows {
                            continue;
                        }
                        let sb = b_ip[k].max(0) as usize;
                        let eb = b_ip[k + 1].max(0) as usize;
                        for pb in sb..eb {
                            let vb = unsafe { *b_vl.get_unchecked(pb) };
                            if vb != 0.0 {
                                let j = unsafe { *b_ix.get_unchecked(pb) };
                                if j < 0 || (j as usize) >= n_cols {
                                    continue;
                                }
                                spa.add(tag, j, va * vb);
                            }
                        }
                    }
                    spa.flush_sorted(&mut loc_idx, &mut loc_val);
                }
                row_lens.push((loc_idx.len() - before) as i32);
            }
            TileChunk {
                row_lens,
                indices: loc_idx,
                values: loc_val,
            }
        },
    );

    merge_tile_chunks(n_rows, &tile_bounds, tiles)
}

pub fn csr_coarsen_f64_core(
    n_rows: usize,
    n_groups: usize,
    indptr: &[i32],
    indices: &[i32],
    values: &[f64],
    labels: &[i32],
) -> CsrOut {
    if n_rows == 0 || n_groups == 0 || values.is_empty() || labels.len() < n_rows {
        return CsrOut {
            indptr: vec![0i32; n_groups + 1],
            indices: Vec::new(),
            values: Vec::new(),
        };
    }

    let ng_i32 = n_groups as i32;
    let mut grp_counts = vec![0usize; n_groups];
    let mut grp_work = vec![0usize; n_groups];
    let mut valid_rows = 0usize;
    let mut tot_work = 0usize;

    for u in 0..n_rows {
        let g = unsafe { *labels.get_unchecked(u) };
        if g >= 0 && g < ng_i32 {
            let gu = g as usize;
            grp_counts[gu] += 1;
            valid_rows += 1;
            let deg = (indptr[u + 1] - indptr[u]).max(0) as usize;
            grp_work[gu] += deg;
            tot_work += deg;
        }
    }

    if valid_rows == 0 || tot_work == 0 {
        return CsrOut {
            indptr: vec![0i32; n_groups + 1],
            indices: Vec::new(),
            values: Vec::new(),
        };
    }

    let mut grp_ptr = vec![0usize; n_groups + 1];
    for g in 0..n_groups {
        grp_ptr[g + 1] = grp_ptr[g] + grp_counts[g];
    }
    let mut grp_nodes = vec![0u32; valid_rows];
    let mut heads = grp_ptr[..n_groups].to_vec();
    for u in 0..n_rows {
        let g = unsafe { *labels.get_unchecked(u) };
        if g >= 0 && g < ng_i32 {
            let gu = g as usize;
            let pos = heads[gu];
            grp_nodes[pos] = u as u32;
            heads[gu] = pos + 1;
        }
    }

    let nt = num_threads();
    if tot_work < 16_384 || n_groups < 32 || nt <= 1 {
        let mut spa = Spa::new(n_groups);
        let cap_est = tot_work.min(n_groups.saturating_mul(n_groups)).min(1 << 20);
        let mut out_ptr = Vec::with_capacity(n_groups + 1);
        let mut out_idx = Vec::with_capacity(cap_est);
        let mut out_val = Vec::with_capacity(cap_est);
        out_ptr.push(0);

        for g in 0..n_groups {
            let gw = grp_work[g];
            if gw > 0 {
                spa.prepare_row(gw);
                let tag = g as i32;
                for &u32_id in &grp_nodes[grp_ptr[g]..grp_ptr[g + 1]] {
                    let u = u32_id as usize;
                    let s = indptr[u].max(0) as usize;
                    let e = indptr[u + 1].max(0) as usize;
                    for p in s..e {
                        let v = unsafe { *values.get_unchecked(p) };
                        if v == 0.0 {
                            continue;
                        }
                        let col = unsafe { *indices.get_unchecked(p) } as usize;
                        if col < labels.len() {
                            let h = unsafe { *labels.get_unchecked(col) };
                            if h >= 0 && h < ng_i32 {
                                spa.add(tag, h, v);
                            }
                        }
                    }
                }
                spa.flush_sorted(&mut out_idx, &mut out_val);
            }
            out_ptr.push(out_idx.len() as i32);
        }
        return CsrOut {
            indptr: out_ptr,
            indices: out_idx,
            values: out_val,
        };
    }

    let n_tiles = (nt * 4).min(n_groups).max(2);
    let tile_bounds = build_flop_tiles(&grp_work, n_tiles);
    let tiles = parallel_map_init(
        n_tiles,
        || Spa::new(n_groups),
        |spa, t| {
            let g_lo = tile_bounds[t];
            let g_hi = tile_bounds[t + 1];
            if g_lo >= g_hi {
                return TileChunk {
                    row_lens: Vec::new(),
                    indices: Vec::new(),
                    values: Vec::new(),
                };
            }
            let tw: usize = grp_work[g_lo..g_hi].iter().sum();
            let cap_est = (tw / 4).clamp(16, 1 << 19);
            let mut row_lens = Vec::with_capacity(g_hi - g_lo);
            let mut loc_idx = Vec::with_capacity(cap_est);
            let mut loc_val = Vec::with_capacity(cap_est);

            for g in g_lo..g_hi {
                let before = loc_idx.len();
                let gw = grp_work[g];
                if gw > 0 {
                    spa.prepare_row(gw);
                    let tag = g as i32;
                    for &u32_id in &grp_nodes[grp_ptr[g]..grp_ptr[g + 1]] {
                        let u = u32_id as usize;
                        let s = indptr[u].max(0) as usize;
                        let e = indptr[u + 1].max(0) as usize;
                        for p in s..e {
                            let v = unsafe { *values.get_unchecked(p) };
                            if v == 0.0 {
                                continue;
                            }
                            let col = unsafe { *indices.get_unchecked(p) } as usize;
                            if col < labels.len() {
                                let h = unsafe { *labels.get_unchecked(col) };
                                if h >= 0 && h < ng_i32 {
                                    spa.add(tag, h, v);
                                }
                            }
                        }
                    }
                    spa.flush_sorted(&mut loc_idx, &mut loc_val);
                }
                row_lens.push((loc_idx.len() - before) as i32);
            }
            TileChunk {
                row_lens,
                indices: loc_idx,
                values: loc_val,
            }
        },
    );

    merge_tile_chunks(n_groups, &tile_bounds, tiles)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_coarsen_f64(
    a: BlCsrView,
    n_groups: usize,
    labels_ptr: *const i32,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let labels = unsafe { slice_or_empty(labels_ptr, a.n_rows) };

    let res = csr_coarsen_f64_core(a.n_rows, n_groups, ip, ix, vl, labels);
    unsafe {
        *out = BlCsrResult::from_out(n_groups, n_groups, res);
    }
}
