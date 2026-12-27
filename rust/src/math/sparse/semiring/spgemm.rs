//! Parallel Gustavson and sparse-mask dot-product GraphBLAS semiring `SpGEMM` kernels (`bl_semiring_spgemm`).

use crate::math::sparse::ops::{csr_transpose_core, prune_sorted_row_in_place};
use crate::math::sparse::spmm::{
    BlCsrResult, CsrOut, Spa, TileChunk, build_flop_tiles, csr_spgemm_f64_core, merge_tile_chunks,
};
use crate::soa::buf::BlCsrView;
use crate::soa::pool::{num_threads, parallel_map, parallel_map_init};

use super::*;

#[derive(Clone, Copy)]
struct MaskSpec<'a> {
    has_mask: bool,
    complement: bool,
    ip: &'a [i32],
    ix: &'a [i32],
}

#[derive(Clone, Copy)]
struct PruneSpec {
    threshold: f64,
    max_keep: usize,
    drop_diag: bool,
    allow_zero_val: bool,
}

impl PruneSpec {
    #[inline(always)]
    fn active(self) -> bool {
        self.drop_diag || self.threshold > 0.0 || self.max_keep > 0
    }
}

#[allow(clippy::too_many_arguments)]
fn spgemm_masked_dot_rows<S: SemiringOps>(
    sr: S,
    r_lo: usize,
    r_hi: usize,
    a_ip: &[i32],
    a_ix: &[i32],
    a_vl: &[f64],
    bt_rows: usize,
    bt_ip: &[i32],
    bt_ix: &[i32],
    bt_vl: &[f64],
    m_ip: &[i32],
    m_ix: &[i32],
    prune: PruneSpec,
) -> TileChunk {
    let zero = sr.zero();
    let mut row_lens = Vec::with_capacity(r_hi - r_lo);
    let mut out_idx = Vec::new();
    let mut out_val = Vec::new();
    let mut scratch = Vec::<f64>::new();

    for i in r_lo..r_hi {
        let row_start = out_idx.len();
        let sa = a_ip[i].max(0) as usize;
        let ea = a_ip[i + 1].max(0) as usize;
        let sm = m_ip[i].max(0) as usize;
        let em = m_ip[i + 1].max(0) as usize;
        if sa < ea && sm < em {
            for pm in sm..em {
                let j_i32 = m_ix[pm];
                let j = j_i32 as usize;
                if j >= bt_rows || (prune.drop_diag && j_i32 == i as i32) {
                    continue;
                }
                let mut ia = sa;
                let mut ib = bt_ip[j].max(0) as usize;
                let eb = bt_ip[j + 1].max(0) as usize;
                let mut acc = zero;
                let mut hit = false;
                while ia < ea && ib < eb {
                    let ka = a_ix[ia];
                    let kb = bt_ix[ib];
                    match ka.cmp(&kb) {
                        std::cmp::Ordering::Less => ia += 1,
                        std::cmp::Ordering::Greater => ib += 1,
                        std::cmp::Ordering::Equal => {
                            let va = a_vl[ia];
                            let vb = bt_vl[ib];
                            if va != zero && vb != zero {
                                let prod = sr.mul(va, vb);
                                acc = if hit { sr.add(acc, prod) } else { prod };
                                hit = true;
                            }
                            ia += 1;
                            ib += 1;
                        }
                    }
                }
                if hit && acc != zero {
                    out_idx.push(j_i32);
                    out_val.push(acc);
                }
            }
            if prune.active() {
                prune_sorted_row_in_place(
                    i as i32,
                    &mut out_idx,
                    &mut out_val,
                    row_start,
                    prune.threshold,
                    prune.max_keep,
                    prune.drop_diag,
                    prune.allow_zero_val,
                    &mut scratch,
                );
            }
        }
        row_lens.push((out_idx.len() - row_start) as i32);
    }
    TileChunk {
        row_lens,
        indices: out_idx,
        values: out_val,
    }
}

#[allow(clippy::too_many_arguments)]
fn spgemm_masked_dot_par<S: SemiringOps + Sync>(
    sr: S,
    n_rows: usize,
    b_rows: usize,
    b_cols: usize,
    a_ip: &[i32],
    a_ix: &[i32],
    a_vl: &[f64],
    b_ip: &[i32],
    b_ix: &[i32],
    b_vl: &[f64],
    m_ip: &[i32],
    m_ix: &[i32],
    prune: PruneSpec,
) -> CsrOut {
    let bt = csr_transpose_core(b_rows, b_cols, b_ip, b_ix, b_vl);
    let bt_rows = bt.indptr.len().saturating_sub(1);
    let nt = num_threads();
    if n_rows < 64 || nt <= 1 || m_ix.len() < 1_024 {
        let chunk = spgemm_masked_dot_rows(
            sr,
            0,
            n_rows,
            a_ip,
            a_ix,
            a_vl,
            bt_rows,
            &bt.indptr,
            &bt.indices,
            &bt.values,
            m_ip,
            m_ix,
            prune,
        );
        let mut indptr = vec![0i32; n_rows + 1];
        for (i, &ln) in chunk.row_lens.iter().enumerate() {
            indptr[i + 1] = indptr[i] + ln;
        }
        return CsrOut {
            indptr,
            indices: chunk.indices,
            values: chunk.values,
        };
    }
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
        spgemm_masked_dot_rows(
            sr,
            r_lo,
            r_hi,
            a_ip,
            a_ix,
            a_vl,
            bt_rows,
            &bt.indptr,
            &bt.indices,
            &bt.values,
            m_ip,
            m_ix,
            prune,
        )
    });
    merge_tile_chunks(n_rows, &tile_bounds, tiles)
}

#[allow(clippy::too_many_arguments)]
fn spgemm_plustimes_masked_pruned(
    n_rows: usize,
    n_cols: usize,
    a_ip: &[i32],
    a_ix: &[i32],
    a_vl: &[f64],
    b_rows: usize,
    b_ip: &[i32],
    b_ix: &[i32],
    b_vl: &[f64],
    mask: MaskSpec<'_>,
    prune: PruneSpec,
    row_work: &[usize],
    tot_flops: usize,
) -> CsrOut {
    let run_tile = |spa: &mut Spa,
                    mask_mark: &mut Vec<i32>,
                    scratch: &mut Vec<f64>,
                    r_lo: usize,
                    r_hi: usize|
     -> TileChunk {
        if mask.has_mask && mask_mark.len() < n_cols {
            mask_mark.resize(n_cols, -1);
        }
        let mut row_lens = Vec::with_capacity(r_hi - r_lo);
        let mut loc_idx = Vec::new();
        let mut loc_val = Vec::new();
        for i in r_lo..r_hi {
            let row_start = loc_idx.len();
            let rw = row_work[i];
            if rw > 0 {
                let tag = i as i32;
                let mut skip_row = false;
                if mask.has_mask {
                    let sm = mask.ip[i].max(0) as usize;
                    let em = mask.ip[i + 1].max(0) as usize;
                    if !mask.complement && sm >= em {
                        skip_row = true;
                    } else {
                        for pm in sm..em {
                            let j = mask.ix[pm] as usize;
                            if j < n_cols {
                                mask_mark[j] = tag;
                            }
                        }
                    }
                }
                if !skip_row {
                    spa.prepare_row(rw);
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
                            if vb == 0.0 {
                                continue;
                            }
                            let j_i32 = unsafe { *b_ix.get_unchecked(pb) };
                            let j = j_i32 as usize;
                            if j >= n_cols || (prune.drop_diag && j_i32 == tag) {
                                continue;
                            }
                            if mask.has_mask && ((mask_mark[j] == tag) == mask.complement) {
                                continue;
                            }
                            spa.add(tag, j_i32, va * vb);
                        }
                    }
                    spa.flush_sorted(&mut loc_idx, &mut loc_val);
                    if prune.active() {
                        prune_sorted_row_in_place(
                            tag,
                            &mut loc_idx,
                            &mut loc_val,
                            row_start,
                            prune.threshold,
                            prune.max_keep,
                            prune.drop_diag,
                            false,
                            scratch,
                        );
                    }
                }
            }
            row_lens.push((loc_idx.len() - row_start) as i32);
        }
        TileChunk {
            row_lens,
            indices: loc_idx,
            values: loc_val,
        }
    };

    let nt = num_threads();
    if tot_flops < 8_192 || n_rows < 64 || nt <= 1 {
        let mut spa = Spa::new(n_cols);
        let mut mask_mark = if mask.has_mask {
            vec![-1i32; n_cols]
        } else {
            Vec::new()
        };
        let mut scratch = Vec::new();
        let chunk = run_tile(&mut spa, &mut mask_mark, &mut scratch, 0, n_rows);
        let mut indptr = vec![0i32; n_rows + 1];
        for (i, &ln) in chunk.row_lens.iter().enumerate() {
            indptr[i + 1] = indptr[i] + ln;
        }
        return CsrOut {
            indptr,
            indices: chunk.indices,
            values: chunk.values,
        };
    }

    let n_tiles = (nt * 4).min(n_rows).max(2);
    let tile_bounds = build_flop_tiles(row_work, n_tiles);
    let tiles = parallel_map_init(
        n_tiles,
        || {
            (
                Spa::new(n_cols),
                if mask.has_mask {
                    vec![-1i32; n_cols]
                } else {
                    Vec::new()
                },
                Vec::<f64>::new(),
            )
        },
        |(spa, mask_mark, scratch), t| {
            let r_lo = tile_bounds[t];
            let r_hi = tile_bounds[t + 1];
            if r_lo >= r_hi {
                return TileChunk {
                    row_lens: Vec::new(),
                    indices: Vec::new(),
                    values: Vec::new(),
                };
            }
            run_tile(spa, mask_mark, scratch, r_lo, r_hi)
        },
    );
    merge_tile_chunks(n_rows, &tile_bounds, tiles)
}

#[allow(clippy::too_many_arguments)]
fn spgemm_gustavson_rows<S: SemiringOps>(
    sr: S,
    r_lo: usize,
    r_hi: usize,
    n_cols: usize,
    a_ip: &[i32],
    a_ix: &[i32],
    a_vl: &[f64],
    b_rows: usize,
    b_ip: &[i32],
    b_ix: &[i32],
    b_vl: &[f64],
    mask: MaskSpec<'_>,
    prune: PruneSpec,
) -> TileChunk {
    let zero = sr.zero();
    let mut mark = vec![-1i32; n_cols];
    let mut acc = vec![zero; n_cols];
    let mut mask_mark = if mask.has_mask {
        vec![-1i32; n_cols]
    } else {
        Vec::new()
    };
    let mut cols = Vec::<i32>::with_capacity(64);
    let mut row_lens = Vec::with_capacity(r_hi - r_lo);
    let mut out_idx = Vec::<i32>::new();
    let mut out_val = Vec::<f64>::new();
    let mut scratch = Vec::<f64>::new();

    for i in r_lo..r_hi {
        let row_start = out_idx.len();
        let tag = i as i32;
        let mut skip_row = false;
        if mask.has_mask {
            let sm = mask.ip[i].max(0) as usize;
            let em = mask.ip[i + 1].max(0) as usize;
            if !mask.complement && sm >= em {
                skip_row = true;
            } else {
                for pm in sm..em {
                    let j = mask.ix[pm] as usize;
                    if j < n_cols {
                        mask_mark[j] = tag;
                    }
                }
            }
        }
        if !skip_row {
            cols.clear();
            let sa = a_ip[i].max(0) as usize;
            let ea = a_ip[i + 1].max(0) as usize;
            for pa in sa..ea {
                let va = a_vl[pa];
                if va == zero {
                    continue;
                }
                let k = a_ix[pa] as usize;
                if k >= b_rows {
                    continue;
                }
                let sb = b_ip[k].max(0) as usize;
                let eb = b_ip[k + 1].max(0) as usize;
                for pb in sb..eb {
                    let vb = b_vl[pb];
                    let j_i32 = b_ix[pb];
                    let j = j_i32 as usize;
                    if vb == zero || j >= n_cols || (prune.drop_diag && j_i32 == tag) {
                        continue;
                    }
                    if mask.has_mask && ((mask_mark[j] == tag) == mask.complement) {
                        continue;
                    }
                    if mark[j] != tag {
                        mark[j] = tag;
                        acc[j] = sr.mul(va, vb);
                        cols.push(j_i32);
                    } else {
                        acc[j] = sr.add(acc[j], sr.mul(va, vb));
                    }
                }
            }
            if cols.len() > 1 {
                cols.sort_unstable();
            }
            for &c in &cols {
                let v = acc[c as usize];
                if v != zero {
                    out_idx.push(c);
                    out_val.push(v);
                }
            }
            if prune.active() {
                prune_sorted_row_in_place(
                    tag,
                    &mut out_idx,
                    &mut out_val,
                    row_start,
                    prune.threshold,
                    prune.max_keep,
                    prune.drop_diag,
                    prune.allow_zero_val,
                    &mut scratch,
                );
            }
        }
        row_lens.push((out_idx.len() - row_start) as i32);
    }
    TileChunk {
        row_lens,
        indices: out_idx,
        values: out_val,
    }
}

#[allow(clippy::too_many_arguments)]
fn spgemm_gustavson_par<S: SemiringOps + Sync>(
    sr: S,
    n_rows: usize,
    n_cols: usize,
    a_ip: &[i32],
    a_ix: &[i32],
    a_vl: &[f64],
    b_rows: usize,
    b_ip: &[i32],
    b_ix: &[i32],
    b_vl: &[f64],
    mask: MaskSpec<'_>,
    prune: PruneSpec,
) -> CsrOut {
    let nt = num_threads();
    if n_rows < 64 || nt <= 1 || a_vl.len() < 1_024 {
        let chunk = spgemm_gustavson_rows(
            sr, 0, n_rows, n_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl, mask, prune,
        );
        let mut indptr = vec![0i32; n_rows + 1];
        for (i, &ln) in chunk.row_lens.iter().enumerate() {
            indptr[i + 1] = indptr[i] + ln;
        }
        return CsrOut {
            indptr,
            indices: chunk.indices,
            values: chunk.values,
        };
    }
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
        spgemm_gustavson_rows(
            sr, r_lo, r_hi, n_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl, mask, prune,
        )
    });
    merge_tile_chunks(n_rows, &tile_bounds, tiles)
}

#[allow(clippy::too_many_arguments)]
fn estimate_row_work(
    n_rows: usize,
    b_rows: usize,
    b_cols: usize,
    b_nnz: usize,
    a_ip: &[i32],
    a_ix: &[i32],
    b_ip: &[i32],
    mask: MaskSpec<'_>,
) -> (Vec<usize>, usize, usize) {
    let mut row_work = vec![0usize; n_rows];
    let mut tot_flops = 0usize;
    let avg_b_col = b_nnz / b_cols.max(1);
    let mut dot_work = b_nnz;
    for i in 0..n_rows {
        let deg_m = if mask.has_mask {
            (mask.ip[i + 1] - mask.ip[i]).max(0) as usize
        } else {
            0
        };
        if mask.has_mask && !mask.complement && deg_m == 0 {
            continue;
        }
        let sa = a_ip[i].max(0) as usize;
        let ea = a_ip[i + 1].max(0) as usize;
        let deg_a = ea - sa;
        let mut w = 0usize;
        for pa in sa..ea {
            let k = a_ix[pa] as usize;
            if k < b_rows {
                w += (b_ip[k + 1] - b_ip[k]).max(0) as usize;
            }
        }
        row_work[i] = w;
        tot_flops = tot_flops.saturating_add(w);
        if mask.has_mask && !mask.complement {
            dot_work = dot_work.saturating_add(deg_m.saturating_mul(deg_a + avg_b_col + 1));
        }
    }
    (row_work, tot_flops, dot_work)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_semiring_spgemm(
    op_id: i32,
    a: BlCsrView,
    b: BlCsrView,
    has_mask: u8,
    mask: BlCsrView,
    complement_mask: u8,
    threshold: f64,
    max_keep: usize,
    drop_diagonal: u8,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    let (a_rows, b_rows, b_cols) = (a.n_rows, b.n_rows, b.n_cols);
    let use_mask = has_mask != 0;
    let comp_mask = complement_mask != 0;
    if a_rows == 0
        || b_cols == 0
        || a.nnz == 0
        || b.nnz == 0
        || (use_mask && (mask.n_rows < a_rows || mask.indptr.is_null()))
        || (use_mask && !comp_mask && mask.nnz == 0)
    {
        unsafe {
            *out = BlCsrResult::empty(a_rows, b_cols);
        }
        return;
    }

    let a_ip = unsafe { a.indptr_slice() };
    let a_ix = unsafe { a.indices_slice() };
    let a_vl = unsafe { a.values_slice() };
    let b_ip = unsafe { b.indptr_slice() };
    let b_ix = unsafe { b.indices_slice() };
    let b_vl = unsafe { b.values_slice() };

    let prune = PruneSpec {
        threshold,
        max_keep,
        drop_diag: drop_diagonal != 0,
        allow_zero_val: op_id != 0,
    };

    if op_id == 0 && !use_mask && !prune.active() {
        let res = csr_spgemm_f64_core(a_rows, b_cols, a_ip, a_ix, a_vl, b_ip, b_ix, b_vl);
        unsafe {
            *out = BlCsrResult::from_out(a_rows, b_cols, res);
        }
        return;
    }

    let m_spec = if use_mask {
        MaskSpec {
            has_mask: true,
            complement: comp_mask,
            ip: unsafe { mask.indptr_slice() },
            ix: unsafe { mask.indices_slice() },
        }
    } else {
        MaskSpec {
            has_mask: false,
            complement: false,
            ip: &[],
            ix: &[],
        }
    };

    let (row_work, tot_flops, dot_work) =
        estimate_row_work(a_rows, b_rows, b_cols, b.nnz, a_ip, a_ix, b_ip, m_spec);
    if tot_flops == 0 {
        unsafe {
            *out = BlCsrResult::empty(a_rows, b_cols);
        }
        return;
    }

    let use_dot = use_mask && !comp_mask && mask.nnz > 0 && dot_work.saturating_mul(2) < tot_flops;
    let res = if use_dot {
        match op_id {
            0 => spgemm_masked_dot_par(
                SrPlusTimes,
                a_rows,
                b_rows,
                b_cols,
                a_ip,
                a_ix,
                a_vl,
                b_ip,
                b_ix,
                b_vl,
                m_spec.ip,
                m_spec.ix,
                prune,
            ),
            1 => spgemm_masked_dot_par(
                SrMinPlus, a_rows, b_rows, b_cols, a_ip, a_ix, a_vl, b_ip, b_ix, b_vl, m_spec.ip,
                m_spec.ix, prune,
            ),
            2 => spgemm_masked_dot_par(
                SrMaxPlus, a_rows, b_rows, b_cols, a_ip, a_ix, a_vl, b_ip, b_ix, b_vl, m_spec.ip,
                m_spec.ix, prune,
            ),
            3 => spgemm_masked_dot_par(
                SrMaxMin, a_rows, b_rows, b_cols, a_ip, a_ix, a_vl, b_ip, b_ix, b_vl, m_spec.ip,
                m_spec.ix, prune,
            ),
            _ => CsrOut {
                indptr: vec![0i32; a_rows + 1],
                indices: Vec::new(),
                values: Vec::new(),
            },
        }
    } else {
        match op_id {
            0 => spgemm_plustimes_masked_pruned(
                a_rows, b_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl, m_spec, prune,
                &row_work, tot_flops,
            ),
            1 => spgemm_gustavson_par(
                SrMinPlus, a_rows, b_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl, m_spec,
                prune,
            ),
            2 => spgemm_gustavson_par(
                SrMaxPlus, a_rows, b_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl, m_spec,
                prune,
            ),
            3 => spgemm_gustavson_par(
                SrMaxMin, a_rows, b_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl, m_spec, prune,
            ),
            _ => CsrOut {
                indptr: vec![0i32; a_rows + 1],
                indices: Vec::new(),
                values: Vec::new(),
            },
        }
    };
    unsafe {
        *out = BlCsrResult::from_out(a_rows, b_cols, res);
    }
}
