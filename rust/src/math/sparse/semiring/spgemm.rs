//! Parallel Gustavson GraphBLAS semiring `SpGEMM` kernel (`bl_semiring_spgemm`).

use crate::math::sparse::spmm::{
    BlCsrResult, CsrOut, TileChunk, csr_spgemm_f64_core, merge_tile_chunks,
};
use crate::soa::buf::slice_or_empty;
use crate::soa::pool::{num_threads, parallel_map};

use super::*;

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
) -> TileChunk {
    let zero = sr.zero();
    let is_any = sr.is_any();
    let mut mark = vec![-1i32; n_cols];
    let mut acc = vec![zero; n_cols];
    let mut cols = Vec::<i32>::with_capacity(64);
    let mut row_lens = Vec::with_capacity(r_hi - r_lo);
    let mut out_idx = Vec::<i32>::new();
    let mut out_val = Vec::<f64>::new();

    for i in r_lo..r_hi {
        let tag = i as i32;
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
                if vb == zero || j >= n_cols {
                    continue;
                }
                if mark[j] != tag {
                    mark[j] = tag;
                    acc[j] = sr.mul(va, vb);
                    cols.push(j_i32);
                } else if !is_any {
                    acc[j] = sr.add(acc[j], sr.mul(va, vb));
                }
            }
        }
        if cols.len() > 1 {
            cols.sort_unstable();
        }
        let before = out_idx.len();
        for &c in &cols {
            let v = acc[c as usize];
            if v != zero {
                out_idx.push(c);
                out_val.push(v);
            }
        }
        row_lens.push((out_idx.len() - before) as i32);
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
) -> CsrOut {
    if n_rows == 0 || n_cols == 0 || a_vl.is_empty() || b_vl.is_empty() {
        return CsrOut {
            indptr: vec![0i32; n_rows + 1],
            indices: Vec::new(),
            values: Vec::new(),
        };
    }
    let nt = num_threads();
    if n_rows < 64 || nt <= 1 || a_vl.len() < 1024 {
        let chunk = spgemm_gustavson_rows(
            sr, 0, n_rows, n_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl,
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
            sr, r_lo, r_hi, n_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl,
        )
    });
    merge_tile_chunks(n_rows, &tile_bounds, tiles)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_semiring_spgemm(
    op_id: i32,
    a_rows: usize,
    b_cols: usize,
    a_ip_ptr: *const i32,
    a_ix_ptr: *const i32,
    a_vl_ptr: *const f64,
    b_rows: usize,
    b_ip_ptr: *const i32,
    b_ix_ptr: *const i32,
    b_vl_ptr: *const f64,
    out: *mut BlCsrResult,
) {
    if out.is_null() {
        return;
    }
    let a_ip = unsafe { slice_or_empty(a_ip_ptr, a_rows + 1) };
    let a_nnz = if a_rows > 0 && !a_ip.is_empty() {
        a_ip[a_rows].max(0) as usize
    } else {
        0
    };
    let a_ix = unsafe { slice_or_empty(a_ix_ptr, a_nnz) };
    let a_vl = unsafe { slice_or_empty(a_vl_ptr, a_nnz) };

    let b_ip = unsafe { slice_or_empty(b_ip_ptr, b_rows + 1) };
    let b_nnz = if b_rows > 0 && !b_ip.is_empty() {
        b_ip[b_rows].max(0) as usize
    } else {
        0
    };
    let b_ix = unsafe { slice_or_empty(b_ix_ptr, b_nnz) };
    let b_vl = unsafe { slice_or_empty(b_vl_ptr, b_nnz) };

    let res = match op_id {
        0 => csr_spgemm_f64_core(a_rows, b_cols, a_ip, a_ix, a_vl, b_ip, b_ix, b_vl),
        1 => spgemm_gustavson_par(
            SrMinPlus, a_rows, b_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl,
        ),
        2 => spgemm_gustavson_par(
            SrMaxPlus, a_rows, b_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl,
        ),
        3 => spgemm_gustavson_par(
            SrMaxTimes, a_rows, b_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl,
        ),
        4 => spgemm_gustavson_par(
            SrMaxMin, a_rows, b_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl,
        ),
        5 => spgemm_gustavson_par(
            SrPlusPair, a_rows, b_cols, a_ip, a_ix, a_vl, b_rows, b_ip, b_ix, b_vl,
        ),
        6 => spgemm_gustavson_par(
            SrAnySecond,
            a_rows,
            b_cols,
            a_ip,
            a_ix,
            a_vl,
            b_rows,
            b_ip,
            b_ix,
            b_vl,
        ),
        _ => CsrOut {
            indptr: vec![0i32; a_rows + 1],
            indices: Vec::new(),
            values: Vec::new(),
        },
    };
    unsafe {
        *out = BlCsrResult::from_out(a_rows, b_cols, res);
    }
}
