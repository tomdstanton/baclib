//! Monomorphized GraphBLAS `Semiring` engine (`spmv`, `spmm`, `spgemm`) over parallel built-in semirings.

use crate::math::sparse::spmm::csr_spmm_f64_core;
use crate::soa::buf::{BlCsrView, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

pub mod spgemm;

pub use spgemm::*;

pub trait SemiringOps: Copy {
    fn zero(self) -> f64;
    fn add(self, a: f64, b: f64) -> f64;
    fn mul(self, a: f64, b: f64) -> f64;
}

#[derive(Copy, Clone)]
pub struct SrPlusTimes;
impl SemiringOps for SrPlusTimes {
    #[inline(always)]
    fn zero(self) -> f64 {
        0.0
    }
    #[inline(always)]
    fn add(self, a: f64, b: f64) -> f64 {
        a + b
    }
    #[inline(always)]
    fn mul(self, a: f64, b: f64) -> f64 {
        a * b
    }
}

#[derive(Copy, Clone)]
pub struct SrMinPlus;
impl SemiringOps for SrMinPlus {
    #[inline(always)]
    fn zero(self) -> f64 {
        f64::INFINITY
    }
    #[inline(always)]
    fn add(self, a: f64, b: f64) -> f64 {
        if a <= b { a } else { b }
    }
    #[inline(always)]
    fn mul(self, a: f64, b: f64) -> f64 {
        a + b
    }
}

#[derive(Copy, Clone)]
pub struct SrMaxPlus;
impl SemiringOps for SrMaxPlus {
    #[inline(always)]
    fn zero(self) -> f64 {
        f64::NEG_INFINITY
    }
    #[inline(always)]
    fn add(self, a: f64, b: f64) -> f64 {
        if a >= b { a } else { b }
    }
    #[inline(always)]
    fn mul(self, a: f64, b: f64) -> f64 {
        a + b
    }
}

#[derive(Copy, Clone)]
pub struct SrMaxMin;
impl SemiringOps for SrMaxMin {
    #[inline(always)]
    fn zero(self) -> f64 {
        f64::NEG_INFINITY
    }
    #[inline(always)]
    fn add(self, a: f64, b: f64) -> f64 {
        if a >= b { a } else { b }
    }
    #[inline(always)]
    fn mul(self, a: f64, b: f64) -> f64 {
        if a <= b { a } else { b }
    }
}

#[inline]
fn spmv_rows<S: SemiringOps>(
    sr: S,
    r_lo: usize,
    r_hi: usize,
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
    x: &[f64],
    mask: &[u8],
    use_mask: bool,
    comp_mask: bool,
    out_slice: &mut [f64],
) {
    let zero = sr.zero();
    for i in r_lo..r_hi {
        if use_mask {
            let m = mask[i] != 0;
            if (comp_mask && m) || (!comp_mask && !m) {
                continue;
            }
        }
        let s = ip[i].max(0) as usize;
        let e = ip[i + 1].max(0) as usize;
        let mut acc = zero;
        let mut hit = false;
        for p in s..e {
            let col = ix[p] as usize;
            if col >= x.len() {
                continue;
            }
            let xj = x[col];
            if xj == zero {
                continue;
            }
            let prod = sr.mul(vl[p], xj);
            acc = if !hit { prod } else { sr.add(acc, prod) };
            hit = true;
        }
        if hit {
            out_slice[i - r_lo] = sr.add(out_slice[i - r_lo], acc);
        }
    }
}

fn spmv_par<S: SemiringOps + Sync>(
    sr: S,
    n_rows: usize,
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
    x: &[f64],
    mask: &[u8],
    use_mask: bool,
    comp_mask: bool,
    out: &mut [f64],
) {
    if n_rows < 256 || vl.len() < 8_192 {
        spmv_rows(sr, 0, n_rows, ip, ix, vl, x, mask, use_mask, comp_mask, out);
        return;
    }
    let p_out = SendMutPtr(out.as_mut_ptr());
    parallel_for(n_rows, 128, |s, e| {
        let dst = unsafe { core::slice::from_raw_parts_mut(p_out.ptr().add(s), e - s) };
        spmv_rows(sr, s, e, ip, ix, vl, x, mask, use_mask, comp_mask, dst);
    });
}

fn spmm_rows<S: SemiringOps>(
    sr: S,
    r_lo: usize,
    r_hi: usize,
    d: usize,
    n_cols: usize,
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
    b: &[f64],
    out_slice: &mut [f64],
) {
    let zero = sr.zero();
    out_slice.fill(zero);
    let mut hit = vec![0u8; d];
    for i in r_lo..r_hi {
        let s = ip[i].max(0) as usize;
        let e = ip[i + 1].max(0) as usize;
        if e <= s {
            continue;
        }
        hit.fill(0);
        let dst = &mut out_slice[(i - r_lo) * d..(i - r_lo + 1) * d];
        for p in s..e {
            let va = vl[p];
            if va == zero {
                continue;
            }
            let k = ix[p] as usize;
            if k >= n_cols {
                continue;
            }
            let b_row = &b[k * d..(k + 1) * d];
            for col in 0..d {
                let bk = b_row[col];
                if bk == zero {
                    continue;
                }
                if hit[col] == 0 {
                    dst[col] = sr.mul(va, bk);
                    hit[col] = 1;
                } else {
                    dst[col] = sr.add(dst[col], sr.mul(va, bk));
                }
            }
        }
    }
}

fn spmm_par<S: SemiringOps + Sync>(
    sr: S,
    n_rows: usize,
    n_cols: usize,
    d: usize,
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
    b: &[f64],
    out: &mut [f64],
) {
    if n_rows < 64 || vl.len() * d < 8_192 {
        spmm_rows(sr, 0, n_rows, d, n_cols, ip, ix, vl, b, out);
        return;
    }
    let p_out = SendMutPtr(out.as_mut_ptr());
    parallel_for(n_rows, 32, |s, e| {
        let dst = unsafe { core::slice::from_raw_parts_mut(p_out.ptr().add(s * d), (e - s) * d) };
        spmm_rows(sr, s, e, d, n_cols, ip, ix, vl, b, dst);
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_semiring_spmv(
    op_id: i32,
    a: BlCsrView,
    x_ptr: *const f64,
    mask_ptr: *const u8,
    use_mask: u8,
    complement_mask: u8,
    out_ptr: *mut f64,
) {
    let n_rows = a.n_rows;
    if n_rows == 0 || out_ptr.is_null() {
        return;
    }
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let x = unsafe { slice_or_empty(x_ptr, a.n_cols) };
    let um = use_mask != 0;
    let cm = complement_mask != 0;
    let mask = unsafe { slice_or_empty(mask_ptr, if um { n_rows } else { 0 }) };
    let out = unsafe { slice_mut_or_empty(out_ptr, n_rows) };

    match op_id {
        0 => spmv_par(SrPlusTimes, n_rows, ip, ix, vl, x, mask, um, cm, out),
        1 => spmv_par(SrMinPlus, n_rows, ip, ix, vl, x, mask, um, cm, out),
        2 => spmv_par(SrMaxPlus, n_rows, ip, ix, vl, x, mask, um, cm, out),
        3 => spmv_par(SrMaxMin, n_rows, ip, ix, vl, x, mask, um, cm, out),
        _ => {}
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_semiring_spmm(
    op_id: i32,
    a: BlCsrView,
    d: usize,
    b_ptr: *const f64,
    out_ptr: *mut f64,
) {
    let (n_rows, n_cols) = (a.n_rows, a.n_cols);
    if n_rows == 0 || d == 0 || out_ptr.is_null() {
        return;
    }
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let b = unsafe { slice_or_empty(b_ptr, n_cols * d) };
    let out = unsafe { slice_mut_or_empty(out_ptr, n_rows * d) };

    match op_id {
        0 => csr_spmm_f64_core(n_rows, d, ip, ix, vl, b, n_cols, out),
        1 => spmm_par(SrMinPlus, n_rows, n_cols, d, ip, ix, vl, b, out),
        2 => spmm_par(SrMaxPlus, n_rows, n_cols, d, ip, ix, vl, b, out),
        3 => spmm_par(SrMaxMin, n_rows, n_cols, d, ip, ix, vl, b, out),
        _ => {}
    }
}
