//! Rayon-parallel columnar delimited-text (`TSV` / `CSV` / `BED` / `VCF` / `PAF`) formatter & parser.

pub mod parse;

use std::io::Write;

use crate::soa::ascii::write_u64_decimal;
use crate::soa::buf::{BlBuf, slice_or_empty};
use crate::soa::pool::parallel_map_chunks;

/// Column type tags synchronized with `NativeIO.TABULAR_KIND_*` in `src/baclib/_native/io.py`.
pub const TABULAR_KIND_BOOL: u8 = 0;
pub const TABULAR_KIND_I8: u8 = 1;
pub const TABULAR_KIND_I16: u8 = 2;
pub const TABULAR_KIND_I32: u8 = 3;
pub const TABULAR_KIND_I64: u8 = 4;
pub const TABULAR_KIND_U8: u8 = 5;
pub const TABULAR_KIND_U16: u8 = 6;
pub const TABULAR_KIND_U32: u8 = 7;
pub const TABULAR_KIND_U64: u8 = 8;
pub const TABULAR_KIND_F32: u8 = 9;
pub const TABULAR_KIND_F64: u8 = 10;
pub const TABULAR_KIND_FIXED_BYTES: u8 = 11;
pub const TABULAR_KIND_RAGGED_BYTES: u8 = 12;
pub const TABULAR_KIND_CONST_BYTES: u8 = 13;
pub const TABULAR_KIND_SPANS: u8 = 14;

/// Per-column formatter flag: omit both preceding separator and cell when a byte cell is empty or missing.
pub const TABULAR_FLAG_OMIT_IF_EMPTY: u8 = 1 << 0;

/// C-ABI descriptor for one columnar field passed to `bl_tabular_format_batch`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlTabularCol {
    pub kind: u8,
    pub flags: u8,
    pub precision: u8,
    pub _pad: u8,
    pub stride: u32,
    pub data_ptr: *const u8,
    pub data_len: usize,
    pub offs_ptr: *const i32,
    pub lens_ptr: *const i32,
}

enum ColData<'a> {
    Bool(&'a [u8]),
    I8(&'a [u8]),
    I16(&'a [u8]),
    I32(&'a [u8]),
    I64(&'a [u8]),
    U8(&'a [u8]),
    U16(&'a [u8]),
    U32(&'a [u8]),
    U64(&'a [u8]),
    F32(&'a [u8], usize),
    F64(&'a [u8], usize),
    FixedBytes(&'a [u8], usize),
    RaggedBytes(&'a [u8], Option<&'a [u8]>, Option<&'a [u8]>),
    ConstBytes(Vec<u8>),
}

struct ColSpec<'a> {
    data: ColData<'a>,
    omit_if_empty: bool,
}

#[inline]
unsafe fn checked_num_bytes<'a, T>(
    ptr: *const u8,
    byte_len: usize,
    n_rows: usize,
) -> Option<&'a [u8]> {
    let need = n_rows.checked_mul(core::mem::size_of::<T>())?;
    if ptr.is_null() || byte_len < need {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(ptr, need) })
}

#[inline]
fn read_ne<T: Copy>(bytes: &[u8], row: usize) -> T {
    let sz = core::mem::size_of::<T>();
    let off = row * sz;
    debug_assert!(off + sz <= bytes.len());
    unsafe { core::ptr::read_unaligned(bytes.as_ptr().add(off).cast::<T>()) }
}

#[inline]
fn write_i64_decimal(v: i64, out: &mut Vec<u8>) {
    if v < 0 {
        out.push(b'-');
    }
    write_u64_decimal(v.unsigned_abs(), out);
}

#[inline]
fn trim_trailing_nul(mut s: &[u8]) -> &[u8] {
    while let Some(&0) = s.last() {
        s = &s[..s.len() - 1];
    }
    s
}

#[inline]
fn write_sanitized(src: &[u8], out: &mut Vec<u8>) {
    let trimmed = trim_trailing_nul(src);
    if !trimmed
        .iter()
        .any(|&b| matches!(b, b'\t' | b'\r' | b'\n' | 0))
    {
        out.extend_from_slice(trimmed);
        return;
    }
    out.reserve(trimmed.len());
    for &b in trimmed {
        out.push(if matches!(b, b'\t' | b'\r' | b'\n' | 0) {
            b' '
        } else {
            b
        });
    }
}

fn sanitize_to_vec(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len());
    write_sanitized(src, &mut out);
    out
}

#[inline]
fn format_cell(
    col: &ColSpec<'_>,
    row: usize,
    sep: &[u8],
    na_rep: &[u8],
    emitted_any: &mut bool,
    out: &mut Vec<u8>,
) {
    match &col.data {
        ColData::FixedBytes(buf, stride) => {
            let s = if *stride == 0 {
                &[][..]
            } else {
                let start = row * (*stride);
                let end = start + (*stride);
                if end <= buf.len() {
                    trim_trailing_nul(&buf[start..end])
                } else {
                    &[][..]
                }
            };
            if col.omit_if_empty && s.is_empty() {
                return;
            }
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_sanitized(s, out);
            *emitted_any = true;
        }
        ColData::RaggedBytes(buf, offs, lens) => {
            let len = lens.map_or(-1, |b| read_ne::<i32>(b, row));
            if len < 0 {
                if col.omit_if_empty {
                    return;
                }
                if *emitted_any {
                    out.extend_from_slice(sep);
                }
                out.extend_from_slice(na_rep);
                *emitted_any = true;
                return;
            }
            let off = offs.map_or(0, |b| read_ne::<i32>(b, row)).max(0) as usize;
            let end = off.saturating_add(len as usize).min(buf.len());
            let s = if off < end {
                trim_trailing_nul(&buf[off..end])
            } else {
                &[][..]
            };
            if col.omit_if_empty && s.is_empty() {
                return;
            }
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_sanitized(s, out);
            *emitted_any = true;
        }
        ColData::ConstBytes(bytes) => {
            if col.omit_if_empty && bytes.is_empty() {
                return;
            }
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            out.extend_from_slice(bytes);
            *emitted_any = true;
        }
        ColData::Bool(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            let v = vals.get(row).copied().unwrap_or(0);
            out.extend_from_slice(if v != 0 { b"true" } else { b"false" });
            *emitted_any = true;
        }
        ColData::I8(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_i64_decimal(i64::from(read_ne::<i8>(vals, row)), out);
            *emitted_any = true;
        }
        ColData::I16(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_i64_decimal(i64::from(read_ne::<i16>(vals, row)), out);
            *emitted_any = true;
        }
        ColData::I32(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_i64_decimal(i64::from(read_ne::<i32>(vals, row)), out);
            *emitted_any = true;
        }
        ColData::I64(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_i64_decimal(read_ne::<i64>(vals, row), out);
            *emitted_any = true;
        }
        ColData::U8(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_u64_decimal(u64::from(vals[row]), out);
            *emitted_any = true;
        }
        ColData::U16(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_u64_decimal(u64::from(read_ne::<u16>(vals, row)), out);
            *emitted_any = true;
        }
        ColData::U32(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_u64_decimal(u64::from(read_ne::<u32>(vals, row)), out);
            *emitted_any = true;
        }
        ColData::U64(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_u64_decimal(read_ne::<u64>(vals, row), out);
            *emitted_any = true;
        }
        ColData::F32(vals, prec) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            let v = read_ne::<f32>(vals, row);
            if !v.is_finite() {
                out.extend_from_slice(na_rep);
            } else {
                let _ = write!(out, "{v:.prec$}");
            }
            *emitted_any = true;
        }
        ColData::F64(vals, prec) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            let v = read_ne::<f64>(vals, row);
            if !v.is_finite() {
                out.extend_from_slice(na_rep);
            } else {
                let _ = write!(out, "{v:.prec$}");
            }
            *emitted_any = true;
        }
    }
}

/// Format `n_rows` rows across `n_cols` typed columnar buffers into a single zero-copy `BlBuf`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_tabular_format_batch(
    cols_ptr: *const BlTabularCol,
    n_cols: usize,
    n_rows: usize,
    sep_ptr: *const u8,
    sep_len: usize,
    na_ptr: *const u8,
    na_len: usize,
) -> BlBuf {
    if n_rows == 0 || n_cols == 0 || cols_ptr.is_null() {
        return BlBuf::empty::<u8>();
    }
    let raw_cols = unsafe { std::slice::from_raw_parts(cols_ptr, n_cols) };
    let sep = unsafe { slice_or_empty(sep_ptr, sep_len) };
    let na_rep = unsafe { slice_or_empty(na_ptr, na_len) };

    let mut specs = Vec::with_capacity(n_cols);
    let mut est_row_bytes = 2usize;
    for col in raw_cols {
        let omit_if_empty = (col.flags & TABULAR_FLAG_OMIT_IF_EMPTY) != 0;
        let prec = usize::from(col.precision).min(15);
        let data = match col.kind {
            TABULAR_KIND_BOOL => {
                est_row_bytes += 6;
                let Some(b) =
                    (unsafe { checked_num_bytes::<u8>(col.data_ptr, col.data_len, n_rows) })
                else {
                    return BlBuf::empty::<u8>();
                };
                ColData::Bool(b)
            }
            TABULAR_KIND_I8 => {
                est_row_bytes += 5;
                let Some(b) =
                    (unsafe { checked_num_bytes::<i8>(col.data_ptr, col.data_len, n_rows) })
                else {
                    return BlBuf::empty::<u8>();
                };
                ColData::I8(b)
            }
            TABULAR_KIND_I16 => {
                est_row_bytes += 7;
                let Some(b) =
                    (unsafe { checked_num_bytes::<i16>(col.data_ptr, col.data_len, n_rows) })
                else {
                    return BlBuf::empty::<u8>();
                };
                ColData::I16(b)
            }
            TABULAR_KIND_I32 => {
                est_row_bytes += 11;
                let Some(b) =
                    (unsafe { checked_num_bytes::<i32>(col.data_ptr, col.data_len, n_rows) })
                else {
                    return BlBuf::empty::<u8>();
                };
                ColData::I32(b)
            }
            TABULAR_KIND_I64 => {
                est_row_bytes += 14;
                let Some(b) =
                    (unsafe { checked_num_bytes::<i64>(col.data_ptr, col.data_len, n_rows) })
                else {
                    return BlBuf::empty::<u8>();
                };
                ColData::I64(b)
            }
            TABULAR_KIND_U8 => {
                est_row_bytes += 4;
                let Some(b) =
                    (unsafe { checked_num_bytes::<u8>(col.data_ptr, col.data_len, n_rows) })
                else {
                    return BlBuf::empty::<u8>();
                };
                ColData::U8(b)
            }
            TABULAR_KIND_U16 => {
                est_row_bytes += 6;
                let Some(b) =
                    (unsafe { checked_num_bytes::<u16>(col.data_ptr, col.data_len, n_rows) })
                else {
                    return BlBuf::empty::<u8>();
                };
                ColData::U16(b)
            }
            TABULAR_KIND_U32 => {
                est_row_bytes += 10;
                let Some(b) =
                    (unsafe { checked_num_bytes::<u32>(col.data_ptr, col.data_len, n_rows) })
                else {
                    return BlBuf::empty::<u8>();
                };
                ColData::U32(b)
            }
            TABULAR_KIND_U64 => {
                est_row_bytes += 14;
                let Some(b) =
                    (unsafe { checked_num_bytes::<u64>(col.data_ptr, col.data_len, n_rows) })
                else {
                    return BlBuf::empty::<u8>();
                };
                ColData::U64(b)
            }
            TABULAR_KIND_F32 => {
                est_row_bytes += prec + 6;
                let Some(b) =
                    (unsafe { checked_num_bytes::<f32>(col.data_ptr, col.data_len, n_rows) })
                else {
                    return BlBuf::empty::<u8>();
                };
                ColData::F32(b, prec)
            }
            TABULAR_KIND_F64 => {
                est_row_bytes += prec + 6;
                let Some(b) =
                    (unsafe { checked_num_bytes::<f64>(col.data_ptr, col.data_len, n_rows) })
                else {
                    return BlBuf::empty::<u8>();
                };
                ColData::F64(b, prec)
            }
            TABULAR_KIND_FIXED_BYTES => {
                let stride = col.stride as usize;
                est_row_bytes += stride.min(32) + 1;
                let total = n_rows.saturating_mul(stride).min(col.data_len);
                ColData::FixedBytes(unsafe { slice_or_empty(col.data_ptr, total) }, stride)
            }
            TABULAR_KIND_RAGGED_BYTES => {
                let avg = (col.data_len / n_rows).clamp(4, 64);
                est_row_bytes += avg + 1;
                let buf = unsafe { slice_or_empty(col.data_ptr, col.data_len) };
                let need = n_rows.checked_mul(core::mem::size_of::<i32>());
                let offs = (!col.offs_ptr.is_null())
                    .then(|| {
                        need.map(|nb| unsafe {
                            std::slice::from_raw_parts(col.offs_ptr.cast::<u8>(), nb)
                        })
                    })
                    .flatten();
                let lens = (!col.lens_ptr.is_null())
                    .then(|| {
                        need.map(|nb| unsafe {
                            std::slice::from_raw_parts(col.lens_ptr.cast::<u8>(), nb)
                        })
                    })
                    .flatten();
                ColData::RaggedBytes(buf, offs, lens)
            }
            TABULAR_KIND_CONST_BYTES => {
                let cleaned =
                    sanitize_to_vec(unsafe { slice_or_empty(col.data_ptr, col.data_len) });
                est_row_bytes += cleaned.len() + 1;
                ColData::ConstBytes(cleaned)
            }
            _ => ColData::ConstBytes(na_rep.to_vec()),
        };
        specs.push(ColSpec {
            data,
            omit_if_empty,
        });
    }

    let mut chunks = parallel_map_chunks(n_rows, 2048, |s, e| {
        let mut buf = Vec::with_capacity((e - s).saturating_mul(est_row_bytes));
        for r in s..e {
            let mut emitted_any = false;
            for col in &specs {
                format_cell(col, r, sep, na_rep, &mut emitted_any, &mut buf);
            }
            buf.push(b'\n');
        }
        buf
    });

    if chunks.len() == 1 {
        return BlBuf::from_vec(chunks.pop().unwrap_or_default());
    }
    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for c in chunks {
        out.extend_from_slice(&c);
    }
    BlBuf::from_vec(out)
}
