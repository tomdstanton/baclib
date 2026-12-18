//! Rayon-parallel columnar delimited-text (`TSV` / `BED` / `VCF` / `PAF`) formatter (`bl_tsv_format_batch`).

use std::io::Write;

use crate::soa::ascii::write_u64_decimal;
use crate::soa::buf::{BlBuf, slice_or_empty};
use crate::soa::pool::parallel_map_chunks;

/// Column type tags synchronized with `BlTsvCol` in `src/baclib/_native/io.py`.
pub const TSV_KIND_BOOL: u8 = 0;
pub const TSV_KIND_I8: u8 = 1;
pub const TSV_KIND_I16: u8 = 2;
pub const TSV_KIND_I32: u8 = 3;
pub const TSV_KIND_I64: u8 = 4;
pub const TSV_KIND_U8: u8 = 5;
pub const TSV_KIND_U16: u8 = 6;
pub const TSV_KIND_U32: u8 = 7;
pub const TSV_KIND_U64: u8 = 8;
pub const TSV_KIND_F32: u8 = 9;
pub const TSV_KIND_F64: u8 = 10;
pub const TSV_KIND_FIXED_BYTES: u8 = 11;
pub const TSV_KIND_RAGGED_BYTES: u8 = 12;
pub const TSV_KIND_CONST_BYTES: u8 = 13;

/// Per-column flag: omit both preceding separator and cell when a byte cell is empty or missing.
pub const TSV_FLAG_OMIT_IF_EMPTY: u8 = 1 << 0;

/// C-ABI descriptor for one columnar TSV field passed to `bl_tsv_format_batch`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlTsvCol {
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
    I8(&'a [i8]),
    I16(&'a [i16]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    U8(&'a [u8]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    U64(&'a [u64]),
    F32(&'a [f32], usize),
    F64(&'a [f64], usize),
    FixedBytes(&'a [u8], usize),
    RaggedBytes(&'a [u8], &'a [i32], &'a [i32]),
    ConstBytes(Vec<u8>),
}

struct ColSpec<'a> {
    data: ColData<'a>,
    omit_if_empty: bool,
}

#[inline]
unsafe fn typed_slice<'a, T>(ptr: *const u8, len: usize) -> &'a [T] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr.cast::<T>(), len) }
    }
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
            let len = lens.get(row).copied().unwrap_or(-1);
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
            let off = offs.get(row).copied().unwrap_or(0).max(0) as usize;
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
            write_i64_decimal(i64::from(vals[row]), out);
            *emitted_any = true;
        }
        ColData::I16(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_i64_decimal(i64::from(vals[row]), out);
            *emitted_any = true;
        }
        ColData::I32(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_i64_decimal(i64::from(vals[row]), out);
            *emitted_any = true;
        }
        ColData::I64(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_i64_decimal(vals[row], out);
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
            write_u64_decimal(u64::from(vals[row]), out);
            *emitted_any = true;
        }
        ColData::U32(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_u64_decimal(u64::from(vals[row]), out);
            *emitted_any = true;
        }
        ColData::U64(vals) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            write_u64_decimal(vals[row], out);
            *emitted_any = true;
        }
        ColData::F32(vals, prec) => {
            if *emitted_any {
                out.extend_from_slice(sep);
            }
            let v = vals[row];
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
            let v = vals[row];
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
pub unsafe extern "C" fn bl_tsv_format_batch(
    cols_ptr: *const BlTsvCol,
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
        let omit_if_empty = (col.flags & TSV_FLAG_OMIT_IF_EMPTY) != 0;
        let prec = usize::from(col.precision).min(15);
        let data = match col.kind {
            TSV_KIND_BOOL => {
                est_row_bytes += 6;
                ColData::Bool(unsafe { typed_slice::<u8>(col.data_ptr, n_rows) })
            }
            TSV_KIND_I8 => {
                est_row_bytes += 5;
                ColData::I8(unsafe { typed_slice::<i8>(col.data_ptr, n_rows) })
            }
            TSV_KIND_I16 => {
                est_row_bytes += 7;
                ColData::I16(unsafe { typed_slice::<i16>(col.data_ptr, n_rows) })
            }
            TSV_KIND_I32 => {
                est_row_bytes += 11;
                ColData::I32(unsafe { typed_slice::<i32>(col.data_ptr, n_rows) })
            }
            TSV_KIND_I64 => {
                est_row_bytes += 14;
                ColData::I64(unsafe { typed_slice::<i64>(col.data_ptr, n_rows) })
            }
            TSV_KIND_U8 => {
                est_row_bytes += 4;
                ColData::U8(unsafe { typed_slice::<u8>(col.data_ptr, n_rows) })
            }
            TSV_KIND_U16 => {
                est_row_bytes += 6;
                ColData::U16(unsafe { typed_slice::<u16>(col.data_ptr, n_rows) })
            }
            TSV_KIND_U32 => {
                est_row_bytes += 10;
                ColData::U32(unsafe { typed_slice::<u32>(col.data_ptr, n_rows) })
            }
            TSV_KIND_U64 => {
                est_row_bytes += 14;
                ColData::U64(unsafe { typed_slice::<u64>(col.data_ptr, n_rows) })
            }
            TSV_KIND_F32 => {
                est_row_bytes += prec + 6;
                ColData::F32(unsafe { typed_slice::<f32>(col.data_ptr, n_rows) }, prec)
            }
            TSV_KIND_F64 => {
                est_row_bytes += prec + 6;
                ColData::F64(unsafe { typed_slice::<f64>(col.data_ptr, n_rows) }, prec)
            }
            TSV_KIND_FIXED_BYTES => {
                let stride = col.stride as usize;
                est_row_bytes += stride.min(32) + 1;
                let total = n_rows.saturating_mul(stride);
                ColData::FixedBytes(unsafe { slice_or_empty(col.data_ptr, total) }, stride)
            }
            TSV_KIND_RAGGED_BYTES => {
                let avg = (col.data_len / n_rows).clamp(4, 64);
                est_row_bytes += avg + 1;
                let buf = unsafe { slice_or_empty(col.data_ptr, col.data_len) };
                let offs = unsafe { slice_or_empty(col.offs_ptr, n_rows) };
                let lens = unsafe { slice_or_empty(col.lens_ptr, n_rows) };
                ColData::RaggedBytes(buf, offs, lens)
            }
            TSV_KIND_CONST_BYTES => {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::soa::buf::bl_free_buf;

    unsafe fn take_string(mut buf: BlBuf) -> String {
        let bytes = if buf.len == 0 || buf.ptr.is_null() {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(buf.ptr, buf.len).to_vec() }
        };
        unsafe { bl_free_buf(&raw mut buf) };
        String::from_utf8(bytes).expect("valid utf8")
    }

    #[test]
    fn formats_mixed_columns_sanitization_and_omit_empty() {
        let bools: [u8; 3] = [1, 0, 1];
        let ints: [i32; 3] = [-42, 0, 1024];
        let floats: [f64; 3] = [1.5, f64::NAN, f64::INFINITY];
        let fixed: [u8; 18] = *b"a\tb\0\0\0c\nd\0\0\0ok\0\0\0\0";
        let rag_data = b"cg:Z:10=tag2";
        let rag_offs: [i32; 3] = [0, 0, 8];
        let rag_lens: [i32; 3] = [8, -1, 4];
        let const_val = b"PASS";

        let cols = [
            BlTsvCol {
                kind: TSV_KIND_BOOL,
                flags: 0,
                precision: 0,
                _pad: 0,
                stride: 0,
                data_ptr: bools.as_ptr(),
                data_len: bools.len(),
                offs_ptr: std::ptr::null(),
                lens_ptr: std::ptr::null(),
            },
            BlTsvCol {
                kind: TSV_KIND_I32,
                flags: 0,
                precision: 0,
                _pad: 0,
                stride: 0,
                data_ptr: ints.as_ptr().cast::<u8>(),
                data_len: ints.len(),
                offs_ptr: std::ptr::null(),
                lens_ptr: std::ptr::null(),
            },
            BlTsvCol {
                kind: TSV_KIND_F64,
                flags: 0,
                precision: 2,
                _pad: 0,
                stride: 0,
                data_ptr: floats.as_ptr().cast::<u8>(),
                data_len: floats.len(),
                offs_ptr: std::ptr::null(),
                lens_ptr: std::ptr::null(),
            },
            BlTsvCol {
                kind: TSV_KIND_FIXED_BYTES,
                flags: 0,
                precision: 0,
                _pad: 0,
                stride: 6,
                data_ptr: fixed.as_ptr(),
                data_len: fixed.len(),
                offs_ptr: std::ptr::null(),
                lens_ptr: std::ptr::null(),
            },
            BlTsvCol {
                kind: TSV_KIND_CONST_BYTES,
                flags: 0,
                precision: 0,
                _pad: 0,
                stride: 0,
                data_ptr: const_val.as_ptr(),
                data_len: const_val.len(),
                offs_ptr: std::ptr::null(),
                lens_ptr: std::ptr::null(),
            },
            BlTsvCol {
                kind: TSV_KIND_RAGGED_BYTES,
                flags: TSV_FLAG_OMIT_IF_EMPTY,
                precision: 0,
                _pad: 0,
                stride: 0,
                data_ptr: rag_data.as_ptr(),
                data_len: rag_data.len(),
                offs_ptr: rag_offs.as_ptr(),
                lens_ptr: rag_lens.as_ptr(),
            },
        ];

        let out = unsafe {
            let buf = bl_tsv_format_batch(
                cols.as_ptr(),
                cols.len(),
                3,
                b"\t".as_ptr(),
                1,
                b"NA".as_ptr(),
                2,
            );
            take_string(buf)
        };
        assert_eq!(
            out,
            "true\t-42\t1.50\ta b\tPASS\tcg:Z:10=\nfalse\t0\tNA\tc d\tPASS\ntrue\t1024\tNA\tok\tPASS\ttag2\n"
        );
    }
}
