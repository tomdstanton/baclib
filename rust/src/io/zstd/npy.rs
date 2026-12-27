//! Single-pass $O(1)$-RAM `.npy` & `.npy.zst` streaming writer (`137`-byte RFC-8878 `Raw_Block`
//! Frame 0 header patching) and `zeekstd` random-access / Rayon-parallel multi-frame `.npy(.zst)` gatherer.

use core::ptr;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};

use zeekstd::SeekTable;
use zstd_safe::{CCtx, CParameter, compress_bound};

use super::{BackingSource, ZSTD_MAGIC, ZstdReaderHandle, norm_frame_size};
use crate::soa::buf::{BlBuf, slice_or_empty};

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";
const NPY_HDR_BYTES: usize = 128;
/// 9-byte RFC-8878 single-segment `Raw_Block` Zstd frame prefix for a `128`-byte uncompressed payload:
/// - `0..4`: Zstd magic `0xFD2FB528` (`[0x28, 0xB5, 0x2F, 0xFD]`)
/// - `4..6`: `FHD = 0x20` (`Single_Segment_flag = 1`, `FCS_Field_Size = 1`, `Checksum = 0`), `FCS = 128` (`0x80`)
/// - `6..9`: 24-bit LE `Block_Header = (128 << 3) | (0 << 1) | 1 = 0x000401` (`Last_Block = 1`, `Raw_Block`)
const RAW_FRAME0_PREFIX: [u8; 9] = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x80, 0x01, 0x04, 0x00];
const RAW_FRAME0_COMP_SIZE: u32 = (RAW_FRAME0_PREFIX.len() + NPY_HDR_BYTES) as u32;
const MAX_GATHER_CHUNK_U32: u64 = 1 << 30; // 1 GiB sub-spans for slices > 4 GiB

fn format_npy_header_128(
    descr: &str,
    n_rows: u64,
    inner_dims: &[u64],
) -> Option<[u8; NPY_HDR_BYTES]> {
    if descr.is_empty() || descr.contains('\'') || descr.contains('\n') {
        return None;
    }
    let shape_str = if inner_dims.is_empty() {
        format!("({n_rows},)")
    } else {
        let mut s = format!("({n_rows}");
        for &d in inner_dims {
            s.push_str(", ");
            s.push_str(&d.to_string());
        }
        s.push(')');
        s
    };
    let dict_body =
        format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
    let payload_cap = NPY_HDR_BYTES - 10; // 118 bytes total, last byte must be '\n'
    if dict_body.len() >= payload_cap {
        return None;
    }
    let mut out = [b' '; NPY_HDR_BYTES];
    out[0..6].copy_from_slice(NPY_MAGIC);
    out[6] = 1;
    out[7] = 0;
    let hlen = (payload_cap as u16).to_le_bytes();
    out[8] = hlen[0];
    out[9] = hlen[1];
    out[10..10 + dict_body.len()].copy_from_slice(dict_body.as_bytes());
    out[NPY_HDR_BYTES - 1] = b'\n';
    Some(out)
}

struct ParsedNpyHeader {
    descr: String,
    elem_size: usize,
    n_rows: u64,
    inner_dims: Vec<u64>,
    row_stride: usize,
    data_offset: u64,
}

fn parse_quoted_after_key<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let idx = s.find(key)?;
    let rest = s[idx + key.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let q = rest.as_bytes().first().copied()?;
    if q != b'\'' && q != b'"' {
        return None;
    }
    let inner = &rest[1..];
    let end = inner.find(q as char)?;
    Some(&inner[..end])
}

fn parse_descr_elem_size(descr: &str) -> Option<usize> {
    let bytes = descr.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let kind = bytes[1];
    match bytes[0] {
        b'<' | b'|' | b'=' => {}
        b'>' => {
            // Big-endian is valid only for 1-byte non-Unicode types on little-endian hosts
            if kind == b'U' || &descr[2..] != "1" {
                return None;
            }
        }
        _ => return None,
    }
    if !matches!(
        kind,
        b'b' | b'i' | b'u' | b'f' | b'c' | b'S' | b'U' | b'V' | b'M' | b'm'
    ) {
        return None;
    }
    let width: usize = descr[2..].parse().ok()?;
    if width == 0 {
        return None;
    }
    let elem_size = if kind == b'U' {
        width.checked_mul(4)?
    } else {
        width
    };
    if bytes[0] == b'>' && elem_size != 1 {
        return None;
    }
    Some(elem_size)
}

fn parse_npy_header(prefix: &[u8]) -> Option<ParsedNpyHeader> {
    if prefix.len() < 10 || &prefix[0..6] != NPY_MAGIC {
        return None;
    }
    let major = prefix[6];
    let (hdr_start, hdr_len) = match major {
        1 => {
            let hl = u16::from_le_bytes([prefix[8], prefix[9]]) as usize;
            (10usize, hl)
        }
        2 | 3 => {
            if prefix.len() < 12 {
                return None;
            }
            let hl = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize;
            (12usize, hl)
        }
        _ => return None,
    };
    let data_offset = hdr_start.checked_add(hdr_len)?;
    if prefix.len() < data_offset {
        return None;
    }
    let hdr_str = core::str::from_utf8(&prefix[hdr_start..data_offset]).ok()?;

    // Verify 'fortran_order': False
    let fo_idx = hdr_str
        .find("'fortran_order'")
        .or_else(|| hdr_str.find("\"fortran_order\""))?;
    let fo_rest = hdr_str[fo_idx + 15..].trim_start();
    let fo_val = fo_rest.strip_prefix(':')?.trim_start();
    if !fo_val.starts_with("False") {
        return None;
    }

    let descr_raw = parse_quoted_after_key(hdr_str, "'descr'")
        .or_else(|| parse_quoted_after_key(hdr_str, "\"descr\""))?;
    let elem_size = parse_descr_elem_size(descr_raw)?;

    let sh_idx = hdr_str
        .find("'shape'")
        .or_else(|| hdr_str.find("\"shape\""))?;
    let sh_rest = hdr_str[sh_idx + 7..]
        .trim_start()
        .strip_prefix(':')?
        .trim_start();
    let lp = sh_rest.find('(')?;
    let rp = sh_rest[lp + 1..].find(')')?;
    let tuple_inner = sh_rest[lp + 1..lp + 1 + rp].trim();
    let mut dims = Vec::new();
    for tok in tuple_inner.split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            dims.push(t.parse::<u64>().ok()?);
        }
    }
    if dims.is_empty() {
        return None;
    }
    let n_rows = dims[0];
    let inner_dims = dims[1..].to_vec();
    let mut row_stride = elem_size;
    for &d in &inner_dims {
        let du = usize::try_from(d).ok()?;
        row_stride = row_stride.checked_mul(du)?;
    }

    Some(ParsedNpyHeader {
        descr: descr_raw.to_string(),
        elem_size,
        n_rows,
        inner_dims,
        row_stride,
        data_offset: data_offset as u64,
    })
}

// Streaming Writer ----------------------------------------------------------------------------------------------------

struct ZstdFrameSink {
    cctx: CCtx<'static>,
    seek_table: SeekTable,
    frame_size: usize,
    frame_buf: Vec<u8>,
    comp_buf: Vec<u8>,
}

impl ZstdFrameSink {
    fn new(level: i32, frame_size: u32) -> Option<Self> {
        let fs = norm_frame_size(frame_size) as usize;
        let mut cctx = CCtx::try_create()?;
        cctx.set_parameter(CParameter::CompressionLevel(level))
            .ok()?;
        cctx.set_parameter(CParameter::ContentSizeFlag(true)).ok()?;
        let mut seek_table = SeekTable::new();
        seek_table
            .log_frame(RAW_FRAME0_COMP_SIZE, NPY_HDR_BYTES as u32)
            .ok()?;
        Some(Self {
            cctx,
            seek_table,
            frame_size: fs,
            frame_buf: Vec::with_capacity(fs),
            comp_buf: Vec::new(),
        })
    }

    fn flush_chunk(&mut self, writer: &mut BufWriter<File>, raw: &[u8]) -> bool {
        if raw.is_empty() {
            return true;
        }
        let Ok(u_len) = u32::try_from(raw.len()) else {
            return false;
        };
        let bound = compress_bound(raw.len());
        if self.comp_buf.len() < bound {
            self.comp_buf.resize(bound, 0);
        }
        let Ok(c_len) = self.cctx.compress2(&mut self.comp_buf, raw) else {
            return false;
        };
        let Ok(c_u32) = u32::try_from(c_len) else {
            return false;
        };
        if writer.write_all(&self.comp_buf[..c_len]).is_err() {
            return false;
        }
        self.seek_table.log_frame(c_u32, u_len).is_ok()
    }

    fn push_bytes(&mut self, writer: &mut BufWriter<File>, mut src: &[u8]) -> bool {
        if !self.frame_buf.is_empty() {
            let need = self.frame_size - self.frame_buf.len();
            let take = need.min(src.len());
            self.frame_buf.extend_from_slice(&src[..take]);
            src = &src[take..];
            if self.frame_buf.len() == self.frame_size {
                let raw =
                    core::mem::replace(&mut self.frame_buf, Vec::with_capacity(self.frame_size));
                if !self.flush_chunk(writer, &raw) {
                    return false;
                }
                self.frame_buf = raw;
                self.frame_buf.clear();
            }
        }
        while src.len() >= self.frame_size {
            if !self.flush_chunk(writer, &src[..self.frame_size]) {
                return false;
            }
            src = &src[self.frame_size..];
        }
        if !src.is_empty() {
            self.frame_buf.extend_from_slice(src);
        }
        true
    }

    fn finish(mut self, writer: &mut BufWriter<File>) -> bool {
        if !self.frame_buf.is_empty() {
            let tail = core::mem::take(&mut self.frame_buf);
            if !self.flush_chunk(writer, &tail) {
                return false;
            }
        }
        let mut ser = self.seek_table.into_serializer();
        let mut sbuf = [0u8; 4096];
        loop {
            let n = ser.write_into(&mut sbuf);
            if n == 0 {
                break;
            }
            if writer.write_all(&sbuf[..n]).is_err() {
                return false;
            }
        }
        true
    }
}

pub struct NpyWriterHandle {
    writer: Option<BufWriter<File>>,
    zstd_sink: Option<ZstdFrameSink>,
    descr: String,
    inner_dims: Vec<u64>,
    row_stride: usize,
    n_rows: u64,
    compressed: bool,
}

impl NpyWriterHandle {
    fn open(
        path: &str,
        descr: &str,
        inner_dims: &[u64],
        elem_size: usize,
        compress: bool,
        level: i32,
        frame_size: u32,
    ) -> Option<Self> {
        if elem_size == 0 || parse_descr_elem_size(descr) != Some(elem_size) {
            return None;
        }
        let mut row_stride = elem_size;
        for &d in inner_dims {
            let du = usize::try_from(d).ok()?;
            row_stride = row_stride.checked_mul(du)?;
        }
        let hdr0 = format_npy_header_128(descr, 0, inner_dims)?;
        // Verify max expected 20-digit u64 row count also fits in 128 bytes upfront
        let _ = format_npy_header_128(descr, u64::MAX, inner_dims)?;

        let file = File::create(path).ok()?;
        let mut writer = BufWriter::with_capacity(128 * 1024, file);
        let zstd_sink = if compress {
            let sink = ZstdFrameSink::new(level, frame_size)?;
            writer.write_all(&RAW_FRAME0_PREFIX).ok()?;
            writer.write_all(&hdr0).ok()?;
            Some(sink)
        } else {
            writer.write_all(&hdr0).ok()?;
            None
        };

        Some(Self {
            writer: Some(writer),
            zstd_sink,
            descr: descr.to_string(),
            inner_dims: inner_dims.to_vec(),
            row_stride,
            n_rows: 0,
            compressed: compress,
        })
    }

    fn append(&mut self, data: &[u8], rows: u64) -> bool {
        let Some(expected_bytes) = (rows as usize).checked_mul(self.row_stride) else {
            return false;
        };
        if data.len() != expected_bytes {
            return false;
        }
        let Some(new_total) = self.n_rows.checked_add(rows) else {
            return false;
        };
        let Some(writer) = self.writer.as_mut() else {
            return false;
        };
        let ok = if let Some(sink) = self.zstd_sink.as_mut() {
            sink.push_bytes(writer, data)
        } else {
            writer.write_all(data).is_ok()
        };
        if ok {
            self.n_rows = new_total;
        }
        ok
    }

    fn finish(&mut self) -> bool {
        let Some(mut writer) = self.writer.take() else {
            return false;
        };
        if let Some(sink) = self.zstd_sink.take()
            && !sink.finish(&mut writer)
        {
            return false;
        }
        if writer.flush().is_err() {
            return false;
        }
        let Ok(mut file) = writer.into_inner() else {
            return false;
        };
        let Some(final_hdr) = format_npy_header_128(&self.descr, self.n_rows, &self.inner_dims)
        else {
            return false;
        };
        let patch_off = if self.compressed {
            RAW_FRAME0_PREFIX.len() as u64
        } else {
            0
        };
        file.seek(SeekFrom::Start(patch_off)).is_ok()
            && file.write_all(&final_hdr).is_ok()
            && file.flush().is_ok()
    }
}

// Seekable Reader -----------------------------------------------------------------------------------------------------

enum NpyStorage {
    Zstd(ZstdReaderHandle),
    Raw(BackingSource),
}

pub struct NpyReaderHandle {
    storage: NpyStorage,
    hdr: ParsedNpyHeader,
}

impl NpyReaderHandle {
    fn open(path: &str) -> Option<Self> {
        let raw_src = BackingSource::open_path(path)?;
        if raw_src.len() < 10 {
            return None;
        }
        let mut magic = [0u8; 4];
        if !raw_src.read_exact_at(0, &mut magic) {
            return None;
        }
        if magic == ZSTD_MAGIC {
            drop(raw_src);
            let mut zrdr = ZstdReaderHandle::open_path(path)?;
            let probe_len = zrdr.idx.total_decomp().min(4096) as usize;
            let mut probe = vec![0u8; probe_len];
            let got = zrdr.read_at(0, &mut probe)?;
            let hdr = parse_npy_header(&probe[..got])?;
            let data_bytes = (hdr.n_rows as u128).checked_mul(hdr.row_stride as u128)?;
            if (hdr.data_offset as u128) + data_bytes > (zrdr.idx.total_decomp() as u128) {
                return None;
            }
            Some(Self {
                storage: NpyStorage::Zstd(zrdr),
                hdr,
            })
        } else {
            let probe_len = raw_src.len().min(4096) as usize;
            let mut probe = vec![0u8; probe_len];
            if !raw_src.read_exact_at(0, &mut probe) {
                return None;
            }
            let hdr = parse_npy_header(&probe)?;
            let data_bytes = (hdr.n_rows as u128).checked_mul(hdr.row_stride as u128)?;
            if (hdr.data_offset as u128) + data_bytes > (raw_src.len() as u128) {
                return None;
            }
            Some(Self {
                storage: NpyStorage::Raw(raw_src),
                hdr,
            })
        }
    }

    fn gather_byte_ranges(&self, offsets: &[u64], lengths: &[u32]) -> Option<Vec<u8>> {
        match &self.storage {
            NpyStorage::Zstd(zrdr) => zrdr.gather_ranges(offsets, lengths),
            NpyStorage::Raw(src) => {
                if offsets.len() != lengths.len() {
                    return None;
                }
                let mut total = 0usize;
                for (&off, &len) in offsets.iter().zip(lengths.iter()) {
                    let end = off.checked_add(len as u64)?;
                    if end > src.len() {
                        return None;
                    }
                    total = total.checked_add(len as usize)?;
                }
                let mut out = vec![0u8; total];
                let mut cur = 0usize;
                for (&off, &len) in offsets.iter().zip(lengths.iter()) {
                    let l = len as usize;
                    if l > 0 && !src.read_exact_at(off, &mut out[cur..cur + l]) {
                        return None;
                    }
                    cur += l;
                }
                Some(out)
            }
        }
    }

    fn read_slice(&self, start_row: u64, row_count: u64) -> Option<Vec<u8>> {
        let end_row = start_row.checked_add(row_count)?;
        if end_row > self.hdr.n_rows {
            return None;
        }
        if row_count == 0 || self.hdr.row_stride == 0 {
            return Some(Vec::new());
        }
        let byte_start = self
            .hdr
            .data_offset
            .checked_add(start_row.checked_mul(self.hdr.row_stride as u64)?)?;
        let total_bytes = row_count.checked_mul(self.hdr.row_stride as u64)?;
        let _ = usize::try_from(total_bytes).ok()?;

        let mut offs = Vec::new();
        let mut lens = Vec::new();
        let mut rem = total_bytes;
        let mut cur = byte_start;
        while rem > 0 {
            let chunk = rem.min(MAX_GATHER_CHUNK_U32);
            offs.push(cur);
            lens.push(chunk as u32);
            cur += chunk;
            rem -= chunk;
        }
        self.gather_byte_ranges(&offs, &lens)
    }

    fn gather_rows(&self, indices: &[i64]) -> Option<Vec<u8>> {
        if indices.is_empty() || self.hdr.row_stride == 0 {
            return Some(Vec::new());
        }
        let n_i64 = i64::try_from(self.hdr.n_rows).ok()?;
        let stride_u64 = self.hdr.row_stride as u64;
        let stride_u32 = u32::try_from(self.hdr.row_stride).ok()?;
        let mut offs = Vec::with_capacity(indices.len());
        let lens = vec![stride_u32; indices.len()];
        for &raw_idx in indices {
            let idx = if raw_idx < 0 {
                raw_idx + n_i64
            } else {
                raw_idx
            };
            if idx < 0 || idx >= n_i64 {
                return None;
            }
            let b_off = self
                .hdr
                .data_offset
                .checked_add((idx as u64).checked_mul(stride_u64)?)?;
            offs.push(b_off);
        }
        self.gather_byte_ranges(&offs, &lens)
    }
}

// C-ABI Exports -------------------------------------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_npy_writer_open(
    path_ptr: *const u8,
    path_len: usize,
    descr_ptr: *const u8,
    descr_len: usize,
    inner_dims_ptr: *const u64,
    n_inner_dims: usize,
    elem_size: usize,
    compress: u8,
    level: i32,
    frame_size: u32,
) -> *mut NpyWriterHandle {
    let path_b = unsafe { slice_or_empty(path_ptr, path_len) };
    let descr_b = unsafe { slice_or_empty(descr_ptr, descr_len) };
    let inner_dims = unsafe { slice_or_empty(inner_dims_ptr, n_inner_dims) };
    let (Ok(path_str), Ok(descr_str)) =
        (core::str::from_utf8(path_b), core::str::from_utf8(descr_b))
    else {
        return ptr::null_mut();
    };
    let Some(w) = NpyWriterHandle::open(
        path_str,
        descr_str,
        inner_dims,
        elem_size,
        compress != 0,
        level,
        frame_size,
    ) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(w))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_npy_writer_append(
    handle: *mut NpyWriterHandle,
    data_ptr: *const u8,
    data_bytes: usize,
    n_rows: u64,
) -> u8 {
    if handle.is_null() {
        return 0;
    }
    let data = unsafe { slice_or_empty(data_ptr, data_bytes) };
    let w = unsafe { &mut *handle };
    u8::from(w.append(data, n_rows))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_npy_writer_finish(handle: *mut NpyWriterHandle) -> u8 {
    if handle.is_null() {
        return 0;
    }
    let w = unsafe { &mut *handle };
    u8::from(w.finish())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_npy_writer_free(handle: *mut NpyWriterHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_npy_reader_open(
    path_ptr: *const u8,
    path_len: usize,
    out_n_rows: *mut u64,
    out_elem_size: *mut usize,
    out_row_stride: *mut usize,
    out_is_compressed: *mut u8,
    out_descr: *mut BlBuf,
    out_inner_dims: *mut BlBuf,
) -> *mut NpyReaderHandle {
    if !out_descr.is_null() {
        unsafe { *out_descr = BlBuf::empty::<u8>() };
    }
    if !out_inner_dims.is_null() {
        unsafe { *out_inner_dims = BlBuf::empty::<u64>() };
    }
    let path_b = unsafe { slice_or_empty(path_ptr, path_len) };
    let Ok(path_str) = core::str::from_utf8(path_b) else {
        return ptr::null_mut();
    };
    let Some(rdr) = NpyReaderHandle::open(path_str) else {
        return ptr::null_mut();
    };
    if !out_n_rows.is_null() {
        unsafe { *out_n_rows = rdr.hdr.n_rows };
    }
    if !out_elem_size.is_null() {
        unsafe { *out_elem_size = rdr.hdr.elem_size };
    }
    if !out_row_stride.is_null() {
        unsafe { *out_row_stride = rdr.hdr.row_stride };
    }
    if !out_is_compressed.is_null() {
        unsafe {
            *out_is_compressed = u8::from(matches!(rdr.storage, NpyStorage::Zstd(_)));
        }
    }
    if !out_descr.is_null() {
        unsafe { *out_descr = BlBuf::from_vec(rdr.hdr.descr.as_bytes().to_vec()) };
    }
    if !out_inner_dims.is_null() {
        unsafe { *out_inner_dims = BlBuf::from_vec(rdr.hdr.inner_dims.clone()) };
    }
    Box::into_raw(Box::new(rdr))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_npy_reader_read_slice(
    handle: *const NpyReaderHandle,
    start_row: u64,
    row_count: u64,
    out_buf: *mut BlBuf,
) -> u8 {
    if out_buf.is_null() {
        return 0;
    }
    if handle.is_null() {
        unsafe { *out_buf = BlBuf::empty::<u8>() };
        return 0;
    }
    let rdr = unsafe { &*handle };
    match rdr.read_slice(start_row, row_count) {
        Some(v) => {
            unsafe { *out_buf = BlBuf::from_vec(v) };
            1
        }
        None => {
            unsafe { *out_buf = BlBuf::empty::<u8>() };
            0
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_npy_reader_gather_rows(
    handle: *const NpyReaderHandle,
    indices_ptr: *const i64,
    n_indices: usize,
    out_buf: *mut BlBuf,
) -> u8 {
    if out_buf.is_null() {
        return 0;
    }
    if handle.is_null() {
        unsafe { *out_buf = BlBuf::empty::<u8>() };
        return 0;
    }
    let indices = unsafe { slice_or_empty(indices_ptr, n_indices) };
    let rdr = unsafe { &*handle };
    match rdr.gather_rows(indices) {
        Some(v) => {
            unsafe { *out_buf = BlBuf::from_vec(v) };
            1
        }
        None => {
            unsafe { *out_buf = BlBuf::empty::<u8>() };
            0
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_npy_reader_free(handle: *mut NpyReaderHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}
