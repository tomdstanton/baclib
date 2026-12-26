//! Seekable Zstandard (`zeekstd`, RFC-8878 + `0x184D2A5E` / `0x8F92EAB1`) streaming encoder,
//! random-access reader, and `soa::pool` Rayon-parallel multi-frame range gatherer.

pub mod npy;

use core::ptr;
use core::sync::atomic::{AtomicBool, Ordering};
use std::fs::File;
use std::io::{BufWriter, Cursor, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(not(unix))]
use std::sync::Mutex;

use zeekstd::{BytesWrapper, EncodeOptions, Encoder, FrameSizePolicy, SeekTable};
use zstd_safe::{DCtx, InBuffer, OutBuffer};

use crate::soa::buf::{BlBuf, alloc_vec_with, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for_each_init, parallel_for_init};

pub(crate) const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
const SEEKABLE_MAGIC_LE: [u8; 4] = [0xB1, 0xEA, 0x92, 0x8F];
const DEFAULT_FRAME_SIZE: u32 = 65_536;

#[inline]
fn norm_frame_size(frame_size: u32) -> u32 {
    if frame_size == 0 {
        DEFAULT_FRAME_SIZE
    } else {
        frame_size.max(1024)
    }
}

pub(crate) enum BackingSource {
    #[cfg(unix)]
    File {
        file: File,
        len: u64,
    },
    #[cfg(not(unix))]
    File {
        file: Mutex<File>,
        len: u64,
    },
    Bytes(Box<[u8]>),
}

impl BackingSource {
    pub(crate) fn open_path(path: &str) -> Option<Self> {
        let file = File::open(path).ok()?;
        let len = file.metadata().ok()?.len();
        #[cfg(unix)]
        {
            Some(Self::File { file, len })
        }
        #[cfg(not(unix))]
        {
            Some(Self::File {
                file: Mutex::new(file),
                len,
            })
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> u64 {
        match self {
            Self::File { len, .. } => *len,
            Self::Bytes(b) => b.len() as u64,
        }
    }

    pub(crate) fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return offset <= self.len();
        }
        let Some(end) = offset.checked_add(dst.len() as u64) else {
            return false;
        };
        if end > self.len() {
            return false;
        }
        match self {
            #[cfg(unix)]
            Self::File { file, .. } => file.read_exact_at(dst, offset).is_ok(),
            #[cfg(not(unix))]
            Self::File { file, .. } => {
                use std::io::{Seek, SeekFrom};
                let Ok(mut guard) = file.lock() else {
                    return false;
                };
                guard.seek(SeekFrom::Start(offset)).is_ok() && guard.read_exact(dst).is_ok()
            }
            Self::Bytes(b) => {
                dst.copy_from_slice(&b[offset as usize..end as usize]);
                true
            }
        }
    }
}

pub(crate) struct SeekIndex {
    pub(crate) comp_offsets: Box<[u64]>,
    pub(crate) decomp_offsets: Box<[u64]>,
}

impl SeekIndex {
    pub(crate) fn from_seek_table(st: &SeekTable) -> Option<Self> {
        let nf = st.num_frames() as usize;
        let mut comp_offsets = Vec::with_capacity(nf + 1);
        let mut decomp_offsets = Vec::with_capacity(nf + 1);
        comp_offsets.push(0);
        decomp_offsets.push(0);
        for f in 0..st.num_frames() {
            let ce = st.frame_end_comp(f).ok()?;
            let ds = st.frame_start_decomp(f).ok()?;
            let de = st.frame_end_decomp(f).ok()?;
            let _ = usize::try_from(de.checked_sub(ds)?).ok()?;
            comp_offsets.push(ce);
            decomp_offsets.push(de);
        }
        Some(Self {
            comp_offsets: comp_offsets.into_boxed_slice(),
            decomp_offsets: decomp_offsets.into_boxed_slice(),
        })
    }

    #[inline]
    pub(crate) fn num_frames(&self) -> u32 {
        (self.decomp_offsets.len() - 1) as u32
    }

    #[inline]
    pub(crate) fn total_decomp(&self) -> u64 {
        *self.decomp_offsets.last().unwrap_or(&0)
    }

    #[inline]
    pub(crate) fn find_frame(&self, uncomp_pos: u64) -> usize {
        let nf = self.decomp_offsets.len() - 1;
        self.decomp_offsets[1..=nf]
            .partition_point(|&end_off| end_off <= uncomp_pos)
            .min(nf.saturating_sub(1))
    }
}

fn decompress_streaming_fallback(comp: &[u8]) -> Option<Vec<u8>> {
    let mut dctx = DCtx::try_create()?;
    let mut out = Vec::with_capacity(comp.len().saturating_mul(3).max(4096));
    let mut scratch = vec![0u8; 128 * 1024];
    let mut in_buf = InBuffer::around(comp);
    while in_buf.pos() < comp.len() {
        let prev_in = in_buf.pos();
        let mut out_buf = OutBuffer::around(&mut scratch);
        dctx.decompress_stream(&mut out_buf, &mut in_buf).ok()?;
        let produced = out_buf.pos();
        if produced > 0 {
            out.extend_from_slice(&scratch[..produced]);
        } else if in_buf.pos() == prev_in {
            return None;
        }
    }
    Some(out)
}

/// Decompress any `.zst` byte slice in memory, using Rayon-parallel frame decoding when a
/// `0x8F92EAB1` Zstd Seek Table is present and falling back to streaming `libzstd` otherwise.
pub(crate) fn decompress_bytes_all(comp: &[u8]) -> Option<Vec<u8>> {
    if comp.is_empty() {
        return Some(Vec::new());
    }
    if comp.len() >= 17 && comp[comp.len() - 4..] == SEEKABLE_MAGIC_LE {
        let mut wrapper = BytesWrapper::new(comp);
        if let Ok(st) = SeekTable::from_seekable(&mut wrapper)
            && let Some(idx) = SeekIndex::from_seek_table(&st)
        {
            let total = usize::try_from(idx.total_decomp()).ok()?;
            if total == 0 {
                return Some(Vec::new());
            }
            let nf = idx.num_frames() as usize;
            let ok = AtomicBool::new(true);
            let out = unsafe {
                alloc_vec_with::<u8>(total, |raw_dst| {
                    let dst_ptr = SendMutPtr(raw_dst);
                    parallel_for_init(nf, 1, DCtx::try_create, |dctx_opt, fs, fe| {
                        let Some(dctx) = dctx_opt.as_mut() else {
                            ok.store(false, Ordering::Relaxed);
                            return;
                        };
                        for f in fs..fe {
                            let d_start = idx.decomp_offsets[f] as usize;
                            let d_len = (idx.decomp_offsets[f + 1] as usize) - d_start;
                            if d_len == 0 {
                                continue;
                            }
                            let c_start = idx.comp_offsets[f] as usize;
                            let c_end = idx.comp_offsets[f + 1] as usize;
                            if c_end > comp.len() || c_start >= c_end {
                                ok.store(false, Ordering::Relaxed);
                                return;
                            }
                            let dst =
                                core::slice::from_raw_parts_mut(dst_ptr.ptr().add(d_start), d_len);
                            if dctx.decompress(dst, &comp[c_start..c_end]) != Ok(d_len) {
                                ok.store(false, Ordering::Relaxed);
                                return;
                            }
                        }
                    });
                })
            };
            if ok.load(Ordering::Relaxed) {
                return Some(out);
            }
        }
    }
    decompress_streaming_fallback(comp)
}

pub(crate) fn compress_seekable_bytes(src: &[u8], level: i32, frame_size: u32) -> Option<Vec<u8>> {
    let fs = norm_frame_size(frame_size);
    let mut out = Vec::with_capacity(src.len() / 2 + 64);
    let mut enc = EncodeOptions::new()
        .compression_level(level)
        .frame_size_policy(FrameSizePolicy::Uncompressed(fs))
        .into_encoder(&mut out)
        .ok()?;
    enc.write_all(src).ok()?;
    enc.finish().ok()?;
    Some(out)
}

use std::sync::{Arc, Mutex};

#[derive(Clone)]
struct SharedVec(Arc<Mutex<Vec<u8>>>);

impl SharedVec {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(Vec::new())))
    }

    fn drain(&self) -> BlBuf {
        let Ok(mut g) = self.0.lock() else {
            return BlBuf::empty::<u8>();
        };
        BlBuf::from_vec(core::mem::take(&mut *g))
    }
}

impl Write for SharedVec {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut g = self
            .0
            .lock()
            .map_err(|_| std::io::Error::other("poisoned SharedVec mutex"))?;
        g.extend_from_slice(buf);
        Ok(buf.len())
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

enum EncoderInner {
    File(Encoder<'static, BufWriter<File>>),
    Mem {
        enc: Encoder<'static, SharedVec>,
        sink: SharedVec,
    },
}

pub struct ZstdEncoderHandle {
    inner: Option<EncoderInner>,
}

#[derive(Copy, Clone)]
struct RangeCopyTask {
    frame_id: u32,
    dst_pos: usize,
    rel_start: usize,
    len: usize,
}

pub struct ZstdReaderHandle {
    pub(crate) src: BackingSource,
    pub(crate) idx: SeekIndex,
    hot_frame_id: u32,
    hot_buf: Vec<u8>,
}

impl ZstdReaderHandle {
    pub(crate) fn open_path(path: &str) -> Option<Self> {
        let mut file_for_st = File::open(path).ok()?;
        let st = SeekTable::from_seekable(&mut file_for_st).ok()?;
        drop(file_for_st);
        let idx = SeekIndex::from_seek_table(&st)?;
        let src = BackingSource::open_path(path)?;
        Some(Self {
            src,
            idx,
            hot_frame_id: u32::MAX,
            hot_buf: Vec::new(),
        })
    }

    pub(crate) fn open_bytes(data: &[u8]) -> Option<Self> {
        if data.len() < 17 || data[data.len() - 4..] != SEEKABLE_MAGIC_LE {
            return None;
        }
        let mut cursor = Cursor::new(data);
        let st = SeekTable::from_seekable(&mut cursor).ok()?;
        let idx = SeekIndex::from_seek_table(&st)?;
        Some(Self {
            src: BackingSource::Bytes(data.into()),
            idx,
            hot_frame_id: u32::MAX,
            hot_buf: Vec::new(),
        })
    }

    fn load_frame(
        src: &BackingSource,
        idx: &SeekIndex,
        frame_id: usize,
        comp_scratch: &mut Vec<u8>,
        dst: &mut [u8],
        dctx: &mut DCtx<'_>,
    ) -> bool {
        if dst.is_empty() {
            return true;
        }
        let c_start = idx.comp_offsets[frame_id];
        let c_end = idx.comp_offsets[frame_id + 1];
        let Ok(c_len) = usize::try_from(c_end.saturating_sub(c_start)) else {
            return false;
        };
        if c_len == 0 {
            return false;
        }
        match src {
            BackingSource::Bytes(b) => {
                let cs = c_start as usize;
                let ce = cs.saturating_add(c_len);
                if ce > b.len() {
                    return false;
                }
                dctx.decompress(dst, &b[cs..ce]) == Ok(dst.len())
            }
            BackingSource::File { .. } => {
                comp_scratch.resize(c_len, 0);
                if !src.read_exact_at(c_start, comp_scratch) {
                    return false;
                }
                dctx.decompress(dst, comp_scratch) == Ok(dst.len())
            }
        }
    }

    pub(crate) fn read_at(&mut self, uncomp_offset: u64, dst: &mut [u8]) -> Option<usize> {
        let total = self.idx.total_decomp();
        if uncomp_offset >= total || dst.is_empty() {
            return Some(0);
        }
        let to_read = (total - uncomp_offset).min(dst.len() as u64) as usize;
        let mut dctx = DCtx::try_create()?;
        let mut comp_scratch = Vec::new();
        let mut cur_off = uncomp_offset;
        let mut written = 0usize;

        while written < to_read {
            let f = self.idx.find_frame(cur_off);
            let f_u32 = f as u32;
            let f_start = self.idx.decomp_offsets[f];
            let f_len = (self.idx.decomp_offsets[f + 1] - f_start) as usize;
            if self.hot_frame_id != f_u32 {
                self.hot_buf.resize(f_len, 0);
                if !Self::load_frame(
                    &self.src,
                    &self.idx,
                    f,
                    &mut comp_scratch,
                    &mut self.hot_buf,
                    &mut dctx,
                ) {
                    self.hot_frame_id = u32::MAX;
                    return None;
                }
                self.hot_frame_id = f_u32;
            }
            let rel = (cur_off - f_start) as usize;
            let take = (f_len - rel).min(to_read - written);
            dst[written..written + take].copy_from_slice(&self.hot_buf[rel..rel + take]);
            written += take;
            cur_off += take as u64;
        }
        Some(written)
    }

    /// Gather `offsets.len()` uncompressed `(offset, length)` byte spans into a contiguous `Vec<u8>`,
    /// decompressing each touched Zstd frame at most once in parallel across `soa::pool`.
    pub(crate) fn gather_ranges(&self, offsets: &[u64], lengths: &[u32]) -> Option<Vec<u8>> {
        if offsets.len() != lengths.len() {
            return None;
        }
        let total_decomp = self.idx.total_decomp();
        let mut total_out = 0usize;
        for (&off, &len) in offsets.iter().zip(lengths.iter()) {
            let end = off.checked_add(len as u64)?;
            if end > total_decomp {
                return None;
            }
            total_out = total_out.checked_add(len as usize)?;
        }
        if total_out == 0 {
            return Some(Vec::new());
        }

        let mut tasks = Vec::with_capacity(offsets.len());
        let mut dst_cursor = 0usize;
        for (&off, &len) in offsets.iter().zip(lengths.iter()) {
            let mut rem = len as usize;
            let mut cur = off;
            while rem > 0 {
                let f = self.idx.find_frame(cur);
                let f_start = self.idx.decomp_offsets[f];
                let f_len = (self.idx.decomp_offsets[f + 1] - f_start) as usize;
                let rel = (cur - f_start) as usize;
                let take = (f_len - rel).min(rem);
                tasks.push(RangeCopyTask {
                    frame_id: f as u32,
                    dst_pos: dst_cursor,
                    rel_start: rel,
                    len: take,
                });
                dst_cursor += take;
                cur += take as u64;
                rem -= take;
            }
        }
        tasks.sort_unstable_by_key(|t| t.frame_id);

        let mut groups: Vec<(u32, usize, usize)> = Vec::new();
        let mut gs = 0usize;
        while gs < tasks.len() {
            let fid = tasks[gs].frame_id;
            let mut ge = gs + 1;
            while ge < tasks.len() && tasks[ge].frame_id == fid {
                ge += 1;
            }
            groups.push((fid, gs, ge));
            gs = ge;
        }

        let ok = AtomicBool::new(true);
        let tasks_ref = &tasks;
        let out = unsafe {
            alloc_vec_with::<u8>(total_out, |raw_dst| {
                let dst_ptr = SendMutPtr(raw_dst);
                parallel_for_each_init(
                    &groups,
                    || (DCtx::try_create(), Vec::new(), Vec::new()),
                    |(dctx_opt, comp_buf, decomp_buf), _, &(fid, ts, te)| {
                        let Some(dctx) = dctx_opt.as_mut() else {
                            ok.store(false, Ordering::Relaxed);
                            return;
                        };
                        let f = fid as usize;
                        let f_len =
                            (self.idx.decomp_offsets[f + 1] - self.idx.decomp_offsets[f]) as usize;
                        decomp_buf.resize(f_len, 0);
                        if !Self::load_frame(&self.src, &self.idx, f, comp_buf, decomp_buf, dctx) {
                            ok.store(false, Ordering::Relaxed);
                            return;
                        }
                        for task in &tasks_ref[ts..te] {
                            ptr::copy_nonoverlapping(
                                decomp_buf.as_ptr().add(task.rel_start),
                                dst_ptr.ptr().add(task.dst_pos),
                                task.len,
                            );
                        }
                    },
                );
            })
        };
        ok.load(Ordering::Relaxed).then_some(out)
    }

    pub(crate) fn read_all(&self) -> Option<Vec<u8>> {
        let total = usize::try_from(self.idx.total_decomp()).ok()?;
        if total == 0 {
            return Some(Vec::new());
        }
        let off = [0u64];
        if let Ok(len32) = u32::try_from(total) {
            let len = [len32];
            return self.gather_ranges(&off, &len);
        }
        let nf = self.idx.num_frames() as usize;
        let mut offs = Vec::with_capacity(nf);
        let mut lens = Vec::with_capacity(nf);
        for f in 0..nf {
            let s = self.idx.decomp_offsets[f];
            let l = u32::try_from(self.idx.decomp_offsets[f + 1] - s).ok()?;
            offs.push(s);
            lens.push(l);
        }
        self.gather_ranges(&offs, &lens)
    }
}

// C-ABI Exports -------------------------------------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_zstd_compress_seekable(
    src_ptr: *const u8,
    src_len: usize,
    level: i32,
    frame_size: u32,
    out_buf: *mut BlBuf,
) -> u8 {
    if out_buf.is_null() {
        return 0;
    }
    let src = unsafe { slice_or_empty(src_ptr, src_len) };
    match compress_seekable_bytes(src, level, frame_size) {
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
pub unsafe extern "C" fn bl_zstd_decompress_bytes(
    src_ptr: *const u8,
    src_len: usize,
    out_buf: *mut BlBuf,
) -> u8 {
    if out_buf.is_null() {
        return 0;
    }
    let src = unsafe { slice_or_empty(src_ptr, src_len) };
    match decompress_bytes_all(src) {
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
pub unsafe extern "C" fn bl_zstd_decompress_file(
    path_ptr: *const u8,
    path_len: usize,
    out_buf: *mut BlBuf,
) -> u8 {
    if out_buf.is_null() {
        return 0;
    }
    let path_b = unsafe { slice_or_empty(path_ptr, path_len) };
    let Ok(path_str) = core::str::from_utf8(path_b) else {
        unsafe { *out_buf = BlBuf::empty::<u8>() };
        return 0;
    };
    if let Some(rdr) = ZstdReaderHandle::open_path(path_str)
        && let Some(v) = rdr.read_all()
    {
        unsafe { *out_buf = BlBuf::from_vec(v) };
        return 1;
    }
    let mut raw = Vec::new();
    let Ok(mut fh) = File::open(path_str) else {
        unsafe { *out_buf = BlBuf::empty::<u8>() };
        return 0;
    };
    if fh.read_to_end(&mut raw).is_err() {
        unsafe { *out_buf = BlBuf::empty::<u8>() };
        return 0;
    }
    match decompress_bytes_all(&raw) {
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
pub unsafe extern "C" fn bl_zstd_encoder_open_path(
    path_ptr: *const u8,
    path_len: usize,
    level: i32,
    frame_size: u32,
) -> *mut ZstdEncoderHandle {
    let path_b = unsafe { slice_or_empty(path_ptr, path_len) };
    let Ok(path_str) = core::str::from_utf8(path_b) else {
        return ptr::null_mut();
    };
    let Ok(file) = File::create(path_str) else {
        return ptr::null_mut();
    };
    let Ok(enc) = EncodeOptions::new()
        .compression_level(level)
        .frame_size_policy(FrameSizePolicy::Uncompressed(norm_frame_size(frame_size)))
        .into_encoder(BufWriter::with_capacity(128 * 1024, file))
    else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(ZstdEncoderHandle {
        inner: Some(EncoderInner::File(enc)),
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_zstd_encoder_open_mem(
    level: i32,
    frame_size: u32,
) -> *mut ZstdEncoderHandle {
    let sink = SharedVec::new();
    let Ok(enc) = EncodeOptions::new()
        .compression_level(level)
        .frame_size_policy(FrameSizePolicy::Uncompressed(norm_frame_size(frame_size)))
        .into_encoder(sink.clone())
    else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(ZstdEncoderHandle {
        inner: Some(EncoderInner::Mem { enc, sink }),
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_zstd_encoder_write(
    handle: *mut ZstdEncoderHandle,
    data_ptr: *const u8,
    data_len: usize,
    out_chunk: *mut BlBuf,
) -> u8 {
    if !out_chunk.is_null() {
        unsafe { *out_chunk = BlBuf::empty::<u8>() };
    }
    if handle.is_null() {
        return 0;
    }
    let data = unsafe { slice_or_empty(data_ptr, data_len) };
    let h = unsafe { &mut *handle };
    match h.inner.as_mut() {
        Some(EncoderInner::File(enc)) => u8::from(enc.write_all(data).is_ok()),
        Some(EncoderInner::Mem { enc, sink }) => {
            if enc.write_all(data).is_err() {
                return 0;
            }
            if !out_chunk.is_null() {
                unsafe { *out_chunk = sink.drain() };
            }
            1
        }
        None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_zstd_encoder_flush_frame(
    handle: *mut ZstdEncoderHandle,
    out_chunk: *mut BlBuf,
) -> u8 {
    if !out_chunk.is_null() {
        unsafe { *out_chunk = BlBuf::empty::<u8>() };
    }
    if handle.is_null() {
        return 0;
    }
    let h = unsafe { &mut *handle };
    match h.inner.as_mut() {
        Some(EncoderInner::File(enc)) => u8::from(enc.end_frame().is_ok() && enc.flush().is_ok()),
        Some(EncoderInner::Mem { enc, sink }) => {
            if enc.end_frame().is_err() || enc.flush().is_err() {
                return 0;
            }
            if !out_chunk.is_null() {
                unsafe { *out_chunk = sink.drain() };
            }
            1
        }
        None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_zstd_encoder_finish(
    handle: *mut ZstdEncoderHandle,
    out_chunk: *mut BlBuf,
) -> u8 {
    if !out_chunk.is_null() {
        unsafe { *out_chunk = BlBuf::empty::<u8>() };
    }
    if handle.is_null() {
        return 0;
    }
    let h = unsafe { &mut *handle };
    match h.inner.take() {
        Some(EncoderInner::File(enc)) => u8::from(enc.finish().is_ok()),
        Some(EncoderInner::Mem { enc, sink }) => {
            if enc.finish().is_err() {
                return 0;
            }
            if !out_chunk.is_null() {
                unsafe { *out_chunk = sink.drain() };
            }
            1
        }
        None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_zstd_encoder_free(handle: *mut ZstdEncoderHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_zstd_reader_open_path(
    path_ptr: *const u8,
    path_len: usize,
    out_n_frames: *mut u32,
    out_decomp_len: *mut u64,
    out_comp_len: *mut u64,
) -> *mut ZstdReaderHandle {
    let path_b = unsafe { slice_or_empty(path_ptr, path_len) };
    let Ok(path_str) = core::str::from_utf8(path_b) else {
        return ptr::null_mut();
    };
    let Some(rdr) = ZstdReaderHandle::open_path(path_str) else {
        return ptr::null_mut();
    };
    if !out_n_frames.is_null() {
        unsafe { *out_n_frames = rdr.idx.num_frames() };
    }
    if !out_decomp_len.is_null() {
        unsafe { *out_decomp_len = rdr.idx.total_decomp() };
    }
    if !out_comp_len.is_null() {
        unsafe { *out_comp_len = rdr.src.len() };
    }
    Box::into_raw(Box::new(rdr))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_zstd_reader_open_bytes(
    data_ptr: *const u8,
    data_len: usize,
    out_n_frames: *mut u32,
    out_decomp_len: *mut u64,
    out_comp_len: *mut u64,
) -> *mut ZstdReaderHandle {
    let data = unsafe { slice_or_empty(data_ptr, data_len) };
    let Some(rdr) = ZstdReaderHandle::open_bytes(data) else {
        return ptr::null_mut();
    };
    if !out_n_frames.is_null() {
        unsafe { *out_n_frames = rdr.idx.num_frames() };
    }
    if !out_decomp_len.is_null() {
        unsafe { *out_decomp_len = rdr.idx.total_decomp() };
    }
    if !out_comp_len.is_null() {
        unsafe { *out_comp_len = rdr.src.len() };
    }
    Box::into_raw(Box::new(rdr))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_zstd_reader_read_at(
    handle: *mut ZstdReaderHandle,
    uncomp_offset: u64,
    dst_ptr: *mut u8,
    dst_len: usize,
    out_read: *mut usize,
) -> u8 {
    if !out_read.is_null() {
        unsafe { *out_read = 0 };
    }
    if handle.is_null() {
        return 0;
    }
    let dst = unsafe { slice_mut_or_empty(dst_ptr, dst_len) };
    let rdr = unsafe { &mut *handle };
    match rdr.read_at(uncomp_offset, dst) {
        Some(n) => {
            if !out_read.is_null() {
                unsafe { *out_read = n };
            }
            1
        }
        None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_zstd_reader_gather_ranges(
    handle: *const ZstdReaderHandle,
    offsets_ptr: *const u64,
    lengths_ptr: *const u32,
    n_ranges: usize,
    out_buf: *mut BlBuf,
) -> u8 {
    if out_buf.is_null() {
        return 0;
    }
    if handle.is_null() {
        unsafe { *out_buf = BlBuf::empty::<u8>() };
        return 0;
    }
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_ranges) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_ranges) };
    let rdr = unsafe { &*handle };
    match rdr.gather_ranges(offsets, lengths) {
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
pub unsafe extern "C" fn bl_zstd_reader_read_all(
    handle: *const ZstdReaderHandle,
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
    match rdr.read_all() {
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
pub unsafe extern "C" fn bl_zstd_reader_free(handle: *mut ZstdReaderHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}
