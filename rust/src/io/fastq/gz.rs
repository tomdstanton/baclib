//! Bounded-memory streaming raw, `libz`/BGZF `.gz`, and Seekable/streaming Zstandard `.zst`
//! reader (`FastqByteStream`) for multi-GB FASTQ sieving without full-file decompression.

use std::fs::File;
use std::io::Read;

use zstd_safe::{DCtx, InBuffer, OutBuffer};

use crate::io::zstd::{ZSTD_MAGIC, ZstdReaderHandle};

pub(super) const WINDOW_TARGET: usize = 32 * 1024 * 1024;
const COMP_READ_CHUNK: usize = 256 * 1024;
#[cfg(unix)]
const BGZF_COMP_TARGET: usize = 16 * 1024 * 1024;

/// Shift unread bytes to index 0 and top up `dst` from `file` until `dst.len() - *pos >= target_avail` or EOF.
fn fill_from_file(
    file: &mut File,
    dst: &mut Vec<u8>,
    pos: &mut usize,
    target_avail: usize,
    eof: &mut bool,
) -> bool {
    let avail = dst.len().saturating_sub(*pos);
    if avail >= target_avail || *eof {
        return true;
    }
    if *pos > 0 {
        if avail > 0 {
            dst.copy_within(*pos.., 0);
        }
        dst.truncate(avail);
        *pos = 0;
    }
    while dst.len() < target_avail {
        let old = dst.len();
        let want = (target_avail - old).min(1024 * 1024);
        dst.resize(old + want, 0);
        match file.read(&mut dst[old..]) {
            Ok(0) => {
                dst.truncate(old);
                *eof = true;
                break;
            }
            Ok(n) => dst.truncate(old + n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                dst.truncate(old);
                continue;
            }
            Err(_) => {
                dst.truncate(old);
                return false;
            }
        }
    }
    true
}

#[cfg(unix)]
mod libz {
    use core::ffi::{c_char, c_int, c_uint, c_ulong, c_void};
    use core::mem::{size_of, zeroed};
    use core::sync::atomic::{AtomicBool, Ordering};

    use crate::soa::pool::{SendMutPtr, parallel_for};

    pub(super) const Z_OK: c_int = 0;
    pub(super) const Z_STREAM_END: c_int = 1;
    const Z_NO_FLUSH: c_int = 0;
    const Z_FINISH: c_int = 4;
    const GZIP_WINDOW_BITS: c_int = 16 + 15;

    #[repr(C)]
    struct ZStream {
        next_in: *const u8,
        avail_in: c_uint,
        total_in: c_ulong,
        next_out: *mut u8,
        avail_out: c_uint,
        total_out: c_ulong,
        msg: *const c_char,
        state: *mut c_void,
        zalloc: Option<unsafe extern "C" fn(*mut c_void, c_uint, c_uint) -> *mut c_void>,
        zfree: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
        opaque: *mut c_void,
        data_type: c_int,
        adler: c_ulong,
        reserved: c_ulong,
    }

    #[link(name = "z")]
    unsafe extern "C" {
        fn inflateInit2_(
            strm: *mut ZStream,
            window_bits: c_int,
            version: *const c_char,
            stream_size: c_int,
        ) -> c_int;
        fn inflate(strm: *mut ZStream, flush: c_int) -> c_int;
        fn inflateReset(strm: *mut ZStream) -> c_int;
        fn inflateEnd(strm: *mut ZStream) -> c_int;
        fn zlibVersion() -> *const c_char;
    }

    pub(super) struct GzipInflater {
        strm: Box<ZStream>,
        initialized: bool,
    }

    unsafe impl Send for GzipInflater {}

    impl GzipInflater {
        pub(super) fn new() -> Option<Self> {
            let mut strm: Box<ZStream> = Box::new(unsafe { zeroed() });
            let rc = unsafe {
                inflateInit2_(
                    strm.as_mut(),
                    GZIP_WINDOW_BITS,
                    zlibVersion(),
                    size_of::<ZStream>() as c_int,
                )
            };
            (rc == Z_OK).then_some(Self {
                strm,
                initialized: true,
            })
        }

        pub(super) fn reset(&mut self) -> bool {
            unsafe { inflateReset(self.strm.as_mut()) == Z_OK }
        }

        pub(super) fn decompress_member(&mut self, src: &[u8], dst: &mut [u8]) -> Option<usize> {
            if !self.reset() || src.len() > (u32::MAX as usize) || dst.len() > (u32::MAX as usize) {
                return None;
            }
            let mut dummy = [0u8; 1];
            let (out_ptr, out_cap) = if dst.is_empty() {
                (dummy.as_mut_ptr(), 1usize)
            } else {
                (dst.as_mut_ptr(), dst.len())
            };
            self.strm.next_in = src.as_ptr();
            self.strm.avail_in = src.len() as c_uint;
            self.strm.next_out = out_ptr;
            self.strm.avail_out = out_cap as c_uint;
            let rc = unsafe { inflate(self.strm.as_mut(), Z_FINISH) };
            let consumed = src.len() - (self.strm.avail_in as usize);
            let produced = out_cap - (self.strm.avail_out as usize);
            (rc == Z_STREAM_END && consumed == src.len() && produced == dst.len())
                .then_some(produced)
        }

        pub(super) fn inflate_chunk(
            &mut self,
            src: &[u8],
            dst: &mut [u8],
        ) -> (c_int, usize, usize) {
            let chunk_in = src.len().min(u32::MAX as usize);
            self.strm.next_in = src.as_ptr();
            self.strm.avail_in = chunk_in as c_uint;
            self.strm.next_out = dst.as_mut_ptr();
            self.strm.avail_out = dst.len() as c_uint;
            let rc = unsafe { inflate(self.strm.as_mut(), Z_NO_FLUSH) };
            (
                rc,
                chunk_in - (self.strm.avail_in as usize),
                dst.len() - (self.strm.avail_out as usize),
            )
        }
    }

    impl Drop for GzipInflater {
        fn drop(&mut self) {
            if self.initialized {
                unsafe {
                    let _ = inflateEnd(self.strm.as_mut());
                }
                self.initialized = false;
            }
        }
    }

    #[derive(Copy, Clone)]
    pub(super) struct BgzfBlock {
        pub(super) comp_off: usize,
        pub(super) comp_len: usize,
        pub(super) uncomp_off: usize,
        pub(super) uncomp_len: usize,
    }

    pub(super) enum BgzfPrefix {
        Blocks(Vec<BgzfBlock>, usize, usize),
        NeedMore,
        NotBgzf,
    }

    /// Parse one BGZF block header; `Err(true)` means truncated (need more bytes), `Err(false)` means not BGZF.
    pub(super) fn parse_one_bgzf_block(hdr: &[u8]) -> Result<(usize, usize), bool> {
        if hdr.len() < 18 {
            return Err(true);
        }
        if hdr[0] != 0x1f || hdr[1] != 0x8b || hdr[2] != 0x08 || (hdr[3] & 0x04) == 0 {
            return Err(false);
        }
        let xlen = u16::from_le_bytes([hdr[10], hdr[11]]) as usize;
        if 12 + xlen + 8 > hdr.len() {
            return Err(true);
        }
        let extra = &hdr[12..12 + xlen];
        let mut sub_pos = 0usize;
        let mut block_len = 0usize;
        while sub_pos + 4 <= extra.len() {
            let slen = u16::from_le_bytes([extra[sub_pos + 2], extra[sub_pos + 3]]) as usize;
            if extra[sub_pos] == b'B'
                && extra[sub_pos + 1] == b'C'
                && slen == 2
                && sub_pos + 6 <= extra.len()
            {
                block_len =
                    (u16::from_le_bytes([extra[sub_pos + 4], extra[sub_pos + 5]]) as usize) + 1;
                break;
            }
            sub_pos += 4 + slen;
        }
        if block_len < 20 {
            return Err(false);
        }
        if block_len > hdr.len() {
            return Err(true);
        }
        let ip = block_len - 4;
        let u_len = u32::from_le_bytes([hdr[ip], hdr[ip + 1], hdr[ip + 2], hdr[ip + 3]]) as usize;
        if u_len > 65536 {
            return Err(false);
        }
        Ok((block_len, u_len))
    }

    pub(super) fn scan_bgzf_prefix(data: &[u8], is_eof: bool, max_uncomp: usize) -> BgzfPrefix {
        let mut blocks = Vec::new();
        let mut pos = 0usize;
        let mut uncomp_tot = 0usize;
        while pos < data.len() && (blocks.is_empty() || uncomp_tot < max_uncomp) {
            match parse_one_bgzf_block(&data[pos..]) {
                Ok((block_len, u_len)) => {
                    blocks.push(BgzfBlock {
                        comp_off: pos,
                        comp_len: block_len,
                        uncomp_off: uncomp_tot,
                        uncomp_len: u_len,
                    });
                    uncomp_tot += u_len;
                    pos += block_len;
                }
                Err(truncated) => {
                    if pos > 0 {
                        break;
                    }
                    return if truncated && !is_eof {
                        BgzfPrefix::NeedMore
                    } else {
                        BgzfPrefix::NotBgzf
                    };
                }
            }
        }
        if pos > 0 {
            BgzfPrefix::Blocks(blocks, pos, uncomp_tot)
        } else if is_eof {
            BgzfPrefix::NotBgzf
        } else {
            BgzfPrefix::NeedMore
        }
    }

    pub(super) fn decompress_bgzf_batch(
        comp: &[u8],
        blocks: &[BgzfBlock],
        uncomp_total: usize,
        dst: &mut Vec<u8>,
        fallback_inf: &mut GzipInflater,
    ) -> bool {
        if blocks.is_empty() {
            return true;
        }
        let base_off = dst.len();
        if uncomp_total > 0 {
            dst.resize(base_off + uncomp_total, 0);
        }
        if blocks.len() < 4 {
            for &blk in blocks {
                let src = &comp[blk.comp_off..blk.comp_off + blk.comp_len];
                let out_s = if blk.uncomp_len == 0 {
                    &mut [][..]
                } else {
                    &mut dst[base_off + blk.uncomp_off..base_off + blk.uncomp_off + blk.uncomp_len]
                };
                if fallback_inf.decompress_member(src, out_s) != Some(blk.uncomp_len) {
                    dst.truncate(base_off);
                    return false;
                }
            }
            return true;
        }
        let out_ptr = SendMutPtr(unsafe { dst.as_mut_ptr().add(base_off) });
        let ok_flag = AtomicBool::new(true);
        parallel_for(blocks.len(), 8, |bs, be| {
            let Some(mut inf) = GzipInflater::new() else {
                ok_flag.store(false, Ordering::Relaxed);
                return;
            };
            for &blk in &blocks[bs..be] {
                let src = &comp[blk.comp_off..blk.comp_off + blk.comp_len];
                let out_s = if blk.uncomp_len == 0 {
                    &mut [][..]
                } else {
                    unsafe {
                        core::slice::from_raw_parts_mut(
                            out_ptr.ptr().add(blk.uncomp_off),
                            blk.uncomp_len,
                        )
                    }
                };
                if inf.decompress_member(src, out_s) != Some(blk.uncomp_len) {
                    ok_flag.store(false, Ordering::Relaxed);
                    return;
                }
            }
        });
        if !ok_flag.load(Ordering::Relaxed) {
            dst.truncate(base_off);
            return false;
        }
        true
    }
}

enum StreamInner {
    Raw {
        file: File,
    },
    ZstdSeekable {
        reader: ZstdReaderHandle,
        offset: u64,
        total: u64,
    },
    ZstdStream {
        file: File,
        dctx: DCtx<'static>,
        comp: Vec<u8>,
        comp_pos: usize,
        comp_eof: bool,
        in_frame: bool,
        scratch: Vec<u8>,
    },
    #[cfg(unix)]
    Gzip {
        file: File,
        inf: libz::GzipInflater,
        comp: Vec<u8>,
        comp_pos: usize,
        comp_eof: bool,
        in_member: bool,
        bgzf_probe: bool,
        scratch: Vec<u8>,
    },
}

/// Bounded-window decompressor feeding `bl_fastq_read_file` and `bl_fastq_read_paired_files`.
pub(super) struct FastqByteStream {
    inner: StreamInner,
    buf: Vec<u8>,
    eof: bool,
    window_target: usize,
    refill_threshold: usize,
}

impl FastqByteStream {
    pub(super) fn open(path_bytes: &[u8]) -> Option<Self> {
        Self::open_with_window(path_bytes, WINDOW_TARGET)
    }

    pub(super) fn open_with_window(path_bytes: &[u8], window_target: usize) -> Option<Self> {
        let window_target = window_target.max(1);
        let refill_threshold = (window_target / 2).max(1);
        let path_str = core::str::from_utf8(path_bytes).ok()?;
        let mut file = File::open(path_str).ok()?;
        let mut head = [0u8; 4];
        let mut n_head = 0usize;
        while n_head < 4 {
            match file.read(&mut head[n_head..]) {
                Ok(0) => break,
                Ok(n) => n_head += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return None,
            }
        }
        if n_head == 0 {
            return Some(Self {
                inner: StreamInner::Raw { file },
                buf: Vec::new(),
                eof: true,
                window_target,
                refill_threshold,
            });
        }
        if n_head == 4 && head == ZSTD_MAGIC {
            if let Some(reader) = ZstdReaderHandle::open_path(path_str) {
                let total = reader.idx.total_decomp();
                return Some(Self {
                    inner: StreamInner::ZstdSeekable {
                        reader,
                        offset: 0,
                        total,
                    },
                    buf: Vec::new(),
                    eof: total == 0,
                    window_target,
                    refill_threshold,
                });
            }
            let dctx = DCtx::try_create()?;
            let mut comp = Vec::with_capacity(COMP_READ_CHUNK);
            comp.extend_from_slice(&head[..n_head]);
            return Some(Self {
                inner: StreamInner::ZstdStream {
                    file,
                    dctx,
                    comp,
                    comp_pos: 0,
                    comp_eof: false,
                    in_frame: false,
                    scratch: vec![0u8; COMP_READ_CHUNK],
                },
                buf: Vec::new(),
                eof: false,
                window_target,
                refill_threshold,
            });
        }
        if n_head >= 2 && head[0] == 0x1f && head[1] == 0x8b {
            #[cfg(unix)]
            {
                let inf = libz::GzipInflater::new()?;
                let mut comp = Vec::with_capacity(COMP_READ_CHUNK);
                comp.extend_from_slice(&head[..n_head]);
                return Some(Self {
                    inner: StreamInner::Gzip {
                        file,
                        inf,
                        comp,
                        comp_pos: 0,
                        comp_eof: false,
                        in_member: false,
                        bgzf_probe: true,
                        scratch: vec![0u8; COMP_READ_CHUNK],
                    },
                    buf: Vec::new(),
                    eof: false,
                    window_target,
                    refill_threshold,
                });
            }
            #[cfg(not(unix))]
            return None;
        }
        let mut buf = Vec::with_capacity(window_target.min(64 * 1024));
        buf.extend_from_slice(&head[..n_head]);
        Some(Self {
            inner: StreamInner::Raw { file },
            buf,
            eof: false,
            window_target,
            refill_threshold,
        })
    }

    #[inline]
    pub(super) fn buf(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub(super) fn is_eof(&self) -> bool {
        self.eof
    }

    #[inline]
    pub(super) fn needs_refill(&self, force_grow: bool) -> bool {
        !self.eof && (force_grow || self.buf.len() < self.refill_threshold)
    }

    #[inline]
    pub(super) fn consume(&mut self, n: usize) {
        if n == 0 {
            return;
        }
        let len = self.buf.len();
        if n >= len {
            self.buf.clear();
        } else {
            self.buf.copy_within(n.., 0);
            self.buf.truncate(len - n);
        }
    }

    pub(super) fn refill(&mut self, force_grow: bool) -> bool {
        if self.eof {
            return true;
        }
        let target = if force_grow {
            self.buf.len().saturating_add(self.window_target)
        } else {
            self.window_target
        };
        if self.buf.len() >= target {
            return true;
        }
        match &mut self.inner {
            StreamInner::Raw { file } => {
                let mut zero = 0usize;
                fill_from_file(file, &mut self.buf, &mut zero, target, &mut self.eof)
            }
            StreamInner::ZstdSeekable {
                reader,
                offset,
                total,
            } => {
                let take = (*total - *offset)
                    .min((target - self.buf.len()) as u64)
                    .min(u32::MAX as u64) as usize;
                if take == 0 {
                    self.eof = true;
                    return true;
                }
                let Some(chunk) = reader.gather_ranges(&[*offset], &[take as u32]) else {
                    return false;
                };
                self.buf.extend_from_slice(&chunk);
                *offset += take as u64;
                self.eof = *offset >= *total;
                true
            }
            StreamInner::ZstdStream {
                file,
                dctx,
                comp,
                comp_pos,
                comp_eof,
                in_frame,
                scratch,
            } => {
                while self.buf.len() < target {
                    if *comp_pos >= comp.len()
                        && !fill_from_file(file, comp, comp_pos, COMP_READ_CHUNK, comp_eof)
                    {
                        return false;
                    }
                    if *comp_pos >= comp.len() && *comp_eof && !*in_frame {
                        self.eof = true;
                        break;
                    }
                    let src_slice = if *comp_pos < comp.len() {
                        &comp[*comp_pos..]
                    } else {
                        &[]
                    };
                    let mut in_buf = InBuffer::around(src_slice);
                    let mut out_buf = OutBuffer::around(scratch.as_mut_slice());
                    let Ok(hint) = dctx.decompress_stream(&mut out_buf, &mut in_buf) else {
                        return false;
                    };
                    let (consumed, produced) = (in_buf.pos(), out_buf.pos());
                    *comp_pos += consumed;
                    *in_frame = hint != 0;
                    if produced > 0 {
                        self.buf.extend_from_slice(&scratch[..produced]);
                    } else if consumed == 0 && *in_frame {
                        return false;
                    } else if consumed == 0 && *comp_pos >= comp.len() && *comp_eof {
                        self.eof = true;
                        break;
                    } else if consumed == 0 {
                        return false;
                    }
                    if !*in_frame && *comp_pos >= comp.len() && *comp_eof {
                        self.eof = true;
                        break;
                    }
                }
                true
            }
            #[cfg(unix)]
            StreamInner::Gzip {
                file,
                inf,
                comp,
                comp_pos,
                comp_eof,
                in_member,
                bgzf_probe,
                scratch,
            } => {
                while self.buf.len() < target {
                    if *bgzf_probe && !*in_member {
                        if !fill_from_file(file, comp, comp_pos, COMP_READ_CHUNK, comp_eof) {
                            return false;
                        }
                        if *comp_pos >= comp.len() && *comp_eof {
                            self.eof = true;
                            break;
                        }
                        if libz::parse_one_bgzf_block(&comp[*comp_pos..]).is_ok() {
                            if !fill_from_file(file, comp, comp_pos, BGZF_COMP_TARGET, comp_eof) {
                                return false;
                            }
                            match libz::scan_bgzf_prefix(
                                &comp[*comp_pos..],
                                *comp_eof,
                                target - self.buf.len(),
                            ) {
                                libz::BgzfPrefix::Blocks(blocks, comp_consumed, uncomp_total) => {
                                    if !libz::decompress_bgzf_batch(
                                        &comp[*comp_pos..*comp_pos + comp_consumed],
                                        &blocks,
                                        uncomp_total,
                                        &mut self.buf,
                                        inf,
                                    ) {
                                        return false;
                                    }
                                    *comp_pos += comp_consumed;
                                    if *comp_pos >= comp.len() && *comp_eof {
                                        self.eof = true;
                                        break;
                                    }
                                    continue;
                                }
                                libz::BgzfPrefix::NeedMore => continue,
                                libz::BgzfPrefix::NotBgzf => *bgzf_probe = false,
                            }
                        } else {
                            *bgzf_probe = false;
                        }
                    }
                    if *comp_pos >= comp.len()
                        && !fill_from_file(file, comp, comp_pos, COMP_READ_CHUNK, comp_eof)
                    {
                        return false;
                    }
                    if !*in_member {
                        while *comp_pos < comp.len()
                            && matches!(comp[*comp_pos], 0 | b'\n' | b'\r' | b' ' | b'\t')
                        {
                            *comp_pos += 1;
                        }
                        if *comp_pos >= comp.len() {
                            if *comp_eof {
                                self.eof = true;
                                break;
                            }
                            continue;
                        }
                        if !inf.reset() {
                            return false;
                        }
                        *in_member = true;
                    }
                    let src_slice = if *comp_pos < comp.len() {
                        &comp[*comp_pos..]
                    } else {
                        &[]
                    };
                    let (rc, consumed, produced) =
                        inf.inflate_chunk(src_slice, scratch.as_mut_slice());
                    *comp_pos += consumed;
                    if produced > 0 {
                        self.buf.extend_from_slice(&scratch[..produced]);
                    }
                    if rc == libz::Z_STREAM_END {
                        *in_member = false;
                        if *comp_pos >= comp.len() && *comp_eof {
                            self.eof = true;
                            break;
                        }
                    } else if rc != libz::Z_OK || (consumed == 0 && produced == 0) {
                        return false;
                    }
                }
                true
            }
        }
    }
}

#[cfg(test)]
pub(super) fn test_zstd_frames(raw: &[u8], chunk: usize) -> Vec<u8> {
    let mut cctx = zstd_safe::CCtx::try_create().unwrap();
    let mut out = Vec::new();
    for c in raw.chunks(chunk.max(1)) {
        let mut buf = vec![0u8; zstd_safe::compress_bound(c.len())];
        let n = cctx.compress2(&mut buf, c).unwrap();
        out.extend_from_slice(&buf[..n]);
    }
    out
}

#[cfg(all(test, unix))]
pub(super) fn test_gz_member(payload: &[u8], bgzf: bool) -> Vec<u8> {
    let mut crc = !0u32;
    for &b in payload {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    let n = payload.len();
    let defl_len = if bgzf && n == 0 { 2 } else { 5 + n };
    let mut out = Vec::with_capacity(18 + defl_len + 8);
    if bgzf {
        let bsize = (18 + defl_len + 8 - 1) as u16;
        out.extend_from_slice(&[
            0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 6, 0, b'B', b'C', 2, 0,
        ]);
        out.extend_from_slice(&bsize.to_le_bytes());
    } else {
        out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0, 0xff]);
    }
    if bgzf && n == 0 {
        out.extend_from_slice(&[0x03, 0x00]);
    } else {
        out.push(0x01);
        out.extend_from_slice(&(n as u16).to_le_bytes());
        out.extend_from_slice(&(!(n as u16)).to_le_bytes());
        out.extend_from_slice(payload);
    }
    out.extend_from_slice(&(!crc).to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out
}
