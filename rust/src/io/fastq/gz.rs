//! Native raw, `libz`/BGZF `.gz`, and Seekable Zstandard `.zst` file loader for FASTQ sieving.

use std::fs::File;
use std::io::Read;

use crate::io::zstd::{ZSTD_MAGIC, decompress_bytes_all};

#[cfg(unix)]
mod libz {
    use core::ffi::{c_char, c_int, c_uint, c_ulong, c_void};
    use core::mem::{size_of, zeroed};
    use core::sync::atomic::{AtomicBool, Ordering};

    use crate::soa::pool::{SendMutPtr, parallel_for};

    const Z_OK: c_int = 0;
    const Z_STREAM_END: c_int = 1;
    const Z_NO_FLUSH: c_int = 0;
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

    struct GzipInflater {
        strm: ZStream,
        initialized: bool,
    }

    impl GzipInflater {
        fn new() -> Option<Self> {
            let mut strm: ZStream = unsafe { zeroed() };
            let rc = unsafe {
                inflateInit2_(
                    &mut strm,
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

        fn reset(&mut self) -> bool {
            unsafe { inflateReset(&mut self.strm) == Z_OK }
        }

        fn decompress_member(&mut self, src: &[u8], dst: &mut [u8]) -> Option<usize> {
            if !self.reset() {
                return None;
            }
            self.strm.next_in = src.as_ptr();
            self.strm.avail_in = src.len() as c_uint;
            self.strm.next_out = dst.as_mut_ptr();
            self.strm.avail_out = dst.len() as c_uint;
            let rc = unsafe { inflate(&mut self.strm, Z_NO_FLUSH) };
            (rc == Z_STREAM_END || rc == Z_OK).then_some(dst.len() - (self.strm.avail_out as usize))
        }
    }

    impl Drop for GzipInflater {
        fn drop(&mut self) {
            if self.initialized {
                unsafe {
                    let _ = inflateEnd(&mut self.strm);
                }
                self.initialized = false;
            }
        }
    }

    #[derive(Copy, Clone)]
    struct BgzfBlock {
        comp_off: usize,
        comp_len: usize,
        uncomp_off: usize,
        uncomp_len: usize,
    }

    fn scan_bgzf_blocks(data: &[u8]) -> Option<(Vec<BgzfBlock>, usize)> {
        if data.len() < 28 || data[0] != 0x1f || data[1] != 0x8b || data[2] != 0x08 {
            return None;
        }
        let mut blocks = Vec::with_capacity(data.len() / 16384 + 4);
        let mut pos = 0usize;
        let mut uncomp_tot = 0usize;

        while pos < data.len() {
            if pos + 18 > data.len() {
                return None;
            }
            let hdr = &data[pos..];
            if hdr[0] != 0x1f || hdr[1] != 0x8b || hdr[2] != 0x08 || (hdr[3] & 0x04) == 0 {
                return None;
            }
            let xlen = u16::from_le_bytes([hdr[10], hdr[11]]) as usize;
            if pos + 12 + xlen + 8 > data.len() {
                return None;
            }
            let extra = &hdr[12..12 + xlen];
            let mut sub_pos = 0usize;
            let mut bsize_opt: Option<usize> = None;
            while sub_pos + 4 <= extra.len() {
                let slen = u16::from_le_bytes([extra[sub_pos + 2], extra[sub_pos + 3]]) as usize;
                if extra[sub_pos] == b'B'
                    && extra[sub_pos + 1] == b'C'
                    && slen == 2
                    && sub_pos + 6 <= extra.len()
                {
                    let bsize =
                        u16::from_le_bytes([extra[sub_pos + 4], extra[sub_pos + 5]]) as usize;
                    bsize_opt = Some(bsize + 1);
                    break;
                }
                sub_pos += 4 + slen;
            }
            let block_len = bsize_opt?;
            if block_len < 20 || pos + block_len > data.len() {
                return None;
            }
            let ip = pos + block_len - 4;
            let u_len =
                u32::from_le_bytes([data[ip], data[ip + 1], data[ip + 2], data[ip + 3]]) as usize;
            if u_len > 65536 {
                return None;
            }
            if u_len > 0 {
                blocks.push(BgzfBlock {
                    comp_off: pos,
                    comp_len: block_len,
                    uncomp_off: uncomp_tot,
                    uncomp_len: u_len,
                });
                uncomp_tot += u_len;
            }
            pos += block_len;
        }
        Some((blocks, uncomp_tot))
    }

    pub(super) fn decompress_gzip_bytes_all(comp: &[u8]) -> Option<Vec<u8>> {
        if comp.is_empty() {
            return Some(Vec::new());
        }
        if comp.len() < 10 || comp[0] != 0x1f || comp[1] != 0x8b {
            return Some(comp.to_vec());
        }
        if let Some((blocks, total_uncomp)) = scan_bgzf_blocks(comp) {
            if total_uncomp == 0 {
                return Some(Vec::new());
            }
            let mut out = vec![0u8; total_uncomp];
            let out_ptr = SendMutPtr(out.as_mut_ptr());
            let ok_flag = AtomicBool::new(true);
            parallel_for(blocks.len(), 8, |bs, be| {
                let Some(mut inf) = GzipInflater::new() else {
                    ok_flag.store(false, Ordering::Relaxed);
                    return;
                };
                for &blk in &blocks[bs..be] {
                    let src = &comp[blk.comp_off..blk.comp_off + blk.comp_len];
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut(
                            out_ptr.ptr().add(blk.uncomp_off),
                            blk.uncomp_len,
                        )
                    };
                    if inf.decompress_member(src, dst) != Some(blk.uncomp_len) {
                        ok_flag.store(false, Ordering::Relaxed);
                        return;
                    }
                }
            });
            if ok_flag.load(Ordering::Relaxed) {
                return Some(out);
            }
        }

        let mut inf = GzipInflater::new()?;
        let mut out = Vec::with_capacity(comp.len().saturating_mul(3).max(65536));
        let mut scratch = vec![0u8; 256 * 1024];
        let mut in_pos = 0usize;

        while in_pos < comp.len() {
            while in_pos < comp.len() && matches!(comp[in_pos], 0 | b'\n' | b'\r' | b' ' | b'\t') {
                in_pos += 1;
            }
            if in_pos >= comp.len() {
                break;
            }
            if !inf.reset() {
                return None;
            }
            loop {
                let chunk_in = (comp.len() - in_pos).min(u32::MAX as usize);
                inf.strm.next_in = unsafe { comp.as_ptr().add(in_pos) };
                inf.strm.avail_in = chunk_in as c_uint;
                inf.strm.next_out = scratch.as_mut_ptr();
                inf.strm.avail_out = scratch.len() as c_uint;

                let rc = unsafe { inflate(&mut inf.strm, Z_NO_FLUSH) };
                let consumed = chunk_in - (inf.strm.avail_in as usize);
                let produced = scratch.len() - (inf.strm.avail_out as usize);
                in_pos += consumed;
                if produced > 0 {
                    out.extend_from_slice(&scratch[..produced]);
                }
                if rc == Z_STREAM_END {
                    break;
                }
                if rc != Z_OK || (consumed == 0 && produced == 0) {
                    return None;
                }
            }
        }
        Some(out)
    }
}

#[cfg(not(unix))]
mod libz {
    pub(super) fn decompress_gzip_bytes_all(comp: &[u8]) -> Option<Vec<u8>> {
        if comp.len() >= 2 && comp[0] == 0x1f && comp[1] == 0x8b {
            None
        } else {
            Some(comp.to_vec())
        }
    }
}

pub(super) fn read_file_raw_or_compressed(path_bytes: &[u8]) -> Option<Vec<u8>> {
    let path_str = core::str::from_utf8(path_bytes).ok()?;
    let mut file = File::open(path_str).ok()?;
    let mut raw = Vec::new();
    file.read_to_end(&mut raw).ok()?;
    if raw.starts_with(&ZSTD_MAGIC) {
        decompress_bytes_all(&raw)
    } else {
        libz::decompress_gzip_bytes_all(&raw)
    }
}
