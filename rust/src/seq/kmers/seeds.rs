//! Parallel 1-pass strand-aware minimizer and closed-syncmer seed extractors (`bl_extract_minimizers`, `bl_extract_syncmers`).

use core::ops::ControlFlow;

use simd_minimizers::packed_seq::{PackedSeqVec, SeqVec};

use crate::hash::index::{srol, srol1, sror1};
use crate::soa::buf::{BlBuf, BlSeqsView, alloc_vec_with};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map};

pub use crate::seq::kmers::tables::*;

#[repr(C)]
pub struct BlSeedsResult {
    pub n_seqs: usize,
    pub total_seeds: usize,
    pub hashes: BlBuf,
    pub positions: BlBuf,
    pub strands: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlSeedsResult {
    #[inline]
    pub fn empty(n_seqs: usize) -> Self {
        Self {
            n_seqs,
            total_seeds: 0,
            hashes: BlBuf::empty::<u64>(),
            positions: BlBuf::empty::<u32>(),
            strands: BlBuf::empty::<i8>(),
            offsets: BlBuf::from_vec(vec![0i32; n_seqs]),
            lengths: BlBuf::from_vec(vec![0i32; n_seqs]),
        }
    }
}

#[derive(Copy, Clone, Default)]
pub(crate) struct MinEntry {
    pub(crate) hash: u64,
    pub(crate) pos: u32,
    pub(crate) strand: i8,
}

pub(crate) struct RingDeque {
    buf: Vec<MinEntry>,
    mask: usize,
    head: usize,
    tail: usize,
}

impl RingDeque {
    pub(crate) fn with_window(w: usize) -> Self {
        let cap = (w.saturating_add(2)).next_power_of_two().max(4);
        Self {
            buf: vec![MinEntry::default(); cap],
            mask: cap - 1,
            head: 0,
            tail: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.head = 0;
        self.tail = 0;
    }

    #[inline(always)]
    pub(crate) fn push_minimizer(
        &mut self,
        hash: u64,
        pos: u32,
        strand: i8,
        w: u32,
        canonical: bool,
    ) {
        while self.head != self.tail {
            let front = unsafe { *self.buf.get_unchecked(self.head & self.mask) };
            if front.pos.wrapping_add(w) <= pos {
                self.head = self.head.wrapping_add(1);
            } else {
                break;
            }
        }
        while self.head != self.tail {
            let back = unsafe {
                *self
                    .buf
                    .get_unchecked(self.tail.wrapping_sub(1) & self.mask)
            };
            // Preserve earlier position on ties, breaking canonical reverse-strand ties symmetrically.
            if back.hash > hash || (canonical && back.hash == hash && back.strand < 0 && strand < 0)
            {
                self.tail = self.tail.wrapping_sub(1);
            } else {
                break;
            }
        }
        let slot = self.tail & self.mask;
        unsafe {
            *self.buf.get_unchecked_mut(slot) = MinEntry { hash, pos, strand };
        }
        self.tail = self.tail.wrapping_add(1);
    }

    #[inline(always)]
    pub(crate) fn front(&self) -> MinEntry {
        unsafe { *self.buf.get_unchecked(self.head & self.mask) }
    }
}

#[derive(Default)]
pub(super) struct SeedBlock {
    pub(super) hashes: Vec<u64>,
    pub(super) positions: Vec<u32>,
    pub(super) strands: Vec<i8>,
}

impl SeedBlock {
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self {
            hashes: Vec::with_capacity(cap),
            positions: Vec::with_capacity(cap),
            strands: Vec::with_capacity(cap),
        }
    }
}

pub(super) fn stitch_slices_parallel<B: Sync, T: Copy + Send + Sync>(
    blocks: &[B],
    block_offs: &[usize],
    total: usize,
    slice_fn: impl Fn(&B) -> &[T] + Sync,
) -> Vec<T> {
    unsafe {
        alloc_vec_with::<T>(total, |raw_p| {
            let dst_ptr = SendMutPtr(raw_p);
            parallel_for(blocks.len(), 1, |bs, be| {
                for bi in bs..be {
                    let sl = slice_fn(&blocks[bi]);
                    if !sl.is_empty() {
                        core::ptr::copy_nonoverlapping(
                            sl.as_ptr(),
                            dst_ptr.ptr().add(block_offs[bi]),
                            sl.len(),
                        );
                    }
                }
            });
        })
    }
}

pub(super) fn assemble_seeds_tiles(
    tiles: Vec<(SeedBlock, Vec<i32>)>,
    n_seqs: usize,
) -> BlSeedsResult {
    if n_seqs == 0 {
        return BlSeedsResult::empty(0);
    }
    let mut blocks = Vec::with_capacity(tiles.len());
    let mut lengths = Vec::with_capacity(n_seqs);
    let mut offsets = Vec::with_capacity(n_seqs);
    let mut block_offs = Vec::with_capacity(tiles.len());
    let mut acc = 0usize;

    for (blk, tile_lens) in tiles {
        block_offs.push(acc);
        for ln in tile_lens {
            offsets.push(acc as i32);
            acc += ln.max(0) as usize;
            lengths.push(ln);
        }
        blocks.push(blk);
    }

    if acc == 0 {
        return BlSeedsResult {
            n_seqs,
            total_seeds: 0,
            hashes: BlBuf::empty::<u64>(),
            positions: BlBuf::empty::<u32>(),
            strands: BlBuf::empty::<i8>(),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        };
    }
    if blocks.len() == 1 {
        let b0 = blocks.into_iter().next().unwrap();
        return BlSeedsResult {
            n_seqs,
            total_seeds: acc,
            hashes: BlBuf::from_vec(b0.hashes),
            positions: BlBuf::from_vec(b0.positions),
            strands: BlBuf::from_vec(b0.strands),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        };
    }

    let all_h = stitch_slices_parallel(&blocks, &block_offs, acc, |b| &b.hashes);
    let all_p = stitch_slices_parallel(&blocks, &block_offs, acc, |b| &b.positions);
    let all_s = stitch_slices_parallel(&blocks, &block_offs, acc, |b| &b.strands);

    BlSeedsResult {
        n_seqs,
        total_seeds: acc,
        hashes: BlBuf::from_vec(all_h),
        positions: BlBuf::from_vec(all_p),
        strands: BlBuf::from_vec(all_s),
        offsets: BlBuf::from_vec(offsets),
        lengths: BlBuf::from_vec(lengths),
    }
}

#[inline]
fn try_for_each_simd_minimizer_seq<F>(
    seq: &[u8],
    tables: &KmerTables,
    w_eff: usize,
    packed_buf: &mut PackedSeqVec,
    pos_buf: &mut Vec<u32>,
    on_seed: &mut F,
) -> ControlFlow<()>
where
    F: FnMut(u64, u32, i8) -> ControlFlow<()>,
{
    let k = tables.k;
    let win_bp = k + w_eff - 1;
    let mut i = 0usize;
    let n = seq.len();

    while i < n {
        if tables.seed_lut[seq[i] as usize] == 0 {
            i += 1;
            continue;
        }
        let span_s = i;
        i += 1;
        while i < n && tables.seed_lut[seq[i] as usize] != 0 {
            i += 1;
        }
        let span_e = i;
        let span_len = span_e - span_s;
        if span_len >= win_bp {
            let span = &seq[span_s..span_e];
            packed_buf.clear();
            packed_buf.push_ascii(span);
            pos_buf.clear();
            if tables.canonical {
                simd_minimizers::canonical_minimizers(k, w_eff).run(packed_buf.as_slice(), pos_buf);
            } else {
                simd_minimizers::minimizers(k, w_eff).run(packed_buf.as_slice(), pos_buf);
            }
            pos_buf.sort_unstable();
            pos_buf.dedup();
            let base_p = span_s as u32;
            for &rel_p in pos_buf.iter() {
                let (h, st) = tables.eval_nthash_at(span, rel_p as usize);
                on_seed(h, base_p + rel_p, st)?;
            }
        } else if span_len >= k {
            let span = &seq[span_s..span_e];
            let mut best_h = u64::MAX;
            let mut best_p = 0u32;
            let mut best_st = 0i8;
            let mut any = false;
            for rel in 0..=(span.len() - k) {
                let (h, st) = tables.eval_nthash_at(span, rel);
                if !any || h < best_h || (tables.canonical && h == best_h && best_st < 0 && st < 0)
                {
                    best_h = h;
                    best_p = (span_s + rel) as u32;
                    best_st = st;
                    any = true;
                }
            }
            if any {
                on_seed(best_h, best_p, best_st)?;
            }
        }
    }
    ControlFlow::Continue(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn try_for_each_minimizer_seq<F>(
    seq: &[u8],
    tables: &KmerTables,
    w_eff: usize,
    deque: &mut RingDeque,
    packed_buf: &mut PackedSeqVec,
    pos_buf: &mut Vec<u32>,
    mut on_seed: F,
) -> ControlFlow<()>
where
    F: FnMut(u64, u32, i8) -> ControlFlow<()>,
{
    let k = tables.k;
    if seq.len() < k || k == 0 {
        return ControlFlow::Continue(());
    }
    let use_simd_dna = tables.is_default_dna_nthash
        && k <= 32
        && w_eff >= 2
        && (!tables.canonical || (k + w_eff - 1) % 2 == 1);
    if w_eff <= 1 {
        return tables.try_for_each_kmer(seq, |pos, h, st, is_reset| {
            if is_reset {
                ControlFlow::Continue(())
            } else {
                on_seed(h, pos, st)
            }
        });
    }
    if use_simd_dna {
        return try_for_each_simd_minimizer_seq(
            seq,
            tables,
            w_eff,
            packed_buf,
            pos_buf,
            &mut on_seed,
        );
    }
    deque.clear();
    let mut kmer_cnt = 0usize;
    let mut last_emitted = u32::MAX;
    let w_u32 = w_eff as u32;
    let canonical = tables.canonical;
    tables.try_for_each_kmer(seq, |pos, h, st, is_reset| {
        if is_reset {
            if kmer_cnt > 0 && kmer_cnt < w_eff {
                let f = deque.front();
                kmer_cnt = 0;
                last_emitted = u32::MAX;
                deque.clear();
                return on_seed(f.hash, f.pos, f.strand);
            }
            kmer_cnt = 0;
            last_emitted = u32::MAX;
            deque.clear();
        } else {
            deque.push_minimizer(h, pos, st, w_u32, canonical);
            kmer_cnt += 1;
            if kmer_cnt >= w_eff {
                let f = deque.front();
                if f.pos != last_emitted {
                    last_emitted = f.pos;
                    return on_seed(f.hash, f.pos, f.strand);
                }
            }
        }
        ControlFlow::Continue(())
    })?;
    if kmer_cnt > 0 && kmer_cnt < w_eff {
        let f = deque.front();
        on_seed(f.hash, f.pos, f.strand)?;
    }
    ControlFlow::Continue(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn extract_minimizers_seq(
    seq: &[u8],
    tables: &KmerTables,
    w_eff: usize,
    deque: &mut RingDeque,
    packed_buf: &mut PackedSeqVec,
    pos_buf: &mut Vec<u32>,
    out_h: &mut Vec<u64>,
    out_p: &mut Vec<u32>,
    out_st: &mut Vec<i8>,
) -> usize {
    let before = out_h.len();
    let _ = try_for_each_minimizer_seq(
        seq,
        tables,
        w_eff,
        deque,
        packed_buf,
        pos_buf,
        |h, p, st| {
            out_h.push(h);
            out_p.push(p);
            out_st.push(st);
            ControlFlow::Continue(())
        },
    );
    out_h.len() - before
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn try_for_each_closed_syncmer_seq<F>(
    seq: &[u8],
    s_tab: &KmerTables,
    k_tab: &KmerTables,
    deque: &mut RingDeque,
    s_ring: &mut Vec<u64>,
    packed_buf: &mut PackedSeqVec,
    pos_buf: &mut Vec<u32>,
    mut on_seed: F,
) -> ControlFlow<()>
where
    F: FnMut(u64, u32, i8) -> ControlFlow<()>,
{
    let k = k_tab.k;
    let s = s_tab.k;
    if seq.len() < k || s == 0 || s >= k {
        return ControlFlow::Continue(());
    }

    if !k_tab.canonical && k_tab.is_default_dna_nthash && s_tab.is_default_dna_nthash && k <= 32 {
        let w_sync = k - s + 1;
        let mut i = 0usize;
        let n = seq.len();
        while i < n {
            if k_tab.seed_lut[seq[i] as usize] == 0 {
                i += 1;
                continue;
            }
            let span_s = i;
            i += 1;
            while i < n && k_tab.seed_lut[seq[i] as usize] != 0 {
                i += 1;
            }
            let span_e = i;
            if span_e - span_s >= k {
                let span = &seq[span_s..span_e];
                packed_buf.clear();
                packed_buf.push_ascii(span);
                pos_buf.clear();
                simd_minimizers::closed_syncmers(s, w_sync).run(packed_buf.as_slice(), pos_buf);
                pos_buf.sort_unstable();
                pos_buf.dedup();
                let base_p = span_s as u32;
                for &rel_p in pos_buf.iter() {
                    let (h, _) = k_tab.eval_nthash_at(span, rel_p as usize);
                    on_seed(h, base_p + rel_p, 1i8)?;
                }
            }
        }
        return ControlFlow::Continue(());
    }

    let m_usize = k - s + 1;
    let m = m_usize as u32;
    if k_tab.canonical && s_ring.len() < m_usize {
        s_ring.resize(m_usize, 0);
    }
    deque.clear();
    let mut s_step = 0usize;

    if k_tab.hasher_kind == HASHER_SEQ {
        let mut s_fwd = 0u64;
        let mut s_rev = 0u64;
        let mut s_valid = 0usize;
        let mut k_fwd = 0u64;
        let mut k_rev = 0u64;
        let mut k_valid = 0usize;

        if k_tab.canonical {
            for j in 0..seq.len() {
                let b_in = unsafe { *seq.get_unchecked(j) } as usize;
                let seed_in = k_tab.seed_lut[b_in];
                if seed_in == 0 {
                    s_fwd = 0;
                    s_rev = 0;
                    s_valid = 0;
                    k_fwd = 0;
                    k_rev = 0;
                    k_valid = 0;
                    s_step = 0;
                    deque.clear();
                    continue;
                }
                if s_valid < s {
                    s_fwd = srol1(s_fwd) ^ seed_in;
                    s_rev ^= srol(s_tab.comp_seed_lut[b_in], s_valid);
                    s_valid += 1;
                } else {
                    let bs_out = unsafe { *seq.get_unchecked(j - s) } as usize;
                    s_fwd = srol1(s_fwd) ^ s_tab.seed_srol_k[bs_out] ^ seed_in;
                    s_rev = sror1(s_rev ^ s_tab.comp_seed_lut[bs_out]) ^ s_tab.comp_srol_km1[b_in];
                }
                if k_valid < k {
                    k_fwd = srol1(k_fwd) ^ seed_in;
                    k_rev ^= srol(k_tab.comp_seed_lut[b_in], k_valid);
                    k_valid += 1;
                } else {
                    let bk_out = unsafe { *seq.get_unchecked(j - k) } as usize;
                    k_fwd = srol1(k_fwd) ^ k_tab.seed_srol_k[bk_out] ^ seed_in;
                    k_rev = sror1(k_rev ^ k_tab.comp_seed_lut[bk_out]) ^ k_tab.comp_srol_km1[b_in];
                }
                if s_valid >= s {
                    let s_pos = (j + 1 - s) as u32;
                    let s_h = s_fwd.wrapping_add(s_rev);
                    s_ring[s_step % m_usize] = s_h;
                    s_step += 1;
                    deque.push_minimizer(s_h, s_pos, 1, m, false);
                    if k_valid >= k {
                        let min_h = deque.front().hash;
                        let first_h = s_ring[(s_step - m_usize) % m_usize];
                        if first_h == min_h || s_h == min_h {
                            let st = if k_fwd < k_rev {
                                1i8
                            } else if k_rev < k_fwd {
                                -1i8
                            } else {
                                0i8
                            };
                            on_seed(k_fwd.wrapping_add(k_rev), (j + 1 - k) as u32, st)?;
                        }
                    }
                }
            }
        } else {
            for j in 0..seq.len() {
                let b_in = unsafe { *seq.get_unchecked(j) } as usize;
                let seed_in = k_tab.seed_lut[b_in];
                if seed_in == 0 {
                    s_fwd = 0;
                    s_valid = 0;
                    k_fwd = 0;
                    k_valid = 0;
                    deque.clear();
                    continue;
                }
                if s_valid < s {
                    s_fwd = srol1(s_fwd) ^ seed_in;
                    s_valid += 1;
                } else {
                    let bs_out = unsafe { *seq.get_unchecked(j - s) } as usize;
                    s_fwd = srol1(s_fwd) ^ s_tab.seed_srol_k[bs_out] ^ seed_in;
                }
                if k_valid < k {
                    k_fwd = srol1(k_fwd) ^ seed_in;
                    k_valid += 1;
                } else {
                    let bk_out = unsafe { *seq.get_unchecked(j - k) } as usize;
                    k_fwd = srol1(k_fwd) ^ k_tab.seed_srol_k[bk_out] ^ seed_in;
                }
                if s_valid >= s {
                    let s_pos = (j + 1 - s) as u32;
                    deque.push_minimizer(s_fwd, s_pos, 1, m, false);
                    if k_valid >= k {
                        let k_pos = (j + 1 - k) as u32;
                        let min_s_pos = deque.front().pos;
                        if min_s_pos == k_pos || min_s_pos == s_pos {
                            on_seed(k_fwd, k_pos, 1i8)?;
                        }
                    }
                }
            }
        }
    } else {
        let mut s_fwd = 0u64;
        let mut s_rev = 0u64;
        let mut s_valid = 0usize;
        let mut k_fwd = 0u64;
        let mut k_rev = 0u64;
        let mut k_valid = 0usize;
        let bpc = k_tab.bpc;
        let s_mask = s_tab.mask;
        let k_mask = k_tab.mask;
        let s_rev_shift = s_tab.rev_shift;
        let k_rev_shift = k_tab.rev_shift;
        let n_syms = k_tab.n_syms;
        let hk = k_tab.hasher_kind;

        if k_tab.canonical {
            for (j, &b_u8) in seq.iter().enumerate() {
                let b = b_u8 as usize;
                let val = k_tab.lut[b];
                if val >= n_syms {
                    s_fwd = 0;
                    s_rev = 0;
                    s_valid = 0;
                    k_fwd = 0;
                    k_rev = 0;
                    k_valid = 0;
                    s_step = 0;
                    deque.clear();
                    continue;
                }
                let comp = u64::from(k_tab.comp_lut[b]);
                s_fwd = ((s_fwd << bpc) & s_mask) | u64::from(val);
                s_rev = (s_rev >> bpc) | (comp << s_rev_shift);
                if s_valid < s {
                    s_valid += 1;
                }
                k_fwd = ((k_fwd << bpc) & k_mask) | u64::from(val);
                k_rev = (k_rev >> bpc) | (comp << k_rev_shift);
                if k_valid < k {
                    k_valid += 1;
                }
                if s_valid >= s {
                    let s_pos = (j + 1 - s) as u32;
                    let s_h = mix_int(s_fwd.min(s_rev), hk);
                    s_ring[s_step % m_usize] = s_h;
                    s_step += 1;
                    deque.push_minimizer(s_h, s_pos, 1, m, false);
                    if k_valid >= k {
                        let min_h = deque.front().hash;
                        let first_h = s_ring[(s_step - m_usize) % m_usize];
                        if first_h == min_h || s_h == min_h {
                            let (raw_k, st) = if k_fwd < k_rev {
                                (k_fwd, 1i8)
                            } else if k_rev < k_fwd {
                                (k_rev, -1i8)
                            } else {
                                (k_fwd, 0i8)
                            };
                            on_seed(mix_int(raw_k, hk), (j + 1 - k) as u32, st)?;
                        }
                    }
                }
            }
        } else {
            for (j, &b_u8) in seq.iter().enumerate() {
                let val = k_tab.lut[b_u8 as usize];
                if val >= n_syms {
                    s_fwd = 0;
                    s_valid = 0;
                    k_fwd = 0;
                    k_valid = 0;
                    deque.clear();
                    continue;
                }
                s_fwd = ((s_fwd << bpc) & s_mask) | u64::from(val);
                if s_valid < s {
                    s_valid += 1;
                }
                k_fwd = ((k_fwd << bpc) & k_mask) | u64::from(val);
                if k_valid < k {
                    k_valid += 1;
                }
                if s_valid >= s {
                    let s_pos = (j + 1 - s) as u32;
                    deque.push_minimizer(mix_int(s_fwd, hk), s_pos, 1, m, false);
                    if k_valid >= k {
                        let k_pos = (j + 1 - k) as u32;
                        let min_s_pos = deque.front().pos;
                        if min_s_pos == k_pos || min_s_pos == s_pos {
                            on_seed(mix_int(k_fwd, hk), k_pos, 1i8)?;
                        }
                    }
                }
            }
        }
    }

    ControlFlow::Continue(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn extract_closed_syncmers_seq(
    seq: &[u8],
    s_tab: &KmerTables,
    k_tab: &KmerTables,
    deque: &mut RingDeque,
    s_ring: &mut Vec<u64>,
    packed_buf: &mut PackedSeqVec,
    pos_buf: &mut Vec<u32>,
    out_h: &mut Vec<u64>,
    out_p: &mut Vec<u32>,
    out_st: &mut Vec<i8>,
) -> usize {
    let start_len = out_h.len();
    let _ = try_for_each_closed_syncmer_seq(
        seq,
        s_tab,
        k_tab,
        deque,
        s_ring,
        packed_buf,
        pos_buf,
        |h, p, st| {
            out_h.push(h);
            out_p.push(p);
            out_st.push(st);
            ControlFlow::Continue(())
        },
    );
    out_h.len() - start_len
}

#[inline]
pub(super) fn kmer_base_tiles(seqs: &BlSeqsView) -> Vec<(usize, usize)> {
    if seqs.seqs_len >= 16_384 {
        unsafe { seqs.base_tiles(8_192) }
    } else {
        vec![(0, seqs.n_seqs)]
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_extract_minimizers(
    seqs: BlSeqsView,
    k: usize,
    w: usize,
    canonical_flag: u8,
    hasher_kind: u8,
    n_syms: u8,
    bits_per_char: u8,
    lut_ptr: *const u8,
    comp_lut_ptr: *const u8,
    seed_lut_ptr: *const u64,
    comp_seed_lut_ptr: *const u64,
    out: *mut BlSeedsResult,
) {
    if out.is_null() {
        return;
    }
    let n_seqs = seqs.n_seqs;
    if n_seqs == 0 || k == 0 {
        unsafe { *out = BlSeedsResult::empty(n_seqs) };
        return;
    }
    let w_eff = w.max(1);
    let tables = unsafe {
        KmerTables::from_ptrs(
            hasher_kind,
            canonical_flag != 0,
            k,
            n_syms,
            bits_per_char,
            lut_ptr,
            comp_lut_ptr,
            seed_lut_ptr,
            comp_seed_lut_ptr,
        )
    };
    let tiles = kmer_base_tiles(&seqs);
    let tile_results = parallel_map(tiles.len(), |ti| {
        let (s_idx, e_idx) = tiles[ti];
        let mut tot_bases = 0usize;
        for i in s_idx..e_idx {
            tot_bases += unsafe { seqs.seq_slice(i).len() };
        }
        let est = (tot_bases * 2) / (w_eff + 1) + 16;
        let mut blk = SeedBlock::with_capacity(est);
        let mut tile_lens = Vec::with_capacity(e_idx - s_idx);
        let mut deque = RingDeque::with_window(w_eff);
        let mut packed_buf = PackedSeqVec::default();
        let mut pos_buf: Vec<u32> = Vec::new();

        for i in s_idx..e_idx {
            let seq = unsafe { seqs.seq_slice(i) };
            let cnt = extract_minimizers_seq(
                seq,
                &tables,
                w_eff,
                &mut deque,
                &mut packed_buf,
                &mut pos_buf,
                &mut blk.hashes,
                &mut blk.positions,
                &mut blk.strands,
            );
            tile_lens.push(cnt as i32);
        }
        (blk, tile_lens)
    });

    unsafe { *out = assemble_seeds_tiles(tile_results, n_seqs) };
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_extract_syncmers(
    seqs: BlSeqsView,
    k: usize,
    s: usize,
    canonical_flag: u8,
    hasher_kind: u8,
    n_syms: u8,
    bits_per_char: u8,
    lut_ptr: *const u8,
    comp_lut_ptr: *const u8,
    seed_lut_ptr: *const u64,
    comp_seed_lut_ptr: *const u64,
    out: *mut BlSeedsResult,
) {
    if out.is_null() {
        return;
    }
    let n_seqs = seqs.n_seqs;
    if n_seqs == 0 || k == 0 || s == 0 || s >= k {
        unsafe { *out = BlSeedsResult::empty(n_seqs) };
        return;
    }
    let canonical = canonical_flag != 0;
    let s_tab = unsafe {
        KmerTables::from_ptrs(
            hasher_kind,
            canonical,
            s,
            n_syms,
            bits_per_char,
            lut_ptr,
            comp_lut_ptr,
            seed_lut_ptr,
            comp_seed_lut_ptr,
        )
    };
    let k_tab = unsafe {
        KmerTables::from_ptrs(
            hasher_kind,
            canonical,
            k,
            n_syms,
            bits_per_char,
            lut_ptr,
            comp_lut_ptr,
            seed_lut_ptr,
            comp_seed_lut_ptr,
        )
    };
    let m = k - s + 1;

    let tiles = kmer_base_tiles(&seqs);
    let tile_results = parallel_map(tiles.len(), |ti| {
        let (s_idx, e_idx) = tiles[ti];
        let mut tot_bases = 0usize;
        for i in s_idx..e_idx {
            tot_bases += unsafe { seqs.seq_slice(i).len() };
        }
        let est = (tot_bases * 2) / m.max(1) + 16;
        let mut blk = SeedBlock::with_capacity(est);
        let mut tile_lens = Vec::with_capacity(e_idx - s_idx);
        let mut deque = RingDeque::with_window(m);
        let mut s_ring = Vec::new();
        let mut packed_buf = PackedSeqVec::default();
        let mut pos_buf: Vec<u32> = Vec::new();

        for i in s_idx..e_idx {
            let seq = unsafe { seqs.seq_slice(i) };
            let cnt = extract_closed_syncmers_seq(
                seq,
                &s_tab,
                &k_tab,
                &mut deque,
                &mut s_ring,
                &mut packed_buf,
                &mut pos_buf,
                &mut blk.hashes,
                &mut blk.positions,
                &mut blk.strands,
            );
            tile_lens.push(cnt as i32);
        }
        (blk, tile_lens)
    });

    unsafe { *out = assemble_seeds_tiles(tile_results, n_seqs) };
}
