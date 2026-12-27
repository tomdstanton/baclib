//! Parallel randstrobe pairing (`bl_extract_randstrobes`) and early-exit visitor (`try_for_each_randstrobe_seq`).

use core::ops::ControlFlow;

use simd_minimizers::packed_seq::PackedSeqVec;

use crate::seq::kmers::seeds::{
    BlSeedsResult, RingDeque, SeedBlock, assemble_seeds_tiles, extract_closed_syncmers_seq,
    kmer_base_tiles,
};
use crate::seq::kmers::tables::{KmerTables, mix_int};
use crate::soa::buf::BlSeqsView;
use crate::soa::pool::parallel_map;

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn try_for_each_randstrobe_seq<F>(
    seq: &[u8],
    s_tab: &KmerTables,
    k_tab: &KmerTables,
    w_min: usize,
    w_max: usize,
    deque: &mut RingDeque,
    s_ring: &mut Vec<u64>,
    packed_buf: &mut PackedSeqVec,
    pos_buf: &mut Vec<u32>,
    sync_h: &mut Vec<u64>,
    sync_p: &mut Vec<u32>,
    sync_st: &mut Vec<i8>,
    partner_mixed: &mut Vec<u64>,
    mut on_strobe: F,
) -> ControlFlow<()>
where
    F: FnMut(u64, u32) -> ControlFlow<()>,
{
    if w_min == 0 || w_max < w_min {
        return ControlFlow::Continue(());
    }
    sync_h.clear();
    sync_p.clear();
    sync_st.clear();
    let n_sync = extract_closed_syncmers_seq(
        seq, s_tab, k_tab, deque, s_ring, packed_buf, pos_buf, sync_h, sync_p, sync_st,
    );
    if n_sync <= w_min {
        return ControlFlow::Continue(());
    }
    let hk = k_tab.hasher_kind;
    partner_mixed.resize(n_sync, 0);
    for (pm, &sh) in partner_mixed[w_min..n_sync]
        .iter_mut()
        .zip(sync_h[w_min..n_sync].iter())
    {
        *pm = mix_int(sh, hk);
    }
    for st_i in 0..(n_sync - w_min) {
        let h1 = sync_h[st_i];
        let j_end = (st_i + w_max + 1).min(n_sync);
        let mut min_rh = u64::MAX;
        let mut found = false;
        for &pm in &partner_mixed[(st_i + w_min)..j_end] {
            let comb = mix_int(h1 ^ pm, hk);
            if comb < min_rh || !found {
                min_rh = comb;
                found = true;
            }
        }
        if found {
            on_strobe(min_rh, sync_p[st_i])?;
        }
    }
    ControlFlow::Continue(())
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_extract_randstrobes(
    seqs: BlSeqsView,
    k: usize,
    s: usize,
    w_min: usize,
    w_max: usize,
    hasher_kind: u8,
    n_syms: u8,
    bits_per_char: u8,
    lut_ptr: *const u8,
    seed_lut_ptr: *const u64,
    out: *mut BlSeedsResult,
) {
    if out.is_null() {
        return;
    }
    let n_seqs = seqs.n_seqs;
    if n_seqs == 0 || k == 0 || s == 0 || s >= k || w_min == 0 || w_max < w_min {
        unsafe { *out = BlSeedsResult::empty(n_seqs) };
        return;
    }
    let make_tab = |len| unsafe {
        KmerTables::from_ptrs(
            hasher_kind,
            false,
            len,
            n_syms,
            bits_per_char,
            lut_ptr,
            core::ptr::null(),
            seed_lut_ptr,
            core::ptr::null(),
        )
    };
    let s_tab = make_tab(s);
    let k_tab = make_tab(k);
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
        let mut pos_buf = Vec::new();
        let mut sync_h = Vec::new();
        let mut sync_p = Vec::new();
        let mut sync_st = Vec::new();
        let mut partner_mixed = Vec::new();

        for i in s_idx..e_idx {
            let seq = unsafe { seqs.seq_slice(i) };
            let before = blk.hashes.len();
            let _ = try_for_each_randstrobe_seq(
                seq,
                &s_tab,
                &k_tab,
                w_min,
                w_max,
                &mut deque,
                &mut s_ring,
                &mut packed_buf,
                &mut pos_buf,
                &mut sync_h,
                &mut sync_p,
                &mut sync_st,
                &mut partner_mixed,
                |h, p| {
                    blk.hashes.push(h);
                    blk.positions.push(p);
                    blk.strands.push(1i8);
                    ControlFlow::Continue(())
                },
            );
            tile_lens.push((blk.hashes.len() - before) as i32);
        }
        (blk, tile_lens)
    });

    unsafe { *out = assemble_seeds_tiles(tile_results, n_seqs) };
}
