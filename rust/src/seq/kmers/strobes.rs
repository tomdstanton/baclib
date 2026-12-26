//! Parallel randstrobe pairing (`bl_extract_randstrobes`).

use crate::seq::kmers::seeds::{
    BlSeedsResult, RingDeque, SeedBlock, assemble_seeds_tiles, extract_closed_syncmers_seq,
    kmer_base_tiles,
};
use crate::seq::kmers::tables::{KmerTables, mix_int};
use crate::soa::buf::BlSeqsView;
use crate::soa::pool::parallel_map;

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
    let s_tab = unsafe {
        KmerTables::from_ptrs(
            hasher_kind,
            false,
            s,
            n_syms,
            bits_per_char,
            lut_ptr,
            core::ptr::null(),
            seed_lut_ptr,
            core::ptr::null(),
        )
    };
    let k_tab = unsafe {
        KmerTables::from_ptrs(
            hasher_kind,
            false,
            k,
            n_syms,
            bits_per_char,
            lut_ptr,
            core::ptr::null(),
            seed_lut_ptr,
            core::ptr::null(),
        )
    };
    let m = k - s + 1;
    let hk = i32::from(hasher_kind);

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
        let mut s_ring: Vec<u64> = Vec::new();
        let mut pos_buf: Vec<u32> = Vec::new();
        let mut sync_h: Vec<u64> = Vec::new();
        let mut sync_p: Vec<u32> = Vec::new();
        let mut sync_st: Vec<i8> = Vec::new();
        let mut partner_mixed: Vec<u64> = Vec::new();

        for i in s_idx..e_idx {
            let seq = unsafe { seqs.seq_slice(i) };
            sync_h.clear();
            sync_p.clear();
            sync_st.clear();
            let n_sync = extract_closed_syncmers_seq(
                seq,
                &s_tab,
                &k_tab,
                &mut deque,
                &mut s_ring,
                &mut pos_buf,
                &mut sync_h,
                &mut sync_p,
                &mut sync_st,
            );
            let mut emitted = 0usize;
            if n_sync > w_min {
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
                        blk.hashes.push(min_rh);
                        blk.positions.push(sync_p[st_i]);
                        blk.strands.push(1i8);
                        emitted += 1;
                    }
                }
            }
            tile_lens.push(emitted as i32);
        }
        (blk, tile_lens)
    });

    unsafe { *out = assemble_seeds_tiles(tile_results, n_seqs) };
}
