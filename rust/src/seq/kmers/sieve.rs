//! Early-exit sequence-to-BloomFilter sieving kernels delegating directly to the canonical
//! `seeds`, `strobes`, and `tables` visitors with zero duplicated extraction loops.

use core::ops::ControlFlow;

use simd_minimizers::packed_seq::PackedSeqVec;

use crate::hash::bloom_contains_one;
use crate::seq::kmers::seeds::{
    RingDeque, try_for_each_closed_syncmer_seq, try_for_each_minimizer_seq,
};
use crate::seq::kmers::strobes::try_for_each_randstrobe_seq;
use crate::seq::kmers::tables::{KmerTables, try_for_each_seed_kmer};

pub const SIEVE_DENSE: u8 = 0;
pub const SIEVE_MINIMIZER: u8 = 1;
pub const SIEVE_SYNCMER: u8 = 2;
pub const SIEVE_RANDSTROBE: u8 = 3;

/// Reusable per-worker scratch buffers for zero-allocation seeded Bloom sieving.
pub struct SieveScratch {
    deque: RingDeque,
    packed_buf: PackedSeqVec,
    pos_buf: Vec<u32>,
    s_ring: Vec<u64>,
    sync_h: Vec<u64>,
    sync_p: Vec<u32>,
    sync_st: Vec<i8>,
    partner_mixed: Vec<u64>,
}

impl SieveScratch {
    #[inline]
    pub fn with_window(w: usize) -> Self {
        Self {
            deque: RingDeque::with_window(w.max(1)),
            packed_buf: PackedSeqVec::default(),
            pos_buf: Vec::new(),
            s_ring: Vec::new(),
            sync_h: Vec::new(),
            sync_p: Vec::new(),
            sync_st: Vec::new(),
            partner_mixed: Vec::new(),
        }
    }
}

/// Configured sequence-to-BloomFilter probing engine shared by FASTQ readers.
pub enum SieveSeeder {
    DenseSeq {
        k: usize,
        seed_lut: [u64; 256],
        comp_lut: Option<[u64; 256]>,
    },
    Minimizer {
        tables: KmerTables,
        w: usize,
    },
    Syncmer {
        s_tab: KmerTables,
        k_tab: KmerTables,
    },
    Randstrobe {
        s_tab: KmerTables,
        k_tab: KmerTables,
        w_min: usize,
        w_max: usize,
    },
}

impl SieveSeeder {
    #[inline]
    pub fn new_scratch(&self) -> SieveScratch {
        match self {
            Self::DenseSeq { .. } => SieveScratch::with_window(1),
            Self::Minimizer { w, .. } => SieveScratch::with_window(*w),
            Self::Syncmer { s_tab, k_tab } | Self::Randstrobe { s_tab, k_tab, .. } => {
                SieveScratch::with_window(k_tab.k.saturating_sub(s_tab.k) + 1)
            }
        }
    }

    #[inline]
    pub fn matches(
        &self,
        seq: &[u8],
        bloom_row: &[u64],
        n_blocks: usize,
        num_hashes: usize,
        min_hits: usize,
        scratch: &mut SieveScratch,
    ) -> bool {
        if min_hits == 0 {
            return true;
        }
        if n_blocks == 0 || num_hashes == 0 || bloom_row.len() < n_blocks * 8 {
            return false;
        }
        let min_len = match self {
            Self::DenseSeq { k, .. } => {
                if *k == 0 {
                    return false;
                }
                k.saturating_add(min_hits - 1)
            }
            Self::Minimizer { tables, .. } => {
                if tables.k == 0 {
                    return false;
                }
                tables.k.saturating_add(min_hits - 1)
            }
            Self::Syncmer { s_tab, k_tab } => {
                if k_tab.k == 0 || s_tab.k == 0 || s_tab.k >= k_tab.k {
                    return false;
                }
                k_tab.k.saturating_add(min_hits - 1)
            }
            Self::Randstrobe {
                s_tab,
                k_tab,
                w_min,
                w_max,
            } => {
                if k_tab.k == 0
                    || s_tab.k == 0
                    || s_tab.k >= k_tab.k
                    || *w_min == 0
                    || *w_max < *w_min
                {
                    return false;
                }
                k_tab.k.saturating_add(*w_min).saturating_add(min_hits - 1)
            }
        };
        if seq.len() < min_len {
            return false;
        }
        let mut hits = 0usize;
        let mut probe = |h: u64| -> ControlFlow<()> {
            if bloom_contains_one(bloom_row, h, n_blocks, num_hashes) {
                hits += 1;
                if hits >= min_hits {
                    return ControlFlow::Break(());
                }
            }
            ControlFlow::Continue(())
        };

        let flow = match self {
            Self::DenseSeq {
                k,
                seed_lut,
                comp_lut,
            } => {
                let n = seq.len();
                if *k == 0 || n < *k || (n - *k + 1) < min_hits {
                    return false;
                }
                let res = try_for_each_seed_kmer(
                    seq,
                    *k,
                    seed_lut,
                    comp_lut.as_ref(),
                    |j, h_out, is_reset| {
                        if is_reset {
                            return if hits + n.saturating_sub(j + *k) < min_hits {
                                ControlFlow::Break(false)
                            } else {
                                ControlFlow::Continue(())
                            };
                        }
                        if bloom_contains_one(bloom_row, h_out, n_blocks, num_hashes) {
                            hits += 1;
                            if hits >= min_hits {
                                return ControlFlow::Break(true);
                            }
                        }
                        if hits + (n - 1 - j) < min_hits {
                            return ControlFlow::Break(false);
                        }
                        ControlFlow::Continue(())
                    },
                );
                return matches!(res, ControlFlow::Break(true));
            }
            Self::Minimizer { tables, w } => try_for_each_minimizer_seq(
                seq,
                tables,
                *w,
                &mut scratch.deque,
                &mut scratch.packed_buf,
                &mut scratch.pos_buf,
                |h, _, _| probe(h),
            ),
            Self::Syncmer { s_tab, k_tab } => try_for_each_closed_syncmer_seq(
                seq,
                s_tab,
                k_tab,
                &mut scratch.deque,
                &mut scratch.s_ring,
                &mut scratch.packed_buf,
                &mut scratch.pos_buf,
                |h, _, _| probe(h),
            ),
            Self::Randstrobe {
                s_tab,
                k_tab,
                w_min,
                w_max,
            } => try_for_each_randstrobe_seq(
                seq,
                s_tab,
                k_tab,
                *w_min,
                *w_max,
                &mut scratch.deque,
                &mut scratch.s_ring,
                &mut scratch.packed_buf,
                &mut scratch.pos_buf,
                &mut scratch.sync_h,
                &mut scratch.sync_p,
                &mut scratch.sync_st,
                &mut scratch.partner_mixed,
                |h, _| probe(h),
            ),
        };
        flow.is_break()
    }
}
