//! Branch-and-bound k-mer neighborhood seeder for position-specific profiles (`bl_profile_extract_seeds`).

use crate::hash::index::{srol, srol1};
use crate::seq::kmers::{BlSeedsResult, HASHER_SEQ, mix_int};
use crate::soa::buf::{BlBuf, BlRaggedView, slice_or_empty};
use crate::soa::pool::{num_threads, parallel_map_init};

#[derive(Copy, Clone)]
struct CandSeed {
    score: i32,
    hash: u64,
    strand: i8,
}

struct SeedHeap {
    items: Vec<CandSeed>,
    min_sc: i32,
    min_idx: usize,
}

impl SeedHeap {
    fn with_capacity(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            min_sc: i32::MIN,
            min_idx: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.items.clear();
        self.min_sc = i32::MIN;
        self.min_idx = 0;
    }

    #[inline]
    fn refresh_min(&mut self) {
        let mut mi = 0usize;
        let mut ms = self.items[0].score;
        for (idx, c) in self.items.iter().enumerate().skip(1) {
            if c.score < ms {
                ms = c.score;
                mi = idx;
            }
        }
        self.min_sc = ms;
        self.min_idx = mi;
    }

    #[inline]
    fn push_bounded(&mut self, cand: CandSeed, max_keep: usize) {
        if self.items.len() < max_keep {
            self.items.push(cand);
            if self.items.len() == max_keep {
                self.refresh_min();
            }
        } else if cand.score > self.min_sc {
            self.items[self.min_idx] = cand;
            self.refresh_min();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dfs_enumerate_window(
    depth: usize,
    k: usize,
    acc_score: i32,
    min_score: i32,
    win_sorted: &[(i32, usize)],
    n_syms: usize,
    suffix_max: &[i32],
    hasher_kind: u8,
    canonical: bool,
    bpc: u32,
    rev_shift: u32,
    comp_sym_idx: &[u8],
    sym_seeds: &[u64],
    comp_sym_seeds: &[u64],
    h_fwd: u64,
    h_rev: u64,
    max_keep: usize,
    heap: &mut SeedHeap,
) {
    if depth == k {
        let hk = i32::from(hasher_kind);
        let (hash, st) = if hk == HASHER_SEQ {
            if canonical {
                let st = if h_fwd < h_rev {
                    1i8
                } else if h_rev < h_fwd {
                    -1i8
                } else {
                    0i8
                };
                (h_fwd.wrapping_add(h_rev), st)
            } else {
                (h_fwd, 1i8)
            }
        } else if canonical {
            let (rk, st) = if h_fwd < h_rev {
                (h_fwd, 1i8)
            } else if h_rev < h_fwd {
                (h_rev, -1i8)
            } else {
                (h_fwd, 0i8)
            };
            (mix_int(rk, hk), st)
        } else {
            (mix_int(h_fwd, hk), 1i8)
        };

        heap.push_bounded(
            CandSeed {
                score: acc_score,
                hash,
                strand: st,
            },
            max_keep,
        );
        return;
    }

    let floor = if heap.items.len() >= max_keep {
        heap.min_sc.max(min_score)
    } else {
        min_score
    };
    let rem_max = suffix_max[depth + 1];
    let row = &win_sorted[depth * n_syms..(depth + 1) * n_syms];

    for &(sc, sym_i) in row {
        if acc_score + sc + rem_max < floor {
            break;
        }
        let (nf, nr) = if i32::from(hasher_kind) == HASHER_SEQ {
            let nf = srol1(h_fwd) ^ sym_seeds[sym_i];
            let nr = if canonical {
                h_rev ^ srol(comp_sym_seeds[sym_i], depth)
            } else {
                0
            };
            (nf, nr)
        } else {
            let nf = (h_fwd << bpc) | (sym_i as u64);
            let nr = if canonical {
                (h_rev >> bpc) | (u64::from(comp_sym_idx[sym_i]) << rev_shift)
            } else {
                0
            };
            (nf, nr)
        };
        dfs_enumerate_window(
            depth + 1,
            k,
            acc_score + sc,
            min_score,
            win_sorted,
            n_syms,
            suffix_max,
            hasher_kind,
            canonical,
            bpc,
            rev_shift,
            comp_sym_idx,
            sym_seeds,
            comp_sym_seeds,
            nf,
            nr,
            max_keep,
            heap,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_profile_extract_seeds(
    log_odds: BlRaggedView,
    n_syms: usize,
    score_scale: f64,
    k: usize,
    min_score: f64,
    max_kmer_per_pos: usize,
    hasher_kind: u8,
    canonical: u8,
    bits_per_char: u8,
    comp_sym_idx_ptr: *const u8,
    sym_seeds_ptr: *const u64,
    comp_sym_seeds_ptr: *const u64,
    sort_by_hash: u8,
    out: *mut BlSeedsResult,
) {
    if out.is_null() {
        return;
    }
    let n_profiles = log_odds.n_records;
    let total_len = log_odds.data_len;
    if n_profiles == 0
        || k == 0
        || n_syms == 0
        || max_kmer_per_pos == 0
        || log_odds.data.is_null()
        || log_odds.offsets.is_null()
        || log_odds.lengths.is_null()
    {
        unsafe {
            *out = BlSeedsResult {
                n_seqs: n_profiles,
                total_seeds: 0,
                hashes: BlBuf::empty::<u64>(),
                positions: BlBuf::empty::<u32>(),
                strands: BlBuf::empty::<i8>(),
                offsets: BlBuf::from_vec(vec![0i32; n_profiles]),
                lengths: BlBuf::from_vec(vec![0i32; n_profiles]),
            };
        }
        return;
    }
    let Some(total_lo_elems) = total_len.checked_mul(n_syms) else {
        unsafe {
            *out = BlSeedsResult {
                n_seqs: n_profiles,
                total_seeds: 0,
                hashes: BlBuf::empty::<u64>(),
                positions: BlBuf::empty::<u32>(),
                strands: BlBuf::empty::<i8>(),
                offsets: BlBuf::from_vec(vec![0i32; n_profiles]),
                lengths: BlBuf::from_vec(vec![0i32; n_profiles]),
            };
        }
        return;
    };
    let offsets = unsafe { log_odds.offsets_slice() };
    let lengths = unsafe { log_odds.lengths_slice() };
    let log_odds = unsafe { slice_or_empty(log_odds.data as *const f32, total_lo_elems) };
    let comp_sym_idx =
        unsafe { slice_or_empty(comp_sym_idx_ptr, if canonical != 0 { n_syms } else { 0 }) };
    let sym_seeds = unsafe {
        slice_or_empty(
            sym_seeds_ptr,
            if i32::from(hasher_kind) == HASHER_SEQ {
                n_syms
            } else {
                0
            },
        )
    };
    let comp_sym_seeds = unsafe {
        slice_or_empty(
            comp_sym_seeds_ptr,
            if i32::from(hasher_kind) == HASHER_SEQ && canonical != 0 {
                n_syms
            } else {
                0
            },
        )
    };

    let fp_scale = 256.0 * score_scale.max(1e-6);
    let min_sc_fp = (min_score * 256.0).round() as i32;
    let bpc = u32::from(bits_per_char);
    let rev_shift = bpc.saturating_mul(k.saturating_sub(1) as u32);
    let is_canon = canonical != 0
        && comp_sym_idx.len() == n_syms
        && (i32::from(hasher_kind) != HASHER_SEQ || comp_sym_seeds.len() == n_syms);
    if i32::from(hasher_kind) == HASHER_SEQ && sym_seeds.len() < n_syms {
        unsafe {
            *out = BlSeedsResult {
                n_seqs: n_profiles,
                total_seeds: 0,
                hashes: BlBuf::empty::<u64>(),
                positions: BlBuf::empty::<u32>(),
                strands: BlBuf::empty::<i8>(),
                offsets: BlBuf::from_vec(vec![0i32; n_profiles]),
                lengths: BlBuf::from_vec(vec![0i32; n_profiles]),
            };
        }
        return;
    }

    struct ChunkSeeds {
        hashes: Vec<u64>,
        positions: Vec<u32>,
        strands: Vec<i8>,
        counts: Vec<i32>,
    }

    let n_tiles = (num_threads() * 4).min(n_profiles).max(1);
    let tile_sz = n_profiles.div_ceil(n_tiles);
    let do_sort = sort_by_hash != 0;

    let chunks: Vec<ChunkSeeds> = parallel_map_init(
        n_tiles,
        || {
            (
                vec![(0i32, 0usize); k * n_syms],
                vec![0i32; k + 1],
                SeedHeap::with_capacity(max_kmer_per_pos),
                Vec::<(u64, u32, i8)>::new(),
            )
        },
        |(win_sorted, suffix_max, heap, sort_scratch), t| {
            let p_lo = t * tile_sz;
            let p_hi = (p_lo + tile_sz).min(n_profiles);
            if p_lo >= p_hi {
                return ChunkSeeds {
                    hashes: Vec::new(),
                    positions: Vec::new(),
                    strands: Vec::new(),
                    counts: Vec::new(),
                };
            }
            let mut loc_h = Vec::new();
            let mut loc_p = Vec::new();
            let mut loc_s = Vec::new();
            let mut loc_c = Vec::with_capacity(p_hi - p_lo);

            for p_idx in p_lo..p_hi {
                let off = offsets[p_idx].max(0) as usize;
                let ln = lengths[p_idx].max(0) as usize;
                if ln < k || off.checked_add(ln).is_none_or(|e| e > total_len) {
                    loc_c.push(0);
                    continue;
                }
                let before = loc_h.len();
                for pos in 0..=(ln - k) {
                    for d in 0..k {
                        let src = &log_odds[(off + pos + d) * n_syms..(off + pos + d + 1) * n_syms];
                        let dst = &mut win_sorted[d * n_syms..(d + 1) * n_syms];
                        for a in 0..n_syms {
                            dst[a] = ((f64::from(src[a]) * fp_scale).round() as i32, a);
                        }
                        dst.sort_unstable_by_key(|v| core::cmp::Reverse(v.0));
                    }
                    suffix_max[k] = 0;
                    for d in (0..k).rev() {
                        suffix_max[d] = suffix_max[d + 1] + win_sorted[d * n_syms].0;
                    }
                    if suffix_max[0] < min_sc_fp {
                        continue;
                    }
                    heap.clear();
                    dfs_enumerate_window(
                        0,
                        k,
                        0,
                        min_sc_fp,
                        win_sorted,
                        n_syms,
                        suffix_max,
                        hasher_kind,
                        is_canon,
                        bpc,
                        rev_shift,
                        comp_sym_idx,
                        sym_seeds,
                        comp_sym_seeds,
                        0,
                        0,
                        max_kmer_per_pos,
                        heap,
                    );
                    heap.items.sort_unstable_by(|u, v| {
                        v.score.cmp(&u.score).then_with(|| u.hash.cmp(&v.hash))
                    });
                    for c in &heap.items {
                        loc_h.push(c.hash);
                        loc_p.push(pos as u32);
                        loc_s.push(c.strand);
                    }
                }
                let count = loc_h.len() - before;
                if do_sort && count > 1 {
                    sort_scratch.clear();
                    sort_scratch.reserve(count);
                    for j in before..loc_h.len() {
                        sort_scratch.push((loc_h[j], loc_p[j], loc_s[j]));
                    }
                    sort_scratch.sort_unstable_by_key(|x| x.0);
                    for (k_i, &(h, p, s)) in sort_scratch.iter().enumerate() {
                        loc_h[before + k_i] = h;
                        loc_p[before + k_i] = p;
                        loc_s[before + k_i] = s;
                    }
                }
                loc_c.push(count as i32);
            }
            ChunkSeeds {
                hashes: loc_h,
                positions: loc_p,
                strands: loc_s,
                counts: loc_c,
            }
        },
    );

    let mut out_offs = Vec::with_capacity(n_profiles);
    let mut out_lens = Vec::with_capacity(n_profiles);
    let mut tot_seeds = 0usize;
    for ch in &chunks {
        for &cnt in &ch.counts {
            out_offs.push(tot_seeds as i32);
            out_lens.push(cnt);
            tot_seeds += cnt as usize;
        }
    }

    let mut hashes = Vec::with_capacity(tot_seeds);
    let mut positions = Vec::with_capacity(tot_seeds);
    let mut strands = Vec::with_capacity(tot_seeds);
    for ch in chunks {
        hashes.extend_from_slice(&ch.hashes);
        positions.extend_from_slice(&ch.positions);
        strands.extend_from_slice(&ch.strands);
    }

    unsafe {
        *out = BlSeedsResult {
            n_seqs: n_profiles,
            total_seeds: tot_seeds,
            hashes: BlBuf::from_vec(hashes),
            positions: BlBuf::from_vec(positions),
            strands: BlBuf::from_vec(strands),
            offsets: BlBuf::from_vec(out_offs),
            lengths: BlBuf::from_vec(out_lens),
        };
    }
}
