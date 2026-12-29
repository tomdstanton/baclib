//! Fused Rayon-parallel pileup substitution and indel consensus (`bl_pileup_consensus`).

use crate::seq::variants::{TargetEditPlan, resolve_non_overlapping_edits, splice_target_edits};
use crate::soa::buf::{
    BlAllelesResult, BlBuf, BlRaggedView, BlSeqsView, csr_bucket_order, slice_or_empty,
};
use crate::soa::pool::parallel_map_init;

/// Borrowed C-ABI input descriptor for `bl_pileup_consensus`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlPileupConsensusInput {
    pub targets: BlSeqsView,
    pub counts_fwd_ptr: *const u32,
    pub counts_rev_ptr: *const u32,
    pub qual_sums_ptr: *const u32,
    pub span_depths_ptr: *const u32,
    pub total_rows: usize,
    pub n_syms: usize,
    pub pile_offsets_ptr: *const i32,
    pub pile_lengths_ptr: *const i32,
    pub indel_target_indices_ptr: *const u32,
    pub indel_positions_ptr: *const i32,
    pub indel_ref_lengths_ptr: *const i32,
    pub indel_alts: BlRaggedView,
    pub indel_counts_fwd_ptr: *const u32,
    pub indel_counts_rev_ptr: *const u32,
    pub indel_qual_sums_ptr: *const u32,
    pub symbols_ptr: *const u8,
    pub min_depth: u32,
    pub min_indel_depth: u32,
    pub min_indel_fraction: f64,
    pub substitutions: u8,
    pub indels: u8,
}

#[derive(Copy, Clone)]
struct IndelCand {
    pos: usize,
    ref_len: usize,
    idx: usize,
    frac: f64,
    qual_sum: u32,
    count: u64,
}

struct ColumnPileup<'a> {
    cf: &'a [u32],
    cr: &'a [u32],
    qs: &'a [u32],
    pile_offsets: &'a [i32],
    symbols: &'a [u8],
    n_syms: usize,
    total_rows: usize,
    min_depth: u64,
    substitutions: bool,
}

impl ColumnPileup<'_> {
    #[inline]
    fn spell_span(&self, ti: usize, t_seq: &[u8], s: usize, e: usize, dst: &mut [u8]) {
        let n = e - s;
        let p_off = self.pile_offsets.get(ti).copied().unwrap_or(0).max(0) as usize;
        if !self.substitutions || self.n_syms == 0 || p_off + e > self.total_rows {
            dst[..n].copy_from_slice(&t_seq[s..e]);
            return;
        }
        for r in 0..n {
            let pos = s + r;
            let row = (p_off + pos) * self.n_syms;
            let (mut depth, mut best_sym, mut best_score) = (0u64, 0usize, 0u64);
            for a in 0..self.n_syms {
                let cnt = u64::from(self.cf[row + a]) + u64::from(self.cr[row + a]);
                depth += cnt;
                let score = (u64::from(self.qs[row + a]) << 10) + cnt;
                if a == 0 || score > best_score {
                    best_score = score;
                    best_sym = a;
                }
            }
            dst[r] = if depth >= self.min_depth {
                self.symbols[best_sym]
            } else {
                t_seq[pos]
            };
        }
    }
}

struct IndelTable<'a> {
    span_depths: &'a [u32],
    pos: &'a [i32],
    rlen: &'a [i32],
    cf: &'a [u32],
    cr: &'a [u32],
    qs: &'a [u32],
    alts: BlRaggedView,
    min_depth: u64,
    min_fraction: f64,
}

impl IndelTable<'_> {
    fn plan_target(
        &self,
        raw_idxs: &[usize],
        scratch: &mut Vec<usize>,
        t_len: usize,
        p_off: usize,
    ) -> TargetEditPlan {
        if raw_idxs.is_empty() {
            return TargetEditPlan {
                edits: Vec::new(),
                out_len: t_len,
            };
        }
        scratch.clear();
        scratch.extend_from_slice(raw_idxs);
        scratch.sort_unstable_by_key(|&i| (self.pos[i], self.rlen[i], i));

        let mut cands: Vec<IndelCand> = Vec::new();
        let mut gi = 0usize;
        while gi < scratch.len() {
            let first_pos = self.pos[scratch[gi]];
            let mut ge = gi + 1;
            while ge < scratch.len() && self.pos[scratch[ge]] == first_pos {
                ge += 1;
            }
            if first_pos >= 0 && (first_pos as usize) <= t_len {
                let p = first_pos as usize;
                let (mut sum_cnt, mut best_idx, mut best_cnt, mut best_q, mut best_rl) =
                    (0u64, usize::MAX, 0u64, 0u32, 0usize);
                for &idx in &scratch[gi..ge] {
                    let rl_raw = self.rlen[idx];
                    if rl_raw < 0 || p.saturating_add(rl_raw as usize) > t_len {
                        continue;
                    }
                    let cnt = u64::from(self.cf[idx]) + u64::from(self.cr[idx]);
                    sum_cnt += cnt;
                    let q = self.qs[idx];
                    if best_idx == usize::MAX || cnt > best_cnt || (cnt == best_cnt && q > best_q) {
                        best_idx = idx;
                        best_cnt = cnt;
                        best_q = q;
                        best_rl = rl_raw as usize;
                    }
                }
                if best_idx != usize::MAX && best_cnt >= self.min_depth {
                    let span_idx = if p < t_len {
                        Some(p_off + p)
                    } else if t_len > 0 {
                        Some(p_off + t_len - 1)
                    } else {
                        None
                    };
                    let raw_span = span_idx
                        .and_then(|k| self.span_depths.get(k).copied())
                        .map_or(0, u64::from);
                    let eff_span = raw_span.max(sum_cnt);
                    if eff_span > 0
                        && best_cnt > eff_span.saturating_sub(sum_cnt)
                        && (best_cnt as f64) >= self.min_fraction * (eff_span as f64)
                    {
                        cands.push(IndelCand {
                            pos: p,
                            ref_len: best_rl,
                            idx: best_idx,
                            frac: (best_cnt as f64) / (eff_span as f64),
                            qual_sum: best_q,
                            count: best_cnt,
                        });
                    }
                }
            }
            gi = ge;
        }
        if cands.is_empty() {
            return TargetEditPlan {
                edits: Vec::new(),
                out_len: t_len,
            };
        }
        cands.sort_unstable_by(|a, b| {
            b.frac
                .total_cmp(&a.frac)
                .then_with(|| b.qual_sum.cmp(&a.qual_sum))
                .then_with(|| b.count.cmp(&a.count))
                .then_with(|| a.pos.cmp(&b.pos))
                .then_with(|| a.ref_len.cmp(&b.ref_len))
        });
        resolve_non_overlapping_edits(
            t_len,
            cands.into_iter().map(|c| (c.pos, c.ref_len, c.idx)),
            |idx| unsafe { self.alts.record_slice::<u8>(idx) }.len(),
        )
    }
}

/// Fused Rayon-parallel pileup substitution and indel consensus builder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_pileup_consensus(
    inp_ptr: *const BlPileupConsensusInput,
    out: *mut BlAllelesResult,
) {
    if out.is_null() {
        return;
    }
    if inp_ptr.is_null() {
        unsafe { *out = BlAllelesResult::empty() };
        return;
    }
    let inp = unsafe { *inp_ptr };
    let targets = inp.targets;
    let n_targets = targets.n_seqs;
    if n_targets == 0 {
        unsafe { *out = BlAllelesResult::empty() };
        return;
    }

    let cell_len = inp.total_rows.saturating_mul(inp.n_syms);
    let cols = ColumnPileup {
        cf: unsafe { slice_or_empty(inp.counts_fwd_ptr, cell_len) },
        cr: unsafe { slice_or_empty(inp.counts_rev_ptr, cell_len) },
        qs: unsafe { slice_or_empty(inp.qual_sums_ptr, cell_len) },
        pile_offsets: unsafe { slice_or_empty(inp.pile_offsets_ptr, n_targets) },
        symbols: unsafe { slice_or_empty(inp.symbols_ptr, inp.n_syms) },
        n_syms: inp.n_syms,
        total_rows: inp.total_rows,
        min_depth: u64::from(inp.min_depth.max(1)),
        substitutions: inp.substitutions != 0,
    };

    let n_indels = inp.indel_alts.n_records;
    let plans: Vec<TargetEditPlan> = if inp.indels != 0 && n_indels > 0 {
        let i_tidx = unsafe { slice_or_empty(inp.indel_target_indices_ptr, n_indels) };
        let ind_tbl = IndelTable {
            span_depths: unsafe { slice_or_empty(inp.span_depths_ptr, inp.total_rows) },
            pos: unsafe { slice_or_empty(inp.indel_positions_ptr, n_indels) },
            rlen: unsafe { slice_or_empty(inp.indel_ref_lengths_ptr, n_indels) },
            cf: unsafe { slice_or_empty(inp.indel_counts_fwd_ptr, n_indels) },
            cr: unsafe { slice_or_empty(inp.indel_counts_rev_ptr, n_indels) },
            qs: unsafe { slice_or_empty(inp.indel_qual_sums_ptr, n_indels) },
            alts: inp.indel_alts,
            min_depth: u64::from(inp.min_indel_depth.max(1)),
            min_fraction: inp.min_indel_fraction,
        };
        let (indptr, order) = csr_bucket_order(n_indels, n_targets, |i| Some(i_tidx[i] as usize));
        parallel_map_init(n_targets, Vec::<usize>::new, |scratch, ti| {
            let t_len = unsafe { targets.seq_slice_checked(ti) }.map_or(0, <[u8]>::len);
            let p_off = cols.pile_offsets.get(ti).copied().unwrap_or(0).max(0) as usize;
            ind_tbl.plan_target(&order[indptr[ti]..indptr[ti + 1]], scratch, t_len, p_off)
        })
    } else {
        (0..n_targets)
            .map(|ti| TargetEditPlan {
                edits: Vec::new(),
                out_len: unsafe { targets.seq_slice_checked(ti) }.map_or(0, <[u8]>::len),
            })
            .collect()
    };

    let (out_seqs, out_offsets, out_lengths) =
        splice_target_edits(targets, &plans, inp.indel_alts, |ti, t_seq, s, e, dst| {
            cols.spell_span(ti, t_seq, s, e, dst);
        });

    unsafe {
        *out = BlAllelesResult {
            values: BlBuf::from_vec(out_seqs),
            offsets: BlBuf::from_vec(out_offsets),
            lengths: BlBuf::from_vec(out_lengths),
        };
    }
}
