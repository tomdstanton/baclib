//! Deterministic `SplitMix64` target-shuffled composition-matched `Z-score` batch kernel (`bl_align_zscores`).

use crate::math::prng::{prng_init_state, prng_next_int, splitmix64};
use crate::seq::align::sw_simd::SwScratch;
use crate::soa::buf::{BlSeqsView, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for_each_init};

use super::screen::QueryProfPair;

#[inline]
fn target_len_valid(t_seq: &[u8], q_len: usize) -> bool {
    t_seq.len() >= 2 && q_len > 0
}

#[inline]
fn z_from_stats(obs_score: i32, mean: f64, std: f64) -> f32 {
    let diff = f64::from(obs_score) - mean;
    if std < 1e-6 {
        if diff > 1e-6 { diff as f32 } else { 0.0 }
    } else {
        (diff / std) as f32
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_null_stats(
    q_prof: &QueryProfPair,
    target_seq: &[u8],
    gap_open: i32,
    gap_extend: i32,
    n_shuffles: usize,
    seed: u64,
    q_idx: u32,
    t_idx: u32,
    shuf_buf: &mut Vec<u8>,
    shuf2: &mut Vec<u8>,
    sw_sc: &mut SwScratch,
) -> (f64, f64) {
    if !target_len_valid(target_seq, q_prof.fwd.q_len) || n_shuffles < 2 {
        return (0.0, 0.0);
    }
    let pair_key = ((q_idx as u64) << 32) | (t_idx as u64);
    let mut rng = prng_init_state(splitmix64(seed ^ pair_key));
    shuf_buf.clear();
    shuf_buf.extend_from_slice(target_seq);
    let len = shuf_buf.len();

    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    let mut done = 0usize;
    while done + 1 < n_shuffles {
        for i in (1..len).rev() {
            let j = prng_next_int(&mut rng, i + 1);
            shuf_buf.swap(i, j);
        }
        shuf2.clear();
        shuf2.extend_from_slice(shuf_buf);
        for i in (1..len).rev() {
            let j = prng_next_int(&mut rng, i + 1);
            shuf_buf.swap(i, j);
        }
        let ((s0_i, _), (s1_i, _)) =
            q_prof.score_pair(shuf2, shuf_buf, gap_open, gap_extend, sw_sc);
        for s in [f64::from(s0_i), f64::from(s1_i)] {
            done += 1;
            let delta = s - mean;
            mean += delta / (done as f64);
            m2 += delta * (s - mean);
        }
    }
    if done < n_shuffles {
        for i in (1..len).rev() {
            let j = prng_next_int(&mut rng, i + 1);
            shuf_buf.swap(i, j);
        }
        let s = f64::from(q_prof.score(shuf_buf, gap_open, gap_extend, sw_sc).0);
        done += 1;
        let delta = s - mean;
        mean += delta / (done as f64);
        m2 += delta * (s - mean);
    }
    (mean, (m2 / ((n_shuffles - 1) as f64)).max(0.0).sqrt())
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn compute_pair_zscore(
    q_prof: &QueryProfPair,
    target_seq: &[u8],
    obs_score: i32,
    gap_open: i32,
    gap_extend: i32,
    n_shuffles: usize,
    seed: u64,
    q_idx: u32,
    t_idx: u32,
    shuf_buf: &mut Vec<u8>,
    shuf2: &mut Vec<u8>,
    sw_sc: &mut SwScratch,
) -> f32 {
    if !target_len_valid(target_seq, q_prof.fwd.q_len) || n_shuffles < 2 {
        return 0.0;
    }
    let (mean, std) = compute_null_stats(
        q_prof, target_seq, gap_open, gap_extend, n_shuffles, seed, q_idx, t_idx, shuf_buf, shuf2,
        sw_sc,
    );
    z_from_stats(obs_score, mean, std)
}

/// Deterministic `SplitMix64` target-shuffled composition-matched `Z-score` batch evaluator.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_align_zscores(
    queries: BlSeqsView,
    targets: BlSeqsView,
    q_indices_ptr: *const u32,
    t_indices_ptr: *const u32,
    scores_ptr: *const i32,
    n_pairs: usize,
    lut_ptr: *const i8,
    comp_lut_ptr: *const u8,
    gap_open: i32,
    gap_extend: i32,
    both_strands_flag: u8,
    n_shuffles: usize,
    seed: u64,
    out_zscores_ptr: *mut f32,
) {
    if n_pairs == 0
        || out_zscores_ptr.is_null()
        || q_indices_ptr.is_null()
        || t_indices_ptr.is_null()
        || scores_ptr.is_null()
        || lut_ptr.is_null()
        || comp_lut_ptr.is_null()
    {
        return;
    }

    let n_q = queries.n_seqs;
    let n_t = targets.n_seqs;
    let q_indices = unsafe { slice_or_empty(q_indices_ptr, n_pairs) };
    let t_indices = unsafe { slice_or_empty(t_indices_ptr, n_pairs) };
    let scores = unsafe { slice_or_empty(scores_ptr, n_pairs) };
    let out_z = unsafe { slice_mut_or_empty(out_zscores_ptr, n_pairs) };
    if n_q == 0 || n_t == 0 || n_shuffles < 2 {
        out_z.fill(0.0);
        return;
    }

    let lut: &[i8; 65536] = unsafe { &*(lut_ptr as *const [i8; 65536]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let both = both_strands_flag != 0;
    let p_out = SendMutPtr(out_z.as_mut_ptr());

    // Group row positions by `(q_idx, t_idx)` so each query builds its striped profile once
    // and duplicate `(q_idx, t_idx)` rows share null statistics.
    let mut order: Vec<u32> = (0..n_pairs as u32).collect();
    order.sort_unstable_by(|&a, &b| {
        let ia = a as usize;
        let ib = b as usize;
        q_indices[ia]
            .cmp(&q_indices[ib])
            .then_with(|| t_indices[ia].cmp(&t_indices[ib]))
    });

    let mut q_runs: Vec<(usize, usize)> = Vec::new();
    let mut run_start = 0usize;
    while run_start < n_pairs {
        let q0 = q_indices[order[run_start] as usize];
        let mut run_end = run_start + 1;
        while run_end < n_pairs && q_indices[order[run_end] as usize] == q0 {
            run_end += 1;
        }
        q_runs.push((run_start, run_end));
        run_start = run_end;
    }

    parallel_for_each_init(
        &q_runs,
        || (SwScratch::new(), Vec::new(), Vec::new()),
        |(sw_sc, shuf_buf, shuf2), _, &(lo, hi)| {
            let qi = q_indices[order[lo] as usize] as usize;
            let Some(q_seq) = (unsafe { queries.seq_slice_checked(qi) }) else {
                for &pos in &order[lo..hi] {
                    unsafe { *p_out.ptr().add(pos as usize) = 0.0 };
                }
                return;
            };
            let prof = QueryProfPair::new(q_seq, lut, comp_lut, both);

            let mut cur = lo;
            while cur < hi {
                let first_pos = order[cur] as usize;
                let ti_u32 = t_indices[first_pos];
                let ti = ti_u32 as usize;
                let mut next_t = cur + 1;
                while next_t < hi && t_indices[order[next_t] as usize] == ti_u32 {
                    next_t += 1;
                }
                let Some(t_seq) = (unsafe { targets.seq_slice_checked(ti) }) else {
                    for &pos in &order[cur..next_t] {
                        unsafe { *p_out.ptr().add(pos as usize) = 0.0 };
                    }
                    cur = next_t;
                    continue;
                };
                if !target_len_valid(t_seq, prof.fwd.q_len) {
                    for &pos in &order[cur..next_t] {
                        unsafe { *p_out.ptr().add(pos as usize) = 0.0 };
                    }
                } else {
                    let (mean, std) = compute_null_stats(
                        &prof, t_seq, gap_open, gap_extend, n_shuffles, seed, qi as u32, ti_u32,
                        shuf_buf, shuf2, sw_sc,
                    );
                    for &pos_u32 in &order[cur..next_t] {
                        let pos = pos_u32 as usize;
                        unsafe { *p_out.ptr().add(pos) = z_from_stats(scores[pos], mean, std) };
                    }
                }
                cur = next_t;
            }
        },
    );
}
