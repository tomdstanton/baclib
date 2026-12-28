//! High-throughput Rust `SIMD` Position-Weight Motif engine:
//! - Parallel `TFM-PVALUE` (Touzet & Varré 2007) iterative granularity-refinement exact P-value & threshold solver,
//! - Zero-transpose in-place `NEON vqtbl1q_u8` / `AVX2 _mm256_shuffle_epi8` 4×4 dinucleotide-pair & `SimdLut32`
//!   scanner with IC-sorted superblock early-exit and L1-tiled multi-motif Rayon parallelism.

use crate::soa::buf::{BlBuf, BlIntervalsResult, BlRaggedView, BlSeqsView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map, parallel_map_init};
use crate::soa::simd::SimdAsciiLut;

pub mod compile;
pub mod pvalue;

use compile::*;
pub use pvalue::*;

#[repr(C)]
pub struct BlMotifScanResult {
    pub n_hits: usize,
    pub seq_indices: BlBuf,
    pub motif_indices: BlBuf,
    pub intervals: BlIntervalsResult,
    pub scores: BlBuf,
    pub pvalues: BlBuf,
    pub window_counts: BlBuf, // u64 per motif: total evaluated windows (for FIMO BH q-values)
}

impl BlMotifScanResult {
    const fn empty(n_motifs: usize) -> Self {
        let _ = n_motifs;
        Self {
            n_hits: 0,
            seq_indices: BlBuf::empty::<u32>(),
            motif_indices: BlBuf::empty::<u32>(),
            intervals: BlIntervalsResult::empty(),
            scores: BlBuf::empty::<f32>(),
            pvalues: BlBuf::empty::<f32>(),
            window_counts: BlBuf::empty::<u64>(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_motif_scan(
    seqs: BlSeqsView,
    probs: BlRaggedView,
    log_odds_ptr: *const f32,
    symbols_ptr: *const u8,
    k_alpha: usize,
    bg_ptr: *const f32,
    thresholds_ptr: *const f32,
    comp_lut_ptr: *const u8,
    both_strands: u8,
    out: *mut BlMotifScanResult,
) {
    if out.is_null() {
        return;
    }
    let n_motifs = probs.n_records;
    let total_len = probs.data_len;
    if seqs.n_seqs == 0
        || n_motifs == 0
        || k_alpha == 0
        || probs.data.is_null()
        || probs.offsets.is_null()
        || probs.lengths.is_null()
        || log_odds_ptr.is_null()
        || symbols_ptr.is_null()
        || bg_ptr.is_null()
        || thresholds_ptr.is_null()
    {
        unsafe { *out = BlMotifScanResult::empty(n_motifs) };
        return;
    }
    let Some(total_elems) = total_len.checked_mul(k_alpha) else {
        unsafe { *out = BlMotifScanResult::empty(n_motifs) };
        return;
    };

    let offsets = unsafe { probs.offsets_slice() };
    let lengths = unsafe { probs.lengths_slice() };
    let probs = unsafe { slice_or_empty(probs.data as *const f32, total_elems) };
    let log_odds = unsafe { slice_or_empty(log_odds_ptr, total_elems) };
    let symbols = unsafe { slice_or_empty(symbols_ptr, k_alpha) };
    let bg = unsafe { slice_or_empty(bg_ptr, k_alpha) };
    let thresholds = unsafe { slice_or_empty(thresholds_ptr, n_motifs) };
    let has_rc = both_strands != 0 && !comp_lut_ptr.is_null() && k_alpha == 4;

    let is_dna4 = k_alpha == 4
        && symbols
            .iter()
            .all(|&b| matches!(b.to_ascii_uppercase(), b'A' | b'C' | b'G' | b'T' | b'U'));

    // Build case-insensitive ASCII -> compact symbol code (`0..k`, unknown = `k.min(31)`)
    let unk_code = k_alpha.min(31) as u8;
    let mut code_lut = [unk_code; 256];
    for (a, &sym) in symbols.iter().take(31).enumerate() {
        code_lut[sym.to_ascii_uppercase() as usize] = a as u8;
        code_lut[sym.to_ascii_lowercase() as usize] = a as u8;
        if is_dna4 {
            if sym.eq_ignore_ascii_case(&b'T') {
                code_lut[b'U' as usize] = a as u8;
                code_lut[b'u' as usize] = a as u8;
            } else if sym.eq_ignore_ascii_case(&b'U') {
                code_lut[b'T' as usize] = a as u8;
                code_lut[b't' as usize] = a as u8;
            }
        }
    }
    let encoder = SimdAsciiLut::new(&code_lut);

    // Precompile all forward + reverse-complement motif orientations in parallel
    let mut comp_perm = [0usize; 4];
    if has_rc {
        let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
        for a in 0..4 {
            let cb = comp_lut[symbols[a] as usize];
            comp_perm[a] = (code_lut[cb as usize] as usize).min(3);
        }
    }

    let n_oris = if has_rc { n_motifs * 2 } else { n_motifs };
    let ori_triples: Vec<(
        PreparedPssm,
        CompiledOrientation,
        Option<CompiledOrientation>,
    )> = parallel_map(n_motifs, |m| {
        let off = offsets[m].max(0) as usize;
        let ln = lengths[m].max(0) as usize;
        let th = f64::from(thresholds[m]);
        let (m_probs, m_lo) = if ln > 0 && off.checked_add(ln).is_some_and(|e| e <= total_len) {
            (
                &probs[off * k_alpha..(off + ln) * k_alpha],
                &log_odds[off * k_alpha..(off + ln) * k_alpha],
            )
        } else {
            (&[][..], &[][..])
        };
        let eff_ln = if m_probs.is_empty() { 0 } else { ln };
        let (prep, fwd) = CompiledOrientation::compile(
            m as u32, 1, m_probs, m_lo, eff_ln, k_alpha, symbols, bg, th, is_dna4,
        );
        let rev = if has_rc {
            let mut rc_p = vec![0.0f32; eff_ln * 4];
            let mut rc_lo = vec![0.0f32; eff_ln * 4];
            let mut rc_bg = [0.0f32; 4];
            for a in 0..4 {
                rc_bg[comp_perm[a]] = bg[a];
            }
            for i in 0..eff_ln {
                let src_i = eff_ln - 1 - i;
                for a in 0..4 {
                    let ca = comp_perm[a];
                    rc_p[i * 4 + ca] = m_probs[src_i * 4 + a];
                    rc_lo[i * 4 + ca] = m_lo[src_i * 4 + a];
                }
            }
            let (_, rev_ori) = CompiledOrientation::compile(
                m as u32, -1, &rc_p, &rc_lo, eff_ln, 4, symbols, &rc_bg, th, true,
            );
            Some(rev_ori)
        } else {
            None
        };
        (prep, fwd, rev)
    });

    let mut preps = Vec::with_capacity(n_motifs);
    let mut compiled = Vec::with_capacity(n_oris);
    for (prep, fwd, rev_opt) in ori_triples {
        preps.push(prep);
        compiled.push(fwd);
        if let Some(rev) = rev_opt {
            compiled.push(rev);
        }
    }
    let max_m_len = compiled.iter().map(|c| c.len).max().unwrap_or(0);

    // Exact per-motif window count across all sequences (`sum((seq_len - L + 1) * strands)`)
    let strand_mult = if has_rc { 2u64 } else { 1u64 };
    let mut win_counts = vec![0u64; n_motifs];
    for s_i in 0..seqs.n_seqs {
        let sl = unsafe { seqs.seq_len(s_i) };
        for m in 0..n_motifs {
            let ml = lengths[m].max(0) as usize;
            if ml > 0 && sl >= ml {
                win_counts[m] += ((sl - ml + 1) as u64) * strand_mult;
            }
        }
    }

    if max_m_len == 0 || compiled.iter().all(|c| c.impossible) {
        unsafe {
            *out = BlMotifScanResult {
                window_counts: BlBuf::from_vec(win_counts),
                ..BlMotifScanResult::empty(n_motifs)
            };
        }
        return;
    }

    // Partition sequences into 32 KiB L1-resident tiles `(seq_idx, win_start, tile_base_limit)`
    const TILE_STEP: usize = 32 * 1024;
    let mut tiles: Vec<(u32, usize, usize)> = Vec::new();
    for s_i in 0..seqs.n_seqs {
        let sl = unsafe { seqs.seq_len(s_i) };
        if sl == 0 {
            continue;
        }
        let mut ws = 0usize;
        while ws < sl {
            let we = (ws + TILE_STEP).min(sl);
            tiles.push((s_i as u32, ws, we));
            ws = we;
        }
    }

    let parts: Vec<Vec<RawHit>> = parallel_map_init(
        tiles.len(),
        || Vec::<u8>::with_capacity(TILE_STEP + max_m_len + 32),
        |codes_buf, tid| {
            let (seq_idx, ws, we) = tiles[tid];
            let Some(raw_seq) = (unsafe { seqs.seq_slice_checked(seq_idx as usize) }) else {
                return Vec::new();
            };
            let sl = raw_seq.len();
            if ws >= sl {
                return Vec::new();
            }
            let code_end = (we + max_m_len).min(sl);
            let span_len = code_end - ws;
            codes_buf.resize(span_len, unk_code);
            encoder.map_slice(&raw_seq[ws..code_end], &mut codes_buf[..span_len]);

            let mut loc_hits = Vec::new();
            for ori in &compiled {
                if ori.impossible || sl < ori.len {
                    continue;
                }
                let max_valid_start = sl - ori.len + 1;
                if ws >= max_valid_start {
                    continue;
                }
                let eff_we = we.min(max_valid_start);
                if eff_we > ws {
                    ori.scan_tile(seq_idx, raw_seq, codes_buf, ws, eff_we, &mut loc_hits);
                }
            }
            if !loc_hits.is_empty() {
                loc_hits.sort_unstable_by(|a, b| {
                    a.seq_idx
                        .cmp(&b.seq_idx)
                        .then_with(|| a.start.cmp(&b.start))
                        .then_with(|| a.motif_idx.cmp(&b.motif_idx))
                        .then_with(|| b.strand.cmp(&a.strand))
                });
            }
            loc_hits
        },
    );
    let total_hits: usize = parts.iter().map(Vec::len).sum();
    if total_hits == 0 {
        unsafe {
            *out = BlMotifScanResult {
                window_counts: BlBuf::from_vec(win_counts),
                ..BlMotifScanResult::empty(n_motifs)
            };
        }
        return;
    }

    let mut seq_indices = Vec::with_capacity(total_hits);
    let mut motif_indices = Vec::with_capacity(total_hits);
    let mut starts = Vec::with_capacity(total_hits);
    let mut ends = Vec::with_capacity(total_hits);
    let mut strands = Vec::with_capacity(total_hits);
    let mut scores = Vec::with_capacity(total_hits);
    let mut hit_counts = vec![0usize; n_motifs];

    for vec in parts {
        for h in vec {
            seq_indices.push(h.seq_idx);
            motif_indices.push(h.motif_idx);
            starts.push(h.start);
            ends.push(h.end);
            strands.push(h.strand);
            scores.push(h.score);
            hit_counts[h.motif_idx as usize] += 1;
        }
    }

    // Lazily build one `TailCdfTable` per motif only when dense hits (`> 64`) amortize its DP;
    // sparse hits evaluate exact iterative `TFM-PVALUE` `score_to_pvalue` directly.
    const CDF_TABLE_MIN_HITS: usize = 64;
    let cdf_tables: Vec<Option<TailCdfTable>> = parallel_map(n_motifs, |m| {
        if hit_counts[m] > CDF_TABLE_MIN_HITS {
            Some(preps[m].build_tail_cdf_table(f64::from(thresholds[m]) - 1e-5))
        } else {
            None
        }
    });

    let mut pvalues = vec![0.0f32; total_hits];
    let p_out = SendMutPtr(pvalues.as_mut_ptr());
    let mi_ref = &motif_indices;
    let sc_ref = &scores;
    let preps_ref = &preps;
    let cdfs_ref = &cdf_tables;
    parallel_for(total_hits, 16, |hs, he| {
        for i in hs..he {
            let m = mi_ref[i] as usize;
            let sc = f64::from(sc_ref[i]);
            let pv = if let Some(ref tbl) = cdfs_ref[m] {
                tbl.lookup_pvalue(sc)
            } else {
                preps_ref[m].score_to_pvalue(sc) as f32
            };
            unsafe { *p_out.ptr().add(i) = pv };
        }
    });

    unsafe {
        *out = BlMotifScanResult {
            n_hits: total_hits,
            seq_indices: BlBuf::from_vec(seq_indices),
            motif_indices: BlBuf::from_vec(motif_indices),
            intervals: BlIntervalsResult::from_vecs(starts, ends, strands),
            scores: BlBuf::from_vec(scores),
            pvalues: BlBuf::from_vec(pvalues),
            window_counts: BlBuf::from_vec(win_counts),
        };
    }
}
