//! 3-zone bilateral circular padding and origin-spanning gene unwrapping for Prodigal.

use super::{BITMAP_LUTS, CProdigalGeneOut, RawPredictedGene};

pub(super) const CIRC_LEFT_PAD_MAX: usize = 16_384;
pub(super) const CIRC_RIGHT_PAD_MAX: usize = 32_768;
pub(super) const CIRC_TRAIN_PAD_MAX: usize = 8_192;

/// Build `[L - left_pad .. L) + [0 .. L) + [0 .. right_pad)` and compute exact single-copy GC fraction.
pub(super) fn build_circular_padded(s_raw: &[u8], out_buf: &mut Vec<u8>) -> (usize, f64) {
    let len = s_raw.len();
    out_buf.clear();
    if len == 0 {
        return (0, 0.0);
    }
    let gc_lut = &BITMAP_LUTS.2;
    let mut gc_count = 0usize;
    for &b in s_raw {
        gc_count += gc_lut[b as usize] as usize;
    }
    let gc = (gc_count as f64) / (len as f64);

    let left_pad = len.min(CIRC_LEFT_PAD_MAX);
    let right_pad = len.min(CIRC_RIGHT_PAD_MAX);
    out_buf.reserve(left_pad + len + right_pad);
    out_buf.extend_from_slice(&s_raw[len - left_pad..len]);
    out_buf.extend_from_slice(s_raw);
    out_buf.extend_from_slice(&s_raw[..right_pad]);
    (left_pad, gc)
}

/// Append a contig (plus circular wrap suffix when `is_circ`) to Prodigal's training buffer.
/// Returns `true` if `max_bp` capacity was reached/exhausted.
pub(super) fn append_training_contig(
    joined: &mut Vec<u8>,
    s_raw: &[u8],
    is_circ: bool,
    max_bp: usize,
) -> bool {
    let rem = max_bp.saturating_sub(joined.len());
    if rem == 0 {
        return true;
    }
    let take = s_raw.len().min(rem);
    joined.extend_from_slice(&s_raw[..take]);
    if take < s_raw.len() {
        return true;
    }
    if is_circ && s_raw.len() >= 3 {
        let wrap = s_raw.len().min(CIRC_TRAIN_PAD_MAX);
        let rem_after = max_bp.saturating_sub(joined.len());
        if rem_after == 0 {
            return true;
        }
        let wrap_take = wrap.min(rem_after);
        joined.extend_from_slice(&s_raw[..wrap_take]);
        if wrap_take < wrap {
            return true;
        }
    }
    false
}

/// Prepare prediction slice, left pad, and optional true-GC override for contig `si`.
pub(super) fn prepare_contig_slice<'a>(
    s_raw: &'a [u8],
    circ_slice: &[u8],
    si: usize,
    circ_buf: &'a mut Vec<u8>,
) -> (&'a [u8], usize, Option<f64>) {
    if si < circ_slice.len() && circ_slice[si] != 0 {
        let (lp, true_gc) = build_circular_padded(s_raw, circ_buf);
        if circ_buf.len() <= std::ffi::c_int::MAX as usize {
            return (circ_buf.as_slice(), lp, Some(true_gc));
        }
    }
    (s_raw, 0, None)
}

/// Unwrap Prodigal predictions from a 3-zone circular buffer back to canonical `0 <= start < L`,
/// clearing artificial boundary partiality and resolving any rare origin-crossing DP tie-breaks.
pub(super) fn unpack_circular_prodigal_genes(
    raw_genes: &[CProdigalGeneOut],
    contig_idx: u32,
    seq_len: usize,
    left_pad: usize,
    padded_len: usize,
    do_mask: bool,
    max_overlap: usize,
) -> Vec<RawPredictedGene> {
    let mut local = Vec::with_capacity(raw_genes.len());
    let win_end = left_pad + seq_len;

    for g in raw_genes {
        let st_pad = g.start_0.max(0) as usize;
        let en_pad = g.end_0.max(0) as usize;
        if st_pad < left_pad || st_pad >= win_end || en_pad <= st_pad {
            continue;
        }
        let st = st_pad - left_pad;
        let en = en_pad - left_pad;
        if en - st > seq_len {
            continue;
        }
        let p5 = if do_mask && st_pad > 0 {
            g.partial_5p
        } else {
            0
        };
        let p3 = if do_mask && en_pad < padded_len {
            g.partial_3p
        } else {
            0
        };
        local.push(RawPredictedGene {
            contig_idx,
            start: st as i32,
            end: en as i32,
            strand: if g.strand >= 0 { 1 } else { -1 },
            partial_5p: p5,
            partial_3p: p3,
            trans_table: g.trans_table,
            score: g.score,
        });
    }

    if local.len() > 1 {
        local.sort_unstable_by(|a, b| {
            a.start
                .cmp(&b.start)
                .then_with(|| b.end.cmp(&a.end))
                .then_with(|| b.strand.cmp(&a.strand))
        });

        let mut drop_flags = vec![false; local.len()];
        for ti in 0..local.len() {
            if drop_flags[ti] || (local[ti].end as usize) <= seq_len {
                continue;
            }
            let wrap_end = (local[ti].end as usize) - seq_len;
            for hi in 0..local.len() {
                if hi == ti || drop_flags[hi] {
                    continue;
                }
                let h_start = local[hi].start as usize;
                if h_start >= wrap_end {
                    break;
                }
                let ov = wrap_end - h_start;
                let same_strand = local[hi].strand == local[ti].strand;
                let is_conflict = if same_strand {
                    ov > max_overlap || (h_start == 0 && (local[hi].end as usize) == wrap_end)
                } else {
                    ov > 200
                };
                if is_conflict {
                    if local[hi].score > local[ti].score {
                        drop_flags[ti] = true;
                        break;
                    }
                    drop_flags[hi] = true;
                }
            }
        }
        if drop_flags.iter().any(|&d| d) {
            let mut idx = 0usize;
            local.retain(|_| {
                let keep = !drop_flags[idx];
                idx += 1;
                keep
            });
        }
    }

    local
}
