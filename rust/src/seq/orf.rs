//! Exact parallel 6-frame open reading frame (`ORF`) scanner.

use crate::seq::models::{build_comp_upper, pack_cds_intervals};
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::parallel_map_chunks;
use crate::soa::simd::reverse_complement_slice;

#[repr(C)]
pub struct BlOrfFindResult {
    pub n_orfs: usize,
    pub starts: BlBuf,
    pub ends: BlBuf,
    pub strands: BlBuf,
    pub contig_indices: BlBuf,
    pub partial_5p: BlBuf,
    pub partial_3p: BlBuf,
    pub cds_seqs: BlBuf,
    pub cds_offsets: BlBuf,
    pub cds_lengths: BlBuf,
}

impl BlOrfFindResult {
    const fn empty() -> Self {
        Self {
            n_orfs: 0,
            starts: BlBuf::empty::<i32>(),
            ends: BlBuf::empty::<i32>(),
            strands: BlBuf::empty::<i8>(),
            contig_indices: BlBuf::empty::<u32>(),
            partial_5p: BlBuf::empty::<u8>(),
            partial_3p: BlBuf::empty::<u8>(),
            cds_seqs: BlBuf::empty::<u8>(),
            cds_offsets: BlBuf::empty::<i32>(),
            cds_lengths: BlBuf::empty::<i32>(),
        }
    }
}

#[derive(Copy, Clone)]
struct RawOrf {
    contig_idx: u32,
    start: i32,
    end: i32,
    strand: i8,
    partial_5p: u8,
    partial_3p: u8,
}

#[allow(clippy::too_many_arguments)]
fn scan_oriented_strand(
    seq_ori: &[u8],
    orig_len: usize,
    contig_idx: u32,
    strand: i8,
    kmer_lut: &[u8; 256],
    start_mask: &[u8; 64],
    stop_mask: &[u8; 64],
    min_len: usize,
    require_start: bool,
    longest_per_stop: bool,
    include_partial: bool,
    out: &mut Vec<RawOrf>,
) {
    let n = seq_ori.len();
    if n < 3 || n < min_len {
        return;
    }

    let push_orf = |ori_s: usize, ori_e: usize, p5: u8, p3: u8, dst: &mut Vec<RawOrf>| {
        let (cs, ce) = if strand >= 0 {
            (ori_s as i32, ori_e as i32)
        } else {
            ((orig_len - ori_e) as i32, (orig_len - ori_s) as i32)
        };
        dst.push(RawOrf {
            contig_idx,
            start: cs,
            end: ce,
            strand,
            partial_5p: p5,
            partial_3p: p3,
        });
    };

    for frame in 0..3usize {
        if frame + 3 > n {
            continue;
        }
        let mut seg_open = frame;
        let mut starts_in_seg: Vec<usize> = Vec::new();
        let mut pos = frame;

        while pos + 3 <= n {
            let b0 = kmer_lut[seq_ori[pos] as usize] as usize;
            let b1 = kmer_lut[seq_ori[pos + 1] as usize] as usize;
            let b2 = kmer_lut[seq_ori[pos + 2] as usize] as usize;
            let valid = (b0 | b1 | b2) < 4;
            let idx = if valid {
                (b0 << 4) | (b1 << 2) | b2
            } else {
                64
            };

            if idx < 64 && stop_mask[idx] != 0 {
                let orf_end = pos + 3;
                if !require_start {
                    if orf_end - seg_open >= min_len {
                        push_orf(
                            seg_open,
                            orf_end,
                            u8::from(seg_open == frame && include_partial),
                            0,
                            out,
                        );
                    }
                } else {
                    let allow_5prime_partial = include_partial && seg_open == frame;
                    if longest_per_stop {
                        let cand = if allow_5prime_partial {
                            Some((seg_open, 1u8))
                        } else {
                            starts_in_seg.first().map(|&s| (s, 0u8))
                        };
                        let chosen = if let Some(&s0) = starts_in_seg.first() {
                            if orf_end - s0 >= min_len {
                                Some((s0, 0u8))
                            } else if allow_5prime_partial && orf_end - seg_open >= min_len {
                                Some((seg_open, 1u8))
                            } else {
                                None
                            }
                        } else if let Some((s_p, flg)) = cand
                            && orf_end - s_p >= min_len
                        {
                            Some((s_p, flg))
                        } else {
                            None
                        };
                        if let Some((s_pos, part_flag)) = chosen {
                            push_orf(s_pos, orf_end, part_flag, 0, out);
                        }
                    } else {
                        if allow_5prime_partial
                            && starts_in_seg.first().copied() != Some(seg_open)
                            && orf_end - seg_open >= min_len
                        {
                            push_orf(seg_open, orf_end, 1, 0, out);
                        }
                        for &s_pos in &starts_in_seg {
                            if orf_end - s_pos >= min_len {
                                push_orf(s_pos, orf_end, 0, 0, out);
                            }
                        }
                    }
                }
                starts_in_seg.clear();
                seg_open = pos + 3;
            } else if idx < 64 && start_mask[idx] != 0 {
                starts_in_seg.push(pos);
            }
            pos += 3;
        }

        if include_partial && pos > seg_open {
            let orf_end = pos;
            if !require_start {
                if orf_end - seg_open >= min_len {
                    push_orf(seg_open, orf_end, u8::from(seg_open == frame), 1, out);
                }
            } else if longest_per_stop {
                let chosen = if let Some(&s0) = starts_in_seg.first() {
                    if orf_end - s0 >= min_len {
                        Some((s0, 0u8))
                    } else if seg_open == frame && orf_end - seg_open >= min_len {
                        Some((seg_open, 1u8))
                    } else {
                        None
                    }
                } else if seg_open == frame && orf_end - seg_open >= min_len {
                    Some((seg_open, 1u8))
                } else {
                    None
                };
                if let Some((s_pos, p5)) = chosen {
                    push_orf(s_pos, orf_end, p5, 1, out);
                }
            } else {
                if seg_open == frame
                    && starts_in_seg.first().copied() != Some(seg_open)
                    && orf_end - seg_open >= min_len
                {
                    push_orf(seg_open, orf_end, 1, 1, out);
                }
                for &s_pos in &starts_in_seg {
                    if orf_end - s_pos >= min_len {
                        push_orf(s_pos, orf_end, 0, 1, out);
                    }
                }
            }
        }
    }
}

#[inline]
fn codon_idx_mod(seq_ori: &[u8], kmer_lut: &[u8; 256], p: usize) -> usize {
    let l = seq_ori.len();
    let b0 = kmer_lut[seq_ori[p] as usize] as usize;
    let b1 = kmer_lut[seq_ori[(p + 1) % l] as usize] as usize;
    let b2 = kmer_lut[seq_ori[(p + 2) % l] as usize] as usize;
    if (b0 | b1 | b2) < 4 {
        (b0 << 4) | (b1 << 2) | b2
    } else {
        64
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_circular_oriented_strand(
    seq_ori: &[u8],
    contig_idx: u32,
    strand: i8,
    kmer_lut: &[u8; 256],
    start_mask: &[u8; 64],
    stop_mask: &[u8; 64],
    min_len: usize,
    require_start: bool,
    longest_per_stop: bool,
    out: &mut Vec<RawOrf>,
) {
    let orig_len = seq_ori.len();
    if orig_len < 3 || orig_len < min_len {
        return;
    }

    let push_circ = |s_pos: usize, orf_len: usize, dst: &mut Vec<RawOrf>| {
        let (cs, ce) = if strand >= 0 {
            (s_pos as i32, (s_pos + orf_len) as i32)
        } else {
            let ori_end_mod = (s_pos + orf_len) % orig_len;
            let s = ((orig_len - ori_end_mod) % orig_len) as i32;
            (s, s + orf_len as i32)
        };
        dst.push(RawOrf {
            contig_idx,
            start: cs,
            end: ce,
            strand,
            partial_5p: 0,
            partial_3p: 0,
        });
    };

    let (cycle_starts, n_codons): (&[usize], usize) = if orig_len.is_multiple_of(3) {
        (&[0, 1, 2], orig_len / 3)
    } else {
        (&[0], orig_len)
    };

    let mut starts_in_seg: Vec<(usize, usize)> = Vec::new();
    for &c_start in cycle_starts {
        let mut p = c_start;
        let mut first_stop = None;
        for _ in 0..n_codons {
            let idx = codon_idx_mod(seq_ori, kmer_lut, p);
            if idx < 64 && stop_mask[idx] != 0 {
                first_stop = Some(p);
                break;
            }
            p = (p + 3) % orig_len;
        }
        let Some(first_stop_pos) = first_stop else {
            continue;
        };

        starts_in_seg.clear();
        let mut cur = (first_stop_pos + 3) % orig_len;
        let mut seg_open_step = 0usize;
        let mut seg_open_pos = cur;

        for step in 0..n_codons {
            let idx = codon_idx_mod(seq_ori, kmer_lut, cur);
            if idx < 64 && stop_mask[idx] != 0 {
                if !require_start {
                    let orf_len = (step + 1 - seg_open_step) * 3;
                    if orf_len >= min_len && orf_len <= orig_len {
                        push_circ(seg_open_pos, orf_len, out);
                    }
                } else if longest_per_stop {
                    for &(s_step, s_pos) in &starts_in_seg {
                        let orf_len = (step + 1 - s_step) * 3;
                        if orf_len <= orig_len && orf_len >= min_len {
                            push_circ(s_pos, orf_len, out);
                            break;
                        }
                    }
                } else {
                    for &(s_step, s_pos) in &starts_in_seg {
                        let orf_len = (step + 1 - s_step) * 3;
                        if orf_len >= min_len && orf_len <= orig_len {
                            push_circ(s_pos, orf_len, out);
                        }
                    }
                }
                starts_in_seg.clear();
                seg_open_step = step + 1;
                seg_open_pos = (cur + 3) % orig_len;
            } else if idx < 64 && start_mask[idx] != 0 {
                starts_in_seg.push((step, cur));
            }
            cur = (cur + 3) % orig_len;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_orf_find_6frame(
    seqs: BlSeqsView,
    kmer_lut_ptr: *const u8,
    comp_lut_ptr: *const u8,
    start_mask_64_ptr: *const u8,
    stop_mask_64_ptr: *const u8,
    circular_ptr: *const u8,
    min_length: usize,
    require_start: u8,
    longest_per_stop: u8,
    include_partial: u8,
    both_strands: u8,
    out: *mut BlOrfFindResult,
) {
    if out.is_null() {
        return;
    }
    let n_seqs = seqs.n_seqs;
    if n_seqs == 0
        || kmer_lut_ptr.is_null()
        || comp_lut_ptr.is_null()
        || start_mask_64_ptr.is_null()
        || stop_mask_64_ptr.is_null()
    {
        unsafe { *out = BlOrfFindResult::empty() };
        return;
    }

    let kmer_lut: &[u8; 256] = unsafe { &*(kmer_lut_ptr as *const [u8; 256]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let start_slice = unsafe { slice_or_empty(start_mask_64_ptr, 64) };
    let stop_slice = unsafe { slice_or_empty(stop_mask_64_ptr, 64) };
    let mut start_mask = [0u8; 64];
    let mut stop_mask = [0u8; 64];
    start_mask.copy_from_slice(start_slice);
    stop_mask.copy_from_slice(stop_slice);
    let comp_upper = build_comp_upper(comp_lut);

    let circ_slice = if circular_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(circular_ptr, n_seqs) }
    };

    let eff_min = min_length.max(3);
    let req_s = require_start != 0;
    let longest = longest_per_stop != 0;
    let inc_part = include_partial != 0;
    let both = both_strands != 0;

    let chunk_vecs = parallel_map_chunks(n_seqs, 1, |ss, se| {
        let mut rc_buf: Vec<u8> = Vec::new();
        let mut chunk_out: Vec<RawOrf> = Vec::new();
        let mut local: Vec<RawOrf> = Vec::new();
        for si in ss..se {
            let s_raw = unsafe { seqs.seq_slice(si) };
            if s_raw.len() < eff_min {
                continue;
            }
            let is_circ = si < circ_slice.len() && circ_slice[si] != 0;
            local.clear();
            if is_circ {
                scan_circular_oriented_strand(
                    s_raw,
                    si as u32,
                    1,
                    kmer_lut,
                    &start_mask,
                    &stop_mask,
                    eff_min,
                    req_s,
                    longest,
                    &mut local,
                );
            } else {
                scan_oriented_strand(
                    s_raw,
                    s_raw.len(),
                    si as u32,
                    1,
                    kmer_lut,
                    &start_mask,
                    &stop_mask,
                    eff_min,
                    req_s,
                    longest,
                    inc_part,
                    &mut local,
                );
            }
            if both {
                rc_buf.resize(s_raw.len(), 0);
                reverse_complement_slice(s_raw, &mut rc_buf, &comp_upper);
                if is_circ {
                    scan_circular_oriented_strand(
                        &rc_buf,
                        si as u32,
                        -1,
                        kmer_lut,
                        &start_mask,
                        &stop_mask,
                        eff_min,
                        req_s,
                        longest,
                        &mut local,
                    );
                } else {
                    scan_oriented_strand(
                        &rc_buf,
                        s_raw.len(),
                        si as u32,
                        -1,
                        kmer_lut,
                        &start_mask,
                        &stop_mask,
                        eff_min,
                        req_s,
                        longest,
                        inc_part,
                        &mut local,
                    );
                }
            }
            local.sort_unstable_by(|a, b| {
                a.start
                    .cmp(&b.start)
                    .then_with(|| a.end.cmp(&b.end))
                    .then_with(|| b.strand.cmp(&a.strand))
            });
            chunk_out.extend_from_slice(&local);
        }
        chunk_out
    });

    let total_orfs: usize = chunk_vecs.iter().map(Vec::len).sum();
    if total_orfs == 0 {
        unsafe { *out = BlOrfFindResult::empty() };
        return;
    }

    let mut starts = Vec::with_capacity(total_orfs);
    let mut ends = Vec::with_capacity(total_orfs);
    let mut strands = Vec::with_capacity(total_orfs);
    let mut contig_indices = Vec::with_capacity(total_orfs);
    let mut partial_5p = Vec::with_capacity(total_orfs);
    let mut partial_3p = Vec::with_capacity(total_orfs);
    let mut cds_offsets = Vec::with_capacity(total_orfs);
    let mut cds_lengths = Vec::with_capacity(total_orfs);
    let mut total_nt = 0usize;

    for v in chunk_vecs {
        for r in v {
            let ln = (r.end - r.start).max(0);
            starts.push(r.start);
            ends.push(r.end);
            strands.push(r.strand);
            contig_indices.push(r.contig_idx);
            partial_5p.push(r.partial_5p);
            partial_3p.push(r.partial_3p);
            cds_offsets.push(total_nt as i32);
            cds_lengths.push(ln);
            total_nt += ln as usize;
        }
    }

    let cds_seqs = unsafe {
        pack_cds_intervals(
            seqs,
            &contig_indices,
            &starts,
            &ends,
            &strands,
            &cds_offsets,
            total_nt,
            &comp_upper,
        )
    };

    unsafe {
        *out = BlOrfFindResult {
            n_orfs: total_orfs,
            starts: BlBuf::from_vec(starts),
            ends: BlBuf::from_vec(ends),
            strands: BlBuf::from_vec(strands),
            contig_indices: BlBuf::from_vec(contig_indices),
            partial_5p: BlBuf::from_vec(partial_5p),
            partial_3p: BlBuf::from_vec(partial_3p),
            cds_seqs: BlBuf::from_vec(cds_seqs),
            cds_offsets: BlBuf::from_vec(cds_offsets),
            cds_lengths: BlBuf::from_vec(cds_lengths),
        };
    }
}
