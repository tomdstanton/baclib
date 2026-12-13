//! GFF3 single-contig `Features` and multi-contig `AnnotatedSeqs` serializer (`bl_gff_format_*`).

use crate::io::fasta::bl_fasta_format_batch;
use crate::soa::ascii::write_u64_decimal;
use crate::soa::buf::{BlBuf, BlSeqsView, bl_free_buf, slice_or_empty};
use crate::soa::simd::trimmed_nul_span;

use super::*;

// GFF3 Batch & Multi-Contig `AnnotatedSeqs` Formatter -----------------------------------------------------------------
fn format_single_feature_line(
    seqid: &[u8],
    source: &[u8],
    fkey: u8,
    start_0: i32,
    end_0: i32,
    strand: i8,
    qual_keys: &[u8],
    qual_key_stride: usize,
    qual_values: &[u8],
    qual_val_offsets: &[i32],
    qual_val_lengths: &[i32],
    q_off: usize,
    q_len: usize,
    score_override: Option<&[u8]>,
    phase_override: Option<&[u8]>,
    out: &mut Vec<u8>,
) {
    let eff_seqid = if seqid.is_empty() { b"contig_1" } else { seqid };
    let eff_source = if source.is_empty() { b"." } else { source };

    let start_1 = (i64::from(start_0) + 1).max(1) as u64;
    let end_1 = (i64::from(end_0).max(start_1 as i64)) as u64;
    let strand_b = match strand {
        s if s > 0 => b'+',
        s if s < 0 => b'-',
        _ => b'.',
    };

    let q_slice_key = |qi: usize| -> &[u8] {
        if qual_key_stride == 0 {
            return &[];
        }
        let row = &qual_keys[qi * qual_key_stride..(qi + 1) * qual_key_stride];
        let end = trimmed_nul_span(row, false).1;
        &row[..end]
    };
    let q_slice_val = |qi: usize| -> &[u8] {
        let vo = qual_val_offsets[qi].max(0) as usize;
        let vl = qual_val_lengths[qi].max(0) as usize;
        let ve = vo.saturating_add(vl).min(qual_values.len());
        if vo < ve { &qual_values[vo..ve] } else { &[] }
    };

    let mut found_score: Option<&[u8]> = None;
    let mut found_phase: Option<&[u8]> = None;
    let mut found_gbkey: Option<&[u8]> = None;
    let q_end = q_off.saturating_add(q_len);
    for qi in q_off..q_end {
        let k = q_slice_key(qi);
        if found_score.is_none() && k == b"score" {
            let v = q_slice_val(qi);
            if !v.is_empty() {
                found_score = Some(v);
            }
        } else if found_phase.is_none() && k == b"phase" {
            let v = q_slice_val(qi);
            if !v.is_empty() {
                found_phase = Some(v);
            }
        } else if fkey == FK_UNKNOWN && found_gbkey.is_none() && k == b"gbkey" {
            let v = q_slice_val(qi);
            if !v.is_empty() && !v.iter().any(|&b| matches!(b, b'\t' | b'\n' | b'\r')) {
                found_gbkey = Some(v);
            }
        }
    }

    let type_b = if fkey == FK_UNKNOWN {
        found_gbkey.unwrap_or(b"unknown")
    } else {
        FEATURE_KEY_NAMES
            .get(fkey as usize)
            .copied()
            .unwrap_or(b"unknown")
    };

    let score_b = score_override.or(found_score).unwrap_or(b".");
    let default_phase: &[u8] = if fkey == FK_CDS { b"0" } else { b"." };
    let phase_b = phase_override.or(found_phase).unwrap_or(default_phase);

    out.extend_from_slice(eff_seqid);
    out.push(b'\t');
    out.extend_from_slice(eff_source);
    out.push(b'\t');
    out.extend_from_slice(type_b);
    out.push(b'\t');
    write_u64_decimal(start_1, out);
    out.push(b'\t');
    write_u64_decimal(end_1, out);
    out.push(b'\t');
    out.extend_from_slice(score_b);
    out.push(b'\t');
    out.push(strand_b);
    out.push(b'\t');
    out.extend_from_slice(phase_b);
    out.push(b'\t');

    if q_len == 0 {
        out.extend_from_slice(b".\n");
        return;
    }

    let mut groups: Vec<(&[u8], Vec<&[u8]>)> = Vec::new();
    for qi in q_off..q_end {
        let k = q_slice_key(qi);
        if k == b"score" || k == b"phase" {
            continue;
        }
        let v = q_slice_val(qi);
        if let Some((_, vals)) = groups.iter_mut().find(|(gk, _)| *gk == k) {
            vals.push(v);
        } else {
            groups.push((k, vec![v]));
        }
    }

    if groups.is_empty() {
        out.extend_from_slice(b".\n");
        return;
    }

    for (gi, (k, vals)) in groups.iter().enumerate() {
        if gi > 0 {
            out.push(b';');
        }
        write_gff3_escaped(k, out);
        out.push(b'=');
        for (vi, v) in vals.iter().enumerate() {
            if vi > 0 {
                out.push(b',');
            }
            write_gff3_escaped(v, out);
        }
    }
    out.push(b'\n');
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_gff_format_features(
    seqid_ptr: *const u8,
    seqid_len: usize,
    source_ptr: *const u8,
    source_len: usize,
    has_score_override: u8,
    score_ptr: *const u8,
    score_len: usize,
    has_phase_override: u8,
    phase_ptr: *const u8,
    phase_len: usize,
    n_features: usize,
    feat_keys_ptr: *const u8,
    starts_ptr: *const i32,
    ends_ptr: *const i32,
    strands_ptr: *const i8,
    feat_qual_offsets_ptr: *const i32,
    feat_qual_lengths_ptr: *const i32,
    n_quals: usize,
    qual_keys_ptr: *const u8,
    qual_key_stride: usize,
    qual_values_ptr: *const u8,
    qual_values_len: usize,
    qual_val_offsets_ptr: *const i32,
    qual_val_lengths_ptr: *const i32,
) -> BlBuf {
    if n_features == 0 {
        return BlBuf::empty::<u8>();
    }
    let seqid = unsafe { slice_or_empty(seqid_ptr, seqid_len) };
    let source = unsafe { slice_or_empty(source_ptr, source_len) };
    let score_ov = if has_score_override != 0 {
        Some(unsafe { slice_or_empty(score_ptr, score_len) })
    } else {
        None
    };
    let phase_ov = if has_phase_override != 0 {
        Some(unsafe { slice_or_empty(phase_ptr, phase_len) })
    } else {
        None
    };
    let feat_keys = unsafe { slice_or_empty(feat_keys_ptr, n_features) };
    let starts = unsafe { slice_or_empty(starts_ptr, n_features) };
    let ends = unsafe { slice_or_empty(ends_ptr, n_features) };
    let strands = unsafe { slice_or_empty(strands_ptr, n_features) };
    let fq_offs = unsafe { slice_or_empty(feat_qual_offsets_ptr, n_features) };
    let fq_lens = unsafe { slice_or_empty(feat_qual_lengths_ptr, n_features) };
    let qual_keys =
        unsafe { slice_or_empty(qual_keys_ptr, n_quals.saturating_mul(qual_key_stride)) };
    let qual_values = unsafe { slice_or_empty(qual_values_ptr, qual_values_len) };
    let qv_offs = unsafe { slice_or_empty(qual_val_offsets_ptr, n_quals) };
    let qv_lens = unsafe { slice_or_empty(qual_val_lengths_ptr, n_quals) };

    let mut out = Vec::with_capacity(n_features * 64 + qual_values_len);
    for i in 0..n_features {
        let qo = fq_offs[i].max(0) as usize;
        let ql = fq_lens[i].max(0) as usize;
        format_single_feature_line(
            seqid,
            source,
            feat_keys[i],
            starts[i],
            ends[i],
            strands[i],
            qual_keys,
            qual_key_stride,
            qual_values,
            qv_offs,
            qv_lens,
            qo,
            ql,
            score_ov,
            phase_ov,
            &mut out,
        );
    }
    BlBuf::from_vec(out)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_gff_format_annotated(
    source_ptr: *const u8,
    source_len: usize,
    include_header: u8,
    include_fasta: u8,
    emit_region_features: u8,
    n_seqs: usize,
    seq_ids_ptr: *const u8,
    seq_id_stride: usize,
    seqs_view: BlSeqsView,
    circular_ptr: *const u8,
    rec_feat_offsets_ptr: *const i32,
    rec_feat_lengths_ptr: *const i32,
    n_features: usize,
    feat_keys_ptr: *const u8,
    starts_ptr: *const i32,
    ends_ptr: *const i32,
    strands_ptr: *const i8,
    feat_qual_offsets_ptr: *const i32,
    feat_qual_lengths_ptr: *const i32,
    n_quals: usize,
    qual_keys_ptr: *const u8,
    qual_key_stride: usize,
    qual_values_ptr: *const u8,
    qual_values_len: usize,
    qual_val_offsets_ptr: *const i32,
    qual_val_lengths_ptr: *const i32,
) -> BlBuf {
    let mut out = Vec::with_capacity(n_features * 64 + seqs_view.seqs_len + 128);
    if include_header != 0 {
        out.extend_from_slice(b"##gff-version 3\n");
    }
    if n_seqs == 0 {
        return BlBuf::from_vec(out);
    }

    let source = unsafe { slice_or_empty(source_ptr, source_len) };
    let eff_source = if source.is_empty() { b"." } else { source };
    let seq_ids = unsafe { slice_or_empty(seq_ids_ptr, n_seqs.saturating_mul(seq_id_stride)) };
    let circular = unsafe { slice_or_empty(circular_ptr, n_seqs) };
    let rf_offs = unsafe { slice_or_empty(rec_feat_offsets_ptr, n_seqs) };
    let rf_lens = unsafe { slice_or_empty(rec_feat_lengths_ptr, n_seqs) };

    let feat_keys = unsafe { slice_or_empty(feat_keys_ptr, n_features) };
    let starts = unsafe { slice_or_empty(starts_ptr, n_features) };
    let ends = unsafe { slice_or_empty(ends_ptr, n_features) };
    let strands = unsafe { slice_or_empty(strands_ptr, n_features) };
    let fq_offs = unsafe { slice_or_empty(feat_qual_offsets_ptr, n_features) };
    let fq_lens = unsafe { slice_or_empty(feat_qual_lengths_ptr, n_features) };
    let qual_keys =
        unsafe { slice_or_empty(qual_keys_ptr, n_quals.saturating_mul(qual_key_stride)) };
    let qual_values = unsafe { slice_or_empty(qual_values_ptr, qual_values_len) };
    let qv_offs = unsafe { slice_or_empty(qual_val_offsets_ptr, n_quals) };
    let qv_lens = unsafe { slice_or_empty(qual_val_lengths_ptr, n_quals) };

    let seq_id_at = |ri: usize| -> &[u8] {
        if seq_id_stride == 0 {
            return b"contig_1";
        }
        let row = &seq_ids[ri * seq_id_stride..(ri + 1) * seq_id_stride];
        let end = trimmed_nul_span(row, false).1;
        if end == 0 { b"contig_1" } else { &row[..end] }
    };

    for ri in 0..n_seqs {
        let sid = seq_id_at(ri);
        let slen = unsafe { seqs_view.seq_len(ri) };
        let fo = rf_offs[ri].max(0) as usize;
        let fl = rf_lens[ri].max(0) as usize;
        let mut max_coord = slen as u64;
        for fi in fo..fo.saturating_add(fl).min(n_features) {
            let e_c = ends[fi].max(0) as u64;
            if slen == 0 && e_c > max_coord {
                max_coord = e_c;
            }
        }
        out.extend_from_slice(b"##sequence-region ");
        out.extend_from_slice(sid);
        out.extend_from_slice(b" 1 ");
        write_u64_decimal(max_coord.max(1), &mut out);
        out.push(b'\n');
        if circular[ri] != 0 && emit_region_features == 0 {
            out.extend_from_slice(b"##is-circular ");
            out.extend_from_slice(sid);
            out.push(b'\n');
        }
    }

    for ri in 0..n_seqs {
        let sid = seq_id_at(ri);
        let slen = unsafe { seqs_view.seq_len(ri) };
        let fo = rf_offs[ri].max(0) as usize;
        let fl = rf_lens[ri].max(0) as usize;
        let f_end = fo.saturating_add(fl).min(n_features);

        if emit_region_features != 0 && circular[ri] != 0 {
            let has_circ_region = (fo..f_end).any(|fi| {
                if feat_keys[fi] != FK_REGION && feat_keys[fi] != FK_SOURCE {
                    return false;
                }
                let qo = fq_offs[fi].max(0) as usize;
                let ql = fq_lens[fi].max(0) as usize;
                (qo..qo + ql).any(|qi| {
                    let row = &qual_keys[qi * qual_key_stride..(qi + 1) * qual_key_stride];
                    let ke = trimmed_nul_span(row, false).1;
                    let vo = qv_offs[qi].max(0) as usize;
                    let vl = qv_lens[qi].max(0) as usize;
                    row[..ke].eq_ignore_ascii_case(b"Is_circular")
                        && qual_values[vo..vo + vl].eq_ignore_ascii_case(b"true")
                })
            });
            if !has_circ_region {
                out.extend_from_slice(sid);
                out.push(b'\t');
                out.extend_from_slice(eff_source);
                out.extend_from_slice(b"\tregion\t1\t");
                write_u64_decimal((slen as u64).max(1), &mut out);
                out.extend_from_slice(b"\t.\t+\t.\tIs_circular=true\n");
            }
        }

        for fi in fo..f_end {
            let qo = fq_offs[fi].max(0) as usize;
            let ql = fq_lens[fi].max(0) as usize;
            format_single_feature_line(
                sid,
                eff_source,
                feat_keys[fi],
                starts[fi],
                ends[fi],
                strands[fi],
                qual_keys,
                qual_key_stride,
                qual_values,
                qv_offs,
                qv_lens,
                qo,
                ql,
                None,
                None,
                &mut out,
            );
        }
    }

    if include_fasta != 0 && seqs_view.seqs_len > 0 {
        out.extend_from_slice(b"##FASTA\n");
        let mut fa_buf = unsafe {
            bl_fasta_format_batch(
                seq_ids_ptr,
                n_seqs,
                seq_id_stride,
                seqs_view.seqs,
                seqs_view.seqs_len,
                seqs_view.offsets,
                seqs_view.lengths,
                0,
                0,
            )
        };
        let fa_bytes = unsafe { slice_or_empty(fa_buf.ptr, fa_buf.len) };
        out.extend_from_slice(fa_bytes);
        unsafe { bl_free_buf(&raw mut fa_buf) };
    }

    BlBuf::from_vec(out)
}
