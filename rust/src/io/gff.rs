//! High-performance Rust GFF3 single-contig `Features` and multi-contig `AnnotatedSeqs` parser & formatter.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::hash::fnv1a64_span;
use crate::io::fasta::{BlFastaParseResult, bl_fasta_parse};
use crate::soa::ascii::{fixed_id_slice, parse_i64_ascii};
use crate::soa::buf::{BlSeqsView, alloc_vec_with, bl_free_buf, slice_or_empty};
#[cfg(target_arch = "aarch64")]
use crate::soa::simd::neon_movemask_nibble;
use crate::soa::simd::{copy_uppercase_simd, find_byte, find_newline};

pub mod format;

pub use crate::io::annot::*;
pub use format::*;

// GFF3 Escaping, Unescaping, and Line Parsing -------------------------------------------------------------------------
#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

#[inline]
fn gff3_unescape(raw: &[u8]) -> Vec<u8> {
    let Some(first_pct) = find_byte(raw, b'%') else {
        return raw.to_vec();
    };
    let mut out = Vec::with_capacity(raw.len());
    out.extend_from_slice(&raw[..first_pct]);
    let mut i = first_pct;
    while i < raw.len() {
        if raw[i] == b'%'
            && i + 2 < raw.len()
            && let (Some(hi), Some(lo)) = (hex_val(raw[i + 1]), hex_val(raw[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(raw[i]);
            i += 1;
        }
        if i < raw.len() {
            match find_byte(&raw[i..], b'%') {
                Some(rel) => {
                    if rel > 0 {
                        out.extend_from_slice(&raw[i..i + rel]);
                        i += rel;
                    }
                }
                None => {
                    out.extend_from_slice(&raw[i..]);
                    break;
                }
            }
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_gff3_escape_avx2(buf: &[u8]) -> Option<usize> {
    let n = buf.len();
    let ptr = buf.as_ptr();
    let v_pct = _mm256_set1_epi8(b'%' as i8);
    let v_amp = _mm256_set1_epi8(b'&' as i8);
    let v_sem = _mm256_set1_epi8(b';' as i8);
    let v_eq = _mm256_set1_epi8(b'=' as i8);
    let v_com = _mm256_set1_epi8(b',' as i8);
    let v_tb = _mm256_set1_epi8(b'\t' as i8);
    let v_nl = _mm256_set1_epi8(b'\n' as i8);
    let v_cr = _mm256_set1_epi8(b'\r' as i8);
    let mut i = 0usize;
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let h0 = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_pct), _mm256_cmpeq_epi8(v, v_amp));
        let h1 = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sem), _mm256_cmpeq_epi8(v, v_eq));
        let h2 = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_com), _mm256_cmpeq_epi8(v, v_tb));
        let h3 = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_nl), _mm256_cmpeq_epi8(v, v_cr));
        let hit = _mm256_or_si256(_mm256_or_si256(h0, h1), _mm256_or_si256(h2, h3));
        let m = _mm256_movemask_epi8(hit) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    buf[i..]
        .iter()
        .position(|&b| matches!(b, b'%' | b';' | b'=' | b'&' | b',' | b'\t' | b'\n' | b'\r'))
        .map(|p| i + p)
}

#[inline]
fn find_gff3_escape_byte(buf: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let n = buf.len();
        let ptr = buf.as_ptr();
        let v_pct = vdupq_n_u8(b'%');
        let v_amp = vdupq_n_u8(b'&');
        let v_sem = vdupq_n_u8(b';');
        let v_eq = vdupq_n_u8(b'=');
        let v_com = vdupq_n_u8(b',');
        let v_tb = vdupq_n_u8(b'\t');
        let v_nl = vdupq_n_u8(b'\n');
        let v_cr = vdupq_n_u8(b'\r');
        let mut i = 0usize;
        while i + 16 <= n {
            let v = vld1q_u8(ptr.add(i));
            let h0 = vorrq_u8(vceqq_u8(v, v_pct), vceqq_u8(v, v_amp));
            let h1 = vorrq_u8(vceqq_u8(v, v_sem), vceqq_u8(v, v_eq));
            let h2 = vorrq_u8(vceqq_u8(v, v_com), vceqq_u8(v, v_tb));
            let h3 = vorrq_u8(vceqq_u8(v, v_nl), vceqq_u8(v, v_cr));
            let hit = vorrq_u8(vorrq_u8(h0, h1), vorrq_u8(h2, h3));
            if vmaxvq_u8(hit) != 0 {
                let m = neon_movemask_nibble(hit);
                return Some(i + (m.trailing_zeros() as usize >> 2));
            }
            i += 16;
        }
        return buf[i..]
            .iter()
            .position(|&b| matches!(b, b'%' | b';' | b'=' | b'&' | b',' | b'\t' | b'\n' | b'\r'))
            .map(|p| i + p);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { find_gff3_escape_avx2(buf) };
        }
    }
    #[allow(unreachable_code)]
    buf.iter()
        .position(|&b| matches!(b, b'%' | b';' | b'=' | b'&' | b',' | b'\t' | b'\n' | b'\r'))
}

#[inline]
pub(super) fn write_gff3_escaped(raw: &[u8], out: &mut Vec<u8>) {
    let mut cur = 0usize;
    while cur < raw.len() {
        match find_gff3_escape_byte(&raw[cur..]) {
            None => {
                out.extend_from_slice(&raw[cur..]);
                return;
            }
            Some(rel) => {
                if rel > 0 {
                    out.extend_from_slice(&raw[cur..cur + rel]);
                }
                let esc: &[u8] = match raw[cur + rel] {
                    b'%' => b"%25",
                    b';' => b"%3B",
                    b'=' => b"%3D",
                    b'&' => b"%26",
                    b',' => b"%2C",
                    b'\t' => b"%09",
                    b'\n' => b"%0A",
                    b'\r' => b"%0D",
                    _ => unreachable!(),
                };
                out.extend_from_slice(esc);
                cur += rel + 1;
            }
        }
    }
}

#[inline]
fn parse_gff_qualifiers(raw: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)> {
    let attr = trim_ascii_ws(raw);
    if attr.is_empty() || attr == b"." {
        return Vec::new();
    }
    let mut out = Vec::new();
    for raw_tok in attr.split(|&b| b == b';') {
        let tok = trim_ascii_ws(raw_tok);
        if tok.is_empty() {
            continue;
        }
        if let Some(eq_pos) = find_byte(tok, b'=') {
            let key_b = gff3_unescape(trim_ascii_ws(&tok[..eq_pos]));
            let val_raw = &tok[eq_pos + 1..];
            for sub_val in val_raw.split(|&b| b == b',') {
                out.push((key_b.clone(), gff3_unescape(sub_val)));
            }
        } else {
            out.push((gff3_unescape(tok), Vec::new()));
        }
    }
    out
}

fn parse_gff_feature_line(line: &[u8]) -> Option<(&[u8], RawFeat, bool)> {
    let mut cols: [&[u8]; 9] = [&[]; 9];
    let mut n_cols = 0usize;
    let mut cur = 0usize;
    while cur <= line.len() && n_cols < 9 {
        match find_byte(&line[cur..], b'\t') {
            Some(rel) => {
                cols[n_cols] = &line[cur..cur + rel];
                n_cols += 1;
                cur += rel + 1;
            }
            None => {
                cols[n_cols] = &line[cur..];
                n_cols += 1;
                break;
            }
        }
    }
    if n_cols < 8 {
        return None;
    }
    let seqid = trim_ascii_ws(cols[0]);
    let type_col = cols[2];
    let start_col = cols[3];
    let end_col = cols[4];
    let score_col = trim_ascii_ws(cols[5]);
    let strand_col = trim_ascii_ws(cols[6]);
    let phase_col = trim_ascii_ws(cols[7]);
    let attr_col = if n_cols >= 9 { cols[8] } else { b"." };

    let s1 = parse_i64_ascii(trim_ascii_ws(start_col))?;
    let e1 = parse_i64_ascii(trim_ascii_ws(end_col))?;
    let mut start_0 = (s1 - 1).max(0) as i32;
    let mut end_0 = e1 as i32;
    if end_0 < start_0 {
        core::mem::swap(&mut start_0, &mut end_0);
    }

    let strand = match strand_col {
        b"+" => 1i8,
        b"-" => -1i8,
        _ => 0i8,
    };
    let fkey = resolve_feature_key(type_col, false);
    let mut quals = parse_gff_qualifiers(attr_col);

    if !score_col.is_empty() && score_col != b"." && !quals.iter().any(|(k, _)| k == b"score") {
        quals.push((b"score".to_vec(), score_col.to_vec()));
    }
    let default_phase: &[u8] = if fkey == FK_CDS { b"0" } else { b"." };
    if !phase_col.is_empty()
        && phase_col != b"."
        && phase_col != default_phase
        && !quals.iter().any(|(k, _)| k == b"phase")
    {
        quals.push((b"phase".to_vec(), phase_col.to_vec()));
    }

    let mut marks_circular = false;
    if (fkey == FK_REGION || fkey == FK_SOURCE)
        && quals
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case(b"Is_circular") && v.eq_ignore_ascii_case(b"true"))
    {
        marks_circular = true;
    }

    Some((
        seqid,
        RawFeat {
            key: fkey,
            start: start_0,
            end: end_0,
            strand,
            quals,
        },
        marks_circular,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_gff_parse_features(
    buf_ptr: *const u8,
    buf_len: usize,
    max_records: usize,
    out: *mut BlAnnotatedParseResult,
) {
    if out.is_null() {
        return;
    }
    let buf = unsafe { slice_or_empty(buf_ptr, buf_len) };
    if buf.is_empty() {
        unsafe { *out = BlAnnotatedParseResult::empty(0) };
        return;
    }

    let mut feats: Vec<RawFeat> = Vec::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        if max_records > 0 && feats.len() >= max_records {
            break;
        }
        let (line_end, next_pos) = match find_newline(&buf[pos..]) {
            Some(rel) => (pos + rel, pos + rel + 1),
            None => (buf.len(), buf.len()),
        };
        let line = buf[pos..line_end]
            .strip_suffix(b"\r")
            .unwrap_or(&buf[pos..line_end]);
        pos = next_pos;

        if line.starts_with(b"##FASTA") {
            break;
        }
        if line.is_empty() || line.starts_with(b"#") || trim_ascii_ws(line).is_empty() {
            continue;
        }
        if let Some((_, feat, _)) = parse_gff_feature_line(line) {
            feats.push(feat);
        }
    }

    unsafe { *out = pack_features_only_into_result(feats) };
}

// Multi-Contig `AnnotatedSeqs` GFF3 Parser ----------------------------------------------------------------------------
struct SeqIdTable {
    names: Vec<Vec<u8>>,
    slots: Vec<i32>,
}

impl SeqIdTable {
    fn new() -> Self {
        Self {
            names: Vec::new(),
            slots: vec![-1; 16],
        }
    }

    fn get_or_insert(&mut self, key: &[u8]) -> usize {
        if let Some(idx) = self.get(key) {
            return idx;
        }
        if (self.names.len() + 1) * 2 >= self.slots.len() {
            let new_cap = self.slots.len() * 2;
            let mask = new_cap - 1;
            let mut new_slots = vec![-1i32; new_cap];
            for (i, existing) in self.names.iter().enumerate() {
                let mut s = (fnv1a64_span(existing) as usize) & mask;
                while new_slots[s] >= 0 {
                    s = (s + 1) & mask;
                }
                new_slots[s] = i as i32;
            }
            self.slots = new_slots;
        }
        let idx = self.names.len();
        let mask = self.slots.len() - 1;
        let mut s = (fnv1a64_span(key) as usize) & mask;
        while self.slots[s] >= 0 {
            s = (s + 1) & mask;
        }
        self.slots[s] = idx as i32;
        self.names.push(key.to_vec());
        idx
    }

    fn get(&self, key: &[u8]) -> Option<usize> {
        let mask = self.slots.len() - 1;
        let mut s = (fnv1a64_span(key) as usize) & mask;
        loop {
            let cand = self.slots[s];
            if cand < 0 {
                return None;
            }
            if self.names[cand as usize] == key {
                return Some(cand as usize);
            }
            s = (s + 1) & mask;
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_gff_parse_annotated(
    buf_ptr: *const u8,
    buf_len: usize,
    has_ext_seqs: u8,
    ext_ids_ptr: *const u8,
    ext_id_stride: usize,
    ext_seqs: BlSeqsView,
    uppercase: u8,
    out: *mut BlAnnotatedParseResult,
) {
    if out.is_null() {
        return;
    }
    let buf = unsafe { slice_or_empty(buf_ptr, buf_len) };
    let mut table = SeqIdTable::new();
    let mut records: Vec<RawRecord> = Vec::new();

    let ensure_contig = |name: &[u8], tbl: &mut SeqIdTable, recs: &mut Vec<RawRecord>| -> usize {
        let idx = tbl.get_or_insert(name);
        if idx == recs.len() {
            recs.push(RawRecord {
                id: name.to_vec(),
                seq: Vec::new(),
                circular: false,
                feats: Vec::new(),
            });
        }
        idx
    };

    if has_ext_seqs != 0 && ext_seqs.n_seqs > 0 {
        let ext_ids =
            unsafe { slice_or_empty(ext_ids_ptr, ext_seqs.n_seqs.saturating_mul(ext_id_stride)) };
        for i in 0..ext_seqs.n_seqs {
            let id_raw = fixed_id_slice(ext_ids, i, ext_id_stride, false);
            let seq_slice = unsafe { ext_seqs.seq_slice(i) };
            let idx = ensure_contig(id_raw, &mut table, &mut records);
            if records[idx].seq.is_empty() && !seq_slice.is_empty() {
                if uppercase != 0 {
                    records[idx].seq = unsafe {
                        alloc_vec_with::<u8>(seq_slice.len(), |p| {
                            copy_uppercase_simd(
                                seq_slice,
                                core::slice::from_raw_parts_mut(p, seq_slice.len()),
                            );
                        })
                    };
                } else {
                    records[idx].seq = seq_slice.to_vec();
                }
            }
        }
    }

    let mut fasta_offset: Option<usize> = None;
    let mut gff_seq_order: Vec<usize> = Vec::new();
    let mut in_gff_order: Vec<bool> = vec![false; records.len()];
    let mut gff_feats: Vec<(usize, RawFeat)> = Vec::new();
    let mut circular_flags: Vec<(usize, bool)> = Vec::new();

    let mut pos = 0usize;
    while pos < buf.len() {
        let (line_end, next_pos) = match find_newline(&buf[pos..]) {
            Some(rel) => (pos + rel, pos + rel + 1),
            None => (buf.len(), buf.len()),
        };
        let line = buf[pos..line_end]
            .strip_suffix(b"\r")
            .unwrap_or(&buf[pos..line_end]);
        pos = next_pos;

        if line.starts_with(b"##FASTA") {
            fasta_offset = Some(pos);
            break;
        }
        if let Some(rest_raw) = line.strip_prefix(b"##sequence-region") {
            let rest = trim_ascii_ws(rest_raw);
            let mut toks = rest
                .split(u8::is_ascii_whitespace)
                .filter(|t| !t.is_empty());
            if let Some(sid) = toks.next() {
                let idx = ensure_contig(sid, &mut table, &mut records);
                if idx >= in_gff_order.len() {
                    in_gff_order.resize(records.len(), false);
                }
                if !in_gff_order[idx] {
                    in_gff_order[idx] = true;
                    gff_seq_order.push(idx);
                }
                if toks.any(|t| t.eq_ignore_ascii_case(b"circular")) {
                    circular_flags.push((idx, true));
                }
            }
            continue;
        }
        if let Some(rest_raw) = line.strip_prefix(b"##is-circular") {
            let sid = trim_ascii_ws(rest_raw);
            if !sid.is_empty() {
                let idx = ensure_contig(sid, &mut table, &mut records);
                circular_flags.push((idx, true));
            }
            continue;
        }
        if line.is_empty() || line.starts_with(b"#") || trim_ascii_ws(line).is_empty() {
            continue;
        }
        if let Some((seqid, feat, is_circ)) = parse_gff_feature_line(line) {
            let eff_id = if seqid.is_empty() { b"contig_1" } else { seqid };
            let idx = ensure_contig(eff_id, &mut table, &mut records);
            if idx >= in_gff_order.len() {
                in_gff_order.resize(records.len(), false);
            }
            if !in_gff_order[idx] {
                in_gff_order[idx] = true;
                gff_seq_order.push(idx);
            }
            if is_circ {
                circular_flags.push((idx, true));
            }
            gff_feats.push((idx, feat));
        }
    }

    let mut fasta_order: Vec<usize> = Vec::new();
    let mut in_fasta_order: Vec<bool> = vec![false; records.len()];
    if has_ext_seqs == 0
        && let Some(fa_start) = fasta_offset
        && fa_start < buf.len()
    {
        let fa_slice = &buf[fa_start..];
        let mut fa_res = BlFastaParseResult::empty();
        unsafe {
            bl_fasta_parse(
                fa_slice.as_ptr(),
                fa_slice.len(),
                1,
                uppercase,
                0,
                &raw mut fa_res,
            );
        }
        if fa_res.n_records > 0 {
            let n_fa = fa_res.n_records;
            let stride = fa_res.max_id;
            let ids_b = unsafe { slice_or_empty(fa_res.ids.ptr, n_fa * stride) };
            let seqs_b = unsafe { slice_or_empty(fa_res.seqs.ptr, fa_res.seqs.len) };
            let offs_b = unsafe { slice_or_empty(fa_res.offsets.ptr as *const i32, n_fa) };
            let lens_b = unsafe { slice_or_empty(fa_res.lengths.ptr as *const i32, n_fa) };

            for i in 0..n_fa {
                let sid = fixed_id_slice(ids_b, i, stride, false);
                let idx = ensure_contig(sid, &mut table, &mut records);
                if idx >= in_fasta_order.len() {
                    in_fasta_order.resize(records.len(), false);
                }
                if !in_fasta_order[idx] {
                    in_fasta_order[idx] = true;
                    fasta_order.push(idx);
                }
                let so = offs_b[i].max(0) as usize;
                let sl = lens_b[i].max(0) as usize;
                if records[idx].seq.is_empty() && so + sl <= seqs_b.len() {
                    records[idx].seq = seqs_b[so..so + sl].to_vec();
                }
            }
        }
        unsafe {
            bl_free_buf(&raw mut fa_res.ids);
            bl_free_buf(&raw mut fa_res.seqs);
            bl_free_buf(&raw mut fa_res.offsets);
            bl_free_buf(&raw mut fa_res.lengths);
        }
    }

    for (idx, flag) in circular_flags {
        if flag && idx < records.len() {
            records[idx].circular = true;
        }
    }
    for (idx, feat) in gff_feats {
        if idx < records.len() {
            records[idx].feats.push(feat);
        }
    }

    if records.is_empty() {
        unsafe { *out = BlAnnotatedParseResult::empty(0) };
        return;
    }

    let final_records = if has_ext_seqs == 0 && !fasta_order.is_empty() {
        let mut seen = vec![false; records.len()];
        let mut order = Vec::with_capacity(records.len());
        for &idx in &fasta_order {
            if !seen[idx] {
                seen[idx] = true;
                order.push(idx);
            }
        }
        for &idx in &gff_seq_order {
            if !seen[idx] {
                seen[idx] = true;
                order.push(idx);
            }
        }
        for (idx, &s) in seen.iter().enumerate() {
            if !s {
                order.push(idx);
            }
        }
        let mut slots: Vec<Option<RawRecord>> = records.into_iter().map(Some).collect();
        order.into_iter().filter_map(|i| slots[i].take()).collect()
    } else {
        records
    };

    unsafe { *out = pack_records_into_result(final_records) };
}
