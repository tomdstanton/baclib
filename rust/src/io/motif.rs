//! Shared `BlMotifsParseResult` packer and `MEME` (minimal / v4 / v5) parser & serializer.

use std::io::Write as _;

use crate::io::annot::trim_ascii_ws;
use crate::soa::ascii::{fixed_id_slice, write_u64_decimal};
use crate::soa::buf::{BlBuf, alloc_vec_with, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::{find_byte, find_newline};

pub(super) const DNA_SYMS: &[u8; 4] = b"ACGT";
pub(super) const RNA_SYMS: &[u8; 4] = b"ACGU";
pub(super) const AMINO_SYMS: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

#[repr(C)]
pub struct BlMotifsParseResult {
    pub status: u8,
    pub n_motifs: usize,
    pub k_alpha: usize,
    pub max_id: usize,
    pub ids: BlBuf,
    pub probs: BlBuf,
    pub log_odds: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
    pub symbols: BlBuf,
    pub background: BlBuf,
}

impl BlMotifsParseResult {
    #[inline]
    pub(super) const fn empty_err(status: u8) -> Self {
        Self {
            status,
            n_motifs: 0,
            k_alpha: 0,
            max_id: 1,
            ids: BlBuf::empty::<u8>(),
            probs: BlBuf::empty::<f32>(),
            log_odds: BlBuf::empty::<f32>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
            symbols: BlBuf::empty::<u8>(),
            background: BlBuf::empty::<f32>(),
        }
    }
}

pub(super) struct RawMotif {
    pub(super) id: Vec<u8>,
    pub(super) n_rows: usize,
    pub(super) flat_vals: Vec<f64>,
}

/// Canonicalize nucleotide `{A,C,G,T}` -> `b"ACGT"`, `{A,C,G,U}` -> `b"ACGU"`, and 20-AA
/// protein symbols -> `b"ACDEFGHIKLMNPQRSTVWY"`, returning `(canonical_symbols, raw_col_to_canon_col)`.
pub(super) fn canonicalize_alphabet(raw_syms: &[u8]) -> Option<(Vec<u8>, Vec<usize>)> {
    if raw_syms.is_empty() || raw_syms.len() > 128 {
        return None;
    }
    let mut up: Vec<u8> = Vec::with_capacity(raw_syms.len());
    for &b in raw_syms {
        if b <= b' ' || b > b'~' {
            return None;
        }
        let u = b.to_ascii_uppercase();
        if up.contains(&u) {
            return None;
        }
        up.push(u);
    }

    if up.len() == 4 {
        if up.iter().all(|b| DNA_SYMS.contains(b)) {
            let map = up
                .iter()
                .map(|&b| DNA_SYMS.iter().position(|&c| c == b).unwrap_or(0))
                .collect();
            return Some((DNA_SYMS.to_vec(), map));
        }
        if up.iter().all(|b| RNA_SYMS.contains(b)) {
            let map = up
                .iter()
                .map(|&b| RNA_SYMS.iter().position(|&c| c == b).unwrap_or(0))
                .collect();
            return Some((RNA_SYMS.to_vec(), map));
        }
    } else if up.len() == 20 && up.iter().all(|b| AMINO_SYMS.contains(b)) {
        let map = up
            .iter()
            .map(|&b| AMINO_SYMS.iter().position(|&c| c == b).unwrap_or(0))
            .collect();
        return Some((AMINO_SYMS.to_vec(), map));
    }

    let k = up.len();
    Some((up, (0..k).collect()))
}

#[inline]
pub(super) fn find_canon_sym(canon_syms: &[u8], raw_b: u8) -> Option<usize> {
    let u = raw_b.to_ascii_uppercase();
    if let Some(pos) = canon_syms.iter().position(|&c| c == u) {
        return Some(pos);
    }
    if canon_syms == DNA_SYMS && u == b'U' {
        return Some(3);
    }
    if canon_syms == RNA_SYMS && u == b'T' {
        return Some(3);
    }
    None
}

#[inline]
pub(super) fn parse_f64_nonneg(tok: &[u8]) -> Option<f64> {
    let s = core::str::from_utf8(tok).ok()?;
    let v = s.parse::<f64>().ok()?;
    if v.is_finite() && v >= 0.0 {
        Some(v)
    } else {
        None
    }
}

#[inline]
fn normalize_bg(raw_bg: Option<&[f64]>, k_alpha: usize) -> (Vec<f32>, Vec<f64>) {
    let k = k_alpha.max(1);
    let mut bg64 = vec![1.0 / (k as f64); k];
    if let Some(src) = raw_bg
        && src.len() == k
    {
        let mut tot = 0.0f64;
        for (i, &v) in src.iter().enumerate() {
            let c = v.max(1e-9);
            bg64[i] = c;
            tot += c;
        }
        if tot > 0.0 {
            for x in &mut bg64 {
                *x /= tot;
            }
        }
    }
    let bg_f32: Vec<f32> = bg64.iter().map(|&x| x as f32).collect();
    let bg_for_lo: Vec<f64> = bg_f32.iter().map(|&x| f64::from(x).max(1e-9)).collect();
    (bg_f32, bg_for_lo)
}

pub(super) fn pack_motifs_result(
    motifs: Vec<RawMotif>,
    symbols: Vec<u8>,
    raw_bg: Option<&[f64]>,
    pseudocount: f32,
) -> BlMotifsParseResult {
    let k_alpha = symbols.len();
    let (bg_f32, bg_lo) = normalize_bg(raw_bg, k_alpha);
    let n_motifs = motifs.len();
    if n_motifs == 0 {
        return BlMotifsParseResult {
            status: 0,
            n_motifs: 0,
            k_alpha,
            max_id: 1,
            ids: BlBuf::empty::<u8>(),
            probs: BlBuf::empty::<f32>(),
            log_odds: BlBuf::empty::<f32>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
            symbols: BlBuf::from_vec(symbols),
            background: BlBuf::from_vec(bg_f32),
        };
    }

    let mut max_id = 1usize;
    let mut offsets = Vec::with_capacity(n_motifs);
    let mut lengths = Vec::with_capacity(n_motifs);
    let mut total_len = 0usize;

    for m in &motifs {
        max_id = max_id.max(m.id.len());
        offsets.push(total_len as i32);
        lengths.push(m.n_rows as i32);
        total_len += m.n_rows;
    }

    let mut ids = vec![0u8; n_motifs * max_id];
    for (i, m) in motifs.iter().enumerate() {
        if !m.id.is_empty() {
            ids[i * max_id..i * max_id + m.id.len()].copy_from_slice(&m.id);
        }
    }

    let tot_elems = total_len * k_alpha;
    let pc = if pseudocount.is_finite() && pseudocount > 0.0 {
        f64::from(pseudocount)
    } else {
        0.0
    };
    let unif = 1.0 / (k_alpha as f64);

    let mut log_odds: Vec<f32> = Vec::with_capacity(tot_elems);
    let lo_ptr = SendMutPtr(log_odds.spare_capacity_mut().as_mut_ptr() as *mut f32);
    let motifs_ref = &motifs;
    let offs_ref = &offsets;
    let bg_ref = &bg_lo;

    let probs = unsafe {
        let p_vec = alloc_vec_with::<f32>(tot_elems, |raw_p| {
            let p_ptr = SendMutPtr(raw_p);
            parallel_for(n_motifs, 32, |ms, me| {
                let mut row_tmp = vec![0.0f64; k_alpha];
                for mi in ms..me {
                    let m = &motifs_ref[mi];
                    let row_off = offs_ref[mi] as usize;
                    for r in 0..m.n_rows {
                        let src = &m.flat_vals[r * k_alpha..(r + 1) * k_alpha];
                        let mut rsum = 0.0f64;
                        for a in 0..k_alpha {
                            let v = src[a].max(0.0) + pc;
                            row_tmp[a] = v;
                            rsum += v;
                        }
                        let base = (row_off + r) * k_alpha;
                        for a in 0..k_alpha {
                            let p = if rsum > 0.0 {
                                (row_tmp[a] / rsum) as f32
                            } else {
                                unif as f32
                            };
                            let lo = (f64::from(p).max(1e-9) / bg_ref[a]).ln() as f32;
                            *p_ptr.ptr().add(base + a) = p;
                            *lo_ptr.ptr().add(base + a) = lo;
                        }
                    }
                }
            });
        });
        log_odds.set_len(tot_elems);
        p_vec
    };

    BlMotifsParseResult {
        status: 0,
        n_motifs,
        k_alpha,
        max_id,
        ids: BlBuf::from_vec(ids),
        probs: BlBuf::from_vec(probs),
        log_odds: BlBuf::from_vec(log_odds),
        offsets: BlBuf::from_vec(offsets),
        lengths: BlBuf::from_vec(lengths),
        symbols: BlBuf::from_vec(symbols),
        background: BlBuf::from_vec(bg_f32),
    }
}

#[inline]
fn starts_with_ci(s: &[u8], prefix: &[u8]) -> bool {
    s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix)
}

#[inline]
fn is_meme_motif_header(line: &[u8]) -> bool {
    starts_with_ci(line, b"MOTIF") && (line.len() == 5 || line[5] == b' ' || line[5] == b'\t')
}

fn parse_meme_matrix_attrs(rest: &[u8]) -> (Option<usize>, Option<usize>) {
    let mut alength: Option<usize> = None;
    let mut width: Option<usize> = None;
    let toks: Vec<&[u8]> = rest
        .split(u8::is_ascii_whitespace)
        .filter(|t| !t.is_empty())
        .collect();
    let mut i = 0usize;
    while i < toks.len() {
        let t = toks[i];
        if let Some(eq_p) = find_byte(t, b'=') {
            let key = &t[..eq_p];
            let val_part = if eq_p + 1 < t.len() {
                Some(&t[eq_p + 1..])
            } else if i + 1 < toks.len() {
                i += 1;
                Some(toks[i])
            } else {
                None
            };
            if let Some(vp) = val_part
                && let Ok(vs) = core::str::from_utf8(vp)
                && let Ok(parsed) = vs.parse::<usize>()
            {
                if key.eq_ignore_ascii_case(b"alength") {
                    alength = Some(parsed);
                } else if key.eq_ignore_ascii_case(b"w") {
                    width = Some(parsed);
                }
            }
        }
        i += 1;
    }
    (alength, width)
}

fn extract_meme_block_core_syms(block_lines: &[&[u8]]) -> Vec<u8> {
    let mut raw = Vec::new();
    for &ln in block_lines {
        let code = match find_byte(ln, b'#') {
            Some(p) => trim_ascii_ws(&ln[..p]),
            None => trim_ascii_ws(ln),
        };
        if code.is_empty() || starts_with_ci(code, b"LIKE ") {
            continue;
        }
        // Ambiguous / wildcard / alias definitions contain `=` outside quotes
        let mut in_q = false;
        let mut has_eq = false;
        for &b in code {
            if b == b'"' {
                in_q = !in_q;
            } else if !in_q && b == b'=' {
                has_eq = true;
                break;
            }
        }
        if has_eq {
            continue;
        }
        for side in code.split(|&b| b == b'~') {
            let tr = trim_ascii_ws(side);
            let Some(tok) = tr.split(u8::is_ascii_whitespace).next() else {
                continue;
            };
            let unq = tok
                .strip_prefix(b"\"")
                .and_then(|s| s.strip_suffix(b"\""))
                .or_else(|| tok.strip_prefix(b"'").and_then(|s| s.strip_suffix(b"'")))
                .unwrap_or(tok);
            if unq.len() == 1 && !matches!(unq[0], b'*' | b'?' | b'.' | b'-') {
                raw.push(unq[0]);
            }
        }
    }
    raw
}

// 1. MEME Parser (`bl_meme_parse`) ------------------------------------------------------------------------------------
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_meme_parse(
    buf_ptr: *const u8,
    buf_len: usize,
    pseudocount: f32,
    max_motifs: usize,
    out: *mut BlMotifsParseResult,
) {
    if out.is_null() {
        return;
    }
    let buf = unsafe { slice_or_empty(buf_ptr, buf_len) };
    if trim_ascii_ws(buf).is_empty() {
        unsafe { *out = pack_motifs_result(Vec::new(), DNA_SYMS.to_vec(), None, pseudocount) };
        return;
    }

    let mut canon_syms: Vec<u8> = DNA_SYMS.to_vec();
    let mut col_map: Vec<usize> = vec![0, 1, 2, 3];
    let mut has_explicit_alpha = false;
    let mut seen_header = false;

    let mut raw_bg: Option<Vec<f64>> = None;
    let mut in_bg = false;
    let mut in_alpha_block = false;
    let mut alpha_block_lines: Vec<&[u8]> = Vec::new();

    let mut motifs: Vec<RawMotif> = Vec::new();
    let mut cur_id: Vec<u8> = b"Unknown".to_vec();
    let mut in_matrix = false;
    let mut expected_w: Option<usize> = None;
    let mut cur_rows = 0usize;
    let mut cur_vals: Vec<f64> = Vec::new();

    let mut pos = 0usize;
    while pos < buf.len() {
        let (nl, next_pos) = match find_newline(&buf[pos..]) {
            Some(rel) => (pos + rel, pos + rel + 1),
            None => (buf.len(), buf.len()),
        };
        let raw_line = buf[pos..nl].strip_suffix(b"\r").unwrap_or(&buf[pos..nl]);
        pos = next_pos;
        let line = trim_ascii_ws(raw_line);

        if in_alpha_block {
            if starts_with_ci(line, b"END ALPHABET") {
                let block_syms = extract_meme_block_core_syms(&alpha_block_lines);
                let Some((cs, cm)) = canonicalize_alphabet(&block_syms) else {
                    unsafe { *out = BlMotifsParseResult::empty_err(1) };
                    return;
                };
                canon_syms = cs;
                col_map = cm;
                has_explicit_alpha = true;
                in_alpha_block = false;
                alpha_block_lines.clear();
            } else {
                alpha_block_lines.push(line);
            }
            continue;
        }

        if in_matrix {
            let is_boundary = line.is_empty()
                || is_meme_motif_header(line)
                || starts_with_ci(line, b"URL")
                || starts_with_ci(line, b"log-odds matrix:")
                || starts_with_ci(line, b"regular expression")
                || line.starts_with(b"---")
                || line.starts_with(b"***");

            if line.starts_with(b"#") && cur_rows == 0 {
                continue;
            }
            if is_boundary || line.starts_with(b"#") {
                if cur_rows == 0 && expected_w != Some(0) {
                    unsafe { *out = BlMotifsParseResult::empty_err(1) };
                    return;
                }
                if cur_rows > 0 {
                    motifs.push(RawMotif {
                        id: core::mem::replace(&mut cur_id, b"Unknown".to_vec()),
                        n_rows: cur_rows,
                        flat_vals: core::mem::take(&mut cur_vals),
                    });
                }
                cur_rows = 0;
                expected_w = None;
                in_matrix = false;
                if max_motifs > 0 && motifs.len() >= max_motifs {
                    break;
                }
                if line.is_empty() || line.starts_with(b"#") {
                    continue;
                }
                // Fall through to process boundary line (`MOTIF`, `URL`, etc.) in outer parser
            } else {
                let toks: Vec<&[u8]> = line
                    .split(u8::is_ascii_whitespace)
                    .filter(|t| !t.is_empty())
                    .collect();
                if !has_explicit_alpha
                    && motifs.is_empty()
                    && cur_rows == 0
                    && raw_bg.is_none()
                    && toks.len() == 20
                {
                    canon_syms = AMINO_SYMS.to_vec();
                    col_map = (0..20).collect();
                    has_explicit_alpha = true;
                }
                let k = canon_syms.len();
                if toks.len() != k {
                    unsafe { *out = BlMotifsParseResult::empty_err(1) };
                    return;
                }
                let base = cur_vals.len();
                cur_vals.resize(base + k, 0.0);
                for (c, &tok) in toks.iter().enumerate() {
                    let Some(v) = parse_f64_nonneg(tok) else {
                        unsafe { *out = BlMotifsParseResult::empty_err(1) };
                        return;
                    };
                    cur_vals[base + col_map[c]] = v;
                }
                cur_rows += 1;
                continue;
            }
        }

        if in_bg {
            if line.is_empty() {
                if raw_bg.is_some() {
                    in_bg = false;
                }
                continue;
            }
            if line.starts_with(b"#") {
                continue;
            }
            if is_meme_motif_header(line)
                || starts_with_ci(line, b"ALPHABET")
                || starts_with_ci(line, b"strands:")
            {
                in_bg = false;
            } else {
                let toks: Vec<&[u8]> = line
                    .split(u8::is_ascii_whitespace)
                    .filter(|t| !t.is_empty())
                    .collect();
                if toks.len() >= 2 && toks.len().is_multiple_of(2) {
                    let k = canon_syms.len();
                    let bg_vec = raw_bg.get_or_insert_with(|| vec![1.0 / (k as f64); k]);
                    let mut pair_ok = true;
                    for pair in toks.as_chunks::<2>().0 {
                        if pair[0].len() != 1 {
                            pair_ok = false;
                            break;
                        }
                        let Some(fv) = parse_f64_nonneg(pair[1]) else {
                            unsafe { *out = BlMotifsParseResult::empty_err(1) };
                            return;
                        };
                        if let Some(idx) = find_canon_sym(&canon_syms, pair[0][0]) {
                            bg_vec[idx] = fv;
                        }
                    }
                    if pair_ok {
                        continue;
                    }
                }
                in_bg = false;
            }
        }

        if line.is_empty() || line.starts_with(b"#") {
            continue;
        }
        if starts_with_ci(line, b"MEME version") || starts_with_ci(line, b"strands:") {
            seen_header = true;
            continue;
        }
        if starts_with_ci(line, b"ALPHABET") {
            seen_header = true;
            let rest = trim_ascii_ws(&line[8..]);
            if let Some(after_eq) = rest.strip_prefix(b"=") {
                let clean_end = find_byte(after_eq, b'#').unwrap_or(after_eq.len());
                let raw_s: Vec<u8> = after_eq[..clean_end]
                    .iter()
                    .copied()
                    .filter(|&b| !b.is_ascii_whitespace() && b != b'"' && b != b'\'')
                    .collect();
                let Some((cs, cm)) = canonicalize_alphabet(&raw_s) else {
                    unsafe { *out = BlMotifsParseResult::empty_err(1) };
                    return;
                };
                canon_syms = cs;
                col_map = cm;
                has_explicit_alpha = true;
            } else if rest.is_empty() || rest.starts_with(b"\"") || rest.starts_with(b"'") {
                in_alpha_block = true;
                alpha_block_lines.clear();
            }
            continue;
        }
        if starts_with_ci(line, b"Background letter frequencies") {
            seen_header = true;
            in_bg = true;
            continue;
        }
        if is_meme_motif_header(line) {
            if max_motifs > 0 && motifs.len() >= max_motifs {
                break;
            }
            let mut toks = line
                .split(u8::is_ascii_whitespace)
                .filter(|t| !t.is_empty());
            let _ = toks.next();
            cur_id = match toks.next() {
                Some(id_tok) => id_tok.to_vec(),
                None => format!("motif_{}", motifs.len() + 1).into_bytes(),
            };
            continue;
        }
        if starts_with_ci(line, b"letter-probability matrix:") {
            if max_motifs > 0 && motifs.len() >= max_motifs {
                break;
            }
            let (al_opt, w_opt) = parse_meme_matrix_attrs(&line[26..]);
            if let Some(al) = al_opt {
                if has_explicit_alpha {
                    if al != canon_syms.len() {
                        unsafe { *out = BlMotifsParseResult::empty_err(1) };
                        return;
                    }
                } else if motifs.is_empty() {
                    if al == 4 {
                        canon_syms = DNA_SYMS.to_vec();
                        col_map = vec![0, 1, 2, 3];
                        has_explicit_alpha = true;
                    } else if al == 20 {
                        canon_syms = AMINO_SYMS.to_vec();
                        col_map = (0..20).collect();
                        has_explicit_alpha = true;
                    } else {
                        unsafe { *out = BlMotifsParseResult::empty_err(1) };
                        return;
                    }
                }
            }
            expected_w = w_opt;
            cur_rows = 0;
            cur_vals.clear();
            if w_opt == Some(0) {
                motifs.push(RawMotif {
                    id: core::mem::replace(&mut cur_id, b"Unknown".to_vec()),
                    n_rows: 0,
                    flat_vals: Vec::new(),
                });
                expected_w = None;
            } else {
                in_matrix = true;
            }
            continue;
        }
    }

    if in_alpha_block {
        unsafe { *out = BlMotifsParseResult::empty_err(1) };
        return;
    }
    if in_matrix {
        if cur_rows == 0 {
            unsafe { *out = BlMotifsParseResult::empty_err(1) };
            return;
        }
        if max_motifs == 0 || motifs.len() < max_motifs {
            motifs.push(RawMotif {
                id: cur_id,
                n_rows: cur_rows,
                flat_vals: cur_vals,
            });
        }
    }

    if motifs.is_empty() && !seen_header {
        unsafe { *out = BlMotifsParseResult::empty_err(1) };
        return;
    }

    unsafe {
        *out = pack_motifs_result(motifs, canon_syms, raw_bg.as_deref(), pseudocount);
    }
}

// 2. Fast Fixed-Point Formatting Helper -----------------------------------------------------------------------------
#[inline]
pub(super) fn write_f64_fixed6(val: f64, trim_zeros: bool, out: &mut Vec<u8>) {
    if !val.is_finite() || val < 0.0 {
        out.extend_from_slice(if trim_zeros { b"0" } else { b"0.000000" });
        return;
    }
    if val >= 1e12 {
        let _ = write!(out, "{val:.6}");
        return;
    }
    let scaled = (val * 1_000_000.0).round() as u64;
    let int_part = scaled / 1_000_000;
    let mut frac = (scaled % 1_000_000) as u32;
    write_u64_decimal(int_part, out);
    if trim_zeros && frac == 0 {
        return;
    }
    out.push(b'.');
    let mut digs = [b'0'; 6];
    for idx in (0..6).rev() {
        digs[idx] = b'0' + ((frac % 10) as u8);
        frac /= 10;
    }
    let mut end = 6usize;
    if trim_zeros {
        while end > 0 && digs[end - 1] == b'0' {
            end -= 1;
        }
    }
    out.extend_from_slice(&digs[..end]);
}

// 3. MEME v5 Formatter (`bl_meme_format`) -----------------------------------------------------------------------------
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_meme_format(
    ids_ptr: *const u8,
    n_motifs: usize,
    id_stride: usize,
    probs_ptr: *const f32,
    total_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    symbols_ptr: *const u8,
    k_alpha: usize,
    bg_ptr: *const f32,
    strands_both: u8,
    include_header: u8,
) -> BlBuf {
    let syms_in = unsafe { slice_or_empty(symbols_ptr, k_alpha) };
    let eff_syms: &[u8] = if syms_in.is_empty() {
        DNA_SYMS
    } else {
        syms_in
    };
    let k = eff_syms.len();

    let ids = unsafe { slice_or_empty(ids_ptr, n_motifs.saturating_mul(id_stride)) };
    let probs = unsafe { slice_or_empty(probs_ptr, total_len.saturating_mul(k)) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_motifs) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_motifs) };

    let hdr_cap = if include_header != 0 { 192 } else { 0 };
    let mut out = Vec::with_capacity(hdr_cap + n_motifs * 64 + total_len * k * 10);
    if include_header != 0 {
        let bg_in = unsafe { slice_or_empty(bg_ptr, k) };
        out.extend_from_slice(b"MEME version 5\n\nALPHABET= ");
        out.extend_from_slice(eff_syms);
        out.extend_from_slice(b"\n\n");

        let is_nuc = eff_syms == DNA_SYMS || eff_syms == RNA_SYMS;
        if is_nuc {
            if strands_both != 0 {
                out.extend_from_slice(b"strands: + -\n\n");
            } else {
                out.extend_from_slice(b"strands: +\n\n");
            }
        }

        out.extend_from_slice(b"Background letter frequencies\n");
        let def_bg = 1.0 / (k as f64);
        for (a, &sym) in eff_syms.iter().enumerate() {
            if a > 0 {
                out.push(if a % 10 == 0 { b'\n' } else { b' ' });
            }
            out.push(sym);
            out.push(b' ');
            let bv = if a < bg_in.len() {
                f64::from(bg_in[a])
            } else {
                def_bg
            };
            write_f64_fixed6(bv, false, &mut out);
        }
        out.extend_from_slice(b"\n\n");
    }

    for m in 0..n_motifs {
        let mid = fixed_id_slice(ids, m, id_stride, true);
        out.extend_from_slice(b"MOTIF ");
        if mid.is_empty() {
            out.extend_from_slice(b"motif_");
            write_u64_decimal((m + 1) as u64, &mut out);
        } else {
            out.extend_from_slice(mid);
        }
        out.push(b'\n');

        let off = offsets[m].max(0) as usize;
        let ln = lengths[m].max(0) as usize;
        let end_r = off.saturating_add(ln).min(total_len);
        let eff_w = end_r.saturating_sub(off);

        out.extend_from_slice(b"letter-probability matrix: alength= ");
        write_u64_decimal(k as u64, &mut out);
        out.extend_from_slice(b" w= ");
        write_u64_decimal(eff_w as u64, &mut out);
        out.push(b'\n');

        for r in off..end_r {
            let row = &probs[r * k..(r + 1) * k];
            for (a, &pv) in row.iter().enumerate() {
                if a > 0 {
                    out.extend_from_slice(b"  ");
                } else {
                    out.push(b' ');
                }
                write_f64_fixed6(f64::from(pv), false, &mut out);
            }
            out.push(b'\n');
        }
        out.push(b'\n');
    }

    BlBuf::from_vec(out)
}
