//! `TRANSFAC` and `JASPAR-TRANSFAC` motif matrix parser & serializer (`bl_transfac_*`).

use crate::io::annot::trim_ascii_ws;
use crate::io::motif::{
    BlMotifsParseResult, DNA_SYMS, RawMotif, canonicalize_alphabet, pack_motifs_result,
    parse_f64_nonneg, write_f64_fixed6,
};
use crate::soa::ascii::{fixed_id_slice, write_u64_decimal};
use crate::soa::buf::{BlBuf, slice_or_empty};
use crate::soa::simd::find_newline;

// 4. TRANSFAC / JASPAR-TRANSFAC Parser (`bl_transfac_parse`) ----------------------------------------------------------
#[inline]
fn is_tf_tag(line: &[u8], tag2: &[u8; 2]) -> bool {
    line.len() >= 2
        && line[..2].eq_ignore_ascii_case(tag2)
        && (line.len() == 2 || line[2] == b' ' || line[2] == b'\t')
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_transfac_parse(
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

    let mut batch_canon: Option<Vec<u8>> = None;
    let mut motifs: Vec<RawMotif> = Vec::new();
    let mut seen_tf_syntax = false;

    let mut cur_id: Vec<u8> = Vec::new();
    let mut cur_ac: Vec<u8> = Vec::new();
    let mut cur_col_map: Option<Vec<usize>> = None;
    let mut cur_rows = 0usize;
    let mut cur_vals: Vec<f64> = Vec::new();

    let resolve_cur_name = |cid: &[u8], cac: &[u8], next_idx: usize| -> Vec<u8> {
        if !cid.is_empty() {
            cid.to_vec()
        } else if !cac.is_empty() {
            cac.to_vec()
        } else {
            format!("motif_{next_idx}").into_bytes()
        }
    };

    let mut pos = 0usize;
    while pos < buf.len() {
        let (nl, next_pos) = match find_newline(&buf[pos..]) {
            Some(rel) => (pos + rel, pos + rel + 1),
            None => (buf.len(), buf.len()),
        };
        let raw_line = buf[pos..nl].strip_suffix(b"\r").unwrap_or(&buf[pos..nl]);
        pos = next_pos;
        let line = trim_ascii_ws(raw_line);

        if line.is_empty() || line.starts_with(b"#") {
            continue;
        }
        if line.starts_with(b"//") {
            seen_tf_syntax = true;
            if cur_rows > 0 {
                let name = resolve_cur_name(&cur_id, &cur_ac, motifs.len() + 1);
                motifs.push(RawMotif {
                    id: name,
                    n_rows: cur_rows,
                    flat_vals: core::mem::take(&mut cur_vals),
                });
                if max_motifs > 0 && motifs.len() >= max_motifs {
                    break;
                }
            } else if cur_col_map.is_some() {
                unsafe { *out = BlMotifsParseResult::empty_err(1) };
                return;
            }
            cur_id.clear();
            cur_ac.clear();
            cur_col_map = None;
            cur_rows = 0;
            cur_vals.clear();
            continue;
        }

        if is_tf_tag(line, b"ID") {
            seen_tf_syntax = true;
            if cur_rows > 0 {
                let name = resolve_cur_name(&cur_id, &cur_ac, motifs.len() + 1);
                motifs.push(RawMotif {
                    id: name,
                    n_rows: cur_rows,
                    flat_vals: core::mem::take(&mut cur_vals),
                });
                cur_ac.clear();
                cur_col_map = None;
                cur_rows = 0;
                if max_motifs > 0 && motifs.len() >= max_motifs {
                    break;
                }
            }
            cur_id = trim_ascii_ws(&line[2..]).to_vec();
            continue;
        }

        if is_tf_tag(line, b"AC") {
            seen_tf_syntax = true;
            if cur_rows > 0 {
                let name = resolve_cur_name(&cur_id, &cur_ac, motifs.len() + 1);
                motifs.push(RawMotif {
                    id: name,
                    n_rows: cur_rows,
                    flat_vals: core::mem::take(&mut cur_vals),
                });
                cur_id.clear();
                cur_col_map = None;
                cur_rows = 0;
                if max_motifs > 0 && motifs.len() >= max_motifs {
                    break;
                }
            }
            let ac_raw = trim_ascii_ws(&line[2..]);
            cur_ac = ac_raw
                .strip_suffix(b";")
                .map_or(ac_raw, trim_ascii_ws)
                .to_vec();
            continue;
        }

        if is_tf_tag(line, b"P0") || is_tf_tag(line, b"PO") {
            seen_tf_syntax = true;
            let mut hdr_syms: Vec<u8> = Vec::new();
            for (ti, tok) in line[2..]
                .split(u8::is_ascii_whitespace)
                .filter(|t| !t.is_empty())
                .enumerate()
            {
                if tok.len() == 1 {
                    hdr_syms.push(tok[0]);
                } else if ti > 0 {
                    break;
                } else {
                    unsafe { *out = BlMotifsParseResult::empty_err(1) };
                    return;
                }
            }
            let Some((cs, cm)) = canonicalize_alphabet(&hdr_syms) else {
                unsafe { *out = BlMotifsParseResult::empty_err(1) };
                return;
            };
            if let Some(ref existing) = batch_canon {
                if existing != &cs {
                    unsafe { *out = BlMotifsParseResult::empty_err(2) };
                    return;
                }
            } else {
                batch_canon = Some(cs);
            }
            cur_col_map = Some(cm);
            cur_rows = 0;
            cur_vals.clear();
            continue;
        }

        if line[0].is_ascii_digit() {
            let toks: Vec<&[u8]> = line
                .split(u8::is_ascii_whitespace)
                .filter(|t| !t.is_empty())
                .collect();
            if toks.is_empty() || !toks[0].iter().all(u8::is_ascii_digit) {
                unsafe { *out = BlMotifsParseResult::empty_err(1) };
                return;
            }
            let Some(ref cm) = cur_col_map else {
                unsafe { *out = BlMotifsParseResult::empty_err(1) };
                return;
            };
            let k = cm.len();
            if toks.len() != 1 + k && toks.len() != 1 + k + 1 {
                unsafe { *out = BlMotifsParseResult::empty_err(1) };
                return;
            }
            let base = cur_vals.len();
            cur_vals.resize(base + k, 0.0);
            for c in 0..k {
                let Some(v) = parse_f64_nonneg(toks[1 + c]) else {
                    unsafe { *out = BlMotifsParseResult::empty_err(1) };
                    return;
                };
                cur_vals[base + cm[c]] = v;
            }
            cur_rows += 1;
            continue;
        }

        if line.len() >= 2
            && line[0].is_ascii_alphabetic()
            && line[1].is_ascii_alphanumeric()
            && (line.len() == 2 || line[2] == b' ' || line[2] == b'\t')
        {
            seen_tf_syntax = true;
            continue;
        }

        unsafe { *out = BlMotifsParseResult::empty_err(1) };
        return;
    }

    if cur_rows > 0 && (max_motifs == 0 || motifs.len() < max_motifs) {
        let name = resolve_cur_name(&cur_id, &cur_ac, motifs.len() + 1);
        motifs.push(RawMotif {
            id: name,
            n_rows: cur_rows,
            flat_vals: cur_vals,
        });
    } else if cur_col_map.is_some()
        && cur_rows == 0
        && (max_motifs == 0 || motifs.len() < max_motifs)
    {
        unsafe { *out = BlMotifsParseResult::empty_err(1) };
        return;
    }

    if motifs.is_empty() && !seen_tf_syntax {
        unsafe { *out = BlMotifsParseResult::empty_err(1) };
        return;
    }

    let final_syms = batch_canon.unwrap_or_else(|| DNA_SYMS.to_vec());
    unsafe {
        *out = pack_motifs_result(motifs, final_syms, None, pseudocount);
    }
}

// 5. TRANSFAC Formatter (`bl_transfac_format`) ------------------------------------------------------------------------
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_transfac_format(
    ids_ptr: *const u8,
    n_motifs: usize,
    id_stride: usize,
    probs_ptr: *const f32,
    total_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    symbols_ptr: *const u8,
    k_alpha: usize,
    scale: f32,
) -> BlBuf {
    if n_motifs == 0 {
        return BlBuf::empty::<u8>();
    }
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
    let eff_scale = if scale.is_finite() && scale > 0.0 {
        f64::from(scale)
    } else {
        1.0
    };

    let mut out = Vec::with_capacity(n_motifs * 64 + total_len * k * 10);
    for m in 0..n_motifs {
        let mid = fixed_id_slice(ids, m, id_stride, true);
        out.extend_from_slice(b"ID ");
        if mid.is_empty() {
            out.extend_from_slice(b"motif_");
            write_u64_decimal((m + 1) as u64, &mut out);
        } else {
            out.extend_from_slice(mid);
        }
        out.extend_from_slice(b"\nBF unknown\nP0");
        for &sym in eff_syms {
            out.push(b' ');
            out.push(sym);
        }
        out.push(b'\n');

        let off = offsets[m].max(0) as usize;
        let ln = lengths[m].max(0) as usize;
        let end_r = off.saturating_add(ln).min(total_len);
        for (ri, r) in (off..end_r).enumerate() {
            let idx_1 = (ri + 1) as u64;
            if idx_1 < 10 {
                out.push(b'0');
            }
            write_u64_decimal(idx_1, &mut out);
            let row = &probs[r * k..(r + 1) * k];
            for &pv in row {
                out.push(b' ');
                write_f64_fixed6(f64::from(pv) * eff_scale, true, &mut out);
            }
            out.push(b'\n');
        }
        out.extend_from_slice(b"XX\n//\n");
    }

    BlBuf::from_vec(out)
}
