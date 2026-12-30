//! High-performance 1-pass INSDC GenBank (`.gb`, `.gbk`, `.gbff`) flat-file parser
//! supporting circular origin-wrapping `join(...)` features and zero-copy `BlBuf` packing.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use core::ptr;

use crate::io::annot::{
    BlAnnotatedParseResult, FK_SOURCE, FK_UNKNOWN, RawFeat, RawRecord, pack_records_into_result,
    resolve_feature_key, trim_ascii_ws,
};
use crate::soa::ascii::parse_u32_digits;
use crate::soa::buf::slice_or_empty;
#[cfg(target_arch = "aarch64")]
use crate::soa::simd::neon_movemask_nibble;
use crate::soa::simd::{find_byte, find_newline, find_subslice_simd};

const FEATURE_INDENT: &[u8] = b"     ";
const QUAL_INDENT: &[u8] = b"                     ";

#[inline]
fn count_trailing_quotes(raw: &[u8]) -> usize {
    let mut i = raw.len();
    while i > 0 && raw[i - 1] == b'"' {
        i -= 1;
    }
    raw.len() - i
}

#[inline]
fn unescape_double_quotes(raw: &[u8]) -> Vec<u8> {
    let Some(first_q) = find_byte(raw, b'"') else {
        return raw.to_vec();
    };
    if find_subslice_simd(&raw[first_q..], b"\"\"").is_none() {
        return raw.to_vec();
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut cur = 0usize;
    while let Some(rel) = find_subslice_simd(&raw[cur..], b"\"\"") {
        let pos = cur + rel;
        out.extend_from_slice(&raw[cur..pos + 1]);
        cur = pos + 2;
    }
    out.extend_from_slice(&raw[cur..]);
    out
}

#[inline]
fn strip_spaces_tabs(raw: &[u8]) -> Vec<u8> {
    raw.iter()
        .copied()
        .filter(|&b| b != b' ' && b != b'\t')
        .collect()
}

fn find_biosample_token(line: &[u8]) -> Option<Vec<u8>> {
    let pat = b"biosample:";
    if line.len() < pat.len() {
        return None;
    }
    for i in 0..=line.len() - pat.len() {
        if line[i..i + pat.len()].eq_ignore_ascii_case(pat) {
            let mut p = i + pat.len();
            while p < line.len() && line[p].is_ascii_whitespace() {
                p += 1;
            }
            let s = p;
            while p < line.len() && (line[p].is_ascii_alphanumeric() || line[p] == b'_') {
                p += 1;
            }
            if p > s {
                return Some(line[s..p].to_vec());
            }
        }
    }
    None
}

fn parse_locus_line(line: &[u8]) -> Result<(Vec<u8>, bool), ()> {
    let tokens: Vec<&[u8]> = line
        .split(u8::is_ascii_whitespace)
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.len() < 2 {
        return Ok((b"unknown".to_vec(), false));
    }
    let mut locus_id = tokens[1];
    let rest = &tokens[2..];
    if !rest.is_empty()
        && (rest[0].eq_ignore_ascii_case(b"bp")
            || rest[0].eq_ignore_ascii_case(b"nt")
            || rest[0].eq_ignore_ascii_case(b"aa")
            || rest[0].eq_ignore_ascii_case(b"rc"))
        && !locus_id.iter().all(u8::is_ascii_digit)
    {
        let mut te = locus_id.len();
        while te > 0 && locus_id[te - 1].is_ascii_digit() {
            te -= 1;
        }
        if te > 0 {
            locus_id = &locus_id[..te];
        }
    }
    if rest.iter().any(|t| t.eq_ignore_ascii_case(b"aa")) {
        return Err(());
    }
    let is_circular = rest.iter().any(|t| {
        t.eq_ignore_ascii_case(b"circular")
            || (t.len() >= 8 && t[t.len() - 8..].eq_ignore_ascii_case(b"circular"))
    });
    Ok((locus_id.to_vec(), is_circular))
}

fn unwrap_outer<'a>(expr: &'a [u8], prefix: &[u8]) -> Option<&'a [u8]> {
    if !(expr.starts_with(prefix) && expr.ends_with(b")")) {
        return None;
    }
    let mut depth = 1i32;
    for &b in &expr[prefix.len()..expr.len() - 1] {
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                return None;
            }
        }
    }
    if depth == 1 {
        Some(&expr[prefix.len()..expr.len() - 1])
    } else {
        None
    }
}

fn parse_insdc_location(
    raw_loc: &[u8],
    is_circular: bool,
    seq_len: usize,
) -> Option<(i32, i32, i8, bool, bool, Vec<u8>)> {
    let loc: Vec<u8> = raw_loc
        .iter()
        .copied()
        .filter(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        .collect();
    if loc.is_empty() || loc.contains(&b':') || loc.contains(&b'^') {
        return None;
    }
    if loc.windows(6).any(|w| w.eq_ignore_ascii_case(b"one-of"))
        || loc.windows(4).any(|w| w.eq_ignore_ascii_case(b"gap("))
    {
        return None;
    }

    let mut outer_comp = false;
    let mut is_compound = false;
    let mut expr: &[u8] = &loc;
    for _ in 0..2 {
        if let Some(inner) = unwrap_outer(expr, b"complement(") {
            outer_comp = !outer_comp;
            expr = inner;
        } else if let Some(inner) = unwrap_outer(expr, b"join(") {
            is_compound = true;
            expr = inner;
        } else if let Some(inner) = unwrap_outer(expr, b"order(") {
            is_compound = true;
            expr = inner;
        } else {
            break;
        }
    }

    let parts: Vec<&[u8]> = expr.split(|&b| b == b',').collect();
    if !is_compound && parts.len() > 1 {
        return None;
    }

    let mut segs: Vec<(i64, i64)> = Vec::with_capacity(parts.len());
    let mut seg_comps: Vec<bool> = Vec::with_capacity(parts.len());
    let mut has_partial = false;

    for part in parts {
        let mut seg_comp = outer_comp;
        let mut seg = part;
        if let Some(rest) = seg
            .strip_prefix(b"complement(")
            .and_then(|s| s.strip_suffix(b")"))
        {
            seg_comp = !seg_comp;
            seg = rest;
        }
        if seg.is_empty() || seg.contains(&b'(') || seg.contains(&b')') {
            return None;
        }
        let clean: Vec<u8> = if seg.contains(&b'<') || seg.contains(&b'>') {
            has_partial = true;
            seg.iter()
                .copied()
                .filter(|&b| b != b'<' && b != b'>')
                .collect()
        } else {
            seg.to_vec()
        };

        let (s1, e1) = if let Some(dots) = find_subslice_simd(&clean, b"..") {
            let s_v = parse_u32_digits(&clean[..dots])?;
            let e_v = parse_u32_digits(&clean[dots + 2..])?;
            (i64::from(s_v), i64::from(e_v))
        } else {
            let v = parse_u32_digits(&clean)?;
            (i64::from(v), i64::from(v))
        };
        if s1 < 1 || e1 < s1 {
            return None;
        }
        segs.push((s1 - 1, e1));
        seg_comps.push(seg_comp);
    }

    let first_comp = seg_comps[0];
    if seg_comps.iter().any(|&c| c != first_comp) {
        return None;
    }
    let strand = if first_comp { -1i8 } else { 1i8 };

    if segs.len() == 1 {
        return Some((
            segs[0].0 as i32,
            segs[0].1 as i32,
            strand,
            has_partial,
            is_compound,
            loc,
        ));
    }

    let desc_rev = first_comp && !outer_comp;
    let is_strictly_collinear = (0..segs.len() - 1).all(|i| {
        if desc_rev {
            segs[i].0 > segs[i + 1].0 && segs[i].1 > segs[i + 1].1
        } else {
            segs[i].0 < segs[i + 1].0 && segs[i].1 < segs[i + 1].1
        }
    });

    if is_strictly_collinear {
        let min_s = segs.iter().map(|&(s, _)| s).min()? as i32;
        let max_e = segs.iter().map(|&(_, e)| e).max()? as i32;
        return Some((min_s, max_e, strand, has_partial, is_compound, loc));
    }

    if is_circular && seq_len > 0 {
        let slen = seq_len as i64;
        if segs.iter().any(|&(_, e)| e > slen) {
            return None;
        }
        if !desc_rev {
            let breaks: Vec<usize> = (0..segs.len() - 1)
                .filter(|&i| !(segs[i].0 < segs[i + 1].0 && segs[i].1 < segs[i + 1].1))
                .collect();
            if breaks.len() == 1 {
                let brk = breaks[0];
                let mut lifted = segs.clone();
                for item in &mut lifted[brk + 1..] {
                    item.0 += slen;
                    item.1 += slen;
                }
                let ok_lifted = (0..lifted.len() - 1)
                    .all(|i| lifted[i].0 < lifted[i + 1].0 && lifted[i].1 < lifted[i + 1].1)
                    && lifted.last().is_some_and(|&(_, e)| e - lifted[0].0 <= slen);
                if ok_lifted {
                    let min_s = lifted[0].0 as i32;
                    let max_e = lifted[lifted.len() - 1].1 as i32;
                    return Some((min_s, max_e, strand, has_partial, is_compound, loc));
                }
            }
        } else {
            let breaks: Vec<usize> = (0..segs.len() - 1)
                .filter(|&i| !(segs[i].0 > segs[i + 1].0 && segs[i].1 > segs[i + 1].1))
                .collect();
            if breaks.len() == 1 {
                let brk = breaks[0];
                let mut lifted = segs.clone();
                for item in &mut lifted[..=brk] {
                    item.0 += slen;
                    item.1 += slen;
                }
                let ok_lifted = (0..lifted.len() - 1)
                    .all(|i| lifted[i].0 > lifted[i + 1].0 && lifted[i].1 > lifted[i + 1].1)
                    && (lifted[0].1 - lifted[lifted.len() - 1].0 <= slen);
                if ok_lifted {
                    let min_s = lifted[lifted.len() - 1].0 as i32;
                    let max_e = lifted[0].1 as i32;
                    return Some((min_s, max_e, strand, has_partial, is_compound, loc));
                }
            }
        }
    }

    None
}

fn finalize_genbank_feature(
    raw_type: &[u8],
    loc_parts: &[&[u8]],
    raw_quals: Vec<(Vec<u8>, Vec<u8>)>,
    is_circular: bool,
    seq_len: usize,
) -> Option<RawFeat> {
    let tot_loc: usize = loc_parts.iter().map(|p| p.len()).sum();
    let mut raw_loc = Vec::with_capacity(tot_loc);
    for p in loc_parts {
        raw_loc.extend_from_slice(p);
    }
    let (start, end, strand, has_partial, is_compound, clean_loc) =
        parse_insdc_location(&raw_loc, is_circular, seq_len)?;
    let fkey = resolve_feature_key(raw_type, true);

    let mut quals = Vec::with_capacity(raw_quals.len() + 3);
    if fkey == FK_UNKNOWN && !raw_type.is_empty() {
        quals.push((b"gbkey".to_vec(), raw_type.to_vec()));
    }
    let mut has_part_q = false;
    let mut has_loc_q = false;
    for (k, v) in raw_quals {
        if k == b"partial" {
            has_part_q = true;
        } else if k == b"location" {
            has_loc_q = true;
        }
        quals.push((k, v));
    }
    if has_partial && !has_part_q {
        quals.push((b"partial".to_vec(), b"true".to_vec()));
    }
    if is_compound && !has_loc_q {
        quals.push((b"location".to_vec(), clean_loc));
    }
    Some(RawFeat {
        key: fkey,
        start,
        end,
        strand,
        quals,
    })
}

fn parse_features_block<'a>(
    lines: &[&'a [u8]],
    header_source_quals: &[(Vec<u8>, Vec<u8>)],
    is_circular: bool,
    seq_len: usize,
) -> Vec<RawFeat> {
    let mut feats: Vec<RawFeat> = Vec::new();
    let mut cur_type: &'a [u8] = b"";
    let mut loc_parts: Vec<&'a [u8]> = Vec::new();
    let mut quals: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut seen_qual = false;
    let mut in_quote = false;
    let mut q_key: Vec<u8> = Vec::new();
    let mut q_parts: Vec<Vec<u8>> = Vec::new();
    let mut enriched_source = false;

    let join_quote_parts = |key: &[u8], parts: &[Vec<u8>]| -> Vec<u8> {
        let is_tr = key == b"translation";
        let sep_len = if is_tr {
            0
        } else {
            parts.len().saturating_sub(1)
        };
        let tot: usize = parts.iter().map(Vec::len).sum::<usize>() + sep_len;
        let mut joined = Vec::with_capacity(tot);
        for (idx, p) in parts.iter().enumerate() {
            if !is_tr && idx > 0 {
                joined.push(b' ');
            }
            joined.extend_from_slice(p);
        }
        unescape_double_quotes(&joined)
    };

    let flush_current = |c_type: &[u8],
                         l_parts: &[&[u8]],
                         mut c_quals: Vec<(Vec<u8>, Vec<u8>)>,
                         enriched: &mut bool,
                         out_feats: &mut Vec<RawFeat>| {
        if c_type.is_empty() {
            return;
        }
        if !header_source_quals.is_empty()
            && !*enriched
            && resolve_feature_key(c_type, true) == FK_SOURCE
        {
            for (hk, hv) in header_source_quals {
                if !c_quals.iter().any(|(k, _)| k == hk) {
                    c_quals.push((hk.clone(), hv.clone()));
                }
            }
            *enriched = true;
        }
        if let Some(f) = finalize_genbank_feature(c_type, l_parts, c_quals, is_circular, seq_len) {
            out_feats.push(f);
        }
    };

    for &raw_line in lines {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if trim_ascii_ws(line).is_empty() {
            continue;
        }
        if line.len() > 5 && line.starts_with(FEATURE_INDENT) && line[5] != b' ' {
            if in_quote {
                quals.push((q_key.clone(), join_quote_parts(&q_key, &q_parts)));
                in_quote = false;
            }
            let prev_quals = core::mem::take(&mut quals);
            flush_current(
                cur_type,
                &loc_parts,
                prev_quals,
                &mut enriched_source,
                &mut feats,
            );
            let rest = trim_ascii_ws(&line[5..]);
            if let Some(ws_pos) = rest.iter().position(u8::is_ascii_whitespace) {
                cur_type = &rest[..ws_pos];
                let lp = trim_ascii_ws(&rest[ws_pos + 1..]);
                loc_parts.clear();
                if !lp.is_empty() {
                    loc_parts.push(lp);
                }
            } else {
                cur_type = rest;
                loc_parts.clear();
            }
            seen_qual = false;
            continue;
        }

        if cur_type.is_empty() || !line.starts_with(b"      ") {
            continue;
        }
        let content = if let Some(stripped) = line.strip_prefix(QUAL_INDENT) {
            stripped
        } else {
            let mut s = 0usize;
            while s < line.len() && line[s] == b' ' {
                s += 1;
            }
            &line[s..]
        };

        if in_quote {
            let mut re = content.len();
            while re > 0 && content[re - 1] == b' ' {
                re -= 1;
            }
            let rstripped = &content[..re];
            if count_trailing_quotes(rstripped) % 2 == 1 {
                let inner = &rstripped[..rstripped.len() - 1];
                q_parts.push(if q_key == b"translation" {
                    strip_spaces_tabs(inner)
                } else {
                    inner.to_vec()
                });
                quals.push((q_key.clone(), join_quote_parts(&q_key, &q_parts)));
                in_quote = false;
            } else {
                q_parts.push(if q_key == b"translation" {
                    strip_spaces_tabs(rstripped)
                } else {
                    rstripped.to_vec()
                });
            }
            continue;
        }

        if !seen_qual && !content.starts_with(b"/") {
            let lp = trim_ascii_ws(content);
            if !lp.is_empty() {
                loc_parts.push(lp);
            }
            continue;
        }

        if let Some(body) = content.strip_prefix(b"/") {
            seen_qual = true;
            let Some(eq_pos) = find_byte(body, b'=') else {
                quals.push((trim_ascii_ws(body).to_vec(), Vec::new()));
                continue;
            };
            q_key = trim_ascii_ws(&body[..eq_pos]).to_vec();
            let v_raw = &body[eq_pos + 1..];
            let mut re = v_raw.len();
            while re > 0 && v_raw[re - 1] == b' ' {
                re -= 1;
            }
            let v_rstripped = &v_raw[..re];
            if let Some(rem) = v_rstripped.strip_prefix(b"\"") {
                if count_trailing_quotes(rem) % 2 == 1 {
                    let mut inner = unescape_double_quotes(&rem[..rem.len() - 1]);
                    if q_key == b"translation" {
                        inner.retain(|&b| b != b' ' && b != b'\t');
                    }
                    quals.push((q_key.clone(), inner));
                } else {
                    in_quote = true;
                    q_parts.clear();
                    q_parts.push(if q_key == b"translation" {
                        strip_spaces_tabs(rem)
                    } else {
                        rem.to_vec()
                    });
                }
            } else {
                quals.push((q_key.clone(), trim_ascii_ws(v_rstripped).to_vec()));
            }
        }
    }

    if in_quote {
        quals.push((q_key.clone(), join_quote_parts(&q_key, &q_parts)));
    }
    flush_current(
        cur_type,
        &loc_parts,
        quals,
        &mut enriched_source,
        &mut feats,
    );

    if !enriched_source && !header_source_quals.is_empty() && seq_len > 0 {
        feats.insert(
            0,
            RawFeat {
                key: FK_SOURCE,
                start: 0,
                end: seq_len as i32,
                strand: 1,
                quals: header_source_quals.to_vec(),
            },
        );
    }
    feats
}

fn find_origin_header(rec: &[u8]) -> Option<usize> {
    let mut pos = 0usize;
    while let Some(rel) = find_subslice_simd(&rec[pos..], b"\nORIGIN") {
        let idx = pos + rel;
        let after = idx + 7;
        if after == rec.len() || matches!(rec[after], b' ' | b'\t' | b'\r' | b'\n') {
            return Some(idx);
        }
        pos = after;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn extract_origin_avx2_prefix(src: &[u8], dp: *mut u8, uppercase: bool) -> (usize, usize) {
    let n = src.len();
    let sp = src.as_ptr();
    let v_a_bias = _mm256_set1_epi8((b'a'.wrapping_sub(128)) as i8);
    let v_26_bias = _mm256_set1_epi8((26u8.wrapping_sub(128)) as i8);
    let v_32 = _mm256_set1_epi8(0x20);
    let v_slash_bias = _mm256_set1_epi8((b'/'.wrapping_sub(128)) as i8);
    let v_11_bias = _mm256_set1_epi8((11u8.wrapping_sub(128)) as i8);
    let v_sp = _mm256_set1_epi8(b' ' as i8);
    let v_nl = _mm256_set1_epi8(b'\n' as i8);
    let v_cr = _mm256_set1_epi8(b'\r' as i8);
    let v_tb = _mm256_set1_epi8(b'\t' as i8);

    let mut i = 0usize;
    let mut wp = 0usize;
    let mut tmp = [0u8; 32];

    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(sp.add(i) as *const __m256i) };
        let v_out = if uppercase {
            let is_low = _mm256_cmpgt_epi8(v_26_bias, _mm256_sub_epi8(v, v_a_bias));
            _mm256_andnot_si256(_mm256_and_si256(is_low, v_32), v)
        } else {
            v
        };
        let skip_num = _mm256_cmpgt_epi8(v_11_bias, _mm256_sub_epi8(v, v_slash_bias));
        let skip_ws1 = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sp), _mm256_cmpeq_epi8(v, v_nl));
        let skip_ws2 = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_cr), _mm256_cmpeq_epi8(v, v_tb));
        let skip = _mm256_or_si256(skip_num, _mm256_or_si256(skip_ws1, skip_ws2));
        let skip_mask = _mm256_movemask_epi8(skip) as u32;

        if skip_mask == 0 {
            unsafe { _mm256_storeu_si256(dp.add(wp) as *mut __m256i, v_out) };
            wp += 32;
        } else if skip_mask != u32::MAX {
            unsafe { _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, v_out) };
            let mut m = !skip_mask;
            let mut pos = 0usize;
            while m != 0 {
                let skip_b = m.trailing_zeros() as usize;
                pos += skip_b;
                m >>= skip_b;
                let keep_b = m.trailing_ones() as usize;
                unsafe {
                    ptr::copy_nonoverlapping(tmp.as_ptr().add(pos), dp.add(wp), keep_b);
                }
                wp += keep_b;
                pos += keep_b;
                m = m.checked_shr(keep_b as u32).unwrap_or(0);
            }
        }
        i += 32;
    }
    (i, wp)
}

fn extract_origin_seq(origin_raw: &[u8], uppercase: bool) -> Vec<u8> {
    let n = origin_raw.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let dp = out.spare_capacity_mut().as_mut_ptr() as *mut u8;
    let mut i = 0usize;
    let mut wp = 0usize;

    #[cfg(target_arch = "aarch64")]
    unsafe {
        let sp = origin_raw.as_ptr();
        let v_a = vdupq_n_u8(b'a');
        let v_26 = vdupq_n_u8(26);
        let v_32 = vdupq_n_u8(0x20);
        let v_slash = vdupq_n_u8(b'/');
        let v_11 = vdupq_n_u8(11);
        let v_sp = vdupq_n_u8(b' ');
        let v_nl = vdupq_n_u8(b'\n');
        let v_cr = vdupq_n_u8(b'\r');
        let v_tb = vdupq_n_u8(b'\t');
        let mut tmp = [0u8; 16];

        while i + 16 <= n {
            let v = vld1q_u8(sp.add(i));
            let v_out = if uppercase {
                let is_low = vcltq_u8(vsubq_u8(v, v_a), v_26);
                vbicq_u8(v, vandq_u8(is_low, v_32))
            } else {
                v
            };
            let skip_num = vcltq_u8(vsubq_u8(v, v_slash), v_11);
            let skip_ws1 = vorrq_u8(vceqq_u8(v, v_sp), vceqq_u8(v, v_nl));
            let skip_ws2 = vorrq_u8(vceqq_u8(v, v_cr), vceqq_u8(v, v_tb));
            let skip = vorrq_u8(skip_num, vorrq_u8(skip_ws1, skip_ws2));

            if vmaxvq_u8(skip) == 0 {
                vst1q_u8(dp.add(wp), v_out);
                wp += 16;
            } else {
                let keep = vmvnq_u8(skip);
                let mut m = neon_movemask_nibble(keep);
                if m != 0 {
                    vst1q_u8(tmp.as_mut_ptr(), v_out);
                    let mut pos = 0usize;
                    while m != 0 {
                        let skip_b = (m.trailing_zeros() as usize) >> 2;
                        pos += skip_b;
                        m >>= skip_b << 2;
                        let keep_b = (m.trailing_ones() as usize) >> 2;
                        ptr::copy_nonoverlapping(tmp.as_ptr().add(pos), dp.add(wp), keep_b);
                        wp += keep_b;
                        pos += keep_b;
                        m = m.checked_shr((keep_b << 2) as u32).unwrap_or(0);
                    }
                }
            }
            i += 16;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            let (ni, nwp) = unsafe { extract_origin_avx2_prefix(origin_raw, dp, uppercase) };
            i = ni;
            wp = nwp;
        }
    }

    while i < n {
        let b = origin_raw[i];
        if !matches!(b, b'\r' | b'\n' | b'\t' | b' ' | b'/'..=b'9') {
            unsafe {
                *dp.add(wp) = if uppercase && b.wrapping_sub(b'a') < 26 {
                    b & !0x20
                } else {
                    b
                };
            }
            wp += 1;
        }
        i += 1;
    }

    unsafe {
        out.set_len(wp);
    }
    out
}

#[inline]
fn is_locus_header_line(line: &[u8]) -> bool {
    line.starts_with(b"LOCUS ") || line.starts_with(b"LOCUS\t")
}

#[inline]
fn is_slash_terminator_line(line: &[u8]) -> bool {
    trim_ascii_ws(line) == b"//"
}

fn truncate_origin_body(body: &[u8]) -> &[u8] {
    const HEADERS: [&[u8]; 7] = [
        b"LOCUS",
        b"CONTIG",
        b"COMMENT",
        b"FEATURES",
        b"DEFINITION",
        b"ACCESSION",
        b"VERSION",
    ];
    let mut pos = 0usize;
    while pos < body.len() {
        let (line_end, next_pos) = match find_newline(&body[pos..]) {
            Some(rel) => (pos + rel, pos + rel + 1),
            None => (body.len(), body.len()),
        };
        let ln = body[pos..line_end]
            .strip_suffix(b"\r")
            .unwrap_or(&body[pos..line_end]);
        if is_slash_terminator_line(ln)
            || HEADERS.iter().any(|kw| {
                ln.strip_prefix(*kw)
                    .is_some_and(|r| r.first().is_some_and(|&b| b == b' ' || b == b'\t'))
            })
        {
            return &body[..pos];
        }
        pos = next_pos;
    }
    body
}

#[inline]
fn push_genbank_slice(raw_rec: &[u8], upper: bool, records: &mut Vec<RawRecord>) -> Result<(), ()> {
    if !trim_ascii_ws(raw_rec).is_empty()
        && let Some(rec) = parse_single_genbank_record(raw_rec, upper)?
    {
        records.push(rec);
    }
    Ok(())
}

fn parse_single_genbank_record(rec_raw: &[u8], uppercase: bool) -> Result<Option<RawRecord>, ()> {
    let rec = if rec_raw.starts_with(b"LOCUS") {
        rec_raw
    } else if let Some(idx) = find_subslice_simd(rec_raw, b"\nLOCUS") {
        &rec_raw[idx + 1..]
    } else {
        return Ok(None);
    };

    let (meta_block, seq_bytes) = if let Some(orig_idx) = find_origin_header(rec) {
        let meta = &rec[..orig_idx];
        let body = match find_newline(&rec[orig_idx + 1..]) {
            Some(rel_nl) => truncate_origin_body(&rec[orig_idx + 1 + rel_nl + 1..]),
            None => &[][..],
        };
        (meta, extract_origin_seq(body, uppercase))
    } else {
        (rec, Vec::new())
    };

    let mut lines: Vec<&[u8]> = Vec::new();
    let mut lpos = 0usize;
    while lpos < meta_block.len() {
        match find_newline(&meta_block[lpos..]) {
            Some(rel) => {
                lines.push(&meta_block[lpos..lpos + rel]);
                lpos += rel + 1;
            }
            None => {
                lines.push(&meta_block[lpos..]);
                break;
            }
        }
    }
    if lines.is_empty() {
        return Ok(None);
    }

    let (locus_id, is_circular) = parse_locus_line(lines[0])?;
    let mut version_id: Vec<u8> = Vec::new();
    let mut acc_id: Vec<u8> = Vec::new();
    let mut org_b: Vec<u8> = Vec::new();
    let mut lineage_parts: Vec<&[u8]> = Vec::new();
    let mut in_org = false;
    let mut pubmed_b: Vec<u8> = Vec::new();
    let mut biosample_b: Vec<u8> = Vec::new();
    let mut feat_start: Option<usize> = None;

    for (idx, &raw_ln) in lines.iter().enumerate().skip(1) {
        let ln = raw_ln.strip_suffix(b"\r").unwrap_or(raw_ln);
        if ln.starts_with(b"FEATURES") {
            feat_start = Some(idx + 1);
            break;
        }
        if in_org {
            if ln.starts_with(b"            ") {
                let tr = trim_ascii_ws(ln);
                if !tr.is_empty() {
                    lineage_parts.push(tr);
                }
                continue;
            }
            in_org = false;
        }
        if ln.starts_with(b"VERSION") {
            let mut toks = ln.split(u8::is_ascii_whitespace).filter(|t| !t.is_empty());
            let _ = toks.next();
            if let Some(v) = toks.next() {
                version_id = v.strip_suffix(b";").unwrap_or(v).to_vec();
            }
        } else if ln.starts_with(b"ACCESSION") && acc_id.is_empty() {
            let mut toks = ln.split(u8::is_ascii_whitespace).filter(|t| !t.is_empty());
            let _ = toks.next();
            if let Some(a) = toks.next() {
                acc_id = a.strip_suffix(b";").unwrap_or(a).to_vec();
            }
        } else if let Some(rest) = ln.strip_prefix(b"  ORGANISM  ") {
            org_b = trim_ascii_ws(rest).to_vec();
            in_org = true;
        } else if ln.starts_with(b" ") {
            if pubmed_b.is_empty() {
                let mut s = 0usize;
                while s < ln.len() && ln[s].is_ascii_whitespace() {
                    s += 1;
                }
                if ln[s..].starts_with(b"PUBMED") {
                    let mut toks = ln[s..]
                        .split(u8::is_ascii_whitespace)
                        .filter(|t| !t.is_empty());
                    let _ = toks.next();
                    if let Some(pm) = toks.next()
                        && pm.iter().all(u8::is_ascii_digit)
                    {
                        pubmed_b = pm.to_vec();
                    }
                    continue;
                }
            }
            if biosample_b.is_empty()
                && ln.starts_with(b"            ")
                && let Some(bs) = find_biosample_token(ln)
            {
                biosample_b = bs;
            }
        } else if biosample_b.is_empty()
            && ln.starts_with(b"DBLINK")
            && let Some(bs) = find_biosample_token(ln)
        {
            biosample_b = bs;
        }
    }

    let mut header_quals: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    if !org_b.is_empty() {
        header_quals.push((b"organism".to_vec(), org_b));
    }
    if !lineage_parts.is_empty() {
        let mut lin = Vec::new();
        for (i, p) in lineage_parts.iter().enumerate() {
            if i > 0 {
                lin.push(b' ');
            }
            lin.extend_from_slice(p);
        }
        header_quals.push((b"lineage".to_vec(), lin));
    }
    if !pubmed_b.is_empty() {
        header_quals.push((b"pubmed".to_vec(), pubmed_b));
    }
    if !biosample_b.is_empty() {
        header_quals.push((b"biosample".to_vec(), biosample_b));
    }

    let seq_id = if !version_id.is_empty() {
        version_id
    } else if !acc_id.is_empty() {
        acc_id
    } else {
        locus_id
    };

    let mut feat_lines: Vec<&[u8]> = Vec::new();
    if let Some(fs) = feat_start {
        for &ln in &lines[fs..] {
            if !ln.is_empty() && !ln.starts_with(b" ") && !trim_ascii_ws(ln).is_empty() {
                break;
            }
            feat_lines.push(ln);
        }
    }

    let seq_len = seq_bytes.len();
    let feats = if !feat_lines.is_empty() || (!header_quals.is_empty() && seq_len > 0) {
        parse_features_block(&feat_lines, &header_quals, is_circular, seq_len)
    } else {
        Vec::new()
    };

    Ok(Some(RawRecord {
        id: seq_id,
        seq: seq_bytes,
        circular: is_circular,
        feats,
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_genbank_parse(
    buf_ptr: *const u8,
    buf_len: usize,
    uppercase: u8,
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

    let upper = uppercase != 0;
    let mut records: Vec<RawRecord> = Vec::new();
    let mut rec_start = 0usize;
    let mut pos = 0usize;
    let mut seen_locus = false;
    let n = buf.len();

    while pos < n && (max_records == 0 || records.len() < max_records) {
        let (line_end, next_pos) = match find_newline(&buf[pos..]) {
            Some(rel) => (pos + rel, pos + rel + 1),
            None => (n, n),
        };
        let line = &buf[pos..line_end];
        if is_slash_terminator_line(line) {
            if push_genbank_slice(&buf[rec_start..pos], upper, &mut records).is_err() {
                unsafe { *out = BlAnnotatedParseResult::empty(1) };
                return;
            }
            rec_start = next_pos;
            seen_locus = false;
            pos = next_pos;
            continue;
        }
        if is_locus_header_line(line) {
            if seen_locus {
                if push_genbank_slice(&buf[rec_start..pos], upper, &mut records).is_err() {
                    unsafe { *out = BlAnnotatedParseResult::empty(1) };
                    return;
                }
                rec_start = pos;
                pos = next_pos;
                continue;
            }
            seen_locus = true;
        }
        pos = next_pos;
    }

    if seen_locus
        && rec_start < n
        && (max_records == 0 || records.len() < max_records)
        && push_genbank_slice(&buf[rec_start..n], upper, &mut records).is_err()
    {
        unsafe { *out = BlAnnotatedParseResult::empty(1) };
        return;
    }

    if records.is_empty() {
        unsafe { *out = BlAnnotatedParseResult::empty(0) };
        return;
    }
    unsafe { *out = pack_records_into_result(records) };
}
