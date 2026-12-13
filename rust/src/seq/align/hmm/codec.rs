//! Plan7 `.hmm` ASCII parser & serializer, single-sequence BLOSUM62 model builder, and MSV/Viterbi/Forward calibration.

use std::io::Write;

use crate::soa::ascii::fixed_id_slice;
use crate::soa::buf::{BlBuf, BlSeqsView, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map};
use crate::soa::simd::find_newline;

use super::*;

#[inline]
pub(super) fn model_needs_calibration(compo20: &[f32], stats12: &[f32]) -> bool {
    if compo20.len() < 20 || stats12.len() < 12 || !compo20[0].is_finite() || compo20[0] < 0.0 {
        return true;
    }
    !(stats12[0].is_finite()
        && stats12[0] > 0.0
        && stats12[1].is_finite()
        && stats12[8].is_finite()
        && stats12[9].is_finite()
        && stats12[9] > 0.0
        && stats12[10].is_finite()
        && stats12[11].is_finite()
        && stats12[11] > 0.0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn calibrate_missing_models(
    offsets: &[i32],
    lengths: &[i32],
    match_em: &[f32],
    ins_em: &[f32],
    trans: &[f32],
    entry_ins: &[f32],
    entry_trans: &[f32],
    seed: u32,
    compo: &mut [f32],
    stats12: &mut [f32],
) -> bool {
    let n_models = lengths.len();
    if n_models == 0 {
        return true;
    }
    if offsets.len() < n_models
        || entry_ins.len() < n_models.saturating_mul(20)
        || entry_trans.len() < n_models.saturating_mul(7)
        || compo.len() < n_models.saturating_mul(20)
        || stats12.len() < n_models.saturating_mul(12)
    {
        return false;
    }

    let mut todo_indices = Vec::new();
    for i in 0..n_models {
        let len_i = lengths[i];
        let off_i = offsets[i];
        if len_i < 0 || off_i < 0 {
            return false;
        }
        if len_i == 0 {
            continue;
        }
        let m_u = len_i as usize;
        let off_u = off_i as usize;
        let Some(end_u) = off_u.checked_add(m_u) else {
            return false;
        };
        if end_u.saturating_mul(20) > match_em.len()
            || end_u.saturating_mul(20) > ins_em.len()
            || end_u.saturating_mul(7) > trans.len()
        {
            return false;
        }
        if model_needs_calibration(&compo[i * 20..(i + 1) * 20], &stats12[i * 12..(i + 1) * 12]) {
            todo_indices.push(i);
        }
    }
    if todo_indices.is_empty() {
        return true;
    }
    ensure_hmmer_init();
    let eff_seed = if seed == 0 { 42 } else { seed };
    let compo_p = SendMutPtr(compo.as_mut_ptr());
    let stats_p = SendMutPtr(stats12.as_mut_ptr());
    let failed = std::sync::atomic::AtomicBool::new(false);

    parallel_for(todo_indices.len(), 1, |s, e| {
        for &i in &todo_indices[s..e] {
            let off = offsets[i] as usize;
            let m = lengths[i];
            let rc = unsafe {
                hmmer_calibrate_model(
                    m,
                    match_em.as_ptr().add(off * 20),
                    ins_em.as_ptr().add(off * 20),
                    trans.as_ptr().add(off * 7),
                    entry_ins.as_ptr().add(i * 20),
                    entry_trans.as_ptr().add(i * 7),
                    eff_seed,
                    compo_p.ptr().add(i * 20),
                    stats_p.ptr().add(i * 12),
                )
            };
            if rc != 0 {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    });
    !failed.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
fn parse_neg_ln_prob(tok: &[u8]) -> Option<f32> {
    if tok == b"*" {
        return Some(0.0);
    }
    let s = core::str::from_utf8(tok).ok()?;
    let v = s.parse::<f32>().ok()?;
    if !v.is_finite() {
        return None;
    }
    Some((-v).exp().clamp(0.0, 1.0))
}

#[inline]
fn parse_prob_vec<'a, const N: usize>(
    tokens: &mut impl Iterator<Item = &'a [u8]>,
    out: &mut [f32; N],
) -> bool {
    for slot in out.iter_mut() {
        let Some(tok) = tokens.next() else {
            return false;
        };
        let Some(p) = parse_neg_ln_prob(tok) else {
            return false;
        };
        *slot = p;
    }
    true
}

#[inline]
fn parse_f32_clean(tok: &[u8]) -> Option<f32> {
    let clean = tok.strip_suffix(b";").unwrap_or(tok);
    core::str::from_utf8(clean).ok()?.parse::<f32>().ok()
}

#[inline]
fn map_hmmer_trans_to_baclib(raw: &[f32; 7]) -> [f32; 7] {
    // HMMER3 `.hmm` order: `[0:MM, 1:MI, 2:MD, 3:IM, 4:II, 5:DM, 6:DD]`
    // `baclib` SoA order:  `[0:MM, 1:IM, 2:MI, 3:DM, 4:II, 5:MD, 6:DD]`
    [raw[0], raw[3], raw[1], raw[5], raw[4], raw[2], raw[6]]
}

#[inline]
fn map_baclib_trans_to_hmmer(tr: &[f32]) -> [f32; 7] {
    [tr[0], tr[2], tr[5], tr[1], tr[4], tr[3], tr[6]]
}

struct ParsedP7Model<'a> {
    name: &'a [u8],
    acc: &'a [u8],
    m: usize,
    match_em: Vec<f32>,
    ins_em: Vec<f32>,
    trans: Vec<f32>,
    entry_ins: [f32; 20],
    entry_tr: [f32; 7],
    compo: [f32; 20],
    stats: [f32; 12],
}

fn parse_single_p7hmm_record(rec: &[u8]) -> Option<ParsedP7Model<'_>> {
    let mut lines = rec
        .split(|&b| b == b'\n')
        .map(|l| l.strip_suffix(b"\r").unwrap_or(l).trim_ascii())
        .filter(|l| !l.is_empty() && !l.starts_with(b"#"));

    let hdr = lines.next()?;
    if !hdr.starts_with(b"HMMER3/") {
        return None;
    }

    let mut name: &[u8] = b"";
    let mut acc: &[u8] = b"";
    let mut leng: Option<usize> = None;
    let mut alph_ok = false;
    let mut st = [f32::NAN; 12];
    let mut saw_hmm_table = false;

    for line in &mut lines {
        if line == b"HMM" || line.starts_with(b"HMM ") || line.starts_with(b"HMM\t") {
            saw_hmm_table = true;
            break;
        }
        let mut toks = line
            .split(u8::is_ascii_whitespace)
            .filter(|t| !t.is_empty());
        let Some(tag) = toks.next() else {
            continue;
        };
        match tag {
            b"NAME" => {
                if let Some(v) = toks.next() {
                    name = v;
                }
            }
            b"ACC" => {
                if let Some(v) = toks.next() {
                    acc = v;
                }
            }
            b"ALPH" => {
                let v = toks.next()?;
                if !v.eq_ignore_ascii_case(b"amino") {
                    return None;
                }
                alph_ok = true;
            }
            b"LENG" => {
                let v = toks.next().and_then(|t| core::str::from_utf8(t).ok())?;
                let m = v.parse::<usize>().ok()?;
                if m == 0 {
                    return None;
                }
                leng = Some(m);
            }
            b"GA" => {
                if let (Some(a), Some(b)) = (
                    toks.next().and_then(parse_f32_clean),
                    toks.next().and_then(parse_f32_clean),
                ) {
                    st[2] = a;
                    st[3] = b;
                }
            }
            b"TC" => {
                if let (Some(a), Some(b)) = (
                    toks.next().and_then(parse_f32_clean),
                    toks.next().and_then(parse_f32_clean),
                ) {
                    st[4] = a;
                    st[5] = b;
                }
            }
            b"NC" => {
                if let (Some(a), Some(b)) = (
                    toks.next().and_then(parse_f32_clean),
                    toks.next().and_then(parse_f32_clean),
                ) {
                    st[6] = a;
                    st[7] = b;
                }
            }
            b"STATS" => {
                let Some(mode) = toks.next() else {
                    continue;
                };
                let Some(dist) = toks.next() else {
                    continue;
                };
                if mode.eq_ignore_ascii_case(b"LOCAL")
                    && let (Some(p1), Some(p2)) = (
                        toks.next().and_then(parse_f32_clean),
                        toks.next().and_then(parse_f32_clean),
                    )
                {
                    if dist.eq_ignore_ascii_case(b"FORWARD") {
                        st[0] = p2;
                        st[1] = p1;
                    } else if dist.eq_ignore_ascii_case(b"MSV") {
                        st[8] = p1;
                        st[9] = p2;
                    } else if dist.eq_ignore_ascii_case(b"VITERBI") {
                        st[10] = p1;
                        st[11] = p2;
                    }
                }
            }
            _ => {}
        }
    }

    let m = leng?;
    if !alph_ok || !saw_hmm_table || name.is_empty() {
        return None;
    }

    let tr_hdr = lines.next()?;
    if !tr_hdr.starts_with(b"m->m") {
        return None;
    }

    let mut cur_line = lines.next()?;
    let mut compo_row = [f32::NAN; 20];
    let mut entry_ins_row = AMINO_BG;
    let mut entry_tr_row = DEFAULT_ENTRY_TRANS;

    if cur_line.starts_with(b"COMPO") {
        let mut c_toks = cur_line
            .split(u8::is_ascii_whitespace)
            .filter(|t| !t.is_empty());
        let _ = c_toks.next();
        if !parse_prob_vec(&mut c_toks, &mut compo_row) {
            return None;
        }
        let ins0_line = lines.next()?;
        let mut i0_toks = ins0_line
            .split(u8::is_ascii_whitespace)
            .filter(|t| !t.is_empty());
        if !parse_prob_vec(&mut i0_toks, &mut entry_ins_row) {
            return None;
        }
        let tr0_line = lines.next()?;
        let mut t0_toks = tr0_line
            .split(u8::is_ascii_whitespace)
            .filter(|t| !t.is_empty());
        let mut raw_t0 = [0.0f32; 7];
        if !parse_prob_vec(&mut t0_toks, &mut raw_t0) {
            return None;
        }
        entry_tr_row = map_hmmer_trans_to_baclib(&raw_t0);
        cur_line = lines.next()?;
    }

    let mut match_em = Vec::with_capacity(m * 20);
    let mut ins_em = Vec::with_capacity(m * 20);
    let mut trans = Vec::with_capacity(m * 7);

    for k in 1..=m {
        if k > 1 {
            cur_line = lines.next()?;
        }
        let mut m_toks = cur_line
            .split(u8::is_ascii_whitespace)
            .filter(|t| !t.is_empty());
        let idx_tok = m_toks.next().and_then(|t| core::str::from_utf8(t).ok())?;
        if idx_tok.parse::<usize>().ok() != Some(k) {
            return None;
        }
        let mut m_row = [0.0f32; 20];
        if !parse_prob_vec(&mut m_toks, &mut m_row) {
            return None;
        }
        if m_row.iter().all(|&v| v <= 0.0) {
            m_row = AMINO_BG;
        }

        let i_line = lines.next()?;
        let mut i_toks = i_line
            .split(u8::is_ascii_whitespace)
            .filter(|t| !t.is_empty());
        let mut i_row = [0.0f32; 20];
        if !parse_prob_vec(&mut i_toks, &mut i_row) {
            return None;
        }
        if i_row.iter().all(|&v| v <= 0.0) {
            i_row = AMINO_BG;
        }

        let t_line = lines.next()?;
        let mut t_toks = t_line
            .split(u8::is_ascii_whitespace)
            .filter(|t| !t.is_empty());
        let mut raw_t = [0.0f32; 7];
        if !parse_prob_vec(&mut t_toks, &mut raw_t) {
            return None;
        }

        match_em.extend_from_slice(&m_row);
        ins_em.extend_from_slice(&i_row);
        trans.extend_from_slice(&map_hmmer_trans_to_baclib(&raw_t));
    }

    if lines.next()? != b"//" {
        return None;
    }

    Some(ParsedP7Model {
        name,
        acc,
        m,
        match_em,
        ins_em,
        trans,
        entry_ins: entry_ins_row,
        entry_tr: entry_tr_row,
        compo: compo_row,
        stats: st,
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_hmm_parse_p7hmm(
    buf_ptr: *const u8,
    buf_len: usize,
    out: *mut BlHmmProfilesResult,
) {
    if out.is_null() {
        return;
    }
    if buf_ptr.is_null() || buf_len == 0 {
        unsafe { *out = BlHmmProfilesResult::empty(1) };
        return;
    }
    let buf = unsafe { slice_or_empty(buf_ptr, buf_len) };

    let mut rec_slices: Vec<&[u8]> = Vec::new();
    let mut rec_start = 0usize;
    let mut pos = 0usize;
    while pos < buf.len() {
        let line_start = pos;
        let line_end = match find_newline(&buf[pos..]) {
            Some(rel_nl) => pos + rel_nl + 1,
            None => buf.len(),
        };
        pos = line_end;
        if buf[line_start..line_end].trim_ascii() == b"//" {
            let rec = &buf[rec_start..line_end];
            rec_start = line_end;
            if rec.iter().any(|&b| !b.is_ascii_whitespace()) {
                rec_slices.push(rec);
            }
        }
    }

    if rec_start < buf.len() && buf[rec_start..].iter().any(|&b| !b.is_ascii_whitespace()) {
        unsafe { *out = BlHmmProfilesResult::empty(0) };
        return;
    }
    if rec_slices.is_empty() {
        unsafe { *out = BlHmmProfilesResult::empty(1) };
        return;
    }

    let parsed_opts: Vec<Option<ParsedP7Model<'_>>> = parallel_map(rec_slices.len(), |i| {
        parse_single_p7hmm_record(rec_slices[i])
    });
    if parsed_opts.iter().any(Option::is_none) {
        unsafe { *out = BlHmmProfilesResult::empty(0) };
        return;
    }

    let n_models = parsed_opts.len();
    let mut total_cols = 0usize;
    let mut tot_id_bytes = 0usize;
    let mut tot_acc_bytes = 0usize;
    for opt in &parsed_opts {
        let pm = opt.as_ref().unwrap();
        total_cols += pm.m;
        tot_id_bytes += pm.name.len();
        tot_acc_bytes += pm.acc.len();
    }

    let mut ids_buf = Vec::with_capacity(tot_id_bytes);
    let mut ids_offs = Vec::with_capacity(n_models);
    let mut ids_lens = Vec::with_capacity(n_models);
    let mut acc_buf = Vec::with_capacity(tot_acc_bytes);
    let mut acc_offs = Vec::with_capacity(n_models);
    let mut acc_lens = Vec::with_capacity(n_models);
    let mut match_em = Vec::with_capacity(total_cols * 20);
    let mut ins_em = Vec::with_capacity(total_cols * 20);
    let mut trans = Vec::with_capacity(total_cols * 7);
    let mut entry_ins = Vec::with_capacity(n_models * 20);
    let mut entry_trans = Vec::with_capacity(n_models * 7);
    let mut compo = Vec::with_capacity(n_models * 20);
    let mut stats = Vec::with_capacity(n_models * 12);
    let mut offsets = Vec::with_capacity(n_models);
    let mut lengths = Vec::with_capacity(n_models);
    let mut col_cursor = 0i32;

    for pm in parsed_opts.into_iter().flatten() {
        ids_offs.push(ids_buf.len() as i32);
        ids_buf.extend_from_slice(pm.name);
        ids_lens.push(pm.name.len() as i32);

        acc_offs.push(acc_buf.len() as i32);
        acc_buf.extend_from_slice(pm.acc);
        acc_lens.push(pm.acc.len() as i32);

        match_em.extend_from_slice(&pm.match_em);
        ins_em.extend_from_slice(&pm.ins_em);
        trans.extend_from_slice(&pm.trans);
        entry_ins.extend_from_slice(&pm.entry_ins);
        entry_trans.extend_from_slice(&pm.entry_tr);
        compo.extend_from_slice(&pm.compo);
        stats.extend_from_slice(&pm.stats);
        offsets.push(col_cursor);
        lengths.push(pm.m as i32);
        col_cursor += pm.m as i32;
    }

    if !calibrate_missing_models(
        &offsets,
        &lengths,
        &match_em,
        &ins_em,
        &trans,
        &entry_ins,
        &entry_trans,
        42,
        &mut compo,
        &mut stats,
    ) {
        unsafe { *out = BlHmmProfilesResult::empty(0) };
        return;
    }

    unsafe {
        *out = BlHmmProfilesResult {
            ok: 1,
            n_models,
            total_len: total_cols,
            ids_buf: BlBuf::from_vec(ids_buf),
            ids_offs: BlBuf::from_vec(ids_offs),
            ids_lens: BlBuf::from_vec(ids_lens),
            acc_buf: BlBuf::from_vec(acc_buf),
            acc_offs: BlBuf::from_vec(acc_offs),
            acc_lens: BlBuf::from_vec(acc_lens),
            match_emissions: BlBuf::from_vec(match_em),
            insert_emissions: BlBuf::from_vec(ins_em),
            transitions: BlBuf::from_vec(trans),
            entry_insert_emissions: BlBuf::from_vec(entry_ins),
            entry_transitions: BlBuf::from_vec(entry_trans),
            compo: BlBuf::from_vec(compo),
            stats: BlBuf::from_vec(stats),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_hmm_from_seqs(
    seqs: BlSeqsView,
    ids_buf_ptr: *const u8,
    ids_buf_len: usize,
    ids_offs_ptr: *const i32,
    ids_lens_ptr: *const i32,
    out: *mut BlHmmProfilesResult,
) {
    if out.is_null() {
        return;
    }
    let n = seqs.n_seqs;
    if n == 0 {
        unsafe { *out = BlHmmProfilesResult::empty(1) };
        return;
    }
    let in_ids_buf = unsafe { slice_or_empty(ids_buf_ptr, ids_buf_len) };
    let in_ids_offs = unsafe { slice_or_empty(ids_offs_ptr, n) };
    let in_ids_lens = unsafe { slice_or_empty(ids_lens_ptr, n) };
    let cond = blosum62_conditional();

    let mut total_cols = 0usize;
    for i in 0..n {
        let Some(raw) = (unsafe { seqs.seq_slice_checked(i) }) else {
            unsafe { *out = BlHmmProfilesResult::empty(0) };
            return;
        };
        if raw.is_empty() {
            unsafe { *out = BlHmmProfilesResult::empty(0) };
            return;
        }
        total_cols += raw.len();
    }

    let mut ids_buf = Vec::with_capacity(in_ids_buf.len() + n * 8);
    let mut ids_offs = Vec::with_capacity(n);
    let mut ids_lens = Vec::with_capacity(n);
    let acc_buf: Vec<u8> = Vec::new();
    let acc_offs = vec![0i32; n];
    let acc_lens = vec![0i32; n];
    let mut match_em = Vec::with_capacity(total_cols * 20);
    let mut ins_em = Vec::with_capacity(total_cols * 20);
    let mut trans = Vec::with_capacity(total_cols * 7);
    let mut entry_ins = Vec::with_capacity(n * 20);
    let mut entry_trans = Vec::with_capacity(n * 7);
    let mut compo = vec![f32::NAN; n * 20];
    let mut stats = vec![f32::NAN; n * 12];
    let mut offsets = Vec::with_capacity(n);
    let mut lengths = Vec::with_capacity(n);
    let mut col_cursor = 0i32;

    for i in 0..n {
        let raw = unsafe { seqs.seq_slice(i) };
        let m = raw.len();
        let id_s = in_ids_offs.get(i).copied().unwrap_or(0).max(0) as usize;
        let id_l = in_ids_lens.get(i).copied().unwrap_or(0).max(0) as usize;
        let id_e = id_s.saturating_add(id_l).min(in_ids_buf.len());
        let name_bytes = if id_s < id_e {
            &in_ids_buf[id_s..id_e]
        } else {
            &[]
        };
        ids_offs.push(ids_buf.len() as i32);
        if name_bytes.is_empty() {
            let before = ids_buf.len();
            let _ = write!(&mut ids_buf, "seq_{i}");
            ids_lens.push((ids_buf.len() - before) as i32);
        } else {
            ids_buf.extend_from_slice(name_bytes);
            ids_lens.push(name_bytes.len() as i32);
        }

        offsets.push(col_cursor);
        lengths.push(m as i32);
        col_cursor += m as i32;

        entry_ins.extend_from_slice(&AMINO_BG);
        entry_trans.extend_from_slice(&DEFAULT_ENTRY_TRANS);

        for (pos, &b) in raw.iter().enumerate() {
            let d = AMINO_DIGITAL_LUT[b as usize] as usize;
            if d < 20 {
                match_em.extend_from_slice(&cond[d]);
            } else {
                match_em.extend_from_slice(&AMINO_BG);
            }
            ins_em.extend_from_slice(&AMINO_BG);
            if pos + 1 == m {
                trans.extend_from_slice(&DEFAULT_END_TRANS);
            } else {
                trans.extend_from_slice(&DEFAULT_COL_TRANS);
            }
        }
    }

    if !calibrate_missing_models(
        &offsets,
        &lengths,
        &match_em,
        &ins_em,
        &trans,
        &entry_ins,
        &entry_trans,
        42,
        &mut compo,
        &mut stats,
    ) {
        unsafe { *out = BlHmmProfilesResult::empty(0) };
        return;
    }

    unsafe {
        *out = BlHmmProfilesResult {
            ok: 1,
            n_models: n,
            total_len: total_cols,
            ids_buf: BlBuf::from_vec(ids_buf),
            ids_offs: BlBuf::from_vec(ids_offs),
            ids_lens: BlBuf::from_vec(ids_lens),
            acc_buf: BlBuf::from_vec(acc_buf),
            acc_offs: BlBuf::from_vec(acc_offs),
            acc_lens: BlBuf::from_vec(acc_lens),
            match_emissions: BlBuf::from_vec(match_em),
            insert_emissions: BlBuf::from_vec(ins_em),
            transitions: BlBuf::from_vec(trans),
            entry_insert_emissions: BlBuf::from_vec(entry_ins),
            entry_transitions: BlBuf::from_vec(entry_trans),
            compo: BlBuf::from_vec(compo),
            stats: BlBuf::from_vec(stats),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_hmm_calibrate(
    n_models: usize,
    total_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    match_em_ptr: *const f32,
    ins_em_ptr: *const f32,
    trans_ptr: *const f32,
    entry_ins_ptr: *const f32,
    entry_trans_ptr: *const f32,
    seed: u32,
    inout_compo_ptr: *mut f32,
    inout_stats12_ptr: *mut f32,
) -> u8 {
    if n_models == 0 {
        return 1;
    }
    if offsets_ptr.is_null()
        || lengths_ptr.is_null()
        || entry_ins_ptr.is_null()
        || entry_trans_ptr.is_null()
        || inout_compo_ptr.is_null()
        || inout_stats12_ptr.is_null()
        || (total_len > 0
            && (match_em_ptr.is_null() || ins_em_ptr.is_null() || trans_ptr.is_null()))
    {
        return 0;
    }
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_models) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_models) };
    let match_em = unsafe { slice_or_empty(match_em_ptr, total_len.saturating_mul(20)) };
    let ins_em = unsafe { slice_or_empty(ins_em_ptr, total_len.saturating_mul(20)) };
    let trans = unsafe { slice_or_empty(trans_ptr, total_len.saturating_mul(7)) };
    let entry_ins = unsafe { slice_or_empty(entry_ins_ptr, n_models.saturating_mul(20)) };
    let entry_trans = unsafe { slice_or_empty(entry_trans_ptr, n_models.saturating_mul(7)) };
    let compo = unsafe { slice_mut_or_empty(inout_compo_ptr, n_models.saturating_mul(20)) };
    let stats12 = unsafe { slice_mut_or_empty(inout_stats12_ptr, n_models.saturating_mul(12)) };

    u8::from(calibrate_missing_models(
        offsets,
        lengths,
        match_em,
        ins_em,
        trans,
        entry_ins,
        entry_trans,
        seed,
        compo,
        stats12,
    ))
}

#[inline]
fn write_neg_ln_prob(p: f32, out: &mut Vec<u8>) {
    let pf = f64::from(p);
    if pf <= 0.0 || !pf.is_finite() {
        out.extend_from_slice(b"      *");
    } else {
        let v = (-pf.ln()).max(0.0);
        let _ = write!(out, "{v:7.5}");
    }
}

#[inline]
fn write_prob_row(probs: &[f32], out: &mut Vec<u8>) {
    for (idx, &p) in probs.iter().enumerate() {
        if idx > 0 {
            out.extend_from_slice(b"  ");
        }
        write_neg_ln_prob(p, out);
    }
}

/// Serialize `n_models` Plan7 Profile-HMMs to lossless HMMER3/f `[3.4 | baclib]` ASCII `.hmm` bytes
/// (auto-calibrating uncalibrated models in parallel).
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_hmm_format_p7hmm(
    n_models: usize,
    total_len: usize,
    ids_ptr: *const u8,
    id_stride: usize,
    acc_ptr: *const u8,
    acc_stride: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    match_em_ptr: *const f32,
    ins_em_ptr: *const f32,
    trans_ptr: *const f32,
    entry_ins_ptr: *const f32,
    entry_trans_ptr: *const f32,
    compo_ptr: *const f32,
    stats12_ptr: *const f32,
    seed: u32,
    out_buf: *mut BlBuf,
) -> u8 {
    if out_buf.is_null() {
        return 0;
    }
    if n_models == 0 {
        unsafe { *out_buf = BlBuf::empty::<u8>() };
        return 1;
    }
    if offsets_ptr.is_null()
        || lengths_ptr.is_null()
        || entry_ins_ptr.is_null()
        || entry_trans_ptr.is_null()
        || compo_ptr.is_null()
        || stats12_ptr.is_null()
        || (total_len > 0
            && (match_em_ptr.is_null() || ins_em_ptr.is_null() || trans_ptr.is_null()))
    {
        unsafe { *out_buf = BlBuf::empty::<u8>() };
        return 0;
    }

    let ids = unsafe { slice_or_empty(ids_ptr, n_models.saturating_mul(id_stride)) };
    let accs = unsafe { slice_or_empty(acc_ptr, n_models.saturating_mul(acc_stride)) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_models) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_models) };
    let match_em = unsafe { slice_or_empty(match_em_ptr, total_len.saturating_mul(20)) };
    let ins_em = unsafe { slice_or_empty(ins_em_ptr, total_len.saturating_mul(20)) };
    let trans = unsafe { slice_or_empty(trans_ptr, total_len.saturating_mul(7)) };
    let entry_ins = unsafe { slice_or_empty(entry_ins_ptr, n_models.saturating_mul(20)) };
    let entry_trans = unsafe { slice_or_empty(entry_trans_ptr, n_models.saturating_mul(7)) };
    let compo_in = unsafe { slice_or_empty(compo_ptr, n_models.saturating_mul(20)) };
    let stats_in = unsafe { slice_or_empty(stats12_ptr, n_models.saturating_mul(12)) };

    for i in 0..n_models {
        if lengths[i] < 0 || offsets[i] < 0 {
            unsafe { *out_buf = BlBuf::empty::<u8>() };
            return 0;
        }
        let end = (offsets[i] as usize).saturating_add(lengths[i] as usize);
        if end > total_len {
            unsafe { *out_buf = BlBuf::empty::<u8>() };
            return 0;
        }
    }

    let any_uncal = (0..n_models).any(|i| {
        lengths[i] > 0
            && model_needs_calibration(
                &compo_in[i * 20..(i + 1) * 20],
                &stats_in[i * 12..(i + 1) * 12],
            )
    });

    let owned_compo: Vec<f32>;
    let owned_stats: Vec<f32>;
    let (compo, stats): (&[f32], &[f32]) = if any_uncal {
        let mut lc = compo_in.to_vec();
        let mut ls = stats_in.to_vec();
        if !calibrate_missing_models(
            offsets,
            lengths,
            match_em,
            ins_em,
            trans,
            entry_ins,
            entry_trans,
            seed,
            &mut lc,
            &mut ls,
        ) {
            unsafe { *out_buf = BlBuf::empty::<u8>() };
            return 0;
        }
        owned_compo = lc;
        owned_stats = ls;
        (&owned_compo, &owned_stats)
    } else {
        (compo_in, stats_in)
    };

    let model_chunks: Vec<Vec<u8>> = parallel_map(n_models, |m_idx| {
        let m_len = lengths[m_idx] as usize;
        let off = offsets[m_idx] as usize;
        let mut out = Vec::with_capacity(640 + m_len * 450);

        out.extend_from_slice(b"HMMER3/f [3.4 | baclib]\nNAME  ");
        let name = fixed_id_slice(ids, m_idx, id_stride, false);
        if name.is_empty() {
            let _ = writeln!(out, "hmm_{m_idx}");
        } else {
            out.extend_from_slice(name);
            out.push(b'\n');
        }
        let acc = fixed_id_slice(accs, m_idx, acc_stride, false);
        if !acc.is_empty() {
            out.extend_from_slice(b"ACC   ");
            out.extend_from_slice(acc);
            out.push(b'\n');
        }
        let _ = writeln!(
            out,
            "ALPH  amino\nRF    no\nMM    no\nCONS  yes\nCS    no\nMAP   yes\nLENG  {m_len}"
        );

        let st = &stats[m_idx * 12..(m_idx + 1) * 12];
        for (tag, c0, c1) in [("GA", 2usize, 3usize), ("TC", 4, 5), ("NC", 6, 7)] {
            if st[c0].is_finite() && st[c1].is_finite() {
                let _ = writeln!(
                    out,
                    "{tag}    {:.2} {:.2};",
                    f64::from(st[c0]),
                    f64::from(st[c1])
                );
            }
        }
        let _ = writeln!(
            out,
            "STATS LOCAL MSV      {:7.4}  {:.5}",
            f64::from(st[8]),
            f64::from(st[9])
        );
        let _ = writeln!(
            out,
            "STATS LOCAL VITERBI  {:7.4}  {:.5}",
            f64::from(st[10]),
            f64::from(st[11])
        );
        let _ = writeln!(
            out,
            "STATS LOCAL FORWARD  {:7.4}  {:.5}",
            f64::from(st[1]),
            f64::from(st[0])
        );

        out.extend_from_slice(b"HMM          ");
        for (idx, &sym) in AMINO_SYMBOLS.iter().enumerate() {
            if idx > 0 {
                out.extend_from_slice(b"  ");
            }
            out.extend_from_slice(b"    ");
            out.push(sym);
            out.extend_from_slice(b"  ");
        }
        out.extend_from_slice(
            b"\n            m->m     m->i     m->d     i->m     i->i     d->m     d->d\n  COMPO   ",
        );
        write_prob_row(&compo[m_idx * 20..(m_idx + 1) * 20], &mut out);
        out.extend_from_slice(b"\n          ");
        write_prob_row(&entry_ins[m_idx * 20..(m_idx + 1) * 20], &mut out);
        out.extend_from_slice(b"\n          ");
        let hmmer_et = map_baclib_trans_to_hmmer(&entry_trans[m_idx * 7..(m_idx + 1) * 7]);
        write_prob_row(&hmmer_et, &mut out);
        out.push(b'\n');

        for col in 0..m_len {
            let em_row = &match_em[(off + col) * 20..(off + col + 1) * 20];
            let ie_row = &ins_em[(off + col) * 20..(off + col + 1) * 20];
            let tr_row = &trans[(off + col) * 7..(off + col + 1) * 7];
            let mut best_idx = 0usize;
            let mut best_val = em_row[0];
            for a in 1..20 {
                if em_row[a] > best_val {
                    best_val = em_row[a];
                    best_idx = a;
                }
            }
            let sym = AMINO_SYMBOLS[best_idx];
            let cons_c = if best_val >= 0.5 {
                sym
            } else {
                sym.to_ascii_lowercase()
            };
            let k1 = col + 1;
            let _ = write!(out, " {k1:6}   ");
            write_prob_row(em_row, &mut out);
            let _ = writeln!(out, " {k1:6} {} - - -", cons_c as char);
            out.extend_from_slice(b"          ");
            write_prob_row(ie_row, &mut out);
            out.extend_from_slice(b"\n          ");
            let hmmer_tr = map_baclib_trans_to_hmmer(tr_row);
            write_prob_row(&hmmer_tr, &mut out);
            out.push(b'\n');
        }
        out.extend_from_slice(b"//\n");
        out
    });

    let total_bytes: usize = model_chunks.iter().map(Vec::len).sum();
    let mut joined = Vec::with_capacity(total_bytes);
    for chunk in model_chunks {
        joined.extend_from_slice(&chunk);
    }
    unsafe {
        *out_buf = BlBuf::from_vec(joined);
    }
    1
}
