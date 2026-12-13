//! High-performance 1-pass GFA v1.0 / v1.1 (`H`, `S`, `L`, `P`, `W`) block parser & serializer.

use std::io::Write as _;

use crate::hash::fnv1a64_span;
use crate::io::annot::trim_ascii_ws;
use crate::math::prng::splitmix64;
use crate::seq::align::cigar::{format_cigar_ops_into, parse_cigar_slice};
use crate::soa::ascii::{fixed_id_slice, parse_u64_digits, write_u64_decimal};
use crate::soa::buf::{BlBuf, BlSeqsView, alloc_vec_with, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::{copy_uppercase_simd, find_byte, find_newline, trimmed_nul_span};

#[repr(C)]
pub struct BlGfaParseResult {
    pub status: u8,
    pub n_segments: usize,
    pub max_sid: usize,
    pub seg_ids: BlBuf,
    pub seqs: BlBuf,
    pub seq_offsets: BlBuf,
    pub seq_lengths: BlBuf,
    pub seg_lengths: BlBuf,
    pub kmer_counts: BlBuf,
    pub depths: BlBuf,
    pub n_links: usize,
    pub sources: BlBuf,
    pub targets: BlBuf,
    pub src_revs: BlBuf,
    pub tgt_revs: BlBuf,
    pub weights: BlBuf,
    pub cigar_ops: BlBuf,
    pub cigar_offsets: BlBuf,
    pub cigar_lengths: BlBuf,
    pub n_paths: usize,
    pub max_pid: usize,
    pub path_ids: BlBuf,
    pub path_nodes: BlBuf,
    pub path_strands: BlBuf,
    pub path_offsets: BlBuf,
    pub path_lengths: BlBuf,
    pub has_colors: u8,
    pub n_color_classes: usize,
    pub num_colors: usize,
    pub color_ids: BlBuf,
    pub cs_indptr: BlBuf,
    pub cs_indices: BlBuf,
}

impl BlGfaParseResult {
    const fn empty(status: u8) -> Self {
        Self {
            status,
            n_segments: 0,
            max_sid: 1,
            seg_ids: BlBuf::empty::<u8>(),
            seqs: BlBuf::empty::<u8>(),
            seq_offsets: BlBuf::empty::<i32>(),
            seq_lengths: BlBuf::empty::<i32>(),
            seg_lengths: BlBuf::empty::<i32>(),
            kmer_counts: BlBuf::empty::<u32>(),
            depths: BlBuf::empty::<f32>(),
            n_links: 0,
            sources: BlBuf::empty::<i32>(),
            targets: BlBuf::empty::<i32>(),
            src_revs: BlBuf::empty::<u8>(),
            tgt_revs: BlBuf::empty::<u8>(),
            weights: BlBuf::empty::<u32>(),
            cigar_ops: BlBuf::empty::<u32>(),
            cigar_offsets: BlBuf::empty::<i32>(),
            cigar_lengths: BlBuf::empty::<i32>(),
            n_paths: 0,
            max_pid: 1,
            path_ids: BlBuf::empty::<u8>(),
            path_nodes: BlBuf::empty::<i32>(),
            path_strands: BlBuf::empty::<i8>(),
            path_offsets: BlBuf::empty::<i32>(),
            path_lengths: BlBuf::empty::<i32>(),
            has_colors: 0,
            n_color_classes: 0,
            num_colors: 0,
            color_ids: BlBuf::empty::<u32>(),
            cs_indptr: BlBuf::empty::<i32>(),
            cs_indices: BlBuf::empty::<i32>(),
        }
    }
}

#[inline]
fn parse_f32_nonneg(s: &[u8]) -> Option<f32> {
    let text = core::str::from_utf8(s).ok()?;
    let v = text.parse::<f32>().ok()?;
    if v >= 0.0 && v.is_finite() {
        Some(v)
    } else {
        None
    }
}

struct SpanIndex<'a> {
    spans: &'a [(&'a [u8], &'a [u8])],
    slots: Vec<i32>,
}

impl<'a> SpanIndex<'a> {
    fn build(spans: &'a [(&'a [u8], &'a [u8])]) -> Self {
        let n = spans.len();
        if n == 0 {
            return Self {
                spans,
                slots: vec![-1; 1],
            };
        }
        let mut cap = 8usize;
        while cap < n.saturating_mul(2) {
            cap <<= 1;
        }
        let mask = cap - 1;
        let mut slots = vec![-1i32; cap];
        for (i, &(id_span, _)) in spans.iter().enumerate() {
            let mut slot = (fnv1a64_span(id_span) as usize) & mask;
            loop {
                let cand = slots[slot];
                if cand < 0 {
                    slots[slot] = i as i32;
                    break;
                }
                if spans[cand as usize].0 == id_span {
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        Self { spans, slots }
    }

    #[inline]
    fn lookup(&self, query: &[u8]) -> Option<i32> {
        if self.spans.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut slot = (fnv1a64_span(query) as usize) & mask;
        loop {
            let cand = self.slots[slot];
            if cand < 0 {
                return None;
            }
            if self.spans[cand as usize].0 == query {
                return Some(cand);
            }
            slot = (slot + 1) & mask;
        }
    }
}

fn build_color_csr(cl_spans: &[Option<&[u8]>]) -> (u8, usize, usize, Vec<u32>, Vec<i32>, Vec<i32>) {
    let n_v = cl_spans.len();
    if n_v == 0 || cl_spans.iter().all(Option::is_none) {
        return (0, 0, 0, vec![0u32; n_v], vec![0i32], Vec::new());
    }

    let mut classes: Vec<Vec<i32>> = Vec::new();
    let mut class_slots: Vec<i32> = vec![-1; 16];
    let mut color_ids = vec![0u32; n_v];
    let mut max_col: i32 = -1;

    let hash_ivec = |v: &[i32]| -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for &x in v {
            h = splitmix64(h ^ (x as u32 as u64));
        }
        h
    };

    for (u, &opt_cl) in cl_spans.iter().enumerate() {
        let mut cols: Vec<i32> = Vec::new();
        if let Some(raw) = opt_cl {
            for tok in raw.split(|&b| b == b',') {
                let tr = trim_ascii_ws(tok);
                if !tr.is_empty()
                    && let Some(c) = parse_u64_digits(tr)
                {
                    let ci = c as i32;
                    if ci > max_col {
                        max_col = ci;
                    }
                    cols.push(ci);
                }
            }
            cols.sort_unstable();
            cols.dedup();
        }

        let hv = hash_ivec(&cols);
        let mut mask = class_slots.len() - 1;
        let mut slot = (hv as usize) & mask;
        let cid = loop {
            let cand = class_slots[slot];
            if cand < 0 {
                if (classes.len() + 1) * 2 >= class_slots.len() {
                    let new_cap = class_slots.len() * 2;
                    let nmask = new_cap - 1;
                    let mut nslots = vec![-1i32; new_cap];
                    for (ci, existing) in classes.iter().enumerate() {
                        let mut s = (hash_ivec(existing) as usize) & nmask;
                        while nslots[s] >= 0 {
                            s = (s + 1) & nmask;
                        }
                        nslots[s] = ci as i32;
                    }
                    class_slots = nslots;
                    mask = nmask;
                    slot = (hv as usize) & mask;
                    while class_slots[slot] >= 0 {
                        slot = (slot + 1) & mask;
                    }
                }
                let idx = classes.len() as u32;
                class_slots[slot] = idx as i32;
                classes.push(cols);
                break idx;
            }
            if classes[cand as usize] == cols {
                break cand as u32;
            }
            slot = (slot + 1) & mask;
        };
        color_ids[u] = cid;
    }

    if max_col < 0 {
        return (0, 0, 0, vec![0u32; n_v], vec![0i32], Vec::new());
    }
    let n_classes = classes.len();
    let tot_nnz: usize = classes.iter().map(Vec::len).sum();
    let mut indptr = Vec::with_capacity(n_classes + 1);
    let mut indices = Vec::with_capacity(tot_nnz);
    let mut acc = 0i32;
    indptr.push(0);
    for cls_row in classes {
        acc += cls_row.len() as i32;
        indptr.push(acc);
        indices.extend_from_slice(&cls_row);
    }
    (
        1,
        n_classes,
        (max_col + 1) as usize,
        color_ids,
        indptr,
        indices,
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_gfa_parse_block(
    buf_ptr: *const u8,
    buf_len: usize,
    uppercase: u8,
    out: *mut BlGfaParseResult,
) {
    if out.is_null() {
        return;
    }
    let buf = unsafe { slice_or_empty(buf_ptr, buf_len) };
    if buf.is_empty() {
        unsafe { *out = BlGfaParseResult::empty(0) };
        return;
    }

    let mut seg_spans: Vec<(&[u8], &[u8])> = Vec::new();
    let mut s_ln: Vec<i32> = Vec::new();
    let mut s_kc: Vec<u32> = Vec::new();
    let mut s_dp: Vec<f32> = Vec::new();
    let mut s_cl: Vec<Option<&[u8]>> = Vec::new();
    let mut max_sid = 1usize;

    let mut links: Vec<(&[u8], u8, &[u8], u8, &[u8], u32)> = Vec::new();
    let mut pws: Vec<(u8, &[u8], &[u8], &[u8], &[u8])> = Vec::new();

    let mut pos = 0usize;
    while pos < buf.len() {
        let (nl, next_pos) = match find_newline(&buf[pos..]) {
            Some(rel) => (pos + rel, pos + rel + 1),
            None => (buf.len(), buf.len()),
        };
        let le = if nl > pos && buf[nl - 1] == b'\r' {
            nl - 1
        } else {
            nl
        };
        let mut ls = pos;
        while ls < le && (buf[ls] == b' ' || buf[ls] == b'\t') {
            ls += 1;
        }
        pos = next_pos;

        if ls + 1 >= le || buf[ls + 1] != b'\t' {
            continue;
        }
        let rec = buf[ls];
        if !matches!(rec, b'S' | b'L' | b'P' | b'W') {
            continue;
        }

        let mut cols: [&[u8]; 7] = [&[]; 7];
        let mut cols_end: [usize; 7] = [0; 7];
        let mut n_cols = 0usize;
        let mut c_cur = ls + 2;
        while c_cur <= le && n_cols < 7 {
            let t_pos = match find_byte(&buf[c_cur..le], b'\t') {
                Some(rel) => c_cur + rel,
                None => le,
            };
            cols[n_cols] = &buf[c_cur..t_pos];
            cols_end[n_cols] = t_pos;
            n_cols += 1;
            c_cur = t_pos + 1;
        }

        match rec {
            b'S' if n_cols >= 2 => {
                let id_s = cols[0];
                let sq_s = if cols[1] == b"*" { &[][..] } else { cols[1] };
                let mut ln_v = sq_s.len() as i32;
                let mut kc_v = 0u32;
                let mut dp_v = 1.0f32;
                let mut cl_v: Option<&[u8]> = None;
                max_sid = max_sid.max(id_s.len());

                let mut tp = cols_end[1] + 1;
                while tp < le {
                    let te = match find_byte(&buf[tp..le], b'\t') {
                        Some(rel) => tp + rel,
                        None => le,
                    };
                    let tag = &buf[tp..te];
                    if tag.len() > 5 && tag[2] == b':' && tag[4] == b':' {
                        let val = &tag[5..];
                        match (&tag[..2], tag[3]) {
                            (b"LN", b'i') => {
                                if let Some(v) = parse_u64_digits(val) {
                                    ln_v = ln_v.max(v as i32);
                                }
                            }
                            (b"KC" | b"RC" | b"FC", b'i') => {
                                if kc_v == 0
                                    && let Some(v) = parse_u64_digits(val)
                                {
                                    kc_v = v.min(u64::from(u32::MAX)) as u32;
                                }
                            }
                            (b"dp", b'f' | b'i') => {
                                if let Some(dv) = parse_f32_nonneg(val) {
                                    dp_v = dv;
                                }
                            }
                            (b"CL", b'Z') => {
                                cl_v = Some(val);
                            }
                            _ => {}
                        }
                    }
                    tp = te + 1;
                }

                seg_spans.push((id_s, sq_s));
                s_ln.push(ln_v);
                s_kc.push(kc_v);
                s_dp.push(dp_v);
                s_cl.push(cl_v);
            }
            b'L' if n_cols >= 5 => {
                let sr = u8::from(cols[1].first() == Some(&b'-'));
                let tr = u8::from(cols[3].first() == Some(&b'-'));
                let mut wt = 1u32;
                let mut tp = cols_end[4] + 1;
                while tp < le {
                    let te = match find_byte(&buf[tp..le], b'\t') {
                        Some(rel) => tp + rel,
                        None => le,
                    };
                    let tag = &buf[tp..te];
                    if tag.len() > 5
                        && tag[2] == b':'
                        && tag[4] == b':'
                        && tag[3] == b'i'
                        && matches!(&tag[..2], b"ec" | b"RC" | b"KC" | b"FC")
                        && let Some(wv) = parse_u64_digits(&tag[5..])
                        && wv >= 1
                    {
                        wt = wv.min(0x1FFF_FFFF) as u32;
                        break;
                    }
                    tp = te + 1;
                }
                links.push((cols[0], sr, cols[2], tr, cols[4], wt));
            }
            b'P' if n_cols >= 2 => {
                pws.push((0, cols[0], &[], &[], cols[1]));
            }
            b'W' if n_cols >= 6 => {
                pws.push((1, cols[0], cols[1], cols[2], cols[5]));
            }
            _ => {}
        }
    }

    let n_v = seg_spans.len();
    if n_v == 0 {
        unsafe { *out = BlGfaParseResult::empty(0) };
        return;
    }

    let mut seq_offsets = vec![0i32; n_v];
    let mut seq_lengths = vec![0i32; n_v];
    let mut tot_seq_bytes = 0usize;
    for i in 0..n_v {
        let sl = seg_spans[i].1.len();
        seq_offsets[i] = tot_seq_bytes as i32;
        seq_lengths[i] = sl as i32;
        tot_seq_bytes += sl;
    }

    let mut seg_ids = vec![0u8; n_v * max_sid];
    let upper = uppercase != 0;
    let spans_ref = &seg_spans;
    let offs_ref = &seq_offsets;
    let ids_p = SendMutPtr(seg_ids.as_mut_ptr());
    let seqs = unsafe {
        alloc_vec_with::<u8>(tot_seq_bytes, |raw_seq_p| {
            let sp = SendMutPtr(raw_seq_p);
            parallel_for(n_v, 256, |us, ue| {
                for u in us..ue {
                    let (id_b, sq_b) = *spans_ref.get_unchecked(u);
                    if !id_b.is_empty() {
                        core::ptr::copy_nonoverlapping(
                            id_b.as_ptr(),
                            ids_p.ptr().add(u * max_sid),
                            id_b.len(),
                        );
                    }
                    if !sq_b.is_empty() {
                        let dst_o = *offs_ref.get_unchecked(u) as usize;
                        let dst = core::slice::from_raw_parts_mut(sp.ptr().add(dst_o), sq_b.len());
                        if upper {
                            copy_uppercase_simd(sq_b, dst);
                        } else {
                            dst.copy_from_slice(sq_b);
                        }
                    }
                }
            });
        })
    };

    let seg_idx = SpanIndex::build(&seg_spans);

    let n_l = links.len();
    let mut sources = Vec::with_capacity(n_l);
    let mut targets = Vec::with_capacity(n_l);
    let mut src_revs = Vec::with_capacity(n_l);
    let mut tgt_revs = Vec::with_capacity(n_l);
    let mut weights = Vec::with_capacity(n_l);
    let mut cigar_ops = Vec::with_capacity(n_l);
    let mut cigar_offsets = Vec::with_capacity(n_l);
    let mut cigar_lengths = Vec::with_capacity(n_l);

    for &(u_id, sr, v_id, tr, cg_span, wt) in &links {
        let (Some(uid), Some(vid)) = (seg_idx.lookup(u_id), seg_idx.lookup(v_id)) else {
            unsafe { *out = BlGfaParseResult::empty(1) };
            return;
        };
        let c_off = cigar_ops.len();
        if !parse_cigar_slice(cg_span, &mut cigar_ops) {
            unsafe { *out = BlGfaParseResult::empty(2) };
            return;
        }
        sources.push(uid);
        targets.push(vid);
        src_revs.push(sr);
        tgt_revs.push(tr);
        weights.push(wt);
        cigar_offsets.push(c_off as i32);
        cigar_lengths.push((cigar_ops.len() - c_off) as i32);
    }

    let n_pw = pws.len();
    let mut path_id_vec: Vec<Vec<u8>> = Vec::with_capacity(n_pw);
    let mut max_pid = 1usize;
    let mut path_nodes: Vec<i32> = Vec::new();
    let mut path_strands: Vec<i8> = Vec::new();
    let mut path_offsets: Vec<i32> = Vec::with_capacity(n_pw);
    let mut path_lengths: Vec<i32> = Vec::with_capacity(n_pw);

    for &(kind, c1, c2, c3, steps) in &pws {
        let pid = if kind == 0 {
            c1.to_vec()
        } else if c1.is_empty() || c1 == b"*" {
            c3.to_vec()
        } else {
            let mut v = Vec::with_capacity(c1.len() + c2.len() + c3.len() + 2);
            v.extend_from_slice(c1);
            v.push(b'#');
            v.extend_from_slice(c2);
            v.push(b'#');
            v.extend_from_slice(c3);
            v
        };
        max_pid = max_pid.max(pid.len());
        path_id_vec.push(pid);

        let p_off = path_nodes.len();
        if !steps.is_empty() && steps != b"*" {
            if kind == 0 {
                for step_tok in steps.split(|&b| b == b',') {
                    if step_tok.is_empty() {
                        continue;
                    }
                    let last = step_tok[step_tok.len() - 1];
                    if last != b'+' && last != b'-' {
                        unsafe { *out = BlGfaParseResult::empty(3) };
                        return;
                    }
                    let Some(uid) = seg_idx.lookup(&step_tok[..step_tok.len() - 1]) else {
                        unsafe { *out = BlGfaParseResult::empty(3) };
                        return;
                    };
                    path_nodes.push(uid);
                    path_strands.push(if last == b'-' { -1 } else { 1 });
                }
            } else {
                let mut sp = 0usize;
                while sp < steps.len() {
                    let ch = steps[sp];
                    if ch != b'>' && ch != b'<' {
                        sp += 1;
                        continue;
                    }
                    let mut sq = sp + 1;
                    while sq < steps.len() && steps[sq] != b'>' && steps[sq] != b'<' {
                        sq += 1;
                    }
                    let Some(uid) = seg_idx.lookup(&steps[sp + 1..sq]) else {
                        unsafe { *out = BlGfaParseResult::empty(3) };
                        return;
                    };
                    path_nodes.push(uid);
                    path_strands.push(if ch == b'>' { 1 } else { -1 });
                    sp = sq;
                }
            }
        }
        path_offsets.push(p_off as i32);
        path_lengths.push((path_nodes.len() - p_off) as i32);
    }

    let mut path_ids = vec![0u8; n_pw * max_pid];
    for (pi, pid) in path_id_vec.iter().enumerate() {
        path_ids[pi * max_pid..pi * max_pid + pid.len()].copy_from_slice(pid);
    }

    let (has_colors, n_color_classes, num_colors, color_ids, cs_indptr, cs_indices) =
        build_color_csr(&s_cl);

    unsafe {
        *out = BlGfaParseResult {
            status: 0,
            n_segments: n_v,
            max_sid,
            seg_ids: BlBuf::from_vec(seg_ids),
            seqs: BlBuf::from_vec(seqs),
            seq_offsets: BlBuf::from_vec(seq_offsets),
            seq_lengths: BlBuf::from_vec(seq_lengths),
            seg_lengths: BlBuf::from_vec(s_ln),
            kmer_counts: BlBuf::from_vec(s_kc),
            depths: BlBuf::from_vec(s_dp),
            n_links: n_l,
            sources: BlBuf::from_vec(sources),
            targets: BlBuf::from_vec(targets),
            src_revs: BlBuf::from_vec(src_revs),
            tgt_revs: BlBuf::from_vec(tgt_revs),
            weights: BlBuf::from_vec(weights),
            cigar_ops: BlBuf::from_vec(cigar_ops),
            cigar_offsets: BlBuf::from_vec(cigar_offsets),
            cigar_lengths: BlBuf::from_vec(cigar_lengths),
            n_paths: n_pw,
            max_pid,
            path_ids: BlBuf::from_vec(path_ids),
            path_nodes: BlBuf::from_vec(path_nodes),
            path_strands: BlBuf::from_vec(path_strands),
            path_offsets: BlBuf::from_vec(path_offsets),
            path_lengths: BlBuf::from_vec(path_lengths),
            has_colors,
            n_color_classes,
            num_colors,
            color_ids: BlBuf::from_vec(color_ids),
            cs_indptr: BlBuf::from_vec(cs_indptr),
            cs_indices: BlBuf::from_vec(cs_indices),
        };
    }
}

// GFA Graph Serializer (`bl_gfa_format_graph`) ------------------------------------------------------------------------
struct TwinSet {
    slots: Vec<u64>,
    len: usize,
}

impl TwinSet {
    fn with_capacity(est: usize) -> Self {
        let mut cap = 16usize;
        while cap < est.saturating_mul(2) {
            cap <<= 1;
        }
        Self {
            slots: vec![u64::MAX; cap],
            len: 0,
        }
    }

    #[inline]
    fn insert(&mut self, key: u64) -> bool {
        if (self.len + 1) * 2 >= self.slots.len() {
            let new_cap = self.slots.len() * 2;
            let nmask = new_cap - 1;
            let mut nslots = vec![u64::MAX; new_cap];
            for &existing in &self.slots {
                if existing != u64::MAX {
                    let mut s = (splitmix64(existing) as usize) & nmask;
                    while nslots[s] != u64::MAX {
                        s = (s + 1) & nmask;
                    }
                    nslots[s] = existing;
                }
            }
            self.slots = nslots;
        }
        let mask = self.slots.len() - 1;
        let mut s = (splitmix64(key) as usize) & mask;
        loop {
            let cand = self.slots[s];
            if cand == u64::MAX {
                self.slots[s] = key;
                self.len += 1;
                return true;
            }
            if cand == key {
                return false;
            }
            s = (s + 1) & mask;
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_gfa_format_graph(
    version_ptr: *const u8,
    version_len: usize,
    dedup_twins: u8,
    write_walks: u8,
    n_v: usize,
    seg_ids_ptr: *const u8,
    seg_id_stride: usize,
    seqs_view: BlSeqsView,
    seg_lengths_ptr: *const i32,
    kmer_counts_ptr: *const u32,
    depths_ptr: *const f32,
    is_colored: u8,
    color_ids_ptr: *const u32,
    cs_indptr_ptr: *const i32,
    cs_indptr_len: usize,
    cs_indices_ptr: *const i32,
    cs_indices_len: usize,
    edge_indptr_ptr: *const u32,
    nnz: usize,
    edge_targets_ptr: *const u32,
    edge_types_ptr: *const u32,
    cigar_ops_ptr: *const u32,
    cigar_ops_len: usize,
    cigar_offsets_ptr: *const i32,
    cigar_lengths_ptr: *const i32,
    n_paths: usize,
    path_ids_ptr: *const u8,
    path_id_stride: usize,
    path_nodes_ptr: *const i32,
    path_steps_len: usize,
    path_strands_ptr: *const i8,
    path_offsets_ptr: *const i32,
    path_lengths_ptr: *const i32,
) -> BlBuf {
    let version = unsafe { slice_or_empty(version_ptr, version_len) };
    let mut out = Vec::with_capacity(seqs_view.seqs_len + n_v * 48 + nnz * 32 + 32);
    out.extend_from_slice(b"H\tVN:Z:");
    out.extend_from_slice(version);
    out.push(b'\n');

    if n_v == 0 {
        return BlBuf::from_vec(out);
    }

    let seg_ids = unsafe { slice_or_empty(seg_ids_ptr, n_v.saturating_mul(seg_id_stride)) };
    let seg_lengths = unsafe { slice_or_empty(seg_lengths_ptr, n_v) };
    let kmer_counts = unsafe { slice_or_empty(kmer_counts_ptr, n_v) };
    let depths = unsafe { slice_or_empty(depths_ptr, n_v) };
    let color_ids = if is_colored != 0 {
        unsafe { slice_or_empty(color_ids_ptr, n_v) }
    } else {
        &[]
    };
    let cs_indptr = if is_colored != 0 {
        unsafe { slice_or_empty(cs_indptr_ptr, cs_indptr_len) }
    } else {
        &[]
    };
    let cs_indices = if is_colored != 0 {
        unsafe { slice_or_empty(cs_indices_ptr, cs_indices_len) }
    } else {
        &[]
    };

    // Precompute trimmed segment ID byte lengths once across all `n_v` segments
    let mut seg_id_lens = vec![0u32; n_v];
    if seg_id_stride > 0 {
        for u in 0..n_v {
            let base = u * seg_id_stride;
            seg_id_lens[u] = trimmed_nul_span(&seg_ids[base..base + seg_id_stride], false).1 as u32;
        }
    }
    let seg_id_slice = |u: usize| -> &[u8] {
        if seg_id_stride == 0 || u >= n_v {
            return &[];
        }
        let base = u * seg_id_stride;
        let len = seg_id_lens[u] as usize;
        &seg_ids[base..base + len]
    };

    // 1. Emit `S` segment lines
    for u in 0..n_v {
        let sid = seg_id_slice(u);
        let sq = unsafe { seqs_view.seq_slice(u) };
        out.extend_from_slice(b"S\t");
        out.extend_from_slice(sid);
        out.push(b'\t');
        if sq.is_empty() {
            out.push(b'*');
        } else {
            out.extend_from_slice(sq);
        }
        out.extend_from_slice(b"\tLN:i:");
        write_u64_decimal(seg_lengths[u].max(0) as u64, &mut out);
        if kmer_counts[u] > 0 {
            out.extend_from_slice(b"\tKC:i:");
            write_u64_decimal(u64::from(kmer_counts[u]), &mut out);
        }
        out.extend_from_slice(b"\tdp:f:");
        let dp_f = f64::from(depths[u]);
        let _ = write!(&mut out, "{dp_f:.4}");
        while out.last() == Some(&b'0') {
            out.pop();
        }
        if out.last() == Some(&b'.') {
            out.pop();
        }
        if is_colored != 0 && !color_ids.is_empty() {
            let cid = color_ids[u] as usize;
            out.extend_from_slice(b"\tCL:Z:");
            if cid + 1 < cs_indptr.len() {
                let cs = cs_indptr[cid].max(0) as usize;
                let ce = cs_indptr[cid + 1].max(0) as usize;
                for (ci, &col) in cs_indices[cs..ce.min(cs_indices.len())].iter().enumerate() {
                    if ci > 0 {
                        out.push(b',');
                    }
                    write_u64_decimal(col.max(0) as u64, &mut out);
                }
            }
        }
        out.push(b'\n');
    }

    // 2. Emit `L` link lines
    if nnz > 0 {
        let ip = unsafe { slice_or_empty(edge_indptr_ptr, n_v + 1) };
        let tg = unsafe { slice_or_empty(edge_targets_ptr, nnz) };
        let et = unsafe { slice_or_empty(edge_types_ptr, nnz) };
        let cig_ops = unsafe { slice_or_empty(cigar_ops_ptr, cigar_ops_len) };
        let cig_offs = unsafe { slice_or_empty(cigar_offsets_ptr, nnz) };
        let cig_lens = unsafe { slice_or_empty(cigar_lengths_ptr, nnz) };
        let dedup = dedup_twins != 0;
        let mut seen = TwinSet::with_capacity(if dedup { nnz } else { 0 });

        for u in 0..n_v {
            let p_start = ip[u] as usize;
            let p_end = (ip[u + 1] as usize).min(nnz);
            let u_sid = seg_id_slice(u);
            for p in p_start..p_end {
                let v = tg[p] as usize;
                let ew = et[p];
                let sr = (ew >> 1) & 1;
                let tr = (ew >> 2) & 1;
                if dedup {
                    let fwd_k = ((u as u64) << 34)
                        | (u64::from(sr) << 33)
                        | ((v as u64) << 1)
                        | u64::from(tr);
                    let rev_k = ((v as u64) << 34)
                        | (u64::from(1 - tr) << 33)
                        | ((u as u64) << 1)
                        | u64::from(1 - sr);
                    let canon_k = fwd_k.min(rev_k);
                    if !seen.insert(canon_k) {
                        continue;
                    }
                }
                let v_sid = seg_id_slice(v);
                out.extend_from_slice(b"L\t");
                out.extend_from_slice(u_sid);
                out.push(b'\t');
                out.push(if sr != 0 { b'-' } else { b'+' });
                out.push(b'\t');
                out.extend_from_slice(v_sid);
                out.push(b'\t');
                out.push(if tr != 0 { b'-' } else { b'+' });
                out.push(b'\t');
                let co = cig_offs[p].max(0) as usize;
                let cl = cig_lens[p].max(0) as usize;
                let c_end = co.saturating_add(cl).min(cig_ops.len());
                format_cigar_ops_into(&cig_ops[co..c_end], &mut out);
                let w_val = ew >> 3;
                if w_val > 1 {
                    out.extend_from_slice(b"\tec:i:");
                    write_u64_decimal(u64::from(w_val), &mut out);
                }
                out.push(b'\n');
            }
        }
    }

    // 3. Emit `P` paths or `W` walks
    if n_paths > 0 {
        let path_ids =
            unsafe { slice_or_empty(path_ids_ptr, n_paths.saturating_mul(path_id_stride)) };
        let p_nodes = unsafe { slice_or_empty(path_nodes_ptr, path_steps_len) };
        let p_strands = unsafe { slice_or_empty(path_strands_ptr, path_steps_len) };
        let p_offs = unsafe { slice_or_empty(path_offsets_ptr, n_paths) };
        let p_lens = unsafe { slice_or_empty(path_lengths_ptr, n_paths) };

        for pi in 0..n_paths {
            let pid = fixed_id_slice(path_ids, pi, path_id_stride, false);
            let po = p_offs[pi].max(0) as usize;
            let pl = p_lens[pi].max(0) as usize;
            let pe = po.saturating_add(pl).min(p_nodes.len());

            if write_walks != 0 {
                let mut parts = pid.splitn(3, |&b| b == b'#');
                let p0 = parts.next().unwrap_or(b"");
                let p1 = parts.next();
                let p2 = parts.next();
                let (s_id, h_id, seq_id): (&[u8], &[u8], &[u8]) = match (p1, p2) {
                    (Some(h), Some(sq)) => (p0, h, sq),
                    _ => (b"*", b"0", pid),
                };
                out.extend_from_slice(b"W\t");
                out.extend_from_slice(s_id);
                out.push(b'\t');
                out.extend_from_slice(h_id);
                out.push(b'\t');
                out.extend_from_slice(seq_id);
                out.extend_from_slice(b"\t*\t*\t");
                for k in po..pe {
                    let nd = p_nodes[k].max(0) as usize;
                    out.push(if p_strands[k] >= 0 { b'>' } else { b'<' });
                    out.extend_from_slice(seg_id_slice(nd));
                }
                out.push(b'\n');
            } else {
                out.extend_from_slice(b"P\t");
                out.extend_from_slice(pid);
                out.push(b'\t');
                for k in po..pe {
                    if k > po {
                        out.push(b',');
                    }
                    let nd = p_nodes[k].max(0) as usize;
                    out.extend_from_slice(seg_id_slice(nd));
                    out.push(if p_strands[k] >= 0 { b'+' } else { b'-' });
                }
                out.extend_from_slice(b"\t*\n");
            }
        }
    }

    BlBuf::from_vec(out)
}
