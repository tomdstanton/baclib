//! Parallel zero-scratch walk-to-sequence spelling kernel (`bl_assembly_spell_walks`).

use crate::seq::align::cigar::{cigar_ops_query_len, cigar_ops_target_len, cigar_span};
use crate::soa::buf::{BlAllelesResult, BlBuf, BlRaggedView, BlSeqsView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::reverse_complement_slice;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlSpellWalksView {
    pub node_offsets: *const u32,
    pub n_graphs: usize,
    pub contigs: BlSeqsView,
    pub edge_indptr: *const u32,
    pub ip_len: usize,
    pub edge_targets: *const u32,
    pub edge_types: *const u32,
    pub n_edges: usize,
    pub edge_cigars: BlRaggedView,
    pub walk_nodes: BlRaggedView,
    pub walk_strands: *const i8,
    pub walk_graph_indices: *const u32,
    pub walk_is_circular: *const u8,
    pub comp_lut: *const u8,
}

struct SpellCtx<'a> {
    edge_indptr: &'a [u32],
    edge_targets: &'a [u32],
    edge_types: &'a [u32],
    cigar_ops: &'a [u32],
    cigar_offs: &'a [i32],
    cigar_lens: &'a [i32],
}

impl<'a> SpellCtx<'a> {
    fn find_oriented_cigar(
        &self,
        u: usize,
        v: usize,
        want_sr: u8,
        want_tr: u8,
    ) -> Option<&'a [u32]> {
        if u + 1 >= self.edge_indptr.len() {
            return None;
        }
        let es = self.edge_indptr[u] as usize;
        let ee = (self.edge_indptr[u + 1] as usize).min(self.edge_targets.len());
        for e in es..ee {
            if self.edge_targets[e] as usize == v {
                let et = self.edge_types[e];
                let sr = ((et >> 1) & 1) as u8;
                let tr = ((et >> 2) & 1) as u8;
                if sr == want_sr && tr == want_tr {
                    return cigar_span(self.cigar_ops, self.cigar_offs, self.cigar_lens, e);
                }
            }
        }
        None
    }

    fn link_overlap(&self, gu_prev: usize, prev_rev: u8, gu_curr: usize, curr_rev: u8) -> usize {
        if let Some(ops) = self.find_oriented_cigar(gu_prev, gu_curr, prev_rev, curr_rev) {
            return cigar_ops_target_len(ops);
        }
        // Fallback when Assemblies was built with expand_twins=False: inspect twin edge (curr, !tr) -> (prev, !sr)
        if let Some(ops) = self.find_oriented_cigar(gu_curr, gu_prev, 1 - curr_rev, 1 - prev_rev) {
            return cigar_ops_query_len(ops);
        }
        0
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_assembly_spell_walks(
    view_ptr: *const BlSpellWalksView,
    out: *mut BlAllelesResult,
) {
    if out.is_null() {
        return;
    }
    if view_ptr.is_null() {
        unsafe {
            *out = BlAllelesResult::empty();
        }
        return;
    }
    let inp = unsafe { *view_ptr };
    let n_walks = inp.walk_nodes.n_records;
    if n_walks == 0 || inp.n_graphs == 0 || inp.node_offsets.is_null() || inp.comp_lut.is_null() {
        unsafe {
            *out = BlAllelesResult::empty();
        }
        return;
    }

    let node_offsets = unsafe { slice_or_empty(inp.node_offsets, inp.n_graphs + 1) };
    let ctx = SpellCtx {
        edge_indptr: unsafe { slice_or_empty(inp.edge_indptr, inp.ip_len) },
        edge_targets: unsafe { slice_or_empty(inp.edge_targets, inp.n_edges) },
        edge_types: unsafe { slice_or_empty(inp.edge_types, inp.n_edges) },
        cigar_ops: unsafe { inp.edge_cigars.data_slice::<u32>() },
        cigar_offs: unsafe { inp.edge_cigars.offsets_slice() },
        cigar_lens: unsafe { inp.edge_cigars.lengths_slice() },
    };
    let w_nodes = unsafe { inp.walk_nodes.data_slice::<i32>() };
    let w_strands = unsafe { slice_or_empty(inp.walk_strands, inp.walk_nodes.data_len) };
    let w_offs = unsafe { inp.walk_nodes.offsets_slice() };
    let w_lens = unsafe { inp.walk_nodes.lengths_slice() };
    let w_gidx = unsafe { slice_or_empty(inp.walk_graph_indices, n_walks) };
    let w_circ = unsafe { slice_or_empty(inp.walk_is_circular, n_walks) };
    let comp_lut: &[u8; 256] = unsafe { &*(inp.comp_lut as *const [u8; 256]) };
    let contigs = inp.contigs;

    // Pass 1: compute exact spelled byte lengths per walk
    let mut out_lens = vec![0i32; n_walks];
    for wi in 0..n_walks {
        let g = w_gidx[wi] as usize;
        if g >= inp.n_graphs {
            continue;
        }
        let n_s = node_offsets[g] as usize;
        let n_e = node_offsets[g + 1] as usize;
        let off = w_offs[wi].max(0) as usize;
        let m = w_lens[wi].max(0) as usize;
        if m == 0 || off + m > w_nodes.len() || off + m > w_strands.len() {
            continue;
        }
        let mut total_bp = 0usize;
        let mut prev_gu = 0usize;
        let mut prev_rev = 0u8;
        let mut first_gu = 0usize;
        let mut first_rev = 0u8;
        let mut valid = true;
        for step in 0..m {
            let loc_u = w_nodes[off + step];
            if loc_u < 0 || n_s + (loc_u as usize) >= n_e {
                valid = false;
                break;
            }
            let gu = n_s + (loc_u as usize);
            let rev = u8::from(w_strands[off + step] < 0);
            let slen = unsafe { contigs.seq_len(gu) };
            if step == 0 {
                first_gu = gu;
                first_rev = rev;
                total_bp = slen;
            } else {
                let ov = ctx.link_overlap(prev_gu, prev_rev, gu, rev);
                total_bp += slen.saturating_sub(ov.min(slen));
            }
            prev_gu = gu;
            prev_rev = rev;
        }
        if !valid {
            continue;
        }
        if w_circ[wi] != 0 && total_bp > 0 {
            let ov_close = ctx.link_overlap(prev_gu, prev_rev, first_gu, first_rev);
            if ov_close > 0 && total_bp > ov_close {
                total_bp -= ov_close;
            }
        }
        out_lens[wi] = total_bp as i32;
    }

    let mut out_offs = vec![0i32; n_walks];
    let mut total_bytes = 0usize;
    for wi in 0..n_walks {
        out_offs[wi] = total_bytes as i32;
        total_bytes += out_lens[wi].max(0) as usize;
    }
    let mut out_seqs = vec![0u8; total_bytes];

    // Pass 2: zero-scratch parallel sequence materialization
    let seqs_ptr = SendMutPtr(out_seqs.as_mut_ptr());
    let out_offs_ref = &out_offs;
    let out_lens_ref = &out_lens;
    let ctx_ref = &ctx;

    parallel_for(n_walks, 64, |ws, we| {
        for wi in ws..we {
            let target_len = out_lens_ref[wi].max(0) as usize;
            if target_len == 0 {
                continue;
            }
            let g = w_gidx[wi] as usize;
            let n_s = node_offsets[g] as usize;
            let off = w_offs[wi].max(0) as usize;
            let m = w_lens[wi].max(0) as usize;
            let dst_base = out_offs_ref[wi] as usize;
            let mut written = 0usize;
            let mut prev_gu = 0usize;
            let mut prev_rev = 0u8;

            for step in 0..m {
                if written >= target_len {
                    break;
                }
                let gu = n_s + (w_nodes[off + step] as usize);
                let rev = u8::from(w_strands[off + step] < 0);
                let raw = unsafe { contigs.seq_slice(gu) };
                let ov = if step == 0 {
                    0
                } else {
                    ctx_ref
                        .link_overlap(prev_gu, prev_rev, gu, rev)
                        .min(raw.len())
                };
                let avail = raw.len().saturating_sub(ov);
                let take = avail.min(target_len - written);
                if take > 0 {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(seqs_ptr.ptr().add(dst_base + written), take)
                    };
                    if rev == 0 {
                        dst.copy_from_slice(&raw[ov..ov + take]);
                    } else {
                        // Skipping leading `ov` bases of RC(raw) and taking `take` bases corresponds to
                        // reverse-complementing raw[avail - take .. avail] (since avail = raw.len() - ov).
                        let src_end = avail;
                        let src_start = avail - take;
                        reverse_complement_slice(&raw[src_start..src_end], dst, comp_lut);
                    }
                    written += take;
                }
                prev_gu = gu;
                prev_rev = rev;
            }
        }
    });

    unsafe {
        *out = BlAllelesResult {
            values: BlBuf::from_vec(out_seqs),
            offsets: BlBuf::from_vec(out_offs),
            lengths: BlBuf::from_vec(out_lens),
        };
    }
}
