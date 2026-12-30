//! Compacted (and optionally colored) bidirected de Bruijn graph construction (`bl_assemble_cdbg`)
//! and walk-to-sequence spelling (`bl_assembly_spell_walks`).

mod clean;
mod consensus;
mod count;
mod kmer;
pub mod mdbg;
mod spell;

use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use clean::{clean_and_recompact, compact_state_chains, pack_unitig_result};
use count::collect_solid_kmers;
use kmer::{BASE_ASCII, KmerWord, U256};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlAssembleCfg {
    pub k: usize,
    pub min_count: u32,
    pub min_base_qual: u8,
    pub canonical: u8,
    pub has_colors: u8,
    pub num_colors: i32,
    pub max_tip_len: usize,
    pub max_bubble_len: usize,
    pub max_bubble_depth_ratio: f32,
    pub min_depth: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlAssembleResult {
    pub n_unitigs: usize,
    pub seqs: BlBuf,
    pub seq_offsets: BlBuf,
    pub seq_lengths: BlBuf,
    pub kmer_counts: BlBuf,
    pub depths: BlBuf,
    pub color_ids: BlBuf,
    pub sources: BlBuf,
    pub targets: BlBuf,
    pub src_revs: BlBuf,
    pub tgt_revs: BlBuf,
    pub link_overlaps: BlBuf,
    pub cs_colors: BlBuf,
    pub cs_offsets: BlBuf,
    pub cs_lengths: BlBuf,
}

impl BlAssembleResult {
    pub const fn empty() -> Self {
        Self {
            n_unitigs: 0,
            seqs: BlBuf::empty::<u8>(),
            seq_offsets: BlBuf::empty::<i32>(),
            seq_lengths: BlBuf::empty::<i32>(),
            kmer_counts: BlBuf::empty::<u32>(),
            depths: BlBuf::empty::<f32>(),
            color_ids: BlBuf::empty::<u32>(),
            sources: BlBuf::empty::<i32>(),
            targets: BlBuf::empty::<i32>(),
            src_revs: BlBuf::empty::<u8>(),
            tgt_revs: BlBuf::empty::<u8>(),
            link_overlaps: BlBuf::empty::<i32>(),
            cs_colors: BlBuf::empty::<i32>(),
            cs_offsets: BlBuf::empty::<i32>(),
            cs_lengths: BlBuf::empty::<i32>(),
        }
    }
}

pub(crate) struct Unitig {
    pub(crate) seq: Vec<u8>,
    pub(crate) kc: u64,
    pub(crate) span: usize,
    pub(crate) color_id: u32,
    pub(crate) alive: bool,
}

impl Unitig {
    #[inline]
    pub(crate) fn depth(&self) -> f32 {
        (self.kc as f64 / self.span.max(1) as f64) as f32
    }
}

fn build_cdbg_typed<K: KmerWord>(
    seqs: BlSeqsView,
    quals: &[u8],
    seq_colors: &[i32],
    comp_lut: &[u8; 256],
    cfg: &BlAssembleCfg,
    use_u64_radix: bool,
) -> BlAssembleResult {
    let k = cfg.k;
    let canonical = cfg.canonical != 0;
    let has_colors = cfg.has_colors != 0;

    let solid = collect_solid_kmers::<K>(seqs, quals, seq_colors, cfg, use_u64_radix);
    let m = solid.kmers.len();
    if m == 0 {
        return BlAssembleResult::empty();
    }

    // Build open-addressed hash table over solid kmers
    let mut cap = 16usize;
    while cap < m.saturating_mul(2) {
        cap <<= 1;
    }
    let mask = cap - 1;
    let mut slots = vec![u32::MAX; cap];
    for (i, &km) in solid.kmers.iter().enumerate() {
        let mut s = (km.hash64() as usize) & mask;
        while slots[s] != u32::MAX {
            s = (s + 1) & mask;
        }
        slots[s] = i as u32;
    }

    let lookup = |key: K| -> Option<usize> {
        let mut s = (key.hash64() as usize) & mask;
        loop {
            let v = slots[s];
            if v == u32::MAX {
                return None;
            }
            if solid.kmers[v as usize] == key {
                return Some(v as usize);
            }
            s = (s + 1) & mask;
        }
    };

    // Probe 4 right-extensions per state into compact inline neighbor lists (deg <= 4)
    let n_states = if canonical { 2 * m } else { m };
    let mut out_deg = vec![0u8; n_states];
    let mut out_nbr = vec![[0u32; 4]; n_states];
    let mut in_deg = vec![0u8; n_states];

    for x in 0..n_states {
        let base_kmer = if canonical {
            let km = solid.kmers[x >> 1];
            if (x & 1) == 0 { km } else { km.rev_comp(k) }
        } else {
            solid.kmers[x]
        };
        let mut deg = 0usize;
        for b in 0u8..4u8 {
            let cand = base_kmer.push_right(b, k);
            let target = if canonical {
                let rc = cand.rev_comp(k);
                let canon = cand.min(rc);
                lookup(canon).map(|j| if canon == cand { 2 * j } else { 2 * j + 1 })
            } else {
                lookup(cand)
            };
            if let Some(y) = target {
                out_nbr[x][deg] = y as u32;
                deg += 1;
                if !canonical {
                    in_deg[y] = in_deg[y].saturating_add(1);
                }
            }
        }
        out_deg[x] = deg as u8;
    }
    if canonical {
        for x in 0..n_states {
            in_deg[x] = out_deg[x ^ 1];
        }
    }

    // Direct 1-to-1 compaction into color-coherent unitigs and outgoing links
    let (kept_chains, raw_links) = compact_state_chains(
        m,
        canonical,
        has_colors,
        |_| true,
        |u| solid.color_ids[u],
        |x| in_deg[x] as usize,
        |x| &out_nbr[x][..out_deg[x] as usize],
    );
    let ov_u32 = k.saturating_sub(1) as u32;
    let mut links: Vec<(usize, u8, usize, u8, u32)> = raw_links
        .into_iter()
        .map(|(u, sr, v, tr)| (u, sr, v, tr, ov_u32))
        .collect();

    let mut unitigs = Vec::<Unitig>::with_capacity(kept_chains.len());
    for canon_ch in &kept_chains {
        let first_idx = if canonical {
            (canon_ch[0] >> 1) as usize
        } else {
            canon_ch[0] as usize
        };
        let mut seq = Vec::<u8>::with_capacity(k + canon_ch.len() - 1);
        let mut kc = 0u64;
        for (step, &st) in canon_ch.iter().enumerate() {
            let ki = if canonical {
                (st >> 1) as usize
            } else {
                st as usize
            };
            kc = kc.saturating_add(u64::from(solid.counts[ki]));
            let word = if canonical && (st & 1) != 0 {
                solid.kmers[ki].rev_comp(k)
            } else {
                solid.kmers[ki]
            };
            if step == 0 {
                word.decode_into(k, &mut seq);
            } else {
                seq.push(BASE_ASCII[word.last_base() as usize]);
            }
        }
        unitigs.push(Unitig {
            seq,
            kc,
            span: canon_ch.len(),
            color_id: solid.color_ids[first_idx],
            alive: true,
        });
    }

    if cfg.max_tip_len > 0 || cfg.max_bubble_len > 0 || cfg.min_depth > 0.0 {
        clean_and_recompact(
            &mut unitigs,
            &mut links,
            canonical,
            has_colors,
            cfg.max_tip_len,
            cfg.max_bubble_len,
            cfg.max_bubble_depth_ratio,
            cfg.min_depth,
            comp_lut,
        );
    }

    pack_unitig_result(
        &unitigs,
        &links,
        solid.cs_colors,
        solid.cs_offsets,
        solid.cs_lengths,
    )
}

// C-ABI Entry Point ---------------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_assemble_cdbg(
    seqs: BlSeqsView,
    quals_ptr: *const u8,
    quals_len: usize,
    seq_colors_ptr: *const i32,
    n_seq_colors: usize,
    comp_lut_ptr: *const u8,
    cfg_ptr: *const BlAssembleCfg,
    out: *mut BlAssembleResult,
) {
    if out.is_null() {
        return;
    }
    if cfg_ptr.is_null() || comp_lut_ptr.is_null() || seqs.n_seqs == 0 {
        unsafe {
            *out = BlAssembleResult::empty();
        }
        return;
    }
    let cfg = unsafe { *cfg_ptr };
    if cfg.k == 0 || cfg.k > 128 {
        unsafe {
            *out = BlAssembleResult::empty();
        }
        return;
    }
    let quals = unsafe { slice_or_empty(quals_ptr, quals_len) };
    let seq_colors = unsafe { slice_or_empty(seq_colors_ptr, n_seq_colors) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };

    let res = if cfg.k <= 32 {
        build_cdbg_typed::<u64>(seqs, quals, seq_colors, comp_lut, &cfg, true)
    } else if cfg.k <= 64 {
        build_cdbg_typed::<u128>(seqs, quals, seq_colors, comp_lut, &cfg, false)
    } else {
        build_cdbg_typed::<U256>(seqs, quals, seq_colors, comp_lut, &cfg, false)
    };
    unsafe {
        *out = res;
    }
}
