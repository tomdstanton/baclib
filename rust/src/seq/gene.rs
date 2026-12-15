//! Parallel SIMD-accelerated prokaryotic gene prediction (`Prodigal v2.6.3`) kernels.

use std::alloc::{Layout, alloc_zeroed, handle_alloc_error};
use std::ffi::{c_double, c_int, c_uchar, c_void};
use std::mem::size_of;
use std::ptr;
use std::sync::OnceLock;

use crate::seq::models::{build_comp_upper, pack_cds_intervals};
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::parallel_map_init;

mod circular;

use circular::{append_training_contig, prepare_contig_slice, unpack_circular_prodigal_genes};

const NUM_META: usize = 50;
const MAX_TRAIN_BP: usize = 32_000_000;
const TRAIN_LINKER: &[u8; 12] = b"TTAATTAATTAA";

#[repr(C)]
#[derive(Copy, Clone)]
struct CMask {
    begin: c_int,
    end: c_int,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct CProdigalCfg {
    min_gene: c_int,
    min_edge_gene: c_int,
    max_overlap: c_int,
    min_mask: c_int,
}

#[repr(C)]
struct CTraining {
    gc: c_double,
    trans_table: c_int,
    st_wt: c_double,
    bias: [c_double; 3],
    type_wt: [c_double; 3],
    uses_sd: c_int,
    rbs_wt: [c_double; 28],
    ups_comp: [[c_double; 4]; 32],
    mot_wt: [[[c_double; 4096]; 4]; 4],
    no_mot: c_double,
    gene_dc: [c_double; 4096],
}

#[repr(C)]
struct CMetagenomicBin {
    index: c_int,
    clusnum: c_int,
    desc: [u8; 128],
    weight: c_double,
    gc: c_double,
    tinf: *const CTraining,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(super) struct CProdigalGeneOut {
    pub(super) start_0: c_int,
    pub(super) end_0: c_int,
    pub(super) strand: i8,
    pub(super) partial_5p: u8,
    pub(super) partial_3p: u8,
    pub(super) trans_table: u8,
    pub(super) score: f32,
}

#[repr(C)]
struct CProdigalDpBuf {
    strands: *mut u8,
    types: *mut u8,
    frames: *mut u8,
    skip: *mut u8,
    cap: c_int,
    simd_mode: c_int,
}

#[repr(C)]
struct CProdigalWorkspace {
    nodes: *mut c_void,
    nodes_cap: c_int,
    genes: *mut c_void,
    genes_cap: c_int,
    out_genes: *mut CProdigalGeneOut,
    out_cap: c_int,
    dp: CProdigalDpBuf,
}

unsafe extern "C" {
    fn prodigal_training_sizeof() -> usize;
    fn prodigal_init_meta_bins(meta: *mut CMetagenomicBin, tinf_storage: *mut CTraining);
    fn prodigal_ws_init(ws: *mut CProdigalWorkspace, simd_mode: c_int);
    fn prodigal_ws_free(ws: *mut CProdigalWorkspace);
    fn prodigal_train_sequence(
        seq: *const c_uchar,
        rseq: *const c_uchar,
        slen: c_int,
        gc: c_double,
        closed: c_int,
        mlist: *const CMask,
        nm: c_int,
        cfg: *const CProdigalCfg,
        trans_table: c_int,
        force_nonsd: c_int,
        start_weight: c_double,
        simd_mode: c_int,
        out_tinf: *mut CTraining,
    ) -> c_int;
    fn prodigal_predict_single(
        ws: *mut CProdigalWorkspace,
        seq: *const c_uchar,
        rseq: *const c_uchar,
        slen: c_int,
        closed: c_int,
        mlist: *const CMask,
        nm: c_int,
        cfg: *const CProdigalCfg,
        tinf: *const CTraining,
    ) -> c_int;
    fn prodigal_predict_meta(
        ws: *mut CProdigalWorkspace,
        seq: *const c_uchar,
        rseq: *const c_uchar,
        slen: c_int,
        gc: c_double,
        closed: c_int,
        mlist: *const CMask,
        nm: c_int,
        cfg: *const CProdigalCfg,
        meta_bins: *const CMetagenomicBin,
    ) -> c_int;
    fn prodigal_predict_meta_bin(
        ws: *mut CProdigalWorkspace,
        seq: *const c_uchar,
        rseq: *const c_uchar,
        slen: c_int,
        closed: c_int,
        mlist: *const CMask,
        nm: c_int,
        cfg: *const CProdigalCfg,
        tinf: *const CTraining,
        out_path_score: *mut c_double,
    ) -> c_int;
}

struct WorkspaceGuard(CProdigalWorkspace);

impl WorkspaceGuard {
    fn new(simd_mode: c_int) -> Self {
        let mut ws = unsafe { std::mem::zeroed::<CProdigalWorkspace>() };
        unsafe { prodigal_ws_init(&raw mut ws, simd_mode) };
        Self(ws)
    }
}

impl Drop for WorkspaceGuard {
    fn drop(&mut self) {
        unsafe { prodigal_ws_free(&raw mut self.0) };
    }
}

struct MetaBinsStore {
    _models: Box<[CTraining]>,
    bins: Box<[CMetagenomicBin]>,
}

unsafe impl Send for CMetagenomicBin {}
unsafe impl Sync for CMetagenomicBin {}
unsafe impl Send for MetaBinsStore {}
unsafe impl Sync for MetaBinsStore {}

static META_BINS: OnceLock<MetaBinsStore> = OnceLock::new();

fn alloc_zeroed_training() -> Box<CTraining> {
    assert_eq!(size_of::<CTraining>(), unsafe {
        prodigal_training_sizeof()
    });
    let layout = Layout::new::<CTraining>();
    let ptr = unsafe { alloc_zeroed(layout).cast::<CTraining>() };
    if ptr.is_null() {
        handle_alloc_error(layout);
    }
    unsafe { Box::from_raw(ptr) }
}

fn get_meta_bins() -> &'static MetaBinsStore {
    META_BINS.get_or_init(|| {
        assert_eq!(size_of::<CTraining>(), unsafe {
            prodigal_training_sizeof()
        });
        let models_layout = Layout::array::<CTraining>(NUM_META).expect("CTraining array layout");
        let models_ptr = unsafe { alloc_zeroed(models_layout).cast::<CTraining>() };
        if models_ptr.is_null() {
            handle_alloc_error(models_layout);
        }
        let mut models =
            unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(models_ptr, NUM_META)) };

        let bins_layout =
            Layout::array::<CMetagenomicBin>(NUM_META).expect("CMetagenomicBin array layout");
        let bins_ptr = unsafe { alloc_zeroed(bins_layout).cast::<CMetagenomicBin>() };
        if bins_ptr.is_null() {
            handle_alloc_error(bins_layout);
        }
        let mut bins = unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(bins_ptr, NUM_META)) };

        unsafe {
            prodigal_init_meta_bins(bins.as_mut_ptr(), models.as_mut_ptr());
        }
        MetaBinsStore {
            _models: models,
            bins,
        }
    })
}

#[inline]
fn detect_simd_mode() -> c_int {
    #[cfg(target_arch = "aarch64")]
    {
        return 1;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return 2;
        }
    }
    #[allow(unreachable_code)]
    0
}

const fn build_bitmap_luts() -> ([u8; 256], [u8; 256], [u8; 256]) {
    // Prodigal 2-bit codes: A=0b00, G=0b01, C=0b10, T=0b11; unknown -> 0b10 (C) on both strands
    let mut fwd = [2u8; 256];
    let mut rev = [2u8; 256];
    let mut is_gc = [0u8; 256];

    fwd[b'A' as usize] = 0;
    fwd[b'a' as usize] = 0;
    rev[b'A' as usize] = 3;
    rev[b'a' as usize] = 3;

    fwd[b'G' as usize] = 1;
    fwd[b'g' as usize] = 1;
    rev[b'G' as usize] = 2;
    rev[b'g' as usize] = 2;
    is_gc[b'G' as usize] = 1;
    is_gc[b'g' as usize] = 1;

    fwd[b'C' as usize] = 2;
    fwd[b'c' as usize] = 2;
    rev[b'C' as usize] = 1;
    rev[b'c' as usize] = 1;
    is_gc[b'C' as usize] = 1;
    is_gc[b'c' as usize] = 1;

    fwd[b'T' as usize] = 3;
    fwd[b't' as usize] = 3;
    fwd[b'U' as usize] = 3;
    fwd[b'u' as usize] = 3;
    rev[b'T' as usize] = 0;
    rev[b't' as usize] = 0;
    rev[b'U' as usize] = 0;
    rev[b'u' as usize] = 0;

    (fwd, rev, is_gc)
}

pub(super) const BITMAP_LUTS: ([u8; 256], [u8; 256], [u8; 256]) = build_bitmap_luts();

fn encode_prodigal_bitmaps(
    raw: &[u8],
    do_mask: bool,
    min_mask: usize,
    seq_bm: &mut Vec<u8>,
    rseq_bm: &mut Vec<u8>,
    masks: &mut Vec<CMask>,
) -> f64 {
    let slen = raw.len();
    let bm_bytes = (slen * 2).div_ceil(8) + 8;
    seq_bm.clear();
    seq_bm.resize(bm_bytes, 0);
    rseq_bm.clear();
    rseq_bm.resize(bm_bytes, 0);
    masks.clear();
    if slen == 0 {
        return 0.0;
    }

    let (fwd_lut, rev_lut, gc_lut) = &BITMAP_LUTS;
    let mut gc_count = 0usize;

    // Pack forward bitmap 4 bases per byte
    let full_chunks = slen / 4;
    for c in 0..full_chunks {
        let base = c * 4;
        let b0 = raw[base] as usize;
        let b1 = raw[base + 1] as usize;
        let b2 = raw[base + 2] as usize;
        let b3 = raw[base + 3] as usize;
        seq_bm[c] = fwd_lut[b0] | (fwd_lut[b1] << 2) | (fwd_lut[b2] << 4) | (fwd_lut[b3] << 6);
        gc_count += (gc_lut[b0] + gc_lut[b1] + gc_lut[b2] + gc_lut[b3]) as usize;
    }
    for i in (full_chunks * 4)..slen {
        let b = raw[i] as usize;
        seq_bm[i >> 2] |= fwd_lut[b] << ((i & 3) * 2);
        gc_count += gc_lut[b] as usize;
    }

    // Pack reverse-complement bitmap 4 bases per byte (`r_pos = 0..slen` maps to `raw[slen - 1 - r_pos]`)
    for c in 0..full_chunks {
        let r0 = slen - 1 - (c * 4);
        let b0 = raw[r0] as usize;
        let b1 = raw[r0 - 1] as usize;
        let b2 = raw[r0 - 2] as usize;
        let b3 = raw[r0 - 3] as usize;
        rseq_bm[c] = rev_lut[b0] | (rev_lut[b1] << 2) | (rev_lut[b2] << 4) | (rev_lut[b3] << 6);
    }
    for r_pos in (full_chunks * 4)..slen {
        let b = raw[slen - 1 - r_pos] as usize;
        rseq_bm[r_pos >> 2] |= rev_lut[b] << ((r_pos & 3) * 2);
    }

    if do_mask {
        let eff_min_mask = min_mask.max(1);
        let mut mask_beg: Option<usize> = None;
        for (i, &ch) in raw.iter().enumerate() {
            let is_n = ch == b'N' || ch == b'n';
            if is_n {
                if mask_beg.is_none() {
                    mask_beg = Some(i);
                }
            } else if let Some(beg) = mask_beg {
                if i - beg >= eff_min_mask {
                    masks.push(CMask {
                        begin: beg as c_int,
                        end: (i - 1) as c_int,
                    });
                }
                mask_beg = None;
            }
        }
        if let Some(beg) = mask_beg
            && slen - beg >= eff_min_mask
        {
            masks.push(CMask {
                begin: beg as c_int,
                end: (slen - 1) as c_int,
            });
        }
    }

    (gc_count as f64) / (slen as f64)
}

fn build_training_buffer(seqs: BlSeqsView, circular: &[u8]) -> Vec<u8> {
    let n = seqs.n_seqs;
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        let s0 = unsafe { seqs.seq_slice(0) };
        let is_circ = !circular.is_empty() && circular[0] != 0;
        if !is_circ {
            let take = s0.len().min(MAX_TRAIN_BP);
            return s0[..take].to_vec();
        }
        let mut joined =
            Vec::with_capacity((s0.len() + circular::CIRC_TRAIN_PAD_MAX).min(MAX_TRAIN_BP));
        append_training_contig(&mut joined, s0, true, MAX_TRAIN_BP);
        return joined;
    }
    let mut total_est = 0usize;
    for i in 0..n {
        let sl = unsafe { seqs.seq_len(i) };
        let extra = if i < circular.len() && circular[i] != 0 {
            sl.min(circular::CIRC_TRAIN_PAD_MAX)
        } else {
            0
        };
        total_est = total_est
            .saturating_add(sl)
            .saturating_add(extra)
            .saturating_add(TRAIN_LINKER.len());
    }
    let mut joined = Vec::with_capacity(total_est.min(MAX_TRAIN_BP + 32));
    for i in 0..n {
        if i > 0 {
            if joined.len() + TRAIN_LINKER.len() > MAX_TRAIN_BP {
                break;
            }
            joined.extend_from_slice(TRAIN_LINKER);
        }
        let s = unsafe { seqs.seq_slice(i) };
        let is_circ = i < circular.len() && circular[i] != 0;
        if append_training_contig(&mut joined, s, is_circ, MAX_TRAIN_BP) {
            break;
        }
    }
    if joined.len() + TRAIN_LINKER.len() <= MAX_TRAIN_BP {
        joined.extend_from_slice(TRAIN_LINKER);
    }
    joined
}

#[allow(clippy::too_many_arguments)]
fn train_from_seqs_inner(
    seqs: BlSeqsView,
    circular: &[u8],
    closed: bool,
    do_mask: bool,
    cfg: CProdigalCfg,
    translation_table: i32,
    force_nonsd: bool,
    start_weight: f64,
    simd_mode: c_int,
) -> Option<Box<CTraining>> {
    let raw = build_training_buffer(seqs, circular);
    if raw.len() < 3 || raw.len() > c_int::MAX as usize {
        return None;
    }
    let mut seq_bm = Vec::new();
    let mut rseq_bm = Vec::new();
    let mut masks = Vec::new();
    let gc = encode_prodigal_bitmaps(
        &raw,
        do_mask,
        cfg.min_mask.max(1) as usize,
        &mut seq_bm,
        &mut rseq_bm,
        &mut masks,
    );
    let mut tinf = alloc_zeroed_training();
    let rc = unsafe {
        prodigal_train_sequence(
            seq_bm.as_ptr(),
            rseq_bm.as_ptr(),
            raw.len() as c_int,
            gc,
            c_int::from(closed),
            if masks.is_empty() {
                ptr::null()
            } else {
                masks.as_ptr()
            },
            masks.len() as c_int,
            &raw const cfg,
            translation_table as c_int,
            c_int::from(force_nonsd),
            start_weight,
            simd_mode,
            &raw mut *tinf,
        )
    };
    if rc == 1 { Some(tinf) } else { None }
}

// 1. Single-Genome Training FFI (`bl_prodigal_train`) -----------------------------------------------------------------

#[repr(C)]
pub struct BlProdigalTrainResult {
    pub ok: u8,
    pub uses_sd: u8,
    pub gc: f64,
    pub training_bytes: BlBuf,
}

impl BlProdigalTrainResult {
    const fn empty() -> Self {
        Self {
            ok: 0,
            uses_sd: 0,
            gc: 0.0,
            training_bytes: BlBuf::empty::<u8>(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_prodigal_train(
    seqs: BlSeqsView,
    circular_ptr: *const u8,
    closed: u8,
    mask: u8,
    min_mask: usize,
    translation_table: i32,
    min_gene: usize,
    min_edge_gene: usize,
    max_overlap: usize,
    force_nonsd: u8,
    start_weight: f64,
    out: *mut BlProdigalTrainResult,
) {
    if out.is_null() {
        return;
    }
    if seqs.n_seqs == 0 || (translation_table != 1 && translation_table != 11) {
        unsafe { *out = BlProdigalTrainResult::empty() };
        return;
    }
    let circ_slice = if circular_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(circular_ptr, seqs.n_seqs) }
    };
    let cfg = CProdigalCfg {
        min_gene: min_gene.max(3) as c_int,
        min_edge_gene: min_edge_gene.max(3) as c_int,
        max_overlap: max_overlap as c_int,
        min_mask: min_mask.max(1) as c_int,
    };
    let simd_mode = detect_simd_mode();
    let Some(tinf) = train_from_seqs_inner(
        seqs,
        circ_slice,
        closed != 0,
        mask != 0,
        cfg,
        translation_table,
        force_nonsd != 0,
        start_weight,
        simd_mode,
    ) else {
        unsafe { *out = BlProdigalTrainResult::empty() };
        return;
    };

    let n_bytes = size_of::<CTraining>();
    let mut raw_bytes = vec![0u8; n_bytes];
    unsafe {
        ptr::copy_nonoverlapping(
            (&raw const *tinf).cast::<u8>(),
            raw_bytes.as_mut_ptr(),
            n_bytes,
        );
        *out = BlProdigalTrainResult {
            ok: 1,
            uses_sd: u8::from(tinf.uses_sd != 0),
            gc: tinf.gc,
            training_bytes: BlBuf::from_vec(raw_bytes),
        };
    }
}

// 2. Parallel Gene Prediction FFI (`bl_gene_find_prodigal`) -----------------------------------------------------------

#[repr(C)]
pub struct BlGeneFindResult {
    pub ok: u8,
    pub n_genes: usize,
    pub starts: BlBuf,
    pub ends: BlBuf,
    pub strands: BlBuf,
    pub contig_indices: BlBuf,
    pub partial_5p: BlBuf,
    pub partial_3p: BlBuf,
    pub translation_tables: BlBuf,
    pub scores: BlBuf,
    pub cds_seqs: BlBuf,
    pub cds_offsets: BlBuf,
    pub cds_lengths: BlBuf,
}

impl BlGeneFindResult {
    const fn empty(ok: u8) -> Self {
        Self {
            ok,
            n_genes: 0,
            starts: BlBuf::empty::<i32>(),
            ends: BlBuf::empty::<i32>(),
            strands: BlBuf::empty::<i8>(),
            contig_indices: BlBuf::empty::<u32>(),
            partial_5p: BlBuf::empty::<u8>(),
            partial_3p: BlBuf::empty::<u8>(),
            translation_tables: BlBuf::empty::<u8>(),
            scores: BlBuf::empty::<f32>(),
            cds_seqs: BlBuf::empty::<u8>(),
            cds_offsets: BlBuf::empty::<i32>(),
            cds_lengths: BlBuf::empty::<i32>(),
        }
    }
}

#[derive(Copy, Clone)]
pub(super) struct RawPredictedGene {
    pub(super) contig_idx: u32,
    pub(super) start: i32,
    pub(super) end: i32,
    pub(super) strand: i8,
    pub(super) partial_5p: u8,
    pub(super) partial_3p: u8,
    pub(super) trans_table: u8,
    pub(super) score: f32,
}

fn unpack_prodigal_genes(
    raw_genes: &[CProdigalGeneOut],
    contig_idx: u32,
    seq_len: usize,
) -> Vec<RawPredictedGene> {
    let mut local = Vec::with_capacity(raw_genes.len());
    for g in raw_genes {
        let st = g.start_0.max(0) as usize;
        let en = (g.end_0.max(0) as usize).min(seq_len);
        if en <= st {
            continue;
        }
        local.push(RawPredictedGene {
            contig_idx,
            start: st as i32,
            end: en as i32,
            strand: if g.strand >= 0 { 1 } else { -1 },
            partial_5p: g.partial_5p,
            partial_3p: g.partial_3p,
            trans_table: g.trans_table,
            score: g.score,
        });
    }
    local
}

enum PredictModel {
    Single(Box<CTraining>),
    Meta(&'static MetaBinsStore),
}

unsafe impl Sync for CTraining {}
unsafe impl Send for CTraining {}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_gene_find_prodigal(
    seqs: BlSeqsView,
    comp_lut_ptr: *const u8,
    circular_ptr: *const u8,
    meta: u8,
    closed: u8,
    mask: u8,
    min_mask: usize,
    translation_table: i32,
    min_gene: usize,
    min_edge_gene: usize,
    max_overlap: usize,
    force_nonsd: u8,
    start_weight: f64,
    training_ptr: *const u8,
    training_len: usize,
    out: *mut BlGeneFindResult,
) {
    if out.is_null() {
        return;
    }
    if comp_lut_ptr.is_null() || (translation_table != 1 && translation_table != 11) {
        unsafe { *out = BlGeneFindResult::empty(0) };
        return;
    }
    let n_seqs = seqs.n_seqs;
    if n_seqs == 0 {
        unsafe { *out = BlGeneFindResult::empty(1) };
        return;
    }

    let circ_slice = if circular_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(circular_ptr, n_seqs) }
    };
    let comp_lut: &[u8; 256] = unsafe { &*comp_lut_ptr.cast::<[u8; 256]>() };
    let comp_upper = build_comp_upper(comp_lut);

    let cfg = CProdigalCfg {
        min_gene: min_gene.max(3) as c_int,
        min_edge_gene: min_edge_gene.max(3) as c_int,
        max_overlap: max_overlap as c_int,
        min_mask: min_mask.max(1) as c_int,
    };
    let is_closed = closed != 0;
    let do_mask = mask != 0;
    let simd_mode = detect_simd_mode();

    let model = if !training_ptr.is_null() && training_len > 0 {
        if training_len != size_of::<CTraining>()
            || training_len != unsafe { prodigal_training_sizeof() }
        {
            unsafe { *out = BlGeneFindResult::empty(0) };
            return;
        }
        let mut t_box = alloc_zeroed_training();
        let src_bytes = unsafe { slice_or_empty(training_ptr, training_len) };
        unsafe {
            ptr::copy_nonoverlapping(
                src_bytes.as_ptr(),
                (&raw mut *t_box).cast::<u8>(),
                training_len,
            );
        }
        PredictModel::Single(t_box)
    } else if meta != 0 {
        PredictModel::Meta(get_meta_bins())
    } else {
        let Some(trained) = train_from_seqs_inner(
            seqs,
            circ_slice,
            is_closed,
            do_mask,
            cfg,
            translation_table,
            force_nonsd != 0,
            start_weight,
            simd_mode,
        ) else {
            unsafe { *out = BlGeneFindResult::empty(0) };
            return;
        };
        PredictModel::Single(trained)
    };

    let all_vecs: Vec<Vec<RawPredictedGene>> = if let PredictModel::Meta(store) = &model
        && n_seqs <= 4
    {
        let mut out_vecs = Vec::with_capacity(n_seqs);
        let mut circ_buf = Vec::new();
        for si in 0..n_seqs {
            let s_raw = unsafe { seqs.seq_slice(si) };
            if s_raw.len() < 3 || s_raw.len() > c_int::MAX as usize {
                continue;
            }
            let (pred_slice, left_pad, gc_override) =
                prepare_contig_slice(s_raw, circ_slice, si, &mut circ_buf);
            let used_circ = gc_override.is_some();
            let eff_closed = if used_circ { 0 } else { c_int::from(is_closed) };
            let mut seq_bm = Vec::new();
            let mut rseq_bm = Vec::new();
            let mut masks = Vec::new();
            let raw_gc = encode_prodigal_bitmaps(
                pred_slice,
                do_mask,
                cfg.min_mask as usize,
                &mut seq_bm,
                &mut rseq_bm,
                &mut masks,
            );
            let gc = gc_override.unwrap_or(raw_gc);
            let low = (0.88495 * gc - 0.0102337).min(0.65);
            let high = (0.86596 * gc + 0.1131991).max(0.35);
            let eligible: Vec<usize> = (0..NUM_META)
                .filter(|&bi| {
                    let bin_gc = unsafe { (*store.bins[bi].tinf).gc };
                    bin_gc >= low && bin_gc <= high
                })
                .collect();
            if eligible.is_empty() {
                continue;
            }
            let m_ptr_val = if masks.is_empty() {
                0usize
            } else {
                masks.as_ptr() as usize
            };
            let bin_results = parallel_map_init(
                eligible.len(),
                || WorkspaceGuard::new(simd_mode),
                |ws, ei| {
                    let bi = eligible[ei];
                    let mut path_sc = -1000.0f64;
                    let ng = unsafe {
                        prodigal_predict_meta_bin(
                            &raw mut ws.0,
                            seq_bm.as_ptr(),
                            rseq_bm.as_ptr(),
                            pred_slice.len() as c_int,
                            eff_closed,
                            m_ptr_val as *const CMask,
                            masks.len() as c_int,
                            &raw const cfg,
                            store.bins[bi].tinf,
                            &raw mut path_sc,
                        )
                    };
                    if ng > 0 && path_sc > -100.0 {
                        let slice = unsafe { slice_or_empty(ws.0.out_genes, ng as usize) };
                        (path_sc, slice.to_vec())
                    } else {
                        (-1000.0, Vec::new())
                    }
                },
            );
            let mut best_sc = -100.0f64;
            let mut best_raw: Vec<CProdigalGeneOut> = Vec::new();
            for (sc, cands) in bin_results {
                if sc > best_sc {
                    best_sc = sc;
                    best_raw = cands;
                }
            }
            let unpacked = if used_circ {
                unpack_circular_prodigal_genes(
                    &best_raw,
                    si as u32,
                    s_raw.len(),
                    left_pad,
                    pred_slice.len(),
                    do_mask,
                    max_overlap,
                )
            } else {
                unpack_prodigal_genes(&best_raw, si as u32, s_raw.len())
            };
            out_vecs.push(unpacked);
        }
        out_vecs
    } else {
        parallel_map_init(
            n_seqs,
            || {
                (
                    WorkspaceGuard::new(simd_mode),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )
            },
            |(ws, seq_bm, rseq_bm, masks, circ_buf), si| {
                let s_raw = unsafe { seqs.seq_slice(si) };
                if s_raw.len() < 3 || s_raw.len() > c_int::MAX as usize {
                    return Vec::new();
                }
                let (pred_slice, left_pad, gc_override) =
                    prepare_contig_slice(s_raw, circ_slice, si, circ_buf);
                let used_circ = gc_override.is_some();
                let eff_closed = if used_circ { 0 } else { c_int::from(is_closed) };
                let raw_gc = encode_prodigal_bitmaps(
                    pred_slice,
                    do_mask,
                    cfg.min_mask as usize,
                    seq_bm,
                    rseq_bm,
                    masks,
                );
                let gc = gc_override.unwrap_or(raw_gc);
                let m_ptr = if masks.is_empty() {
                    ptr::null()
                } else {
                    masks.as_ptr()
                };
                let ng = match &model {
                    PredictModel::Single(tinf) => unsafe {
                        prodigal_predict_single(
                            &raw mut ws.0,
                            seq_bm.as_ptr(),
                            rseq_bm.as_ptr(),
                            pred_slice.len() as c_int,
                            eff_closed,
                            m_ptr,
                            masks.len() as c_int,
                            &raw const cfg,
                            &raw const **tinf,
                        )
                    },
                    PredictModel::Meta(store) => unsafe {
                        prodigal_predict_meta(
                            &raw mut ws.0,
                            seq_bm.as_ptr(),
                            rseq_bm.as_ptr(),
                            pred_slice.len() as c_int,
                            gc,
                            eff_closed,
                            m_ptr,
                            masks.len() as c_int,
                            &raw const cfg,
                            store.bins.as_ptr(),
                        )
                    },
                };
                if ng <= 0 {
                    return Vec::new();
                }
                let raw_genes = unsafe { slice_or_empty(ws.0.out_genes, ng as usize) };
                if used_circ {
                    unpack_circular_prodigal_genes(
                        raw_genes,
                        si as u32,
                        s_raw.len(),
                        left_pad,
                        pred_slice.len(),
                        do_mask,
                        max_overlap,
                    )
                } else {
                    unpack_prodigal_genes(raw_genes, si as u32, s_raw.len())
                }
            },
        )
    };

    let total_genes: usize = all_vecs.iter().map(Vec::len).sum();
    if total_genes == 0 {
        unsafe { *out = BlGeneFindResult::empty(1) };
        return;
    }

    let mut starts = Vec::with_capacity(total_genes);
    let mut ends = Vec::with_capacity(total_genes);
    let mut strands = Vec::with_capacity(total_genes);
    let mut contig_indices = Vec::with_capacity(total_genes);
    let mut partial_5p = Vec::with_capacity(total_genes);
    let mut partial_3p = Vec::with_capacity(total_genes);
    let mut translation_tables = Vec::with_capacity(total_genes);
    let mut scores = Vec::with_capacity(total_genes);
    let mut cds_offsets = Vec::with_capacity(total_genes);
    let mut cds_lengths = Vec::with_capacity(total_genes);
    let mut total_nt = 0usize;

    for v in all_vecs {
        for r in v {
            let ln = (r.end - r.start).max(0);
            starts.push(r.start);
            ends.push(r.end);
            strands.push(r.strand);
            contig_indices.push(r.contig_idx);
            partial_5p.push(r.partial_5p);
            partial_3p.push(r.partial_3p);
            translation_tables.push(r.trans_table);
            scores.push(r.score);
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
        *out = BlGeneFindResult {
            ok: 1,
            n_genes: total_genes,
            starts: BlBuf::from_vec(starts),
            ends: BlBuf::from_vec(ends),
            strands: BlBuf::from_vec(strands),
            contig_indices: BlBuf::from_vec(contig_indices),
            partial_5p: BlBuf::from_vec(partial_5p),
            partial_3p: BlBuf::from_vec(partial_3p),
            translation_tables: BlBuf::from_vec(translation_tables),
            scores: BlBuf::from_vec(scores),
            cds_seqs: BlBuf::from_vec(cds_seqs),
            cds_offsets: BlBuf::from_vec(cds_offsets),
            cds_lengths: BlBuf::from_vec(cds_lengths),
        };
    }
}
