//! Farrar (2007) striped SIMD local Smith-Waterman-Gotoh kernel (`aarch64` NEON & `x86_64` AVX2).
//!
//! Computes 100% exact affine-gap local alignment scores (`gap_cost(L) = gap_open + L * gap_extend`)
//! using a pre-packed L1-resident striped query profile (`u8` biased fast path with automatic `i16`
//! overflow retry and `i32` scalar fallback for mega-alignments `>= 32,767`), plus exact forward +
//! reverse `(qs, qe, ts, te)` endpoint localization for Pass-2 traceback.

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
use neon::{score_i16_dispatch, score_u8_dispatch, score_u8_pair_dispatch};

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
use avx2::{score_i16_dispatch, score_u8_dispatch, score_u8_pair_dispatch};

const N_ALPHA: usize = 26;
const SYM_X: u8 = b'X' - b'A';
const I16_SAT_FLOOR: i32 = 32_700;

/// Maps any ASCII byte to `0..26` (`'A'..='Z'` case-insensitively, all other bytes -> `'X' - 'A'`),
/// matching `block-aligner` `AAMatrix` + `sanitize_ascii_into` byte semantics identically.
pub(crate) const SYM_LUT: [u8; 256] = {
    let mut t = [SYM_X; 256];
    let mut c = b'A';
    while c <= b'Z' {
        t[c as usize] = c - b'A';
        t[(c | 0x20) as usize] = c - b'A';
        c += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
const U8_LANES: usize = 32;
#[cfg(not(target_arch = "x86_64"))]
const U8_LANES: usize = 16;

#[derive(Clone, Copy)]
#[cfg_attr(target_arch = "x86_64", repr(align(32)))]
#[cfg_attr(not(target_arch = "x86_64"), repr(align(16)))]
pub(crate) struct SimdU8(pub [u8; U8_LANES]);

const _: () = assert!(core::mem::size_of::<SimdU8>() == U8_LANES);

impl Default for SimdU8 {
    #[inline]
    fn default() -> Self {
        Self([0u8; U8_LANES])
    }
}

#[cfg(target_arch = "x86_64")]
const I16_LANES: usize = 16;
#[cfg(not(target_arch = "x86_64"))]
const I16_LANES: usize = 8;

/// Pre-packed striped SIMD query profile for a single query sequence.
pub struct StripedQueryProfile {
    pub q_len: usize,
    pub segs_u8: usize,
    pub segs_i16: usize,
    pub bias: u8,
    pub can_use_u8: bool,
    q_syms: Vec<u8>,
    row_scores: [i8; N_ALPHA * N_ALPHA],
    prof_u8: Vec<SimdU8>,
    prof_i16: Vec<i16>,
}

impl Default for StripedQueryProfile {
    #[inline]
    fn default() -> Self {
        Self {
            q_len: 0,
            segs_u8: 0,
            segs_i16: 0,
            bias: 0,
            can_use_u8: false,
            q_syms: Vec::new(),
            row_scores: [0i8; N_ALPHA * N_ALPHA],
            prof_u8: Vec::new(),
            prof_i16: Vec::new(),
        }
    }
}

/// Reusable thread-local DP column buffers for Farrar striped Smith-Waterman.
pub struct SwScratch {
    h_u8: Vec<SimdU8>,
    e_u8: Vec<SimdU8>,
    #[cfg(target_arch = "aarch64")]
    h2_u8: Vec<SimdU8>,
    #[cfg(target_arch = "aarch64")]
    e2_u8: Vec<SimdU8>,
    h_i16: Vec<i16>,
    e_i16: Vec<i16>,
    h_i32: Vec<i32>,
    e_i32: Vec<i32>,
    rev_prof: StripedQueryProfile,
    rev_target: Vec<u8>,
}

impl Default for SwScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl SwScratch {
    #[inline]
    pub fn new() -> Self {
        Self {
            h_u8: Vec::with_capacity(64),
            e_u8: Vec::with_capacity(64),
            #[cfg(target_arch = "aarch64")]
            h2_u8: Vec::with_capacity(64),
            #[cfg(target_arch = "aarch64")]
            e2_u8: Vec::with_capacity(64),
            h_i16: Vec::with_capacity(128 * I16_LANES),
            e_i16: Vec::with_capacity(128 * I16_LANES),
            h_i32: Vec::new(),
            e_i32: Vec::new(),
            rev_prof: StripedQueryProfile::default(),
            rev_target: Vec::with_capacity(1024),
        }
    }

    #[inline]
    fn prep_u8(&mut self, segs: usize) {
        if self.h_u8.len() < segs {
            self.h_u8.resize(segs, SimdU8::default());
            self.e_u8.resize(segs, SimdU8::default());
        }
        self.h_u8[..segs].fill(SimdU8::default());
        self.e_u8[..segs].fill(SimdU8::default());
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn prep_u8_dual(&mut self, segs: usize) {
        self.prep_u8(segs);
        if self.h2_u8.len() < segs {
            self.h2_u8.resize(segs, SimdU8::default());
            self.e2_u8.resize(segs, SimdU8::default());
        }
        self.h2_u8[..segs].fill(SimdU8::default());
        self.e2_u8[..segs].fill(SimdU8::default());
    }

    #[inline]
    fn prep_i16(&mut self, total_elems: usize) {
        self.h_i16.clear();
        self.h_i16.resize(total_elems, 0);
        self.e_i16.clear();
        self.e_i16.resize(total_elems, 0);
    }

    #[inline]
    fn prep_i32(&mut self, q_len: usize) {
        self.h_i32.clear();
        self.h_i32.resize(q_len + 1, 0);
        self.e_i32.clear();
        self.e_i32.resize(q_len + 1, 0);
    }
}

#[inline]
fn extract_alpha_matrix(lut: &[i8; 65536]) -> [i8; N_ALPHA * N_ALPHA] {
    let mut m = [0i8; N_ALPHA * N_ALPHA];
    for a in 0..N_ALPHA {
        let row_off = ((b'A' as usize) + a) << 8;
        for b in 0..N_ALPHA {
            m[a * N_ALPHA + b] = lut[row_off | ((b'A' as usize) + b)];
        }
    }
    m
}

impl StripedQueryProfile {
    /// Build a reusable striped SIMD query profile from raw ASCII `query` and `256 x 256` `lut`.
    pub fn new(query: &[u8], lut: &[i8; 65536]) -> Self {
        let row_scores = extract_alpha_matrix(lut);
        Self::from_alpha_matrix(query, &row_scores)
    }

    /// Populate `self` in-place as a reversed query profile (reusing `q_syms` and `prof_i16`, skipping `prof_u8`).
    fn fill_reversed(
        &mut self,
        query: &[u8],
        row_scores: &[i8; N_ALPHA * N_ALPHA],
        build_i16: bool,
    ) {
        let q_len = query.len();
        self.q_len = q_len;
        self.segs_u8 = 0;
        self.bias = 0;
        self.can_use_u8 = false;
        self.row_scores = *row_scores;
        self.q_syms.clear();
        if q_len == 0 {
            self.segs_i16 = 0;
            self.prof_i16.clear();
            return;
        }
        self.q_syms.reserve(q_len);
        for &b in query.iter().rev() {
            self.q_syms.push(SYM_LUT[b as usize]);
        }
        if !build_i16 {
            self.segs_i16 = 0;
            return;
        }
        let segs_i16 = q_len.div_ceil(I16_LANES);
        let stride_i16 = segs_i16 * I16_LANES;
        self.segs_i16 = segs_i16;
        let total = N_ALPHA * stride_i16;
        self.prof_i16.clear();
        self.prof_i16.resize(total, i16::MIN);
        for c in 0..N_ALPHA {
            let dst = &mut self.prof_i16[c * stride_i16..(c + 1) * stride_i16];
            for seg in 0..segs_i16 {
                for lane in 0..I16_LANES {
                    let qi = lane * segs_i16 + seg;
                    if qi < q_len {
                        let qs = self.q_syms[qi] as usize;
                        dst[seg * I16_LANES + lane] = i16::from(row_scores[qs * N_ALPHA + c]);
                    }
                }
            }
        }
    }

    fn from_alpha_matrix(query: &[u8], row_scores: &[i8; N_ALPHA * N_ALPHA]) -> Self {
        let q_len = query.len();
        if q_len == 0 {
            return Self {
                can_use_u8: true,
                row_scores: *row_scores,
                ..Self::default()
            };
        }

        let mut q_syms = Vec::with_capacity(q_len);
        let mut present = [false; N_ALPHA];
        for &b in query {
            let s = SYM_LUT[b as usize];
            present[s as usize] = true;
            q_syms.push(s);
        }

        let mut min_sc = 0i32;
        let mut max_sc = 0i32;
        for (a, &has_a) in present.iter().enumerate() {
            if !has_a {
                continue;
            }
            for b in 0..N_ALPHA {
                let v = i32::from(row_scores[a * N_ALPHA + b]);
                if v < min_sc {
                    min_sc = v;
                }
                if v > max_sc {
                    max_sc = v;
                }
            }
        }

        let can_use_u8 = min_sc >= -32 && max_sc <= 64;
        let bias = if can_use_u8 { (-min_sc) as u8 } else { 0 };

        let segs_u8 = q_len.div_ceil(U8_LANES);
        let mut prof_u8 = if can_use_u8 {
            vec![SimdU8::default(); N_ALPHA * segs_u8]
        } else {
            Vec::new()
        };
        if can_use_u8 {
            for c in 0..N_ALPHA {
                let dst = &mut prof_u8[c * segs_u8..(c + 1) * segs_u8];
                for (seg, vec_slot) in dst.iter_mut().enumerate() {
                    for lane in 0..U8_LANES {
                        let qi = lane * segs_u8 + seg;
                        if qi < q_len {
                            let qs = q_syms[qi] as usize;
                            let sc = i32::from(row_scores[qs * N_ALPHA + c]);
                            vec_slot.0[lane] = (sc + i32::from(bias)) as u8;
                        }
                    }
                }
            }
        }

        let segs_i16 = q_len.div_ceil(I16_LANES);
        let stride_i16 = segs_i16 * I16_LANES;
        let mut prof_i16 = vec![i16::MIN; N_ALPHA * stride_i16];
        for c in 0..N_ALPHA {
            let dst = &mut prof_i16[c * stride_i16..(c + 1) * stride_i16];
            for seg in 0..segs_i16 {
                for lane in 0..I16_LANES {
                    let qi = lane * segs_i16 + seg;
                    if qi < q_len {
                        let qs = q_syms[qi] as usize;
                        dst[seg * I16_LANES + lane] = i16::from(row_scores[qs * N_ALPHA + c]);
                    }
                }
            }
        }

        Self {
            q_len,
            segs_u8,
            segs_i16,
            bias,
            can_use_u8,
            q_syms,
            row_scores: *row_scores,
            prof_u8,
            prof_i16,
        }
    }
}

/// Compute exact local Smith-Waterman-Gotoh score (`gap_cost(L) = gap_open + L * gap_extend`).
#[inline]
pub fn sw_score_only(
    prof: &StripedQueryProfile,
    target: &[u8],
    gap_open: i32,
    gap_extend: i32,
    scratch: &mut SwScratch,
) -> i32 {
    if prof.q_len == 0 || target.is_empty() {
        return 0;
    }
    let ge = gap_extend.max(1);
    let go = gap_open.max(0);
    let gap_oe = go.saturating_add(ge);

    if prof.can_use_u8 && gap_oe <= 250 && ge <= 250 {
        let maybe_sc = score_u8_dispatch(prof, target, gap_oe as u8, ge as u8, scratch);
        if let Some(sc) = maybe_sc {
            return sc;
        }
    }

    if gap_oe <= 16_000 && ge <= 16_000 {
        let sc16 = score_i16_dispatch(prof, target, gap_oe as i16, ge as i16, scratch, None).0;
        if sc16 < I16_SAT_FLOOR {
            return sc16;
        }
    }

    score_scalar_i32(prof, target, gap_oe, ge, scratch, None).0
}

/// Score two targets `(t0, t1)` simultaneously against `prof` to interleave independent `F`-chains across SIMD pipes.
#[inline]
pub fn sw_score_pair_only(
    prof: &StripedQueryProfile,
    t0: &[u8],
    t1: &[u8],
    gap_open: i32,
    gap_extend: i32,
    scratch: &mut SwScratch,
) -> (i32, i32) {
    if prof.q_len == 0 {
        return (0, 0);
    }
    if t0.is_empty() || t1.is_empty() {
        return (
            sw_score_only(prof, t0, gap_open, gap_extend, scratch),
            sw_score_only(prof, t1, gap_open, gap_extend, scratch),
        );
    }
    let ge = gap_extend.max(1);
    let go = gap_open.max(0);
    let gap_oe = go.saturating_add(ge);
    if prof.can_use_u8 && gap_oe <= 250 && ge <= 250 {
        let (opt0, opt1) = score_u8_pair_dispatch(prof, t0, t1, gap_oe as u8, ge as u8, scratch);
        let s0 = opt0.unwrap_or_else(|| sw_score_only_no_u8(prof, t0, gap_oe, ge, scratch));
        let s1 = opt1.unwrap_or_else(|| sw_score_only_no_u8(prof, t1, gap_oe, ge, scratch));
        return (s0, s1);
    }
    (
        sw_score_only_no_u8(prof, t0, gap_oe, ge, scratch),
        sw_score_only_no_u8(prof, t1, gap_oe, ge, scratch),
    )
}

#[inline]
fn sw_score_only_no_u8(
    prof: &StripedQueryProfile,
    target: &[u8],
    gap_oe: i32,
    ge: i32,
    scratch: &mut SwScratch,
) -> i32 {
    if gap_oe <= 16_000 && ge <= 16_000 {
        let sc16 = score_i16_dispatch(prof, target, gap_oe as i16, ge as i16, scratch, None).0;
        if sc16 < I16_SAT_FLOOR {
            return sc16;
        }
    }
    score_scalar_i32(prof, target, gap_oe, ge, scratch, None).0
}

/// Locate exact optimal local alignment score and 0-based half-open `(qs, qe, ts, te)` intervals.
pub fn sw_locate_endpoints(
    prof: &StripedQueryProfile,
    _lut: &[i8; 65536],
    query: &[u8],
    target: &[u8],
    gap_open: i32,
    gap_extend: i32,
    scratch: &mut SwScratch,
) -> (i32, usize, usize, usize, usize) {
    if prof.q_len == 0 || target.is_empty() {
        return (0, 0, 0, 0, 0);
    }
    let ge = gap_extend.max(1);
    let go = gap_open.max(0);
    let gap_oe = go.saturating_add(ge);

    let (best_sc, qe, te) = if gap_oe <= 16_000 && ge <= 16_000 {
        let r16 = score_i16_dispatch(prof, target, gap_oe as i16, ge as i16, scratch, Some(0));
        if r16.0 < I16_SAT_FLOOR {
            r16
        } else {
            score_scalar_i32(prof, target, gap_oe, ge, scratch, Some(0))
        }
    } else {
        score_scalar_i32(prof, target, gap_oe, ge, scratch, Some(0))
    };

    if best_sc <= 0 || qe == 0 || te == 0 {
        return (0, 0, 0, 0, 0);
    }

    let use_i16 = gap_oe <= 16_000 && ge <= 16_000 && best_sc < I16_SAT_FLOOR;
    let mut rev_prof = core::mem::take(&mut scratch.rev_prof);
    let mut rev_t = core::mem::take(&mut scratch.rev_target);
    rev_prof.fill_reversed(&query[..qe], &prof.row_scores, use_i16);
    rev_t.clear();
    rev_t.reserve(te);
    for &b in target[..te].iter().rev() {
        rev_t.push(b);
    }

    let (rev_sc, rev_qe, rev_te) = if use_i16 {
        score_i16_dispatch(
            &rev_prof,
            &rev_t,
            gap_oe as i16,
            ge as i16,
            scratch,
            Some(best_sc),
        )
    } else {
        score_scalar_i32(&rev_prof, &rev_t, gap_oe, ge, scratch, Some(best_sc))
    };
    scratch.rev_prof = rev_prof;
    scratch.rev_target = rev_t;

    if rev_sc <= 0 || rev_qe == 0 || rev_te == 0 || rev_qe > qe || rev_te > te {
        return (best_sc, 0, qe, 0, te);
    }
    (best_sc, qe - rev_qe, qe, te - rev_te, te)
}

fn score_scalar_i32(
    prof: &StripedQueryProfile,
    target: &[u8],
    gap_oe: i32,
    gap_ext: i32,
    scratch: &mut SwScratch,
    track_goal: Option<i32>,
) -> (i32, usize, usize) {
    let q_len = prof.q_len;
    scratch.prep_i32(q_len);
    let h = &mut scratch.h_i32;
    let e = &mut scratch.e_i32;

    let mut best = 0i32;
    let mut best_qe = 0usize;
    let mut best_te = 0usize;
    let want_end = track_goal.is_some();
    let stop_at = track_goal.unwrap_or(0);

    for (j, &tb) in target.iter().enumerate() {
        let tc = SYM_LUT[tb as usize] as usize;
        let mut h_diag = 0i32;
        let mut f = 0i32;
        for i in 0..q_len {
            let qs = prof.q_syms[i] as usize;
            let sc = i32::from(prof.row_scores[qs * N_ALPHA + tc]);
            let h_old = h[i + 1];
            let e_cur = e[i + 1];
            let mut h_cur = (h_diag + sc).max(0).max(e_cur).max(f);
            if h_cur < 0 {
                h_cur = 0;
            }
            h[i + 1] = h_cur;
            h_diag = h_old;

            let h_open = (h_cur - gap_oe).max(0);
            e[i + 1] = h_open.max((e_cur - gap_ext).max(0));
            f = h_open.max((f - gap_ext).max(0));

            if h_cur > best {
                best = h_cur;
                if want_end {
                    best_qe = i + 1;
                    best_te = j + 1;
                    if stop_at > 0 && best >= stop_at {
                        return (best, best_qe, best_te);
                    }
                }
            }
        }
    }
    (best, best_qe, best_te)
}

#[inline]
fn find_qe_in_striped_i16(h_buf: &[i16], segs: usize, q_len: usize, target_sc: i16) -> usize {
    for i in 0..q_len {
        let seg = i % segs;
        let lane = i / segs;
        if h_buf[seg * I16_LANES + lane] == target_sc {
            return i + 1;
        }
    }
    0
}

// Non-NEON / Non-AVX2 Scalar Fallback --------------------------------------------------------------------------------

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn score_u8_dispatch(
    prof: &StripedQueryProfile,
    target: &[u8],
    gap_oe: u8,
    gap_ext: u8,
    scratch: &mut SwScratch,
) -> Option<i32> {
    Some(
        score_scalar_i32(
            prof,
            target,
            i32::from(gap_oe),
            i32::from(gap_ext),
            scratch,
            None,
        )
        .0,
    )
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn score_u8_pair_dispatch(
    prof: &StripedQueryProfile,
    t0: &[u8],
    t1: &[u8],
    gap_oe: u8,
    gap_ext: u8,
    scratch: &mut SwScratch,
) -> (Option<i32>, Option<i32>) {
    (
        score_u8_dispatch(prof, t0, gap_oe, gap_ext, scratch),
        score_u8_dispatch(prof, t1, gap_oe, gap_ext, scratch),
    )
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn score_i16_dispatch(
    prof: &StripedQueryProfile,
    target: &[u8],
    gap_oe: i16,
    gap_ext: i16,
    scratch: &mut SwScratch,
    track_goal: Option<i32>,
) -> (i32, usize, usize) {
    score_scalar_i32(
        prof,
        target,
        i32::from(gap_oe),
        i32::from(gap_ext),
        scratch,
        track_goal,
    )
}
