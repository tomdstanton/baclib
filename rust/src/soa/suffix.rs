//! Generalized Induced-Sorting Enhanced Suffix Array (`GSA-IS` + Kasai `LCP` + `BWT`),
//! Abouelhoda bottom-up `LCP`-interval repeat discovery, parallel exact substring search,
//! and maximal exact / unique match (`MEM` / `MUM`) streaming over `u8` and `u32` tapes.

use crate::soa::buf::{BlBuf, slice_or_empty};

pub mod matches;
pub mod queries;

pub use {matches::*, queries::*};

pub(super) const REPEAT_SUPERMAXIMAL: i32 = 0;
pub(super) const REPEAT_MAXIMAL: i32 = 1;

#[repr(C)]
pub struct BlSuffixBuildResult {
    pub n: usize,
    pub sa: BlBuf,
    pub lcp: BlBuf,
    pub bwt: BlBuf,
}

#[repr(C)]
pub struct BlExactMatchesResult {
    pub n_matches: usize,
    pub query_indices: BlBuf,
    pub target_indices: BlBuf,
    pub q_starts: BlBuf,
    pub t_starts: BlBuf,
    pub lengths: BlBuf,
    pub strands: BlBuf,
}

#[repr(C)]
pub struct BlRepeatsResult {
    pub n_repeats: usize,
    pub sa_starts: BlBuf,
    pub sa_lengths: BlBuf,
    pub depths: BlBuf,
    pub doc_counts: BlBuf,
}

impl BlExactMatchesResult {
    #[inline]
    const fn empty() -> Self {
        Self {
            n_matches: 0,
            query_indices: BlBuf::empty::<u32>(),
            target_indices: BlBuf::empty::<u32>(),
            q_starts: BlBuf::empty::<i32>(),
            t_starts: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
            strands: BlBuf::empty::<i8>(),
        }
    }
}

// 1. Standard Single-Sentinel SA-IS (used for reduced recursive LMS alphabets) -----------------------------------------

fn get_buckets(s: &[i32], bkt: &mut [i32], alpha: usize, end: bool) {
    bkt[..alpha].fill(0);
    for &c in s {
        bkt[c as usize] += 1;
    }
    let mut sum = 0i32;
    for b in bkt[..alpha].iter_mut() {
        sum += *b;
        *b = if end { sum } else { sum - *b };
    }
}

fn induce_single(s: &[i32], sa: &mut [i32], t: &[bool], bkt: &mut [i32], alpha: usize) {
    let n = s.len();
    get_buckets(s, bkt, alpha, false);
    for i in 0..n {
        let j = sa[i];
        if j > 0 {
            let p = (j - 1) as usize;
            if !t[p] {
                let c = s[p] as usize;
                sa[bkt[c] as usize] = p as i32;
                bkt[c] += 1;
            }
        }
    }
    get_buckets(s, bkt, alpha, true);
    for i in (0..n).rev() {
        let j = sa[i];
        if j > 0 {
            let p = (j - 1) as usize;
            if t[p] {
                let c = s[p] as usize;
                bkt[c] -= 1;
                sa[bkt[c] as usize] = p as i32;
            }
        }
    }
}

fn sais_single_i32(s: &[i32], sa: &mut [i32], alpha: usize) {
    let n = s.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        sa[0] = 0;
        return;
    }
    let mut t = vec![false; n];
    t[n - 1] = true;
    for i in (0..n - 1).rev() {
        t[i] = s[i] < s[i + 1] || (s[i] == s[i + 1] && t[i + 1]);
    }
    let is_lms = |i: usize, types: &[bool]| -> bool { i > 0 && types[i] && !types[i - 1] };

    let mut bkt = vec![0i32; alpha];
    get_buckets(s, &mut bkt, alpha, true);
    sa.fill(-1);
    for i in 1..n {
        if is_lms(i, &t) {
            let c = s[i] as usize;
            bkt[c] -= 1;
            sa[bkt[c] as usize] = i as i32;
        }
    }
    induce_single(s, sa, &t, &mut bkt, alpha);

    let mut n1 = 0usize;
    for i in 0..n {
        let p = sa[i] as usize;
        if is_lms(p, &t) {
            sa[n1] = p as i32;
            n1 += 1;
        }
    }
    sa[n1..].fill(-1);

    let mut name = 0i32;
    let mut prev = -1i32;
    for i in 0..n1 {
        let pos = sa[i] as usize;
        let mut diff = false;
        if prev < 0 {
            diff = true;
        } else {
            let p0 = prev as usize;
            for d in 0..n {
                if s[pos + d] != s[p0 + d] || t[pos + d] != t[p0 + d] {
                    diff = true;
                    break;
                }
                if d > 0 && (is_lms(pos + d, &t) || is_lms(p0 + d, &t)) {
                    break;
                }
            }
        }
        if diff {
            name += 1;
            prev = pos as i32;
        }
        sa[n1 + (pos >> 1)] = name - 1;
    }

    let mut s1 = Vec::with_capacity(n1 + 1);
    let mut p1 = Vec::with_capacity(n1);
    for i in 1..n {
        if is_lms(i, &t) {
            s1.push(sa[n1 + (i >> 1)]);
            p1.push(i as i32);
        }
    }

    let mut sa1 = vec![0i32; n1 + 1];
    if (name as usize) < n1 {
        for v in s1.iter_mut() {
            *v += 1;
        }
        s1.push(0);
        sais_single_i32(&s1, &mut sa1, (name as usize) + 1);
        sa1.remove(0);
    } else {
        for (idx, &nm) in s1.iter().enumerate() {
            sa1[nm as usize] = idx as i32;
        }
    }

    get_buckets(s, &mut bkt, alpha, true);
    sa.fill(-1);
    for i in (0..n1).rev() {
        let j = p1[sa1[i] as usize] as usize;
        let c = s[j] as usize;
        bkt[c] -= 1;
        sa[bkt[c] as usize] = j as i32;
    }
    induce_single(s, sa, &t, &mut bkt, alpha);
}

// 2. Generalized SA-IS (`gsa_is_segments`) with Multi-Segment `0` Sentinels -------------------------------------------

fn induce_gsa(
    work: &[i32],
    sa: &mut [i32],
    t: &[bool],
    seps: &[i32],
    bkt: &mut [i32],
    alpha: usize,
) {
    let m = work.len();
    get_buckets(work, bkt, alpha, false);
    for (idx, &sp) in seps.iter().enumerate() {
        sa[idx] = sp;
    }
    for i in 0..m {
        let j = sa[i];
        if j > 0 {
            let p = (j - 1) as usize;
            if work[p] != 0 && !t[p] {
                let c = work[p] as usize;
                sa[bkt[c] as usize] = p as i32;
                bkt[c] += 1;
            }
        }
    }
    get_buckets(work, bkt, alpha, true);
    for i in (seps.len()..m).rev() {
        let j = sa[i];
        if j > 0 {
            let p = (j - 1) as usize;
            if work[p] != 0 && t[p] {
                let c = work[p] as usize;
                bkt[c] -= 1;
                sa[bkt[c] as usize] = p as i32;
            }
        }
    }
}

fn gsa_is_segments(work: &[i32], seps: &[i32], alpha: usize) -> Vec<i32> {
    let m = work.len();
    let n_seps = seps.len();
    if m == 0 || n_seps == 0 {
        return Vec::new();
    }
    let mut t = vec![false; m];
    t[m - 1] = true;
    for i in (0..m - 1).rev() {
        t[i] = if work[i] == 0 {
            true
        } else if work[i + 1] == 0 {
            false
        } else {
            work[i] < work[i + 1] || (work[i] == work[i + 1] && t[i + 1])
        };
    }
    let is_lms = |i: usize, types: &[bool]| -> bool {
        i > 0 && work[i - 1] != 0 && types[i] && !types[i - 1]
    };

    let mut bkt = vec![0i32; alpha];
    get_buckets(work, &mut bkt, alpha, true);
    let mut sa = vec![-1i32; m];
    for i in 1..m {
        if work[i] != 0 && is_lms(i, &t) {
            let c = work[i] as usize;
            bkt[c] -= 1;
            sa[bkt[c] as usize] = i as i32;
        }
    }
    induce_gsa(work, &mut sa, &t, seps, &mut bkt, alpha);

    let mut lms_sorted = Vec::with_capacity(m / 2 + 1);
    for &p_i32 in &sa {
        let p = p_i32 as usize;
        if is_lms(p, &t) {
            lms_sorted.push(p_i32);
        }
    }
    let n1 = lms_sorted.len();
    let mut names_at = vec![-1i32; m];
    for (rank, &sp) in seps.iter().enumerate() {
        names_at[sp as usize] = rank as i32;
    }

    let mut cur_name = (n_seps as i32) - 1;
    let mut prev_pos: Option<usize> = None;
    for &pos_i32 in &lms_sorted[n_seps..] {
        let pos = pos_i32 as usize;
        let same = if let Some(p0) = prev_pos {
            let mut d = 0usize;
            loop {
                let c1 = work[pos + d];
                let c2 = work[p0 + d];
                if c1 == 0 || c2 == 0 || c1 != c2 || t[pos + d] != t[p0 + d] {
                    break false;
                }
                if d > 0 {
                    let l1 = is_lms(pos + d, &t);
                    let l2 = is_lms(p0 + d, &t);
                    if l1 || l2 {
                        break l1 && l2;
                    }
                }
                d += 1;
            }
        } else {
            false
        };
        if !same {
            cur_name += 1;
            prev_pos = Some(pos);
        }
        names_at[pos] = cur_name;
    }

    let total_names = (cur_name + 1) as usize;
    let mut s1 = Vec::with_capacity(n1 + 1);
    let mut p1 = Vec::with_capacity(n1);
    for i in 1..m {
        if is_lms(i, &t) {
            s1.push(names_at[i]);
            p1.push(i as i32);
        }
    }

    let mut sa1 = vec![0i32; n1 + 1];
    if total_names < n1 {
        for v in s1.iter_mut() {
            *v += 1;
        }
        s1.push(0);
        sais_single_i32(&s1, &mut sa1, total_names + 1);
        sa1.remove(0);
    } else {
        for (idx, &nm) in s1.iter().enumerate() {
            sa1[nm as usize] = idx as i32;
        }
    }

    get_buckets(work, &mut bkt, alpha, true);
    sa.fill(-1);
    for i in (n_seps..n1).rev() {
        let j = p1[sa1[i] as usize] as usize;
        let c = work[j] as usize;
        bkt[c] -= 1;
        sa[bkt[c] as usize] = j as i32;
    }
    induce_gsa(work, &mut sa, &t, seps, &mut bkt, alpha);
    sa[n_seps..].to_vec()
}

// 3. Generic ESA Construction (`sa`, Boundary/Stopper-Clamped `lcp`, Sequential `bwt`) ---------------------------------

pub(super) trait Token: Copy + Eq + Ord + Default + Send + Sync + 'static {
    fn is_zero(self) -> bool;
    fn to_usize(self) -> usize;
}

impl Token for u8 {
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
}

impl Token for u32 {
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
}

pub(super) fn compute_seg_ends<T: Token>(
    tokens: &[T],
    doc_offsets: &[i32],
    zero_is_stopper: bool,
) -> Vec<u32> {
    let n = tokens.len();
    let mut seg_end = vec![0u32; n];
    for w in doc_offsets.windows(2) {
        let s = (w[0].max(0) as usize).min(n);
        let e = (w[1].max(0) as usize).min(n);
        let mut cur_end = e as u32;
        for i in (s..e).rev() {
            if zero_is_stopper && tokens[i].is_zero() {
                seg_end[i] = i as u32;
                cur_end = i as u32;
            } else {
                seg_end[i] = cur_end;
            }
        }
    }
    seg_end
}

fn dense_rank_tokens<T: Token>(tokens: &[T], zero_is_stopper: bool) -> (Vec<i32>, usize) {
    let n = tokens.len();
    if n == 0 {
        return (Vec::new(), 1);
    }
    let max_val = tokens.iter().map(|t| t.to_usize()).max().unwrap_or(0);
    if max_val <= 65536 || max_val <= n.saturating_mul(2) {
        let mut present = vec![0i32; max_val + 1];
        for &tok in tokens {
            if !(zero_is_stopper && tok.is_zero()) {
                present[tok.to_usize()] = 1;
            }
        }
        let mut rank = 0i32;
        for p in present.iter_mut() {
            if *p != 0 {
                rank += 1;
                *p = rank;
            }
        }
        let mapped = tokens
            .iter()
            .map(|&tok| {
                if zero_is_stopper && tok.is_zero() {
                    0
                } else {
                    present[tok.to_usize()]
                }
            })
            .collect();
        return (mapped, (rank as usize) + 1);
    }

    let mut uniq: Vec<T> = tokens
        .iter()
        .copied()
        .filter(|t| !(zero_is_stopper && t.is_zero()))
        .collect();
    uniq.sort_unstable();
    uniq.dedup();
    let mapped = tokens
        .iter()
        .map(|&tok| {
            if zero_is_stopper && tok.is_zero() {
                0
            } else {
                (uniq.binary_search(&tok).unwrap() as i32) + 1
            }
        })
        .collect();
    (mapped, uniq.len() + 1)
}

fn build_esa_core<T: Token>(
    tokens: &[T],
    doc_offsets: &[i32],
    zero_is_stopper: bool,
) -> (Vec<i32>, Vec<i32>, Vec<T>) {
    let n = tokens.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let (ranked, alpha) = dense_rank_tokens(tokens, zero_is_stopper);
    let mut work = Vec::with_capacity(n + doc_offsets.len());
    let mut orig_pos = Vec::with_capacity(n);
    let mut seps = Vec::new();
    let mut stoppers = Vec::new();

    for w in doc_offsets.windows(2) {
        let s = (w[0].max(0) as usize).min(n);
        let e = (w[1].max(0) as usize).min(n);
        let mut in_seg = false;
        for i in s..e {
            let r = ranked[i];
            if r == 0 {
                if in_seg {
                    seps.push(work.len() as i32);
                    work.push(0);
                    in_seg = false;
                }
                stoppers.push(i as i32);
            } else {
                work.push(r);
                orig_pos.push(i as i32);
                in_seg = true;
            }
        }
        if in_seg {
            seps.push(work.len() as i32);
            work.push(0);
        }
    }

    let mut sa = Vec::with_capacity(n);
    sa.extend_from_slice(&stoppers);
    if !seps.is_empty() {
        let work_sa = gsa_is_segments(&work, &seps, alpha);
        let mut work_to_orig = vec![-1i32; work.len()];
        let mut cur = 0usize;
        for (wi, &wv) in work.iter().enumerate() {
            if wv != 0 {
                work_to_orig[wi] = orig_pos[cur];
                cur += 1;
            }
        }
        for wp in work_sa {
            sa.push(work_to_orig[wp as usize]);
        }
    }

    let seg_end = compute_seg_ends(tokens, doc_offsets, zero_is_stopper);
    let mut inv_sa = vec![0usize; n];
    for (r, &p) in sa.iter().enumerate() {
        inv_sa[p as usize] = r;
    }

    let mut lcp = vec![0i32; n];
    let mut h = 0usize;
    for pos in 0..n {
        let se = seg_end[pos] as usize;
        let r = inv_sa[pos];
        if se == pos || r == 0 {
            h = 0;
            continue;
        }
        let prev = sa[r - 1] as usize;
        let max_h = (se - pos).min((seg_end[prev] as usize) - prev);
        if h > max_h {
            h = max_h;
        }
        while h < max_h && tokens[pos + h] == tokens[prev + h] {
            h += 1;
        }
        lcp[r] = h as i32;
        h = h.saturating_sub(1);
    }

    let mut is_doc_start = vec![false; n];
    for w in doc_offsets.windows(2) {
        let s = (w[0].max(0) as usize).min(n);
        let e = (w[1].max(0) as usize).min(n);
        if s < e {
            is_doc_start[s] = true;
        }
    }
    let mut bwt = vec![T::default(); n];
    for (r, &p_i32) in sa.iter().enumerate() {
        let p = p_i32 as usize;
        if !is_doc_start[p]
            && p > 0
            && (!zero_is_stopper || (!tokens[p].is_zero() && !tokens[p - 1].is_zero()))
        {
            bwt[r] = tokens[p - 1];
        }
    }
    (sa, lcp, bwt)
}

// 8. C-ABI Entry Points (`bl_suffix_*`) --------------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_suffix_build(
    tokens_ptr: *const u8,
    n_tokens: usize,
    elem_size: usize,
    doc_offsets_ptr: *const i32,
    n_doc_offsets: usize,
    zero_is_stopper: u8,
    out: *mut BlSuffixBuildResult,
) {
    if out.is_null() {
        return;
    }
    let doc_offs = unsafe { slice_or_empty(doc_offsets_ptr, n_doc_offsets) };
    let z = zero_is_stopper != 0;
    if elem_size == 1 {
        let tokens = unsafe { slice_or_empty(tokens_ptr, n_tokens) };
        let (sa, lcp, bwt) = build_esa_core(tokens, doc_offs, z);
        unsafe {
            *out = BlSuffixBuildResult {
                n: sa.len(),
                sa: BlBuf::from_vec(sa),
                lcp: BlBuf::from_vec(lcp),
                bwt: BlBuf::from_vec(bwt),
            };
        }
    } else {
        let tokens = unsafe { slice_or_empty(tokens_ptr as *const u32, n_tokens) };
        let (sa, lcp, bwt) = build_esa_core(tokens, doc_offs, z);
        unsafe {
            *out = BlSuffixBuildResult {
                n: sa.len(),
                sa: BlBuf::from_vec(sa),
                lcp: BlBuf::from_vec(lcp),
                bwt: BlBuf::from_vec(bwt),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_gsa_oracle(
        tokens: &[u8],
        doc_offsets: &[i32],
        zero_is_stopper: bool,
    ) -> (Vec<i32>, Vec<i32>) {
        let n = tokens.len();
        let seg_end = compute_seg_ends(tokens, doc_offsets, zero_is_stopper);
        let mut sa: Vec<i32> = (0..n as i32).collect();
        sa.sort_by(|&a, &b| {
            let ia = a as usize;
            let ib = b as usize;
            let sa_slice = &tokens[ia..seg_end[ia] as usize];
            let sb_slice = &tokens[ib..seg_end[ib] as usize];
            sa_slice.cmp(sb_slice).then_with(|| ia.cmp(&ib))
        });
        let mut lcp = vec![0i32; n];
        for r in 1..n {
            let a = sa[r - 1] as usize;
            let b = sa[r] as usize;
            let s1 = &tokens[a..seg_end[a] as usize];
            let s2 = &tokens[b..seg_end[b] as usize];
            lcp[r] = s1.iter().zip(s2.iter()).take_while(|(x, y)| x == y).count() as i32;
        }
        (sa, lcp)
    }

    #[test]
    fn gsa_is_matches_naive_oracle_with_docs_and_stoppers() {
        let cases: &[(&[u8], &[i32], bool)] = &[
            (b"ABAAB", &[0, 3, 5], true),
            (b"AA\0A\0ABABA\0\0BABA", &[0, 5, 16], true),
            (b"MISSISSIPPI_BANANA_BANDANA", &[0, 11, 18, 26], true),
            (b"ACGTACGT\0\0ACGTNNACGT", &[0, 10, 20], false),
            (b"A\0B\0A\0A\0B", &[0, 3, 6, 9], true),
            (b"ABAABABAABAABABAABABA", &[0, 8, 13, 21], true),
        ];
        for &(toks, offs, z_stop) in cases {
            let (sa, lcp, _) = build_esa_core(toks, offs, z_stop);
            let (exp_sa, exp_lcp) = naive_gsa_oracle(toks, offs, z_stop);
            assert_eq!(sa, exp_sa, "SA mismatch for {toks:?}");
            assert_eq!(lcp, exp_lcp, "LCP mismatch for {toks:?}");
        }
    }
}
