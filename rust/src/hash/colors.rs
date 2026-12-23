//! Flat-arena color-set interning, $O(M)$ radix hash coloring, quorum pseudoalignment,
//! and equivalence-class merging kernels.

pub mod pseudoalign;

pub use pseudoalign::*;

use crate::math::prng::splitmix64;
use crate::soa::buf::{BlBuf, BlRaggedView, slice_or_empty};
use crate::soa::sort::radix_sort_u64_into;

#[inline(always)]
fn hash_i32_slice(cols: &[i32]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64 ^ (cols.len() as u64);
    for &x in cols {
        h = splitmix64(h ^ (x as u32 as u64));
    }
    h
}

/// Open-addressed flat-arena interner mapping sorted unique `&[i32]` color sets to `u32` IDs.
pub(crate) struct ColorSetInterner {
    colors: Vec<i32>,
    offsets: Vec<i32>,
    lengths: Vec<i32>,
    slots: Vec<i32>,
}

impl ColorSetInterner {
    pub(crate) fn with_capacity(est_classes: usize) -> Self {
        let mut cap = 16usize;
        while cap < est_classes.saturating_mul(2) {
            cap <<= 1;
        }
        Self {
            colors: Vec::with_capacity(est_classes.saturating_mul(4)),
            offsets: Vec::with_capacity(est_classes),
            lengths: Vec::with_capacity(est_classes),
            slots: vec![-1i32; cap],
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.lengths.len()
    }

    #[inline]
    pub(crate) fn slice(&self, cid: u32) -> &[i32] {
        let i = cid as usize;
        let off = self.offsets[i] as usize;
        let ln = self.lengths[i] as usize;
        &self.colors[off..off + ln]
    }

    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let mask = new_cap - 1;
        let mut new_slots = vec![-1i32; new_cap];
        for i in 0..self.lengths.len() {
            let off = self.offsets[i] as usize;
            let ln = self.lengths[i] as usize;
            let mut s = (hash_i32_slice(&self.colors[off..off + ln]) as usize) & mask;
            while new_slots[s] >= 0 {
                s = (s + 1) & mask;
            }
            new_slots[s] = i as i32;
        }
        self.slots = new_slots;
    }

    #[inline]
    pub(crate) fn intern_sorted(&mut self, cols: &[i32]) -> u32 {
        let hv = hash_i32_slice(cols);
        let mut mask = self.slots.len() - 1;
        let mut slot = (hv as usize) & mask;
        loop {
            let cand = self.slots[slot];
            if cand < 0 {
                if (self.lengths.len() + 1) * 2 >= self.slots.len() {
                    self.grow();
                    mask = self.slots.len() - 1;
                    slot = (hv as usize) & mask;
                    while self.slots[slot] >= 0 {
                        slot = (slot + 1) & mask;
                    }
                }
                let idx = self.lengths.len() as u32;
                self.slots[slot] = idx as i32;
                self.offsets.push(self.colors.len() as i32);
                self.lengths.push(cols.len() as i32);
                self.colors.extend_from_slice(cols);
                return idx;
            }
            let ci = cand as usize;
            let off = self.offsets[ci] as usize;
            let ln = self.lengths[ci] as usize;
            if ln == cols.len() && &self.colors[off..off + ln] == cols {
                return cand as u32;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn intern_raw_row(
        &mut self,
        raw: &[i32],
        scratch: &mut Vec<i32>,
        max_col: &mut i32,
        skip_empty: bool,
    ) -> Option<u32> {
        if raw.is_empty() {
            return (!skip_empty).then(|| self.intern_sorted(&[]));
        }
        let mut sorted_unique = raw[0] >= 0;
        if sorted_unique {
            for w in raw.windows(2) {
                if w[0] < 0 || w[0] >= w[1] {
                    sorted_unique = false;
                    break;
                }
            }
        }
        let sl: &[i32] = if sorted_unique {
            if let Some(&last) = raw.last()
                && last > *max_col
            {
                *max_col = last;
            }
            raw
        } else {
            scratch.clear();
            for &c in raw {
                if c >= 0 {
                    if c > *max_col {
                        *max_col = c;
                    }
                    scratch.push(c);
                }
            }
            scratch.sort_unstable();
            scratch.dedup();
            &scratch[..]
        };
        if skip_empty && sl.is_empty() {
            None
        } else {
            Some(self.intern_sorted(sl))
        }
    }

    #[inline]
    pub(crate) fn into_parts(self) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
        (self.colors, self.offsets, self.lengths)
    }
}

#[repr(C)]
pub struct BlColorInternResult {
    pub num_colors: usize,
    pub n_classes: usize,
    pub item_color_ids: BlBuf,
    pub colors: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlColorInternResult {
    const fn empty() -> Self {
        Self {
            num_colors: 0,
            n_classes: 0,
            item_color_ids: BlBuf::empty::<u32>(),
            colors: BlBuf::empty::<i32>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }
}

#[repr(C)]
pub struct BlColoredHashesResult {
    pub num_colors: usize,
    pub n_classes: usize,
    pub n_unique: usize,
    pub item_color_ids: BlBuf,
    pub unique_hashes: BlBuf,
    pub unique_color_ids: BlBuf,
    pub colors: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlColoredHashesResult {
    const fn empty() -> Self {
        Self {
            num_colors: 0,
            n_classes: 0,
            n_unique: 0,
            item_color_ids: BlBuf::empty::<u32>(),
            unique_hashes: BlBuf::empty::<u64>(),
            unique_color_ids: BlBuf::empty::<u32>(),
            colors: BlBuf::empty::<i32>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_color_sets_from_pairs(
    n_items: usize,
    item_ids_ptr: *const u32,
    colors_in_ptr: *const i32,
    n_pairs: usize,
    min_num_colors: usize,
    out: *mut BlColorInternResult,
) {
    if out.is_null() {
        return;
    }
    if n_items == 0 {
        unsafe {
            *out = BlColorInternResult::empty();
        }
        return;
    }
    let item_ids = unsafe { slice_or_empty(item_ids_ptr, n_pairs) };
    let colors_in = unsafe { slice_or_empty(colors_in_ptr, n_pairs) };

    let mut counts = vec![0usize; n_items];
    let mut max_col: i32 = -1;
    let mut valid_pairs = 0usize;
    for k in 0..n_pairs {
        let u = item_ids[k] as usize;
        let c = colors_in[k];
        if u < n_items && c >= 0 {
            counts[u] += 1;
            if c > max_col {
                max_col = c;
            }
            valid_pairs += 1;
        }
    }

    let num_colors = if max_col >= 0 {
        min_num_colors.max((max_col as usize) + 1)
    } else {
        min_num_colors
    };
    if valid_pairs == 0 && num_colors == 0 {
        unsafe {
            *out = BlColorInternResult {
                num_colors: 0,
                n_classes: 0,
                item_color_ids: BlBuf::from_vec(vec![0u32; n_items]),
                colors: BlBuf::empty::<i32>(),
                offsets: BlBuf::empty::<i32>(),
                lengths: BlBuf::empty::<i32>(),
            };
        }
        return;
    }

    let mut indptr = Vec::with_capacity(n_items + 1);
    let mut acc = 0usize;
    indptr.push(0);
    for &cnt in &counts {
        acc += cnt;
        indptr.push(acc);
    }
    let mut write_pos = indptr[..n_items].to_vec();
    let mut bucket_cols = vec![0i32; valid_pairs];
    for k in 0..n_pairs {
        let u = item_ids[k] as usize;
        let c = colors_in[k];
        if u < n_items && c >= 0 {
            let p = write_pos[u];
            bucket_cols[p] = c;
            write_pos[u] = p + 1;
        }
    }

    let mut interner = ColorSetInterner::with_capacity(n_items.clamp(16, 1024));
    let mut out_cids = vec![0u32; n_items];
    for u in 0..n_items {
        let s = indptr[u];
        let e = indptr[u + 1];
        if s == e {
            out_cids[u] = interner.intern_sorted(&[]);
        } else {
            let sl = &mut bucket_cols[s..e];
            sl.sort_unstable();
            let mut w = 1usize;
            for r in 1..sl.len() {
                if sl[r] != sl[w - 1] {
                    sl[w] = sl[r];
                    w += 1;
                }
            }
            out_cids[u] = interner.intern_sorted(&sl[..w]);
        }
    }
    let n_classes = interner.len();
    let (colors, offsets, lengths) = interner.into_parts();
    unsafe {
        *out = BlColorInternResult {
            num_colors,
            n_classes,
            item_color_ids: BlBuf::from_vec(out_cids),
            colors: BlBuf::from_vec(colors),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_color_sets_from_ragged(
    ragged: BlRaggedView,
    min_num_colors: usize,
    out: *mut BlColorInternResult,
) {
    if out.is_null() {
        return;
    }
    let n = ragged.n_records;
    if n == 0 {
        unsafe {
            *out = BlColorInternResult {
                num_colors: min_num_colors,
                ..BlColorInternResult::empty()
            };
        }
        return;
    }
    let mut interner = ColorSetInterner::with_capacity(n.clamp(16, 1024));
    let mut out_cids = vec![0u32; n];
    let mut scratch: Vec<i32> = Vec::new();
    let mut max_col: i32 = -1;
    for (i, cid_slot) in out_cids.iter_mut().enumerate() {
        let raw = unsafe { ragged.record_slice::<i32>(i) };
        *cid_slot = interner
            .intern_raw_row(raw, &mut scratch, &mut max_col, false)
            .unwrap_or(0);
    }
    let num_colors = if max_col >= 0 {
        min_num_colors.max((max_col as usize) + 1)
    } else {
        min_num_colors
    };
    let n_classes = interner.len();
    let (colors, offsets, lengths) = interner.into_parts();
    unsafe {
        *out = BlColorInternResult {
            num_colors,
            n_classes,
            item_color_ids: BlBuf::from_vec(out_cids),
            colors: BlBuf::from_vec(colors),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_color_u64_ragged(
    targets: BlRaggedView,
    out: *mut BlColoredHashesResult,
) {
    if out.is_null() {
        return;
    }
    let nt = targets.n_records;
    if nt == 0 {
        unsafe {
            *out = BlColoredHashesResult::empty();
        }
        return;
    }
    let mut total = 0usize;
    for ti in 0..nt {
        total += unsafe { targets.record_slice::<u64>(ti) }.len();
    }
    if total == 0 {
        unsafe {
            *out = BlColoredHashesResult {
                num_colors: nt,
                ..BlColoredHashesResult::empty()
            };
        }
        return;
    }

    let mut flat_h = Vec::with_capacity(total);
    let mut flat_tid = Vec::with_capacity(total);
    let mut flat_pos = Vec::with_capacity(total);
    let mut cursor = 0u32;
    for ti in 0..nt {
        let sl = unsafe { targets.record_slice::<u64>(ti) };
        let tid = ti as u32;
        for &h in sl {
            flat_h.push(h);
            flat_tid.push(tid);
            flat_pos.push(cursor);
            cursor += 1;
        }
    }

    let mut s_h = vec![0u64; total];
    let mut s_tid = vec![0u32; total];
    let mut s_pos = vec![0u32; total];
    unsafe {
        radix_sort_u64_into(
            &flat_h, &flat_tid, &flat_pos, &mut s_h, &mut s_tid, &mut s_pos,
        );
    }

    let mut interner = ColorSetInterner::with_capacity(nt.saturating_mul(4).max(64));
    let mut item_color_ids = vec![0u32; total];
    let mut unique_hashes = Vec::with_capacity(total / 2 + 1);
    let mut unique_color_ids = Vec::with_capacity(total / 2 + 1);
    let mut cols: Vec<i32> = Vec::with_capacity(32);

    let mut i = 0usize;
    while i < total {
        let h = s_h[i];
        let mut j = i + 1;
        while j < total && s_h[j] == h {
            j += 1;
        }
        cols.clear();
        for &t in &s_tid[i..j] {
            cols.push(t as i32);
        }
        if cols.len() > 1 {
            cols.sort_unstable();
            cols.dedup();
        }
        let cid = interner.intern_sorted(&cols);
        unique_hashes.push(h);
        unique_color_ids.push(cid);
        for &p in &s_pos[i..j] {
            item_color_ids[p as usize] = cid;
        }
        i = j;
    }

    let n_classes = interner.len();
    let n_unique = unique_hashes.len();
    let (colors, offsets, lengths) = interner.into_parts();
    unsafe {
        *out = BlColoredHashesResult {
            num_colors: nt,
            n_classes,
            n_unique,
            item_color_ids: BlBuf::from_vec(item_color_ids),
            unique_hashes: BlBuf::from_vec(unique_hashes),
            unique_color_ids: BlBuf::from_vec(unique_color_ids),
            colors: BlBuf::from_vec(colors),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_dedup_u64_u32(
    hashes_ptr: *const u64,
    cids_ptr: *const u32,
    n: usize,
    out_hashes: *mut BlBuf,
    out_cids: *mut BlBuf,
) {
    if out_hashes.is_null() || out_cids.is_null() {
        return;
    }
    if n == 0 || hashes_ptr.is_null() || cids_ptr.is_null() {
        unsafe {
            *out_hashes = BlBuf::empty::<u64>();
            *out_cids = BlBuf::empty::<u32>();
        }
        return;
    }
    let hashes = unsafe { slice_or_empty(hashes_ptr, n) };
    let cids = unsafe { slice_or_empty(cids_ptr, n) };
    let mut s_h = vec![0u64; n];
    let mut s_c = vec![0u32; n];
    unsafe {
        radix_sort_u64_into(hashes, cids, &[], &mut s_h, &mut s_c, &mut []);
    }
    let mut u_h = Vec::with_capacity(n);
    let mut u_c = Vec::with_capacity(n);
    let mut prev = s_h[0];
    u_h.push(prev);
    u_c.push(s_c[0]);
    for i in 1..n {
        if s_h[i] != prev {
            prev = s_h[i];
            u_h.push(prev);
            u_c.push(s_c[i]);
        }
    }
    unsafe {
        *out_hashes = BlBuf::from_vec(u_h);
        *out_cids = BlBuf::from_vec(u_c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interner_deduplicates_flat_arena() {
        let mut intern = ColorSetInterner::with_capacity(4);
        let c0 = intern.intern_sorted(&[0, 2]);
        let c1 = intern.intern_sorted(&[1]);
        let c2 = intern.intern_sorted(&[0, 2]);
        let c3 = intern.intern_sorted(&[]);
        assert_eq!(c0, 0);
        assert_eq!(c1, 1);
        assert_eq!(c2, 0);
        assert_eq!(c3, 2);
        assert_eq!(intern.slice(c0), &[0, 2]);
        assert_eq!(intern.slice(c3), &[]);
        let (colors, offsets, lengths) = intern.into_parts();
        assert_eq!(colors, vec![0, 2, 1]);
        assert_eq!(offsets, vec![0, 2, 3]);
        assert_eq!(lengths, vec![2, 1, 0]);
    }
}
