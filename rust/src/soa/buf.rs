//! Zero-copy C-ABI buffer ownership (`BlBuf`) and borrowed sequence batch views (`BlSeqsView`).

use std::alloc::{Layout, dealloc};
use std::mem::{ManuallyDrop, align_of, size_of};
use std::ptr;
use std::slice;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlBuf {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
    pub elem_size: usize,
    pub elem_align: usize,
}

impl BlBuf {
    #[inline]
    pub const fn empty<T>() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
            elem_size: size_of::<T>(),
            elem_align: align_of::<T>(),
        }
    }

    #[inline]
    pub fn from_vec<T: Copy>(v: Vec<T>) -> Self {
        let elem_size = size_of::<T>();
        let elem_align = align_of::<T>();
        if v.capacity() == 0 || elem_size == 0 {
            return Self::empty::<T>();
        }
        let mut md = ManuallyDrop::new(v);
        Self {
            ptr: md.as_mut_ptr() as *mut u8,
            len: md.len(),
            cap: md.capacity(),
            elem_size,
            elem_align,
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_free_buf(buf: *mut BlBuf) {
    if buf.is_null() {
        return;
    }
    let b = unsafe { &mut *buf };
    if !b.ptr.is_null()
        && b.cap > 0
        && b.elem_size > 0
        && let Some(byte_cap) = b.cap.checked_mul(b.elem_size)
        && let Ok(layout) = Layout::from_size_align(byte_cap, b.elem_align)
    {
        unsafe {
            dealloc(b.ptr, layout);
        }
    }
    b.ptr = ptr::null_mut();
    b.len = 0;
    b.cap = 0;
}

#[inline]
pub unsafe fn alloc_vec_with<T: Copy>(len: usize, init: impl FnOnce(*mut T)) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    let mut v: Vec<T> = Vec::with_capacity(len);
    init(v.spare_capacity_mut().as_mut_ptr() as *mut T);
    unsafe {
        v.set_len(len);
    }
    v
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlPairsResult {
    pub n_pairs: usize,
    pub first: BlBuf,
    pub second: BlBuf,
    pub values: BlBuf,
}

impl BlPairsResult {
    #[inline]
    pub const fn empty<I, V>() -> Self {
        Self {
            n_pairs: 0,
            first: BlBuf::empty::<I>(),
            second: BlBuf::empty::<I>(),
            values: BlBuf::empty::<V>(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlSeqsView {
    pub seqs: *const u8,
    pub seqs_len: usize,
    pub offsets: *const i32,
    pub lengths: *const i32,
    pub n_seqs: usize,
}

unsafe impl Sync for BlSeqsView {}
unsafe impl Send for BlSeqsView {}

impl BlSeqsView {
    #[inline]
    pub unsafe fn seq_slice(&self, idx: usize) -> &[u8] {
        if idx >= self.n_seqs
            || self.seqs.is_null()
            || self.offsets.is_null()
            || self.lengths.is_null()
        {
            return &[];
        }
        let off = unsafe { *self.offsets.add(idx) }.max(0) as usize;
        let len = unsafe { *self.lengths.add(idx) }.max(0) as usize;
        let end = off.saturating_add(len).min(self.seqs_len);
        if off >= end {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.seqs.add(off), end - off) }
        }
    }

    #[inline]
    pub unsafe fn seq_slice_checked(&self, idx: usize) -> Option<&[u8]> {
        if idx >= self.n_seqs || self.offsets.is_null() || self.lengths.is_null() {
            return None;
        }
        let off_i = unsafe { *self.offsets.add(idx) };
        let len_i = unsafe { *self.lengths.add(idx) };
        if off_i < 0 || len_i < 0 {
            return None;
        }
        let off = off_i as usize;
        let len = len_i as usize;
        if len == 0 {
            return if off <= self.seqs_len {
                Some(&[])
            } else {
                None
            };
        }
        if self.seqs.is_null() {
            return None;
        }
        let end = off.checked_add(len)?;
        if end > self.seqs_len {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(self.seqs.add(off), len) })
        }
    }

    #[inline]
    pub unsafe fn seq_len(&self, idx: usize) -> usize {
        if idx >= self.n_seqs || self.lengths.is_null() {
            0
        } else {
            unsafe { *self.lengths.add(idx) }.max(0) as usize
        }
    }

    /// Partition `0..self.n_seqs` into base-balanced `[start_seq, end_seq)` work-stealing tiles.
    pub unsafe fn base_tiles(&self, min_bases: usize) -> Vec<(usize, usize)> {
        if self.n_seqs == 0 {
            return Vec::new();
        }
        let nt = crate::soa::pool::num_threads();
        if nt <= 1 || self.n_seqs == 1 {
            return vec![(0, self.n_seqs)];
        }
        let mut total_weight = 0usize;
        for i in 0..self.n_seqs {
            total_weight = total_weight.saturating_add(unsafe { self.seq_len(i) }.max(1));
        }
        let target_tiles = (nt * 4).min(self.n_seqs).max(1);
        let tile_budget = total_weight.div_ceil(target_tiles).max(min_bases.max(1));
        let mut tiles = Vec::with_capacity(target_tiles + 1);
        let mut s = 0usize;
        let mut acc = 0usize;
        for i in 0..self.n_seqs {
            acc = acc.saturating_add(unsafe { self.seq_len(i) }.max(1));
            if acc >= tile_budget {
                tiles.push((s, i + 1));
                s = i + 1;
                acc = 0;
            }
        }
        if s < self.n_seqs {
            tiles.push((s, self.n_seqs));
        }
        tiles
    }
}

#[inline]
pub unsafe fn slice_or_empty<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, len) }
    }
}

#[inline]
pub unsafe fn slice_mut_or_empty<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 || ptr.is_null() {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(ptr, len) }
    }
}
