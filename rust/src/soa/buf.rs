//! Zero-copy C-ABI buffer ownership (`BlBuf`), composite result blocks (`BlIntervalsResult`, `BlCigarsResult`),
//! and borrowed Structure-of-Arrays batch views (`BlSeqsView`, `BlRaggedView`, `BlIntervalsView`, `BlCsrView`).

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
#[derive(Copy, Clone, Debug)]
pub struct BlIntervalsResult {
    pub starts: BlBuf,
    pub ends: BlBuf,
    pub strands: BlBuf,
}

impl BlIntervalsResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            starts: BlBuf::empty::<i32>(),
            ends: BlBuf::empty::<i32>(),
            strands: BlBuf::empty::<i8>(),
        }
    }

    #[inline]
    pub fn from_vecs(starts: Vec<i32>, ends: Vec<i32>, strands: Vec<i8>) -> Self {
        Self {
            starts: BlBuf::from_vec(starts),
            ends: BlBuf::from_vec(ends),
            strands: BlBuf::from_vec(strands),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlCigarsResult {
    pub ops: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlCigarsResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            ops: BlBuf::empty::<u32>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }

    #[inline]
    pub fn from_vecs(ops: Vec<u32>, offsets: Vec<i32>, lengths: Vec<i32>) -> Self {
        Self {
            ops: BlBuf::from_vec(ops),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlAllelesResult {
    pub values: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlAllelesResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            values: BlBuf::empty::<u8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }

    #[inline]
    pub fn from_vecs(values: Vec<u8>, offsets: Vec<i32>, lengths: Vec<i32>) -> Self {
        Self {
            values: BlBuf::from_vec(values),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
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

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlRaggedView {
    pub data: *const u8,
    pub data_len: usize,
    pub offsets: *const i32,
    pub lengths: *const i32,
    pub n_records: usize,
}

unsafe impl Sync for BlRaggedView {}
unsafe impl Send for BlRaggedView {}

impl BlRaggedView {
    #[inline]
    pub unsafe fn data_slice<'a, T>(&self) -> &'a [T] {
        unsafe { slice_or_empty(self.data as *const T, self.data_len) }
    }

    #[inline]
    pub unsafe fn offsets_slice<'a>(&self) -> &'a [i32] {
        unsafe { slice_or_empty(self.offsets, self.n_records) }
    }

    #[inline]
    pub unsafe fn lengths_slice<'a>(&self) -> &'a [i32] {
        unsafe { slice_or_empty(self.lengths, self.n_records) }
    }

    #[inline]
    pub unsafe fn record_slice<'a, T>(&self, idx: usize) -> &'a [T] {
        if idx >= self.n_records
            || self.data.is_null()
            || self.offsets.is_null()
            || self.lengths.is_null()
        {
            return &[];
        }
        let off = unsafe { *self.offsets.add(idx) }.max(0) as usize;
        let len = unsafe { *self.lengths.add(idx) }.max(0) as usize;
        let end = off.saturating_add(len).min(self.data_len);
        if off >= end {
            &[]
        } else {
            unsafe { slice::from_raw_parts((self.data as *const T).add(off), end - off) }
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlIntervalsView {
    pub starts: *const i32,
    pub ends: *const i32,
    pub strands: *const i8,
    pub len: usize,
}

unsafe impl Sync for BlIntervalsView {}
unsafe impl Send for BlIntervalsView {}

impl BlIntervalsView {
    #[inline]
    pub unsafe fn starts_slice<'a>(&self) -> &'a [i32] {
        unsafe { slice_or_empty(self.starts, self.len) }
    }

    #[inline]
    pub unsafe fn ends_slice<'a>(&self) -> &'a [i32] {
        unsafe { slice_or_empty(self.ends, self.len) }
    }

    #[inline]
    pub unsafe fn strands_slice<'a>(&self) -> &'a [i8] {
        unsafe { slice_or_empty(self.strands, self.len) }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlCsrView {
    pub n_rows: usize,
    pub n_cols: usize,
    pub indptr: *const i32,
    pub indices: *const i32,
    pub values: *const f64,
    pub nnz: usize,
}

unsafe impl Sync for BlCsrView {}
unsafe impl Send for BlCsrView {}

impl BlCsrView {
    #[inline]
    pub unsafe fn indptr_slice<'a>(&self) -> &'a [i32] {
        if self.indptr.is_null() {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.indptr, self.n_rows + 1) }
        }
    }

    #[inline]
    pub unsafe fn indices_slice<'a>(&self) -> &'a [i32] {
        unsafe { slice_or_empty(self.indices, self.nnz) }
    }

    #[inline]
    pub unsafe fn values_slice<'a>(&self) -> &'a [f64] {
        unsafe { slice_or_empty(self.values, self.nnz) }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlGraphsView {
    pub node_offsets: *const u32,
    pub n_graphs: usize,
    pub node_types: *const u32,
    pub total_nodes: usize,
    pub edge_indptr: *const u32,
    pub edge_targets: *const u32,
    pub edge_types: *const u32,
    pub total_edges: usize,
}

unsafe impl Sync for BlGraphsView {}
unsafe impl Send for BlGraphsView {}

impl BlGraphsView {
    #[inline]
    pub unsafe fn node_offsets_slice<'a>(&self) -> &'a [u32] {
        if self.node_offsets.is_null() {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.node_offsets, self.n_graphs + 1) }
        }
    }

    #[inline]
    pub unsafe fn node_types_slice<'a>(&self) -> &'a [u32] {
        unsafe { slice_or_empty(self.node_types, self.total_nodes) }
    }

    #[inline]
    pub unsafe fn edge_indptr_slice<'a>(&self) -> &'a [u32] {
        if self.edge_indptr.is_null() {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.edge_indptr, self.total_nodes + 1) }
        }
    }

    #[inline]
    pub unsafe fn edge_targets_slice<'a>(&self) -> &'a [u32] {
        unsafe { slice_or_empty(self.edge_targets, self.total_edges) }
    }

    #[inline]
    pub unsafe fn edge_types_slice<'a>(&self) -> &'a [u32] {
        unsafe { slice_or_empty(self.edge_types, self.total_edges) }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlGraphsResult {
    pub node_offsets: BlBuf,
    pub node_types: BlBuf,
    pub edge_indptr: BlBuf,
    pub edge_targets: BlBuf,
    pub edge_types: BlBuf,
}

impl BlGraphsResult {
    #[inline]
    pub fn empty() -> Self {
        Self::from_vecs(vec![0u32], Vec::new(), vec![0u32], Vec::new(), Vec::new())
    }

    #[inline]
    pub fn from_vecs(
        node_offsets: Vec<u32>,
        node_types: Vec<u32>,
        edge_indptr: Vec<u32>,
        edge_targets: Vec<u32>,
        edge_types: Vec<u32>,
    ) -> Self {
        Self {
            node_offsets: BlBuf::from_vec(node_offsets),
            node_types: BlBuf::from_vec(node_types),
            edge_indptr: BlBuf::from_vec(edge_indptr),
            edge_targets: BlBuf::from_vec(edge_targets),
            edge_types: BlBuf::from_vec(edge_types),
        }
    }
}

/// Counting-sort `n_items` into `n_buckets` CSR buckets (`indptr` length `n_buckets + 1`, `order` length `<= n_items`).
#[inline]
pub fn csr_bucket_order<F: Fn(usize) -> Option<usize>>(
    n_items: usize,
    n_buckets: usize,
    bucket_of: F,
) -> (Vec<usize>, Vec<usize>) {
    let mut deg = vec![0usize; n_buckets];
    for i in 0..n_items {
        if let Some(b) = bucket_of(i)
            && b < n_buckets
        {
            deg[b] += 1;
        }
    }
    let mut indptr = vec![0usize; n_buckets + 1];
    for b in 0..n_buckets {
        indptr[b + 1] = indptr[b] + deg[b];
    }
    let mut heads = indptr[..n_buckets].to_vec();
    let mut order = vec![0usize; indptr[n_buckets]];
    for i in 0..n_items {
        if let Some(b) = bucket_of(i)
            && b < n_buckets
        {
            order[heads[b]] = i;
            heads[b] += 1;
        }
    }
    (indptr, order)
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
