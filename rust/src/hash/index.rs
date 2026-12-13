//! Non-cryptographic 64-bit hashers (`SplitMix64`, `Wang64`, `FNV1a64`), split-rotation
//! primitives (`srol1`, `sror1`, `srol`), and open-addressed `BytesIndex` & `UInt64Index` tables.

use crate::math::prng::splitmix64;
use crate::soa::buf::{BlBuf, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::trimmed_nul_span;

pub const FNV_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
pub const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

pub const LO_WIDTH: usize = 33;
pub const HI_WIDTH: usize = 31;
const LO_MASK: u64 = 0x1_FFFF_FFFF;
const HI_MASK: u64 = 0x7FFF_FFFF;
const SROL1_BODY_MASK: u64 = 0x7FFF_FFFE_FFFF_FFFF;
const SROR1_BODY_MASK: u64 = 0xFFFF_FFFD_FFFF_FFFE;
const HI_BIT0_MASK: u64 = 0x2_0000_0000;

// 1. Scalar 64-Bit Mixers & Split-Rotations ---------------------------------------------------------------------------

#[inline(always)]
pub const fn wang64(mut x: u64) -> u64 {
    x = (!x).wrapping_add(x << 21);
    x ^= x >> 24;
    x = x.wrapping_add(x << 3).wrapping_add(x << 8);
    x ^= x >> 14;
    x = x.wrapping_add(x << 2).wrapping_add(x << 4);
    x ^= x >> 28;
    x.wrapping_add(x << 31)
}

#[inline(always)]
pub const fn fnv1a64_u64(x: u64) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    let mut i = 0;
    while i < 64 {
        h = (h ^ ((x >> i) & 0xFF)).wrapping_mul(FNV_PRIME);
        i += 8;
    }
    h
}

#[inline(always)]
pub fn fnv1a64_span(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    (h ^ (bytes.len() as u64)).wrapping_mul(FNV_PRIME)
}

#[inline(always)]
pub const fn srol1(x: u64) -> u64 {
    ((x & SROL1_BODY_MASK) << 1) | ((x >> 32) & 1) | ((x >> 30) & HI_BIT0_MASK)
}

#[inline(always)]
pub const fn sror1(x: u64) -> u64 {
    ((x & SROR1_BODY_MASK) >> 1) | ((x & 1) << 32) | ((x & HI_BIT0_MASK) << 30)
}

#[inline(always)]
pub const fn srol_mod(x: u64, r33: usize, r31: usize) -> u64 {
    let mut lo = x & LO_MASK;
    let mut hi = (x >> LO_WIDTH) & HI_MASK;
    if r33 > 0 {
        lo = ((lo << r33) | (lo >> (LO_WIDTH - r33))) & LO_MASK;
    }
    if r31 > 0 {
        hi = ((hi << r31) | (hi >> (HI_WIDTH - r31))) & HI_MASK;
    }
    lo | (hi << LO_WIDTH)
}

#[inline(always)]
pub const fn srol(x: u64, r: usize) -> u64 {
    srol_mod(x, r % LO_WIDTH, r % HI_WIDTH)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_splitmix64_batch(keys_ptr: *const u64, n: usize, out_ptr: *mut u64) {
    if n == 0 || keys_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let keys = unsafe { slice_or_empty(keys_ptr, n) };
    let dst = SendMutPtr(out_ptr);
    parallel_for(n, 4096, |s, e| {
        for i in s..e {
            unsafe {
                *dst.ptr().add(i) = splitmix64(*keys.get_unchecked(i));
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_wang64_batch(keys_ptr: *const u64, n: usize, out_ptr: *mut u64) {
    if n == 0 || keys_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let keys = unsafe { slice_or_empty(keys_ptr, n) };
    let dst = SendMutPtr(out_ptr);
    parallel_for(n, 4096, |s, e| {
        for i in s..e {
            unsafe {
                *dst.ptr().add(i) = wang64(*keys.get_unchecked(i));
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fnv1a64_batch(keys_ptr: *const u64, n: usize, out_ptr: *mut u64) {
    if n == 0 || keys_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let keys = unsafe { slice_or_empty(keys_ptr, n) };
    let dst = SendMutPtr(out_ptr);
    parallel_for(n, 4096, |s, e| {
        for i in s..e {
            unsafe {
                *dst.ptr().add(i) = fnv1a64_u64(*keys.get_unchecked(i));
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fnv1a64_bytes(data_ptr: *const u8, len: usize) -> u64 {
    let bytes = unsafe { slice_or_empty(data_ptr, len) };
    fnv1a64_span(bytes)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fnv1a64_ragged(
    data_ptr: *const u8,
    data_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n: usize,
    out_ptr: *mut u64,
) {
    if n == 0 || out_ptr.is_null() {
        return;
    }
    let data = unsafe { slice_or_empty(data_ptr, data_len) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n) };
    let dst = SendMutPtr(out_ptr);
    parallel_for(n, 1024, |s, e| {
        for i in s..e {
            let off = unsafe { *offsets.get_unchecked(i) }.max(0) as usize;
            let ln = unsafe { *lengths.get_unchecked(i) }.max(0) as usize;
            let end = off.saturating_add(ln).min(data.len());
            let span = if off < end { &data[off..end] } else { &[] };
            unsafe {
                *dst.ptr().add(i) = fnv1a64_span(span);
            }
        }
    });
}

// 2. Open-Addressed `BytesIndex` --------------------------------------------------------------------------------------

#[inline(always)]
fn trim_fixed_span(buf: &[u8], strip_ws: bool) -> &[u8] {
    let (start, end) = trimmed_nul_span(buf, strip_ws);
    &buf[start..end]
}

#[inline(always)]
fn lookup_fixed_one(
    raw: &[u8],
    n_rows: usize,
    itemsize: usize,
    slots: &[i32],
    strip_ws: bool,
    query: &[u8],
) -> i32 {
    if n_rows == 0 || slots.is_empty() {
        return -1;
    }
    let q_span = trim_fixed_span(query, strip_ws);
    let h = fnv1a64_span(q_span);
    let mask = slots.len() - 1;
    let mut slot = (h as usize) & mask;
    loop {
        let cand = unsafe { *slots.get_unchecked(slot) };
        if cand < 0 {
            return -1;
        }
        let c_idx = cand as usize;
        let row_c = if itemsize == 0 {
            &[][..]
        } else {
            let base = c_idx * itemsize;
            &raw[base..base + itemsize]
        };
        if trim_fixed_span(row_c, strip_ws) == q_span {
            return cand;
        }
        slot = (slot + 1) & mask;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_bytes_index_build(
    raw_ptr: *const u8,
    n_rows: usize,
    itemsize: usize,
    strip_ws: u8,
    skip_empty: u8,
) -> BlBuf {
    if n_rows == 0 {
        return BlBuf::from_vec(vec![-1i32; 1]);
    }
    let raw = unsafe { slice_or_empty(raw_ptr, n_rows.saturating_mul(itemsize)) };
    let sw = strip_ws != 0;
    let se = skip_empty != 0;
    let mut cap = 8usize;
    while cap < n_rows.saturating_mul(2) {
        cap <<= 1;
    }
    let mask = cap - 1;
    let mut slots = vec![-1i32; cap];

    for i in 0..n_rows {
        let row_i = if itemsize == 0 {
            &[][..]
        } else {
            let base = i * itemsize;
            &raw[base..base + itemsize]
        };
        let span_i = trim_fixed_span(row_i, sw);
        if se && span_i.is_empty() {
            continue;
        }
        let h = fnv1a64_span(span_i);
        let mut slot = (h as usize) & mask;
        loop {
            let cand = slots[slot];
            if cand < 0 {
                slots[slot] = i as i32;
                break;
            }
            let c_idx = cand as usize;
            let row_c = if itemsize == 0 {
                &[][..]
            } else {
                let base = c_idx * itemsize;
                &raw[base..base + itemsize]
            };
            if trim_fixed_span(row_c, sw) == span_i {
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    BlBuf::from_vec(slots)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_bytes_index_lookup_one(
    raw_ptr: *const u8,
    n_rows: usize,
    itemsize: usize,
    slots_ptr: *const i32,
    slots_len: usize,
    strip_ws: u8,
    q_ptr: *const u8,
    q_len: usize,
) -> i32 {
    let raw = unsafe { slice_or_empty(raw_ptr, n_rows.saturating_mul(itemsize)) };
    let slots = unsafe { slice_or_empty(slots_ptr, slots_len) };
    let query = unsafe { slice_or_empty(q_ptr, q_len) };
    lookup_fixed_one(raw, n_rows, itemsize, slots, strip_ws != 0, query)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_bytes_index_lookup_batch(
    raw_ptr: *const u8,
    n_rows: usize,
    itemsize: usize,
    slots_ptr: *const i32,
    slots_len: usize,
    strip_ws: u8,
    q_raw_ptr: *const u8,
    m_queries: usize,
    q_itemsize: usize,
    out_ptr: *mut i32,
) {
    if m_queries == 0 || out_ptr.is_null() {
        return;
    }
    if n_rows == 0 || slots_len == 0 {
        let out = unsafe { slice_mut_or_empty(out_ptr, m_queries) };
        out.fill(-1);
        return;
    }
    let raw = unsafe { slice_or_empty(raw_ptr, n_rows.saturating_mul(itemsize)) };
    let slots = unsafe { slice_or_empty(slots_ptr, slots_len) };
    let q_raw = unsafe { slice_or_empty(q_raw_ptr, m_queries.saturating_mul(q_itemsize)) };
    let sw = strip_ws != 0;
    let dst = SendMutPtr(out_ptr);

    parallel_for(m_queries, 512, |s, e| {
        for i in s..e {
            let q_slice = if q_itemsize == 0 {
                &[][..]
            } else {
                let base = i * q_itemsize;
                &q_raw[base..base + q_itemsize]
            };
            let idx = lookup_fixed_one(raw, n_rows, itemsize, slots, sw, q_slice);
            unsafe {
                *dst.ptr().add(i) = idx;
            }
        }
    });
}

// 3. Open-Addressed `UInt64Index` -------------------------------------------------------------------------------------

#[repr(C)]
pub struct BlU64IndexResult {
    pub n_entries: usize,
    pub keys: BlBuf,
    pub values: BlBuf,
    pub slots: BlBuf,
}

impl BlU64IndexResult {
    #[inline]
    pub fn empty() -> Self {
        Self {
            n_entries: 0,
            keys: BlBuf::empty::<u64>(),
            values: BlBuf::empty::<u32>(),
            slots: BlBuf::from_vec(vec![-1i32; 1]),
        }
    }
}

pub fn u64_index_build_core(keys: &[u64], values: &[u32]) -> (Vec<u64>, Vec<u32>, Vec<i32>) {
    let n = keys.len().min(values.len());
    if n == 0 {
        return (Vec::new(), Vec::new(), vec![-1i32; 1]);
    }
    let mut cap = 8usize;
    while cap < n.saturating_mul(2) {
        cap <<= 1;
    }
    let mask = cap - 1;
    let mut slots = vec![-1i32; cap];
    let mut out_keys = Vec::with_capacity(n);
    let mut out_vals = Vec::with_capacity(n);

    for i in 0..n {
        let k = keys[i];
        let v = values[i];
        let mut slot = (splitmix64(k) as usize) & mask;
        loop {
            let existing = unsafe { *slots.get_unchecked(slot) };
            if existing < 0 {
                let idx = out_keys.len() as i32;
                out_keys.push(k);
                out_vals.push(v);
                unsafe {
                    *slots.get_unchecked_mut(slot) = idx;
                }
                break;
            }
            let e_idx = existing as usize;
            if unsafe { *out_keys.get_unchecked(e_idx) } == k {
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    (out_keys, out_vals, slots)
}

#[inline(always)]
pub fn u64_index_lookup_core(
    keys: &[u64],
    values: &[u32],
    slots: &[i32],
    query: u64,
    default_val: i64,
) -> i64 {
    if keys.is_empty() || slots.is_empty() {
        return default_val;
    }
    let mask = slots.len() - 1;
    let mut slot = (splitmix64(query) as usize) & mask;
    loop {
        let cand = unsafe { *slots.get_unchecked(slot) };
        if cand < 0 {
            return default_val;
        }
        let idx = cand as usize;
        if unsafe { *keys.get_unchecked(idx) } == query {
            return i64::from(unsafe { *values.get_unchecked(idx) });
        }
        slot = (slot + 1) & mask;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_u64_index_build(
    keys_ptr: *const u64,
    vals_ptr: *const u32,
    n: usize,
    out: *mut BlU64IndexResult,
) {
    if out.is_null() {
        return;
    }
    let keys = unsafe { slice_or_empty(keys_ptr, n) };
    let vals = unsafe { slice_or_empty(vals_ptr, n) };
    let (uk, uv, slots) = u64_index_build_core(keys, vals);
    let n_ent = uk.len();
    unsafe {
        *out = BlU64IndexResult {
            n_entries: n_ent,
            keys: BlBuf::from_vec(uk),
            values: BlBuf::from_vec(uv),
            slots: BlBuf::from_vec(slots),
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_u64_index_lookup_one(
    keys_ptr: *const u64,
    vals_ptr: *const u32,
    n_entries: usize,
    slots_ptr: *const i32,
    slots_len: usize,
    query: u64,
    default_val: i64,
) -> i64 {
    let keys = unsafe { slice_or_empty(keys_ptr, n_entries) };
    let vals = unsafe { slice_or_empty(vals_ptr, n_entries) };
    let slots = unsafe { slice_or_empty(slots_ptr, slots_len) };
    u64_index_lookup_core(keys, vals, slots, query, default_val)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_u64_index_lookup_batch(
    keys_ptr: *const u64,
    vals_ptr: *const u32,
    n_entries: usize,
    slots_ptr: *const i32,
    slots_len: usize,
    queries_ptr: *const u64,
    m: usize,
    default_val: i64,
    out_ptr: *mut i64,
) {
    if m == 0 || out_ptr.is_null() {
        return;
    }
    if n_entries == 0 || slots_len == 0 {
        unsafe { slice_mut_or_empty(out_ptr, m) }.fill(default_val);
        return;
    }
    let keys = unsafe { slice_or_empty(keys_ptr, n_entries) };
    let vals = unsafe { slice_or_empty(vals_ptr, n_entries) };
    let slots = unsafe { slice_or_empty(slots_ptr, slots_len) };
    let queries = unsafe { slice_or_empty(queries_ptr, m) };
    let dst = SendMutPtr(out_ptr);
    parallel_for(m, 1024, |s, e| {
        for i in s..e {
            let q = unsafe { *queries.get_unchecked(i) };
            unsafe {
                *dst.ptr().add(i) = u64_index_lookup_core(keys, vals, slots, q, default_val);
            }
        }
    });
}
