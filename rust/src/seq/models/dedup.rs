//! Exact byte-verified 64-bit sequence deduplication (`bl_seqs_deduplicate`)
//! and ungapped self-alignment scoring (`bl_seqs_self_scores`).

use std::ptr;

use crate::math::prng::splitmix64;
use crate::soa::buf::{BlBuf, BlSeqsView, slice_mut_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlSeqsDedupResult {
    pub seqs: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
    pub new_first_indices: BlBuf,
    pub inverse_ids: BlBuf,
    pub counts: BlBuf,
}

impl BlSeqsDedupResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            seqs: BlBuf::empty::<u8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
            new_first_indices: BlBuf::empty::<u32>(),
            inverse_ids: BlBuf::empty::<u32>(),
            counts: BlBuf::empty::<u32>(),
        }
    }
}

#[inline(always)]
fn hash_seq_bytes(bytes: &[u8], uppercase: bool) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    if uppercase {
        for &b in bytes {
            h ^= u64::from(b.to_ascii_uppercase());
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    } else {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    splitmix64(h ^ (bytes.len() as u64))
}

#[inline(always)]
fn seqs_equal(a: &[u8], b: &[u8], uppercase: bool) -> bool {
    if uppercase {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_seqs_deduplicate(
    seqs: BlSeqsView,
    has_base: u8,
    base_seqs: BlSeqsView,
    uppercase: u8,
    out: *mut BlSeqsDedupResult,
) {
    if out.is_null() {
        return;
    }
    let n = seqs.n_seqs;
    let b_len = if has_base != 0 { base_seqs.n_seqs } else { 0 };
    if n == 0 && b_len == 0 {
        unsafe { *out = BlSeqsDedupResult::empty() };
        return;
    }
    let up = uppercase != 0;

    let mut base_hashes = vec![0u64; b_len];
    if b_len > 0 {
        let bh_ptr = SendMutPtr(base_hashes.as_mut_ptr());
        parallel_for(b_len, 256, |s, e| {
            for i in s..e {
                let sl = unsafe { base_seqs.seq_slice(i) };
                unsafe { *bh_ptr.ptr().add(i) = hash_seq_bytes(sl, up) };
            }
        });
    }

    let mut seq_hashes = vec![0u64; n];
    if n > 0 {
        let sh_ptr = SendMutPtr(seq_hashes.as_mut_ptr());
        parallel_for(n, 256, |s, e| {
            for i in s..e {
                let sl = unsafe { seqs.seq_slice(i) };
                unsafe { *sh_ptr.ptr().add(i) = hash_seq_bytes(sl, up) };
            }
        });
    }

    let cap = (b_len.saturating_add(n).max(1).saturating_mul(2)).next_power_of_two();
    let mask = cap - 1;
    let mut slots = vec![-1i32; cap];
    let mut slot_hashes = vec![0u64; cap];

    for b in 0..b_len {
        let h = base_hashes[b];
        let cand = unsafe { base_seqs.seq_slice(b) };
        let mut pos = (h as usize) & mask;
        loop {
            let cur = slots[pos];
            if cur < 0 {
                slots[pos] = b as i32;
                slot_hashes[pos] = h;
                break;
            }
            if slot_hashes[pos] == h {
                let prev = unsafe { base_seqs.seq_slice(cur as usize) };
                if seqs_equal(cand, prev, up) {
                    break;
                }
            }
            pos = (pos + 1) & mask;
        }
    }

    let mut new_first_indices: Vec<u32> = Vec::new();
    let mut inverse_ids = vec![0u32; n];
    let mut counts = vec![0u32; b_len];
    for i in 0..n {
        let h = seq_hashes[i];
        let cand = unsafe { seqs.seq_slice(i) };
        let mut pos = (h as usize) & mask;
        loop {
            let cur = slots[pos];
            if cur < 0 {
                let u = b_len + new_first_indices.len();
                new_first_indices.push(i as u32);
                counts.push(1);
                slots[pos] = u as i32;
                slot_hashes[pos] = h;
                inverse_ids[i] = u as u32;
                break;
            }
            if slot_hashes[pos] == h {
                let u = cur as usize;
                let prev = if u < b_len {
                    unsafe { base_seqs.seq_slice(u) }
                } else {
                    unsafe { seqs.seq_slice(new_first_indices[u - b_len] as usize) }
                };
                if seqs_equal(cand, prev, up) {
                    inverse_ids[i] = u as u32;
                    counts[u] = counts[u].saturating_add(1);
                    break;
                }
            }
            pos = (pos + 1) & mask;
        }
    }

    let u_tot = b_len + new_first_indices.len();
    let mut out_lengths = vec![0i32; u_tot];
    let mut out_offsets = vec![0i32; u_tot];
    let mut total_bytes = 0usize;
    for u in 0..u_tot {
        let ln = if u < b_len {
            unsafe { base_seqs.seq_len(u) }
        } else {
            unsafe { seqs.seq_len(new_first_indices[u - b_len] as usize) }
        };
        out_offsets[u] = total_bytes as i32;
        out_lengths[u] = ln as i32;
        total_bytes += ln;
    }

    let mut out_seqs = vec![0u8; total_bytes];
    if total_bytes > 0 {
        let dst_ptr = SendMutPtr(out_seqs.as_mut_ptr());
        let offs_ref = &out_offsets;
        let new_ref = &new_first_indices;
        parallel_for(u_tot, 256, |s, e| {
            for u in s..e {
                let dst_off = offs_ref[u] as usize;
                if u < b_len {
                    let src = unsafe { base_seqs.seq_slice(u) };
                    if !src.is_empty() {
                        unsafe {
                            ptr::copy_nonoverlapping(
                                src.as_ptr(),
                                dst_ptr.ptr().add(dst_off),
                                src.len(),
                            );
                        }
                    }
                } else {
                    let src = unsafe { seqs.seq_slice(new_ref[u - b_len] as usize) };
                    if !src.is_empty() {
                        if up {
                            unsafe {
                                let out_p = dst_ptr.ptr().add(dst_off);
                                for (k, &b) in src.iter().enumerate() {
                                    *out_p.add(k) = b.to_ascii_uppercase();
                                }
                            }
                        } else {
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    src.as_ptr(),
                                    dst_ptr.ptr().add(dst_off),
                                    src.len(),
                                );
                            }
                        }
                    }
                }
            }
        });
    }

    unsafe {
        *out = BlSeqsDedupResult {
            seqs: BlBuf::from_vec(out_seqs),
            offsets: BlBuf::from_vec(out_offsets),
            lengths: BlBuf::from_vec(out_lengths),
            new_first_indices: BlBuf::from_vec(new_first_indices),
            inverse_ids: BlBuf::from_vec(inverse_ids),
            counts: BlBuf::from_vec(counts),
        };
    }
}

pub(crate) unsafe fn compute_seqs_self_scores(
    seqs: BlSeqsView,
    lut: &[i8; 65536],
    out: &mut [i32],
) {
    let n = seqs.n_seqs.min(out.len());
    if n == 0 {
        return;
    }
    let mut diag = [0i32; 256];
    for b in 0..256 {
        diag[b] = i32::from(lut[b * 256 + b]);
    }
    let out_mp = SendMutPtr(out.as_mut_ptr());
    parallel_for(n, 256, |s, e| {
        for i in s..e {
            let sl = unsafe { seqs.seq_slice(i) };
            let mut acc = 0i32;
            for &b in sl {
                acc = acc.saturating_add(diag[b as usize]);
            }
            unsafe { *out_mp.ptr().add(i) = acc };
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_seqs_self_scores(
    seqs: BlSeqsView,
    lut_ptr: *const i8,
    out_ptr: *mut i32,
) {
    if seqs.n_seqs == 0 || lut_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let lut: &[i8; 65536] = unsafe { &*(lut_ptr as *const [i8; 65536]) };
    let out = unsafe { slice_mut_or_empty(out_ptr, seqs.n_seqs) };
    unsafe { compute_seqs_self_scores(seqs, lut, out) };
}
