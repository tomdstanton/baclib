//! Non-cryptographic 64-bit k-mer hashers (`NtHash2`, `SplitMix64`, `Wang64`, `FNV-1a`) and `KmerTables`.

use core::ops::ControlFlow;

use crate::hash::index::{HI_WIDTH, LO_WIDTH, fnv1a64_u64, srol, srol_mod, srol1, sror1, wang64};
use crate::math::prng::splitmix64;

pub const HASHER_SEQ: i32 = 0;
pub const HASHER_SPLITMIX64: i32 = 1;
pub const HASHER_WANG64: i32 = 2;
pub const HASHER_FNV1A64: i32 = 3;

const DEFAULT_DNA_NTHASH_A: u64 = 0x3c8b_fbb3_95c6_0474;
const DEFAULT_DNA_NTHASH_C: u64 = 0x3193_c185_62a0_2b4c;
const DEFAULT_DNA_NTHASH_G: u64 = 0x2032_3ed0_8257_2324;
const DEFAULT_DNA_NTHASH_T: u64 = 0x2955_49f5_4be2_4456;

#[inline(always)]
pub const fn mix_int(x: u64, hasher: i32) -> u64 {
    match hasher {
        HASHER_SEQ => splitmix64(srol1(x)),
        HASHER_WANG64 => wang64(x),
        HASHER_FNV1A64 => fnv1a64_u64(x),
        _ => splitmix64(x),
    }
}

/// Stream rolling `NtHash2` / `AAHash` k-mer hashes over `seq` using raw 256-entry seed tables with early-exit `ControlFlow`.
///
/// Calls `on_step(byte_idx, hash, is_reset)` whenever an invalid byte resets the window (`is_reset == true`)
/// or a valid `k`-mer completes at `byte_idx` (`is_reset == false`).
#[inline]
pub fn try_for_each_seed_kmer<B, F>(
    seq: &[u8],
    k: usize,
    seed_lut: &[u64; 256],
    comp_lut: Option<&[u64; 256]>,
    mut on_step: F,
) -> ControlFlow<B>
where
    F: FnMut(usize, u64, bool) -> ControlFlow<B>,
{
    let n = seq.len();
    if k == 0 || n < k {
        return ControlFlow::Continue(());
    }
    let (k_r33, k_r31) = (k % LO_WIDTH, k % HI_WIDTH);
    let (km1_r33, km1_r31) = ((k - 1) % LO_WIDTH, (k - 1) % HI_WIDTH);
    let mut h_fwd = 0u64;
    let mut h_rev = 0u64;
    let mut valid_len = 0usize;

    for j in 0..n {
        let b_in = unsafe { *seq.get_unchecked(j) } as usize;
        let s_in = seed_lut[b_in];
        if s_in == 0 {
            h_fwd = 0;
            h_rev = 0;
            valid_len = 0;
            on_step(j, 0, true)?;
            continue;
        }
        if valid_len < k {
            h_fwd = srol1(h_fwd) ^ s_in;
            if let Some(cl) = comp_lut {
                h_rev ^= srol(cl[b_in], valid_len);
            }
            valid_len += 1;
            if valid_len == k {
                let h_out = if comp_lut.is_some() {
                    h_fwd.wrapping_add(h_rev)
                } else {
                    h_fwd
                };
                on_step(j, h_out, false)?;
            }
            continue;
        }
        let b_out = unsafe { *seq.get_unchecked(j - k) } as usize;
        h_fwd = srol1(h_fwd) ^ srol_mod(seed_lut[b_out], k_r33, k_r31) ^ s_in;
        let h_out = if let Some(cl) = comp_lut {
            h_rev = sror1(h_rev ^ cl[b_out]) ^ srol_mod(cl[b_in], km1_r33, km1_r31);
            h_fwd.wrapping_add(h_rev)
        } else {
            h_fwd
        };
        on_step(j, h_out, false)?;
    }
    ControlFlow::Continue(())
}

pub struct KmerTables {
    pub(crate) hasher_kind: i32,
    pub(crate) canonical: bool,
    pub(crate) k: usize,
    pub(crate) n_syms: u8,
    pub(crate) bpc: u32,
    pub(crate) mask: u64,
    pub(crate) rev_shift: u32,
    pub(crate) lut: [u8; 256],
    pub(crate) comp_lut: [u8; 256],
    pub(crate) seed_lut: [u64; 256],
    pub(crate) comp_seed_lut: [u64; 256],
    pub(crate) seed_srol_k: [u64; 256],
    pub(crate) comp_srol_km1: [u64; 256],
    pub(crate) seed_xor: u64,
    pub is_default_dna_nthash: bool,
}

impl KmerTables {
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_ptrs(
        hasher_kind: u8,
        canonical: bool,
        k: usize,
        n_syms: u8,
        bits_per_char: u8,
        lut_ptr: *const u8,
        comp_lut_ptr: *const u8,
        seed_lut_ptr: *const u64,
        comp_seed_lut_ptr: *const u64,
    ) -> Self {
        let hk = i32::from(hasher_kind);
        let mut lut = [255u8; 256];
        let mut comp_lut = [255u8; 256];
        let mut seed_lut = [0u64; 256];
        let mut comp_seed_lut = [0u64; 256];
        let mut seed_srol_k = [0u64; 256];
        let mut comp_srol_km1 = [0u64; 256];

        if hk == HASHER_SEQ {
            if !seed_lut_ptr.is_null() {
                seed_lut.copy_from_slice(unsafe { &*(seed_lut_ptr as *const [u64; 256]) });
                for (dst, &s) in seed_srol_k.iter_mut().zip(seed_lut.iter()) {
                    if s != 0 {
                        *dst = srol(s, k);
                    }
                }
            }
            if canonical && !comp_seed_lut_ptr.is_null() {
                comp_seed_lut
                    .copy_from_slice(unsafe { &*(comp_seed_lut_ptr as *const [u64; 256]) });
                let km1 = k.saturating_sub(1);
                for (dst, &cs) in comp_srol_km1.iter_mut().zip(comp_seed_lut.iter()) {
                    if cs != 0 {
                        *dst = srol(cs, km1);
                    }
                }
            }
        } else {
            if !lut_ptr.is_null() {
                lut.copy_from_slice(unsafe { &*(lut_ptr as *const [u8; 256]) });
            }
            if canonical && !comp_lut_ptr.is_null() {
                comp_lut.copy_from_slice(unsafe { &*(comp_lut_ptr as *const [u8; 256]) });
            }
        }

        let bpc = u32::from(bits_per_char);
        let tot_bits = k.saturating_mul(bits_per_char as usize);
        let mask = if tot_bits >= 64 {
            u64::MAX
        } else if tot_bits == 0 {
            0
        } else {
            (1u64 << tot_bits) - 1
        };
        let rev_shift = bpc.saturating_mul(k.saturating_sub(1) as u32);

        let is_default_dna_nthash = hk == HASHER_SEQ
            && n_syms == 4
            && seed_lut[b'A' as usize] == DEFAULT_DNA_NTHASH_A
            && seed_lut[b'C' as usize] == DEFAULT_DNA_NTHASH_C
            && seed_lut[b'G' as usize] == DEFAULT_DNA_NTHASH_G
            && seed_lut[b'T' as usize] == DEFAULT_DNA_NTHASH_T;

        Self {
            hasher_kind: hk,
            canonical,
            k,
            n_syms,
            bpc,
            mask,
            rev_shift,
            lut,
            comp_lut,
            seed_lut,
            comp_seed_lut,
            seed_srol_k,
            comp_srol_km1,
            seed_xor: 0,
            is_default_dna_nthash,
        }
    }

    #[inline]
    pub fn with_seed(mut self, hash_seed: u64) -> Self {
        self.seed_xor = if hash_seed == 0 {
            0
        } else {
            splitmix64(hash_seed)
        };
        self.is_default_dna_nthash = self.seed_xor == 0
            && self.hasher_kind == HASHER_SEQ
            && self.n_syms == 4
            && self.seed_lut[b'A' as usize] == DEFAULT_DNA_NTHASH_A
            && self.seed_lut[b'C' as usize] == DEFAULT_DNA_NTHASH_C
            && self.seed_lut[b'G' as usize] == DEFAULT_DNA_NTHASH_G
            && self.seed_lut[b'T' as usize] == DEFAULT_DNA_NTHASH_T;
        self
    }

    #[inline(always)]
    pub(super) fn eval_nthash_at(&self, seq: &[u8], pos: usize) -> (u64, i8) {
        let sub = &seq[pos..pos + self.k];
        let sx = self.seed_xor;
        let mix_seed = |h: u64| if sx == 0 { h } else { splitmix64(h ^ sx) };
        if self.canonical {
            let mut h_fwd = 0u64;
            let mut h_rev = 0u64;
            for (idx, &b_u8) in sub.iter().enumerate() {
                let b = b_u8 as usize;
                h_fwd = srol1(h_fwd) ^ self.seed_lut[b];
                h_rev ^= srol(self.comp_seed_lut[b], idx);
            }
            let h_out = mix_seed(h_fwd.wrapping_add(h_rev));
            let st = if h_fwd < h_rev {
                1i8
            } else if h_rev < h_fwd {
                -1i8
            } else {
                0i8
            };
            (h_out, st)
        } else {
            let mut h_fwd = 0u64;
            for &b_u8 in sub {
                h_fwd = srol1(h_fwd) ^ self.seed_lut[b_u8 as usize];
            }
            (mix_seed(h_fwd), 1i8)
        }
    }

    #[inline(always)]
    fn try_for_each_kmer_inner<const CHECK_Q: bool, B, F>(
        &self,
        seq: &[u8],
        qual: &[u8],
        min_qual: u8,
        mut on_step: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(u32, u64, i8, bool) -> ControlFlow<B>,
    {
        let k = self.k;
        if seq.len() < k || k == 0 {
            return ControlFlow::Continue(());
        }
        if self.hasher_kind == HASHER_SEQ {
            let sx = self.seed_xor;
            let mix_seed = |h: u64| if sx == 0 { h } else { splitmix64(h ^ sx) };
            let mut h_fwd = 0u64;
            let mut h_rev = 0u64;
            let mut valid = 0usize;
            if self.canonical {
                for j in 0..seq.len() {
                    let b_in = unsafe { *seq.get_unchecked(j) } as usize;
                    let s_in = self.seed_lut[b_in];
                    let low_q = CHECK_Q && unsafe { *qual.get_unchecked(j) } < min_qual;
                    if s_in == 0 || low_q {
                        h_fwd = 0;
                        h_rev = 0;
                        valid = 0;
                        on_step(0, 0, 0, true)?;
                        continue;
                    }
                    if valid < k {
                        h_fwd = srol1(h_fwd) ^ s_in;
                        h_rev ^= srol(self.comp_seed_lut[b_in], valid);
                        valid += 1;
                        if valid == k {
                            let h_out = mix_seed(h_fwd.wrapping_add(h_rev));
                            let st = if h_fwd < h_rev {
                                1i8
                            } else if h_rev < h_fwd {
                                -1i8
                            } else {
                                0i8
                            };
                            on_step((j + 1 - k) as u32, h_out, st, false)?;
                        }
                    } else {
                        let b_out = unsafe { *seq.get_unchecked(j - k) } as usize;
                        h_fwd = srol1(h_fwd) ^ self.seed_srol_k[b_out] ^ s_in;
                        h_rev = sror1(h_rev ^ self.comp_seed_lut[b_out]) ^ self.comp_srol_km1[b_in];
                        let h_out = mix_seed(h_fwd.wrapping_add(h_rev));
                        let st = if h_fwd < h_rev {
                            1i8
                        } else if h_rev < h_fwd {
                            -1i8
                        } else {
                            0i8
                        };
                        on_step((j + 1 - k) as u32, h_out, st, false)?;
                    }
                }
            } else {
                for j in 0..seq.len() {
                    let b_in = unsafe { *seq.get_unchecked(j) } as usize;
                    let s_in = self.seed_lut[b_in];
                    let low_q = CHECK_Q && unsafe { *qual.get_unchecked(j) } < min_qual;
                    if s_in == 0 || low_q {
                        h_fwd = 0;
                        valid = 0;
                        on_step(0, 0, 1, true)?;
                        continue;
                    }
                    if valid < k {
                        h_fwd = srol1(h_fwd) ^ s_in;
                        valid += 1;
                        if valid == k {
                            on_step((j + 1 - k) as u32, mix_seed(h_fwd), 1, false)?;
                        }
                    } else {
                        let b_out = unsafe { *seq.get_unchecked(j - k) } as usize;
                        h_fwd = srol1(h_fwd) ^ self.seed_srol_k[b_out] ^ s_in;
                        on_step((j + 1 - k) as u32, mix_seed(h_fwd), 1, false)?;
                    }
                }
            }
        } else {
            let mut k_fwd = 0u64;
            let mut k_rev = 0u64;
            let mut valid = 0usize;
            let bpc = self.bpc;
            let mask = self.mask;
            let rev_shift = self.rev_shift;
            let n_syms = self.n_syms;
            let hk = self.hasher_kind;
            let sx = self.seed_xor;
            if self.canonical {
                for (j, &b_u8) in seq.iter().enumerate() {
                    let b = b_u8 as usize;
                    let val = self.lut[b];
                    let low_q = CHECK_Q && unsafe { *qual.get_unchecked(j) } < min_qual;
                    if val >= n_syms || low_q {
                        k_fwd = 0;
                        k_rev = 0;
                        valid = 0;
                        on_step(0, 0, 0, true)?;
                        continue;
                    }
                    k_fwd = ((k_fwd << bpc) & mask) | u64::from(val);
                    let comp = u64::from(self.comp_lut[b]);
                    k_rev = (k_rev >> bpc) | (comp << rev_shift);
                    if valid < k {
                        valid += 1;
                    }
                    if valid == k {
                        let (raw_key, st) = if k_fwd < k_rev {
                            (k_fwd, 1i8)
                        } else if k_rev < k_fwd {
                            (k_rev, -1i8)
                        } else {
                            (k_fwd, 0i8)
                        };
                        on_step((j + 1 - k) as u32, mix_int(raw_key ^ sx, hk), st, false)?;
                    }
                }
            } else {
                for (j, &b_u8) in seq.iter().enumerate() {
                    let b = b_u8 as usize;
                    let val = self.lut[b];
                    let low_q = CHECK_Q && unsafe { *qual.get_unchecked(j) } < min_qual;
                    if val >= n_syms || low_q {
                        k_fwd = 0;
                        valid = 0;
                        on_step(0, 0, 1, true)?;
                        continue;
                    }
                    k_fwd = ((k_fwd << bpc) & mask) | u64::from(val);
                    if valid < k {
                        valid += 1;
                    }
                    if valid == k {
                        on_step((j + 1 - k) as u32, mix_int(k_fwd ^ sx, hk), 1, false)?;
                    }
                }
            }
        }
        ControlFlow::Continue(())
    }

    #[inline(always)]
    pub fn try_for_each_kmer<B, F>(&self, seq: &[u8], on_step: F) -> ControlFlow<B>
    where
        F: FnMut(u32, u64, i8, bool) -> ControlFlow<B>,
    {
        self.try_for_each_kmer_inner::<false, B, F>(seq, &[], 0, on_step)
    }

    #[inline(always)]
    pub fn for_each_kmer<F: FnMut(u32, u64, i8, bool)>(&self, seq: &[u8], mut on_step: F) {
        let _ = self.try_for_each_kmer::<(), _>(seq, |pos, h, st, is_reset| {
            on_step(pos, h, st, is_reset);
            ControlFlow::Continue(())
        });
    }

    #[inline(always)]
    pub fn for_each_kmer_qual<F: FnMut(u32, u64, i8, bool)>(
        &self,
        seq: &[u8],
        qual: Option<&[u8]>,
        min_qual: u8,
        mut on_step: F,
    ) {
        if min_qual > 0
            && let Some(q) = qual
            && q.len() >= seq.len()
        {
            let _ = self.try_for_each_kmer_inner::<true, (), _>(
                seq,
                q,
                min_qual,
                |pos, h, st, is_reset| {
                    on_step(pos, h, st, is_reset);
                    ControlFlow::Continue(())
                },
            );
        } else {
            self.for_each_kmer(seq, on_step);
        }
    }
}
