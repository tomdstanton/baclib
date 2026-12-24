//! Monomorphized 2-bit DNA `KmerWord` representations for `u64` (`k <= 32`), `u128` (`33 <= k <= 64`),
//! and `U256` (`65 <= k <= 128`).

use crate::math::prng::splitmix64;

pub(super) const BASE_ASCII: [u8; 4] = *b"ACGT";

pub(super) const DNA_2BIT: [u8; 256] = {
    let mut t = [255u8; 256];
    t[b'A' as usize] = 0;
    t[b'a' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'c' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'g' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b't' as usize] = 3;
    t[b'U' as usize] = 3;
    t[b'u' as usize] = 3;
    t
};

#[inline(always)]
const fn rev_comp_u64_full(mut x: u64) -> u64 {
    x = x.swap_bytes();
    x = ((x & 0x0F0F_0F0F_0F0F_0F0F) << 4) | ((x >> 4) & 0x0F0F_0F0F_0F0F_0F0F);
    x = ((x & 0x3333_3333_3333_3333) << 2) | ((x >> 2) & 0x3333_3333_3333_3333);
    !x
}

/// Big-endian 256-bit 2-bit DNA k-mer word (`limbs[0]` most significant, `limbs[3]` least significant)
/// so derived `Ord` matches exact unsigned 256-bit integer order.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Debug)]
pub(super) struct U256(pub(super) [u64; 4]);

pub(super) trait KmerWord: Copy + Clone + Eq + Ord + Send + Sync + std::fmt::Debug {
    const ZERO: Self;
    fn push_right(self, base: u8, k: usize) -> Self;
    fn push_rev_init(self, comp_base: u8, pos: usize) -> Self;
    fn shift_rev(self, comp_base: u8, k: usize) -> Self;
    fn last_base(self) -> u8;
    fn rev_comp(self, k: usize) -> Self;
    fn decode_into(self, k: usize, out: &mut Vec<u8>);
    fn hash64(self) -> u64;
}

impl KmerWord for u64 {
    const ZERO: Self = 0;

    #[inline(always)]
    fn push_right(self, base: u8, k: usize) -> Self {
        let mask = if k >= 32 {
            u64::MAX
        } else {
            (1u64 << (2 * k)) - 1
        };
        ((self << 2) | u64::from(base & 3)) & mask
    }

    #[inline(always)]
    fn push_rev_init(self, comp_base: u8, pos: usize) -> Self {
        self | (u64::from(comp_base & 3) << (2 * pos))
    }

    #[inline(always)]
    fn shift_rev(self, comp_base: u8, k: usize) -> Self {
        (self >> 2) | (u64::from(comp_base & 3) << (2 * (k - 1)))
    }

    #[inline(always)]
    fn last_base(self) -> u8 {
        (self & 3) as u8
    }

    #[inline(always)]
    fn rev_comp(self, k: usize) -> Self {
        rev_comp_u64_full(self) >> (64 - 2 * k)
    }

    #[inline]
    fn decode_into(self, k: usize, out: &mut Vec<u8>) {
        out.reserve(k);
        for i in (0..k).rev() {
            let b = ((self >> (2 * i)) & 3) as usize;
            out.push(BASE_ASCII[b]);
        }
    }

    #[inline(always)]
    fn hash64(self) -> u64 {
        splitmix64(self)
    }
}

impl KmerWord for u128 {
    const ZERO: Self = 0;

    #[inline(always)]
    fn push_right(self, base: u8, k: usize) -> Self {
        let mask = if k >= 64 {
            u128::MAX
        } else {
            (1u128 << (2 * k)) - 1
        };
        ((self << 2) | u128::from(base & 3)) & mask
    }

    #[inline(always)]
    fn push_rev_init(self, comp_base: u8, pos: usize) -> Self {
        self | (u128::from(comp_base & 3) << (2 * pos))
    }

    #[inline(always)]
    fn shift_rev(self, comp_base: u8, k: usize) -> Self {
        (self >> 2) | (u128::from(comp_base & 3) << (2 * (k - 1)))
    }

    #[inline(always)]
    fn last_base(self) -> u8 {
        (self & 3) as u8
    }

    #[inline(always)]
    fn rev_comp(self, k: usize) -> Self {
        let lo = rev_comp_u64_full(self as u64) as u128;
        let hi = rev_comp_u64_full((self >> 64) as u64) as u128;
        ((lo << 64) | hi) >> (128 - 2 * k)
    }

    #[inline]
    fn decode_into(self, k: usize, out: &mut Vec<u8>) {
        out.reserve(k);
        for i in (0..k).rev() {
            let b = ((self >> (2 * i)) & 3) as usize;
            out.push(BASE_ASCII[b]);
        }
    }

    #[inline(always)]
    fn hash64(self) -> u64 {
        splitmix64((self as u64) ^ splitmix64((self >> 64) as u64))
    }
}

impl U256 {
    #[inline(always)]
    fn mask_to(mut w: [u64; 4], bits: usize) -> Self {
        if bits >= 256 {
            return Self(w);
        }
        let full_lo = bits / 64; // number of full lower 64-bit limbs
        let rem = bits % 64;
        // Limbs indices: 3 is lowest (0..64), 0 is highest (192..256)
        let keep_from = 4 - full_lo; // limbs keep_from..4 are completely kept
        for slot in w.iter_mut().take(keep_from.saturating_sub(1)) {
            *slot = 0;
        }
        if keep_from > 0 {
            let top = keep_from - 1;
            w[top] &= if rem == 0 { 0 } else { (1u64 << rem) - 1 };
        }
        Self(w)
    }

    #[inline(always)]
    fn shr(w: [u64; 4], shift: usize) -> Self {
        if shift == 0 {
            return Self(w);
        }
        if shift >= 256 {
            return Self::ZERO;
        }
        let word_s = shift / 64;
        let bit_s = shift % 64;
        let mut out = [0u64; 4];
        for i in word_s..4 {
            let mut val = w[i - word_s] >> bit_s;
            if bit_s > 0 && i > word_s {
                val |= w[i - word_s - 1] << (64 - bit_s);
            }
            out[i] = val;
        }
        Self(out)
    }
}

impl KmerWord for U256 {
    const ZERO: Self = Self([0, 0, 0, 0]);

    #[inline(always)]
    fn push_right(self, base: u8, k: usize) -> Self {
        let w = self.0;
        let shifted = [
            (w[0] << 2) | (w[1] >> 62),
            (w[1] << 2) | (w[2] >> 62),
            (w[2] << 2) | (w[3] >> 62),
            (w[3] << 2) | u64::from(base & 3),
        ];
        Self::mask_to(shifted, 2 * k)
    }

    #[inline(always)]
    fn push_rev_init(self, comp_base: u8, pos: usize) -> Self {
        let mut w = self.0;
        let bit = 2 * pos;
        let limb = 3 - (bit / 64);
        w[limb] |= u64::from(comp_base & 3) << (bit % 64);
        Self(w)
    }

    #[inline(always)]
    fn shift_rev(self, comp_base: u8, k: usize) -> Self {
        let mut w = Self::shr(self.0, 2).0;
        let bit = 2 * (k - 1);
        let limb = 3 - (bit / 64);
        w[limb] |= u64::from(comp_base & 3) << (bit % 64);
        Self(w)
    }

    #[inline(always)]
    fn last_base(self) -> u8 {
        (self.0[3] & 3) as u8
    }

    #[inline(always)]
    fn rev_comp(self, k: usize) -> Self {
        let w = self.0;
        let rev = [
            rev_comp_u64_full(w[3]),
            rev_comp_u64_full(w[2]),
            rev_comp_u64_full(w[1]),
            rev_comp_u64_full(w[0]),
        ];
        Self::shr(rev, 256 - 2 * k)
    }

    #[inline]
    fn decode_into(self, k: usize, out: &mut Vec<u8>) {
        out.reserve(k);
        for i in (0..k).rev() {
            let bit = 2 * i;
            let limb = 3 - (bit / 64);
            let b = ((self.0[limb] >> (bit % 64)) & 3) as usize;
            out.push(BASE_ASCII[b]);
        }
    }

    #[inline(always)]
    fn hash64(self) -> u64 {
        let w = self.0;
        splitmix64(w[3] ^ splitmix64(w[2] ^ splitmix64(w[1] ^ splitmix64(w[0]))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rc_ascii(s: &[u8]) -> Vec<u8> {
        s.iter()
            .rev()
            .map(|&c| match c {
                b'A' => b'T',
                b'C' => b'G',
                b'G' => b'C',
                b'T' => b'A',
                _ => b'N',
            })
            .collect()
    }

    fn verify_word<K: KmerWord>(k: usize) {
        let pat = b"ACGTTGCACTGAGTCAGCTA";
        let mut seq = Vec::with_capacity(k + 5);
        for i in 0..(k + 5) {
            seq.push(pat[(i * 7 + 3) % pat.len()]);
        }
        let mut fwd = K::ZERO;
        let mut rev = K::ZERO;
        for (idx, &ch) in seq.iter().enumerate() {
            let b = DNA_2BIT[ch as usize];
            let cb = b ^ 3;
            fwd = fwd.push_right(b, k);
            if idx < k {
                rev = rev.push_rev_init(cb, idx);
            } else {
                rev = rev.shift_rev(cb, k);
            }
            if idx + 1 >= k {
                let win = &seq[idx + 1 - k..=idx];
                let mut dec = Vec::new();
                fwd.decode_into(k, &mut dec);
                assert_eq!(dec, win);
                assert_eq!(fwd.last_base(), DNA_2BIT[*win.last().unwrap() as usize]);
                let rc_direct = fwd.rev_comp(k);
                assert_eq!(rc_direct, rev);
                let mut dec_rc = Vec::new();
                rc_direct.decode_into(k, &mut dec_rc);
                assert_eq!(dec_rc, rc_ascii(win));
            }
        }
    }

    #[test]
    fn kmer_word_roundtrip_all_widths() {
        for k in [1, 3, 15, 31, 32] {
            verify_word::<u64>(k);
        }
        for k in [33, 45, 63, 64] {
            verify_word::<u128>(k);
        }
        for k in [65, 81, 127, 128] {
            verify_word::<U256>(k);
        }
    }
}
