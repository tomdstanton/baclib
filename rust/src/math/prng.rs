//! Deterministic `SplitMix64` / `xorshift64*` pseudo-random number generator (`Prng`).

pub const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
pub const SPLITMIX_MIX1: u64 = 0xBF58_476D_1CE4_E5B9;
pub const SPLITMIX_MIX2: u64 = 0x94D0_49BB_1331_11EB;
pub const PRNG_MULT: u64 = 0x2545_F491_4F6C_DD1D;
pub const INV_U64: f64 = 1.0 / 18_446_744_073_709_551_616.0;

#[inline(always)]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(GOLDEN_GAMMA);
    x = (x ^ (x >> 30)).wrapping_mul(SPLITMIX_MIX1);
    x = (x ^ (x >> 27)).wrapping_mul(SPLITMIX_MIX2);
    x ^ (x >> 31)
}

#[inline(always)]
pub const fn prng_init_state(seed: u64) -> u64 {
    if seed != 0 { seed } else { GOLDEN_GAMMA }
}

#[inline(always)]
pub const fn prng_split_state(seed: u64, stream: usize) -> u64 {
    let st = splitmix64(seed.wrapping_add(((stream + 1) as u64).wrapping_mul(GOLDEN_GAMMA)));
    if st != 0 { st } else { GOLDEN_GAMMA }
}

#[inline(always)]
pub fn prng_next_u64(state: &mut u64) -> u64 {
    let mut s = *state;
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    *state = s;
    s.wrapping_mul(PRNG_MULT)
}

#[inline(always)]
pub fn prng_next_f64(state: &mut u64) -> f64 {
    (prng_next_u64(state) as f64) * INV_U64
}

#[inline(always)]
pub fn prng_next_int(state: &mut u64, bound: usize) -> usize {
    if bound <= 1 {
        let _ = prng_next_u64(state);
        return 0;
    }
    (prng_next_u64(state) % (bound as u64)) as usize
}

#[inline]
pub fn prng_shuffle_i32_slice(arr: &mut [i32], state: &mut u64) {
    let n = arr.len();
    for i in (1..n).rev() {
        let j = prng_next_int(state, i + 1);
        arr.swap(i, j);
    }
}

/// Lightweight deterministic `xorshift64*` PRNG wrapper over a non-zero 64-bit state word.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Prng(pub u64);

impl Prng {
    #[inline(always)]
    pub const fn new(seed: u64) -> Self {
        Self(prng_init_state(seed))
    }

    #[inline(always)]
    pub const fn split(seed: u64, stream: usize) -> Self {
        Self(prng_split_state(seed, stream))
    }

    #[inline(always)]
    pub const fn state(self) -> u64 {
        self.0
    }

    #[inline(always)]
    pub fn next_f64(&mut self) -> f64 {
        prng_next_f64(&mut self.0)
    }

    #[inline]
    pub fn shuffle_i32(&mut self, arr: &mut [i32]) {
        prng_shuffle_i32_slice(arr, &mut self.0);
    }
}
