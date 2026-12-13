//! Deterministic `SplitMix64` / `xorshift64*` pseudo-random number generator (`Prng`).

use crate::soa::buf::slice_mut_or_empty;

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

#[inline(always)]
pub fn prng_next_normal_pair(state: &mut u64) -> (f64, f64) {
    let u1 = prng_next_f64(state).max(1e-15);
    let u2 = prng_next_f64(state);
    let mag = (-2.0 * u1.ln()).sqrt();
    let angle = core::f64::consts::TAU * u2;
    (mag * angle.cos(), mag * angle.sin())
}

#[inline(always)]
pub fn prng_next_normal_f64(state: &mut u64) -> f64 {
    prng_next_normal_pair(state).0
}

#[inline(always)]
pub fn prng_sample_cdf(cdf: &[f64], s: usize, e: usize, u_rand: f64) -> usize {
    let target = u_rand * cdf[e - 1];
    let mut lo = s;
    let mut hi = e - 1;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if cdf[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline]
pub fn prng_shuffle_i32_slice(arr: &mut [i32], state: &mut u64) {
    let n = arr.len();
    for i in (1..n).rev() {
        let j = prng_next_int(state, i + 1);
        arr.swap(i, j);
    }
}

#[inline]
pub fn prng_fill_uniform_slice(out: &mut [f64], low: f64, high: f64, state: &mut u64) {
    let span = high - low;
    for v in out.iter_mut() {
        *v = low + span * prng_next_f64(state);
    }
}

#[inline]
pub fn prng_fill_normal_slice(out: &mut [f64], std: f64, state: &mut u64) {
    let n = out.len();
    let mut i = 0usize;
    while i < n {
        let (z0, z1) = prng_next_normal_pair(state);
        out[i] = std * z0;
        if i + 1 < n {
            out[i + 1] = std * z1;
        }
        i += 2;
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
    pub fn next_u64(&mut self) -> u64 {
        prng_next_u64(&mut self.0)
    }

    #[inline(always)]
    pub fn next_f64(&mut self) -> f64 {
        prng_next_f64(&mut self.0)
    }

    #[inline(always)]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        prng_next_int(&mut self.0, bound)
    }

    #[inline(always)]
    pub fn next_normal_f64(&mut self) -> f64 {
        prng_next_normal_f64(&mut self.0)
    }

    #[inline]
    pub fn shuffle_i32(&mut self, arr: &mut [i32]) {
        prng_shuffle_i32_slice(arr, &mut self.0);
    }

    #[inline(always)]
    pub fn sample_cdf(cdf: &[f64], s: usize, e: usize, u_rand: f64) -> usize {
        prng_sample_cdf(cdf, s, e, u_rand)
    }

    #[inline]
    pub fn fill_uniform_f64(&mut self, out: &mut [f64], low: f64, high: f64) {
        prng_fill_uniform_slice(out, low, high, &mut self.0);
    }

    #[inline]
    pub fn fill_normal_f64(&mut self, out: &mut [f64], std: f64) {
        prng_fill_normal_slice(out, std, &mut self.0);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_prng_shuffle_i32(arr_ptr: *mut i32, n: usize, mut state: u64) -> u64 {
    let arr = unsafe { slice_mut_or_empty(arr_ptr, n) };
    prng_shuffle_i32_slice(arr, &mut state);
    state
}
