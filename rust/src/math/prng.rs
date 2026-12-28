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

/// Lightweight deterministic `xorshift64*` PRNG wrapper over a non-zero 64-bit state word.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Prng(pub u64);

impl Prng {
    #[inline(always)]
    pub const fn new(seed: u64) -> Self {
        Self(if seed != 0 { seed } else { GOLDEN_GAMMA })
    }

    #[inline(always)]
    pub const fn split(seed: u64, stream: usize) -> Self {
        let st = splitmix64(seed.wrapping_add(((stream + 1) as u64).wrapping_mul(GOLDEN_GAMMA)));
        Self(if st != 0 { st } else { GOLDEN_GAMMA })
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        self.0 = s;
        s.wrapping_mul(PRNG_MULT)
    }

    #[inline(always)]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() as f64) * INV_U64
    }

    #[inline(always)]
    pub fn next_int(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            let _ = self.next_u64();
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }

    #[inline]
    pub fn shuffle_slice<T>(&mut self, arr: &mut [T]) {
        for i in (1..arr.len()).rev() {
            let j = self.next_int(i + 1);
            arr.swap(i, j);
        }
    }

    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().clamp(1e-15, 1.0 - 1e-15);
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * self.next_f64()).cos()
    }

    #[inline]
    pub fn sample_gamma(&mut self, shape: f64, scale: f64) -> f64 {
        let (k, boost) = if shape < 1.0 {
            (
                shape + 1.0,
                self.next_f64()
                    .clamp(1e-15, 1.0)
                    .powf(1.0 / shape.max(1e-6)),
            )
        } else {
            (shape, 1.0)
        };
        let d = k - (1.0 / 3.0);
        let c = (9.0 * d).sqrt().recip();
        for _ in 0..128 {
            let x = self.next_normal();
            let v0 = 1.0 + c * x;
            if v0 <= 0.0 {
                continue;
            }
            let v = v0 * v0 * v0;
            let u = self.next_f64().clamp(1e-15, 1.0);
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 || u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return d * v * boost * scale;
            }
        }
        shape * scale
    }

    #[inline]
    pub fn sample_discrete(&mut self, cdf: &[f64]) -> usize {
        let u = self.next_f64();
        cdf.iter()
            .position(|&c| u <= c)
            .unwrap_or_else(|| cdf.len().saturating_sub(1))
    }

    #[inline]
    pub fn sample_clamped_len(&mut self, mean: f64, std: f64, min_l: usize, max_l: usize) -> usize {
        if min_l >= max_l {
            return min_l;
        }
        let raw = if std > 0.0 {
            mean + std * self.next_normal()
        } else {
            mean
        };
        (raw.round() as isize).clamp(min_l as isize, max_l as isize) as usize
    }
}
