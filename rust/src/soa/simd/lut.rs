//! Contiguous register-shuffle lookup tables (`SimdAsciiLut`, `SimdLut16`, `SimdLut32`).

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// 3. Unified Contiguous Register-Shuffle LUTs (`SimdAsciiLut`, `SimdLut16`, `SimdLut32`) ------------------------------

/// Exact SIMD mapper for any `[u8; 256]` lookup table over ASCII inputs (`0..127` in hardware registers,
/// transparently falling back to exact scalar indexing for chunks containing bytes `>= 128`).
#[derive(Copy, Clone)]
pub struct SimdAsciiLut {
    pub raw: [u8; 256],
}

impl SimdAsciiLut {
    #[inline]
    pub const fn new(lut: &[u8; 256]) -> Self {
        Self { raw: *lut }
    }

    #[inline]
    pub fn map_slice(&self, src: &[u8], dst: &mut [u8]) {
        let n = src.len();
        debug_assert_eq!(dst.len(), n);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            self.map_slice_neon(src, dst);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                unsafe { self.map_slice_avx2(src, dst) };
                return;
            }
        }
        #[allow(unreachable_code)]
        for i in 0..n {
            unsafe {
                *dst.get_unchecked_mut(i) = *self.raw.get_unchecked(*src.get_unchecked(i) as usize);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn map_slice_neon(&self, src: &[u8], dst: &mut [u8]) {
        let n = src.len();
        let lp = self.raw.as_ptr();
        let lo_tbl = unsafe {
            uint8x16x4_t(
                vld1q_u8(lp),
                vld1q_u8(lp.add(16)),
                vld1q_u8(lp.add(32)),
                vld1q_u8(lp.add(48)),
            )
        };
        let hi_tbl = unsafe {
            uint8x16x4_t(
                vld1q_u8(lp.add(64)),
                vld1q_u8(lp.add(80)),
                vld1q_u8(lp.add(96)),
                vld1q_u8(lp.add(112)),
            )
        };
        let v_64 = unsafe { vdupq_n_u8(64) };
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            let v = unsafe { vld1q_u8(sp.add(i)) };
            if unsafe { vmaxvq_u8(v) } < 128 {
                let m = unsafe {
                    vorrq_u8(vqtbl4q_u8(lo_tbl, v), vqtbl4q_u8(hi_tbl, vsubq_u8(v, v_64)))
                };
                unsafe { vst1q_u8(dp.add(i), m) };
            } else {
                for k in 0..16 {
                    unsafe {
                        *dp.add(i + k) = *self.raw.get_unchecked(*sp.add(i + k) as usize);
                    }
                }
            }
            i += 16;
        }
        while i < n {
            unsafe {
                *dp.add(i) = *self.raw.get_unchecked(*sp.add(i) as usize);
            }
            i += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn map_slice_avx2(&self, src: &[u8], dst: &mut [u8]) {
        let n = src.len();
        let lp = self.raw.as_ptr();
        let q0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp as *const __m128i) });
        let q1 =
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(16) as *const __m128i) });
        let q2 =
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(32) as *const __m128i) });
        let q3 =
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(48) as *const __m128i) });
        let q4 =
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(64) as *const __m128i) });
        let q5 =
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(80) as *const __m128i) });
        let q6 =
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(96) as *const __m128i) });
        let q7 =
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(112) as *const __m128i) });
        let v_0f = _mm256_set1_epi8(0x0F);
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 32 <= n {
            let v = unsafe { _mm256_loadu_si256(sp.add(i) as *const __m256i) };
            if _mm256_movemask_epi8(v) == 0 {
                let nib = _mm256_and_si256(v, v_0f);
                let m4 = _mm256_slli_epi16(v, 3);
                let m5 = _mm256_slli_epi16(v, 2);
                let m6 = _mm256_slli_epi16(v, 1);
                let p01 = _mm256_blendv_epi8(
                    _mm256_shuffle_epi8(q0, nib),
                    _mm256_shuffle_epi8(q1, nib),
                    m4,
                );
                let p23 = _mm256_blendv_epi8(
                    _mm256_shuffle_epi8(q2, nib),
                    _mm256_shuffle_epi8(q3, nib),
                    m4,
                );
                let p45 = _mm256_blendv_epi8(
                    _mm256_shuffle_epi8(q4, nib),
                    _mm256_shuffle_epi8(q5, nib),
                    m4,
                );
                let p67 = _mm256_blendv_epi8(
                    _mm256_shuffle_epi8(q6, nib),
                    _mm256_shuffle_epi8(q7, nib),
                    m4,
                );
                let lo = _mm256_blendv_epi8(p01, p23, m5);
                let hi = _mm256_blendv_epi8(p45, p67, m5);
                let res = _mm256_blendv_epi8(lo, hi, m6);
                unsafe { _mm256_storeu_si256(dp.add(i) as *mut __m256i, res) };
            } else {
                for k in 0..32 {
                    unsafe {
                        *dp.add(i + k) = *self.raw.get_unchecked(*sp.add(i + k) as usize);
                    }
                }
            }
            i += 32;
        }
        while i < n {
            unsafe {
                *dp.add(i) = *self.raw.get_unchecked(*sp.add(i) as usize);
            }
            i += 1;
        }
    }
}

/// 16-entry hardware shuffle table (`K <= 16` residue codes or `4x4` dinucleotide pairs).
#[repr(align(16))]
#[derive(Copy, Clone)]
pub struct SimdLut16 {
    pub table: [u8; 16],
}

impl SimdLut16 {
    #[inline]
    pub const fn new(table: [u8; 16]) -> Self {
        Self { table }
    }
}

/// 32-entry hardware shuffle table (`K <= 32`, covering 20-AA protein alphabets + ambiguity/unknown codes).
#[repr(align(16))]
#[derive(Copy, Clone)]
pub struct SimdLut32 {
    pub lo: [u8; 16],
    pub hi: [u8; 16],
}

impl SimdLut32 {
    #[inline]
    pub fn from_u8_slice(scores: &[u8], default_val: u8) -> Self {
        let mut lo = [default_val; 16];
        let mut hi = [default_val; 16];
        for (idx, &sc) in scores.iter().take(32).enumerate() {
            if idx < 16 {
                lo[idx] = sc;
            } else {
                hi[idx - 16] = sc;
            }
        }
        Self { lo, hi }
    }
}
