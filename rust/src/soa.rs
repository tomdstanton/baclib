//! Foundational Structure-of-Arrays (`SoA`) memory ownership, Rayon work-stealing pool,
//! hardware SIMD byte primitives, parallel radix sort, ragged/Arrow codecs, and interval trees.

pub mod ascii;
pub mod buf;
pub mod interval;
pub mod pool;
pub mod ragged;
pub mod simd;
pub mod sort;
pub mod suffix;
