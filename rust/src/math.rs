//! Deterministic PRNG, dense distance/label kernels, nonparametric/exact statistics, and CSR sparse semiring algebra.

pub mod metrics;
pub mod prng;
pub mod sparse;
pub mod stats;

pub use {metrics::*, prng::*, stats::*};
