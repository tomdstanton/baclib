//! Deterministic PRNG, dense distance/label kernels, nonparametric/exact statistics, Bayesian decomposition, and CSR algebra.

pub mod decomposition;
pub mod metrics;
pub mod prng;
pub mod sparse;
pub mod stats;

pub use {decomposition::*, metrics::*, prng::*, stats::*};
