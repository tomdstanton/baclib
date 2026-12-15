//! Sparse CSR structural primitives, 1-pass Gustavson `SpGEMM` / `coarsen`, 64-shard lock-striped pair builders,
//! maximum-weight bipartite matching, GraphBLAS semirings, and SQUAREM sparse mixture deconvolution.

pub mod algebra;
pub mod deconvolve;
pub mod matching;
pub mod ops;
pub mod semiring;
pub mod spmm;
pub mod transforms;

pub use {algebra::*, deconvolve::*, matching::*, ops::*, semiring::*, spmm::*, transforms::*};
