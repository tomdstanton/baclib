//! Sparse CSR structural primitives, 1-pass Gustavson `SpGEMM` / `coarsen`, 64-shard lock-striped pair builders,
//! maximum-weight bipartite matching, and GraphBLAS semirings.

pub mod algebra;
pub mod matching;
pub mod ops;
pub mod semiring;
pub mod spmm;
pub mod transforms;
pub mod traversal;

pub use {algebra::*, matching::*, ops::*, semiring::*, spmm::*, transforms::*, traversal::*};
