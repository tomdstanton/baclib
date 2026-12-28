//! Lean `baclib-core` C-ABI library for SIMD sequence I/O, k-mers, alignment, homology, CSR graphs, pathways, and trees.

#[cfg(doc)]
pub mod graph;
#[cfg(not(doc))]
pub(crate) mod graph;
#[cfg(doc)]
pub mod hash;
#[cfg(not(doc))]
pub(crate) mod hash;
#[cfg(doc)]
pub mod io;
#[cfg(not(doc))]
pub(crate) mod io;
#[cfg(doc)]
pub mod math;
#[cfg(not(doc))]
pub(crate) mod math;
#[cfg(doc)]
pub mod phylo;
#[cfg(not(doc))]
pub(crate) mod phylo;
#[cfg(doc)]
pub mod seq;
#[cfg(not(doc))]
pub(crate) mod seq;
#[cfg(doc)]
pub mod soa;
#[cfg(not(doc))]
pub(crate) mod soa;
