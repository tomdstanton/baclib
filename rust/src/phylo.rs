//! Phylogenetic tree topology, `O(1)` Euler-tour RMQ LCA, rerooting, UPGMA / Neighbor-Joining, and Robinson-Foulds kernels.

pub mod inference;
pub mod ops;
pub mod topology;

pub use {inference::*, ops::*, topology::*};
