//! Lean `baclib_simd` C-ABI library for SIMD sequence I/O, k-mers, alignment, homology, CSR graphs, pathways, and trees.

pub mod graph;
pub mod hash;
pub mod io;
pub mod math;
pub mod phylo;
pub mod seq;
pub mod soa;

pub use soa::sort::{bl_find_sorted_ranges_u64, bl_radix_sort_u64, bl_radix_sort_u64_i8};
