//! SIMD sequence alignment (`block-aligner` & `WFA2`), seeding/chaining, CIGAR codecs,
//! position-specific profile alignment, vendored `HMMER 3.4` Plan7 Profile-HMMs, `MotifScanner`, and pileups.

pub mod anchors;
pub mod chain_align;
pub mod chaining;
pub mod cigar;
pub mod hmm;
pub mod mapper;
pub mod motif;
pub mod pairwise;
pub mod pileup;
pub mod profile;
pub mod profile_build;
pub mod profile_seeds;
pub mod score;
pub mod sw_simd;
pub mod wfa;

pub use {
    anchors::*, chain_align::*, chaining::*, cigar::*, hmm::*, mapper::*, motif::*, pairwise::*,
    pileup::*, profile::*, profile_build::*, profile_seeds::*, score::*, sw_simd::*, wfa::*,
};
