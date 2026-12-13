# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-09

### Added
- **Core Structure-of-Arrays & Arrow Engine (`baclib.{struct,types,bitfield,catalog,arrow,hashing,interval,suffix}`)**:
  - Immutable zero-copy `Struct`, `Batch`, `RaggedBatch`, `View`, `Column`, `BitPacked` / `BitField`, Apache Arrow C Data Interface streaming, `.save()` / `Struct.load()`, and generalized `SuffixArray` (`GSA-IS` + `LCP` + `BWT`, `MEM`s, `MUM`s, and repeat discovery).
- **Streaming & Magic-Byte Binary I/O (`baclib.io`)**:
  - Parallel Rust/SIMD parsers and writers for `FASTA`, `FASTQ`, `GenBank`, `GFF3`, `GFA`, `PAF`, `BED`, `VCF`, `MEME`, `TRANSFAC`, HMMER3 `.hmm`, and `Newick` with transparent `.gz`/`.bz2`/`.xz`/`.zst` decompression and `BioIO` format auto-detection.
- **Sequences, Gene Prediction, Alignment, Profile-HMMs & Variants (`baclib.seq`)**:
  - `Seqs`, `Reads`, `AnnotatedSeqs`, `Assemblies`, `Genomes` (assembly-graph synteny projection), 6-frame `OrfFinder`, and parallel SIMD `GeneFinder` (vendored `Prodigal v2.6.3` across `single` and `50`-model `meta` modes).
  - `MinimizerSeeder`, `SyncmerSeeder` (`simd-minimizers`), `RandstrobeSeeder`, `MinHashSketcher`, `FracMinHashSketcher`, and `SeqClusterer` (`SeederClusterer`, `SketcherClusterer`, `AlignerClusterer`).
  - `PairwiseAligner` & `ProfileAligner` (`block-aligner` SIMD + `WFA2`), `HmmAligner` (vendored Easel-free `HMMER 3.4` NEON/SSE4.1 SIMD pipeline + `null2`, posterior envelopes, `Domains`, and `GA`/`TC`/`NC` cutoffs), `MotifScanner` (`SimdLut16` + exact `TFM-PVALUE`), `Pileups`, and `Variants` (`bcftools csq`-style compound consequence calling).
- **Graphs, Pathways, Math, Phylogenetics & Clients (`baclib.{graph,math,phylo,client}`)**:
  - CSR `Graphs`, zero-dependency 3-phase `LeidenClusterer` (`Modularity` & `CPM`), sparse column-pruned `MarkovClusterer` (`MCL`), `GreedyCoverClusterer`, DNF `ReactionCatalog`, and `Pathways`.
  - Sparse semiring `CSRMatrix` + exact Dijkstra/Johnson `max_weight_matching`, `SplitMix64` `PRNG`, hypothesis testing, `Taxonomy`, CSR `PhyloTrees` (`kodama` `UPGMA`, `NeighborJoining`, Euler-RMQ LCA, 128-bit Zobrist `RobinsonFouldsKernel`), and async repository clients (`NCBI`, `InterPro`, `KEGG`, `UniProt`, `DSMZ`, `Pathogenwatch`, `PRODORIC`, `BIGSdb`).
