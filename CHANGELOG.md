# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.0.3] - 2026-12-28

### Added
- Implemented HMM-based read error models ([d63e559](https://github.com/tomdstanton/baclib/commit/d63e559fcec8ed2bf0b9f8868c1ed9faf7f6b449))

### Changed
- Pre-v0.0.3 cleanup ([0bf231a](https://github.com/tomdstanton/baclib/commit/0bf231ac4659cf2645fe6246e31b6982eb65eaf5))

### Fixed
- SeekableZstdFile.seekable() in src/baclib/io/zstd.py, removed unused PeekableReader.owned ([e606954](https://github.com/tomdstanton/baclib/commit/e606954c634dd4087c94399f8fab19c204754aeb))

### Documentation
- Update sharp bits ([f370c4e](https://github.com/tomdstanton/baclib/commit/f370c4ed71cc901ec4c5d3479fb768e4015a7cf9))
- Add sharp bits tutorial ([b36f4fa](https://github.com/tomdstanton/baclib/commit/b36f4fa23a155e97b5890770ced553f77a66f739))

## [0.0.2] - 2026-12-27

### Added
- **Core Structure of Arrays, Pipeline, Coloring & Tensor Engine (`baclib.{struct,types,bitfield,pipeline,coloring,arrow,tensor,hashing,interval,suffix}`)**:
  - Immutable zero-copy `Struct`, `Batch`, `RaggedBatch`, `View`, `Column`, `BitPacked` / `BitField`, `KeyedBase` and `LocusBase` mixins, `ColorSets` / `ColoredBase` / `EquivalenceClasses`, composable `Tool` and `Pipeline` engines (`.bind_queries()`, `.bind_targets()`, `|`, out-of-core `.stream()` and `.to_store()`), [Apache Arrow C Data Interface](https://arrow.apache.org/docs/format/CDataInterface.html) streaming, zero-copy `Tensors` bridges for [JAX](https://docs.jax.dev/), [PyTorch](https://pytorch.org/), and [MLX](https://ml-explore.github.io/mlx/), and generalized `SuffixArray` (GSA-IS + LCP + [BWT](https://en.wikipedia.org/wiki/Burrows%E2%80%93Wheeler_transform), MEMs, MUMs, and repeat discovery).
- **Streaming Binary I/O & Seekable Columnar Storage (`baclib.io`)**:
  - Parallel [Rust](https://www.rust-lang.org/)/[SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) parsers and writers for [FASTA](https://en.wikipedia.org/wiki/FASTA_format), [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) (paired-end auto-interleaving and [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) read sieving), [GenBank](https://www.ncbi.nlm.nih.gov/genbank/), [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md), [GFA](https://gfa-spec.github.io/GFA-spec/), [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md), [BED](https://samtools.github.io/hts-specs/BEDv1.pdf), [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf), [TSV](https://en.wikipedia.org/wiki/Tab-separated_values), [MEME](https://meme-suite.org/), [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC), [HMMER](http://hmmer.org/) `.hmm`, and [Newick](https://en.wikipedia.org/wiki/Newick_format) with transparent `.gz`/`.bz2`/`.xz`/`.zst` compression, `BioIO` format auto-detection, and row-group-indexed [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) `.bacz` v2 archives (`BaczReader`, `BaczWriter`, `BatchStore`).
- **Sequences, Reads, Gene Prediction, Alignment, Assembly & Variants (`baclib.seq`)**:
  - `Seqs`, `AnnotatedSeqs`, `Genomes`, `Tokenizer`, `baclib.seq.reads.{models,qc,error,simulate}` (`Reads`, `ReadInfo`, `ReadTrimmer`, alphabet-parameterized `ErrorModel` singletons and empirical alignment fitting, deterministic `ReadSimulator`), 6-frame `OrfFinder`, and parallel SIMD `GeneFinder` (vendored [Prodigal](https://github.com/hyattpd/Prodigal) v2.6.3 across single and 50-model metagenomic modes).
  - `MinimizerSeeder`, `SyncmerSeeder` ([simd-minimizers](https://github.com/rust-seq/simd-minimizers)), `RandstrobeSeeder`, colored `Pseudoaligner`, `MinHashSketcher`, `FracMinHashSketcher`, and `SeqClusterer` (`SeederClusterer`, `SketcherClusterer`, `AlignerClusterer`).
  - `PairwiseAligner` and `ProfileAligner` ([block-aligner](https://github.com/Daniel-Liu-c0deb0t/block-aligner) SIMD + [WFA2](https://github.com/smarco/WFA2-lib)), `Chainer`, indexed short- and long-read `ReadMapper`, `HmmAligner` (vendored Easel-free [HMMER](http://hmmer.org/) 3.4 NEON/SSE4.1 SIMD pipeline with null2, posterior envelopes, `Domains`, and GA/TC/NC cutoffs), `MotifScanner` (SimdLut16 + exact TFM-PVALUE), compacted [de Bruijn graph](https://en.wikipedia.org/wiki/De_Bruijn_graph) `Assembler`, minimizer-space long-read `SeederAssembler`, `WalkSpeller`, `Pileups`, chemistry- and homopolymer-aware `Variants` ([BCFtools](https://samtools.github.io/bcftools/) `csq`-style compound consequence calling), and `Polisher`.
- **Graphs, Walks, Pathways, Math, Resampling, Phylogenetics & Clients (`baclib.{graph,math,phylo,client}`)**:
  - [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) `Graphs`, `Walks` and `GraphWalker` engines (`NonBranchingWalker`, `SafeWalker`, `EulerianWalker`, `PostmanWalker`), zero-dependency 3-phase `LeidenClusterer` ([Modularity](https://en.wikipedia.org/wiki/Modularity_(networks)) and CPM), sparse column-pruned `MarkovClusterer` ([MCL](https://micans.org/mcl/)), `GreedyCoverClusterer`, DNF `ReactionCatalog`, and `Pathways`.
  - Sparse semiring `CSRMatrix` + exact Dijkstra/Johnson `max_weight_matching`, `DirichletModel` equivalence-class EM deconvolution and online/batch variational [Latent Dirichlet Allocation](https://en.wikipedia.org/wiki/Latent_Dirichlet_allocation) (`LatentDirichletAllocation`), `Bootstrap` and `Jackknife` `Resampler` pipelines, `SplitMix64` PRNG, hypothesis testing, `Taxonomy`, CSR `PhyloTrees` ([kodama](https://github.com/BurntSushi/kodama) [UPGMA](https://en.wikipedia.org/wiki/UPGMA), [NeighborJoining](https://en.wikipedia.org/wiki/Neighbor_joining), Euler-RMQ LCA, 128-bit Zobrist `RobinsonFoulds`, `SupportAnnotator`, `PhyloSupport`), and async repository clients ([NCBI](https://www.ncbi.nlm.nih.gov/datasets/), [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/), [InterPro](https://www.ebi.ac.uk/interpro/), [KEGG](https://www.genome.jp/kegg/), [UniProt](https://www.uniprot.org/), [DSMZ](https://bacdive.dsmz.de/), [Pathogenwatch](https://pathogen.watch/), [PRODORIC](https://www.prodoric.de/), [BIGSdb](https://bigsdb.readthedocs.io/)).
