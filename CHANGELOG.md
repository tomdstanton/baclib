# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-09

### Added
- **Core Structure of Arrays & Arrow Engine (`baclib.{struct,types,bitfield,arrow,hashing,interval,suffix}`)**:
  - Immutable zero-copy `Struct`, `Batch`, `RaggedBatch`, `View`, `Column`, `BitPacked` / `BitField`, [Apache Arrow C Data Interface](https://arrow.apache.org/docs/format/CDataInterface.html) streaming, `.save()` / `Struct.load()`, and generalized `SuffixArray` (GSA-IS + LCP + [BWT](https://en.wikipedia.org/wiki/Burrows%E2%80%93Wheeler_transform), MEMs, MUMs, and repeat discovery).
- **Streaming & Magic-Byte Binary I/O (`baclib.io`)**:
  - Parallel [Rust](https://www.rust-lang.org/)/[SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) parsers and writers for [FASTA](https://en.wikipedia.org/wiki/FASTA_format), [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format), [GenBank](https://www.ncbi.nlm.nih.gov/genbank/), [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md), [GFA](https://gfa-spec.github.io/GFA-spec/), [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md), [BED](https://samtools.github.io/hts-specs/BEDv1.pdf), [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf), [MEME](https://meme-suite.org/), [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC), [HMMER](http://hmmer.org/) `.hmm`, and [Newick](https://en.wikipedia.org/wiki/Newick_format) with transparent `.gz`/`.bz2`/`.xz`/`.zst` decompression and `BioIO` format auto-detection.
- **Sequences, Gene Prediction, Alignment, Profile-HMMs & Variants (`baclib.seq`)**:
  - `Seqs`, `Reads`, `AnnotatedSeqs`, `Assemblies`, `Genomes` (assembly-graph synteny projection), 6-frame `OrfFinder`, and parallel SIMD `GeneFinder` (vendored [Prodigal](https://github.com/hyattpd/Prodigal) v2.6.3 across single and 50-model metagenomic modes).
  - `MinimizerSeeder`, `SyncmerSeeder` ([simd-minimizers](https://github.com/rust-seq/simd-minimizers)), `RandstrobeSeeder`, `MinHashSketcher`, `FracMinHashSketcher`, and `SeqClusterer` (`SeederClusterer`, `SketcherClusterer`, `AlignerClusterer`).
  - `PairwiseAligner` & `ProfileAligner` ([block-aligner](https://github.com/Daniel-Liu-c0deb0t/block-aligner) SIMD + [WFA2](https://github.com/smarco/WFA2-lib)), `HmmAligner` (vendored Easel-free HMMER 3.4 NEON/SSE4.1 SIMD pipeline + null2, posterior envelopes, `Domains`, and GA/TC/NC cutoffs), `MotifScanner` (SimdLut16 + exact TFM-PVALUE), `Pileups`, and `Variants` ([BCFtools](https://samtools.github.io/bcftools/) `csq`-style compound consequence calling).
- **Graphs, Pathways, Math, Phylogenetics & Clients (`baclib.{graph,math,phylo,client}`)**:
  - [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) `Graphs`, zero-dependency 3-phase `LeidenClusterer` ([Modularity](https://en.wikipedia.org/wiki/Modularity_(networks)) & CPM), sparse column-pruned `MarkovClusterer` ([MCL](https://micans.org/mcl/)), `GreedyCoverClusterer`, DNF `ReactionCatalog`, and `Pathways`.
  - Sparse semiring `CSRMatrix` + exact Dijkstra/Johnson `max_weight_matching`, `SplitMix64` PRNG, hypothesis testing, `Taxonomy`, CSR `PhyloTrees` ([kodama](https://github.com/BurntSushi/kodama) [UPGMA](https://en.wikipedia.org/wiki/UPGMA), [NeighborJoining](https://en.wikipedia.org/wiki/Neighbor_joining), Euler-RMQ LCA, 128-bit Zobrist `RobinsonFoulds`), and async repository clients ([NCBI](https://www.ncbi.nlm.nih.gov/datasets/), [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/), [InterPro](https://www.ebi.ac.uk/interpro/), [KEGG](https://www.genome.jp/kegg/), [UniProt](https://www.uniprot.org/), [DSMZ](https://bacdive.dsmz.de/), [Pathogenwatch](https://pathogen.watch/), [PRODORIC](https://www.prodoric.de/), [BIGSdb](https://bigsdb.readthedocs.io/)).
