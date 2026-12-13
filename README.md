# baclib

[![License](https://img.shields.io/badge/license-GPLv3-blue.svg?style=flat-square)](https://choosealicense.com/licenses/gpl-3.0/)
[![PyPI](https://img.shields.io/pypi/v/baclib.svg?style=flat-square&logo=PyPI)](https://pypi.org/project/baclib)
[![Source](https://img.shields.io/badge/source-GitHub-303030.svg?style=flat-square)](https://github.com/baclib/baclib)

**High-Performance Structure-of-Arrays + Rust SIMD Python Library for Bacterial & Comparative Genomics**

`baclib` provides zero-copy **Structure-of-Arrays (SoA)** containers (`Batch`, `RaggedBatch`, `View`, `BitPacked`, Apache Arrow C Data Interface) backed by a multithreaded **`aarch64` NEON / `x86_64` AVX2 Rust & C-SIMD engine (`baclib_simd`)**, with **`numpy>=2.4` as its sole Python runtime dependency**.

## Highlights

- **Zero-Copy Binary I/O & Auto-Sniffing (`baclib.io`)**: High-throughput parsers and serializers for `FASTA`, `FASTQ` (including streaming Bloom-filter sieves & paired-end mate verification), `GenBank`, `GFF3`, `GFA`, `PAF`, `BED`, `VCF`, `MEME`, `TRANSFAC`, HMMER3 `.hmm`, and `Newick`, with transparent magic-byte `.gz`/`.bz2`/`.xz`/`.zst` decompression, `mmap`, and `BioIO` auto-detection.
- **Gene Prediction, Seeds, Alignment, Profile-HMMs & Variants (`baclib.seq`)**:
  - `Seqs`, `Reads`, `AnnotatedSeqs`, `Assemblies`, `Genomes` (with cross-contig assembly-to-genome synteny projection), deterministic 6-frame `OrfFinder`, parallel SIMD `GeneFinder` (vendored `Prodigal v2.6.3` across `single` and `50`-model `meta` modes), `Pileups`, and `Variants` (with `bcftools csq`-style compound consequence calling).
  - SIMD `MinimizerSeeder` & `SyncmerSeeder` (`simd-minimizers` + `NtHash2` / `AAHash`), `RandstrobeSeeder`, `MinHashSketcher`, `FracMinHashSketcher`, and generalized `SuffixArray` (`GSA-IS` + `LCP` + `BWT` in `baclib.suffix` for `u8` sequences and `u32` token streams, `MEM`s, `MUM`s, and $O(N)$ repeat discovery).
  - `PairwiseAligner` & `ProfileAligner` (Farrar striped SIMD Smith-Waterman screening + `SplitMix64` shuffled `Z-scores` + `block-aligner` adaptive X-drop SIMD + `WFA2` exact gap-affine, with Yu-Altschul reduced-alphabet `SubstitutionMatrix.project_alphabet`), `HmmAligner` (vendored Easel-free `HMMER 3.4` NEON/SSE4.1 SIMD `MSV -> Bias -> Viterbi -> Forward -> Domaindef` + `null2`, multi-domain envelopes, and `GA`/`TC`/`NC` cutoffs), and `MotifScanner` (`SimdLut16` dinucleotide superblock filter + exact `TFM-PVALUE` + FIMO `qvalues`).
- **Graphs, Pathways, Phylogenetics & Repository Clients (`baclib.{graph,math,phylo,client}`)**:
  - CSR `Graphs`, zero-dependency 3-phase `LeidenClusterer` (`Modularity` & `CPM`), sparse column-pruned `MarkovClusterer` (`MCL`), `GreedyCoverClusterer`, DNF `ReactionCatalog`, and `Pathways` completeness/scope evaluation.
  - Sparse semiring algebra (`CSRMatrix`, `Semiring`), exact bipartite `CSRMatrix.max_weight_matching`, `SplitMix64` PRNG, and distance-matrix utilities.
  - `Taxonomy` & CSR `PhyloTrees` (`kodama` $O(N^2)$ `UPGMA`, `NeighborJoining`, Euler-RMQ LCA, 128-bit Zobrist `RobinsonFouldsKernel`).
  - Rate-limited async clients (`NCBIClient`, `InterProClient`, `KeggClient`, `UniProtClient`, `DSMZClient`, `PathogenwatchClient`, `ProdoricClient`, and `BIGSdbClient`).

## Installation

Requires **Python 3.14+** on **Linux** or **macOS** (`aarch64` NEON or `x86_64` with `AVX2` / `x86-64-v3`):

```bash
pip install baclib
```

## Quick Start

```python
from baclib.io.auto import BioIO
from baclib.seq.align.hmm import HmmAligner, HmmCutoff
from baclib.seq.align.motif import MotifScanner
from baclib.seq.gene import GeneFinder
from baclib.seq.models import Seqs

seqs = BioIO.read("genome.fna.zst", Seqs)
genes = GeneFinder(meta=True).find(seqs)
proteins = genes.translate()
BioIO.write("proteins.faa.gz", proteins)

hmms = BioIO.read_hmms("domains.hmm")
hits = HmmAligner().search(hmms, proteins).filter_cutoffs(hmms, HmmCutoff.GA)

motifs = BioIO.read_motifs("regulon.meme")
motif_hits = MotifScanner(pvalue=1e-4, both_strands=True).scan(seqs, motifs)
```

## License

GNU General Public License v3.0 (`LICENSE`); third-party notices in `THIRD_PARTY_NOTICES.md`.
