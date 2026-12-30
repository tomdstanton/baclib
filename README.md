<div align="center">
  <img alt="baclib" src="docs/assets/logo.svg" width="557" height="150">
  <p><b>High-performance Python library for microbial genomics</b></p>
  <p>
    <a href="https://github.com/tomdstanton/baclib/actions/workflows/ci.yml"><img
    src="https://github.com/tomdstanton/baclib/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="https://pypi.org/project/baclib/"><img src="https://img.shields.io/pypi/v/baclib" alt="PyPI"></a>
    <a href="https://pypi.org/project/baclib/"><img
    src="https://img.shields.io/pypi/pyversions/baclib" alt="Python 3.14+"></a>
    <a href="https://tomdstanton.github.io/baclib/"><img src="https://img.shields.io/badge/docs-online-blue"
    alt="Docs"></a>
    <a href="https://github.com/tomdstanton/baclib/blob/main/LICENSE"><img
    src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="License: GPL-3.0"></a>
  </p>
</div>

---

> [!CAUTION]
> baclib is currently under alpha-phase construction. Whilst everything is tested before commit,
> the API may experience frequent breaking changes before 1.0.

Writing microbial genomics tools in Python has usually forced an annoying trade-off:

- **Pure-Python bioinformatics libraries** (like [Biopython](https://biopython.org/)) wrap every sequence, base, and feature in its own heavy Python object. That is fine for a handful of genes, yet it burns gigabytes of RAM and slows to a crawl once you load a few thousand bacterial genomes.
- **Subprocess glue scripts** stitch together external command-line tools ([Prodigal](https://github.com/hyattpd/Prodigal), [HMMER](http://hmmer.org/), [Minimap2](https://github.com/lh3/minimap2), [Mash](https://github.com/marbl/Mash), [MCL](https://micans.org/mcl/)), dumping temporary [FASTA](https://en.wikipedia.org/wiki/FASTA_format) and TSV files to disk and re-parsing text back into Python at every step.

baclib gives you both speed and clean Python ergonomics in a single install. Your data stays in compact, read-only [NumPy](https://numpy.org/) columns, while all the heavy lifting (gene prediction, sequence alignment, read simulation and mapping, [de Bruijn](https://en.wikipedia.org/wiki/De_Bruijn_graph) and long-read assembly, consensus polishing, [Profile-HMM](https://en.wikipedia.org/wiki/Hidden_Markov_model) searches, [k-mer](https://en.wikipedia.org/wiki/K-mer) sketching, motif scanning, strain mixture deconvolution, sparse graphs, phylogenetics, and compressed streaming I/O) runs inside compiled [Rust](https://www.rust-lang.org/) and C engines across all your CPU cores. Even better, NumPy is the **only** runtime Python dependency.

## Quickstart

Requires **Python 3.14+**. Install baclib from PyPI:

```shell
uv add baclib
# OR
uv pip install baclib
# OR
pip install baclib
```

Now you're ready to analyse some genomes:

```python
from baclib.io.auto import BioIO
from baclib.seq.gene import GeneFinder
from baclib.seq.models import Seqs

# Load any FASTA, FASTQ, GenBank, or GFF file (plain, .gz, or .zst) into array columns
contigs = BioIO.read("assembly.fna.gz", Seqs)

# Predict bacterial genes across all CPU cores and translate them to proteins
genes = GeneFinder(meta=True)(contigs)
proteins = genes.translate()

print(f"Found {len(genes)} genes, first protein length: {len(proteins[0])} aa")

# Save ready-to-use binary columns straight to a compressed .bacz archive
proteins.save("proteins.bacz")
```

> [!TIP]
> **Explicit submodule imports:** baclib keeps every `__init__.py` file empty (0 bytes) on purpose, so importing one class never drags in the whole library on startup. Import classes directly from their defining module, like `from baclib.seq.models import Seqs` or `from baclib.io.auto import BioIO`.

## Core Concepts, Plain and Simple

<img align="right" src="https://i.imgflip.com/b8ax0h.jpg" alt="arrays everywhere" width="360">

baclib is designed around a batched, **array-first** architecture ([Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA)). Think of every dataset as an immutable collection of columns, implemented as plain NumPy arrays.

This lets us run the same operation across thousands of sequences, genes, or graphs at once, a trick called [vectorisation](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data). It fits microbial genomics like a glove, because most analyses run the exact same calculation over thousands of small chromosomes, plasmids, or coding sequences rather than one giant genome at a time.

Everything in baclib is built from four simple ideas.

<br clear="right"/>

### `Struct`, frozen array containers that talk straight to Rust

Think of [`Struct`](https://tomdstanton.github.io/baclib/reference/baclib/struct/) as a read-only Python `@dataclass` built for NumPy arrays. When you build one, baclib checks its array types and shapes, lays the bytes out contiguously, and locks every array against accidental mutation. Because the memory is guaranteed not to move or change under its feet, Python can hand the raw pointer straight into our Rust kernels with **zero copying**. Every `Struct` also knows how to save and reload itself via `.save()`, `.load()`, `.to_bytes()`, and `.from_bytes()`.

### `Batch` and `RaggedBatch`, spreadsheets and tapes instead of millions of tiny boxes

Instead of storing 100,000 intervals or genes as a Python `list` of 100,000 tiny objects, a `Batch` (like `Intervals` or `Features`) stores one contiguous NumPy column per field, just like a spreadsheet.

Biological sequences have different lengths, so a `RaggedBatch` (like `Seqs`, `Reads`, `Genes`, or `Sketches`) packs all the letters end-to-end onto one long byte tape alongside two bookmark columns, `offsets` and `lengths`:

```python
# Contiguous slices share the underlying tape without copying a single base
subset = contigs[100:500]
long_contigs = contigs.filter(contigs.lengths >= 1_000)
```

### `View`, a tiny window into a single row

Indexing one record (`seq = contigs[0]` or `gene = genes[42]`) does **not** copy bytes out into a fresh Python object. Instead, it hands you a tiny 48-byte `View` cursor pointing straight at row 42 of the parent `Batch`, so you still get friendly per-record properties (`seq.id`, `len(seq)`, `gene.interval`) without paying per-record memory overhead.

### `Tool` and `Pipeline`, snap-together engines that stream past RAM

Every algorithm in baclib (`GeneFinder`, `PairwiseAligner`, `ReadMapper`, `HmmAligner`, `MotifScanner`, `FracMinHashSketcher`, `LeidenClusterer`, `NeighborJoining`) is an immutable, callable `Tool` that takes a `Batch` in and returns a `Batch` out.

- **Chain stages with `|`:** `pipe = GeneFinder(meta=True) | Translator()` checks that stage outputs match the next stage's inputs before touching a single sequence.
- **Pin a reference database:** two-input tools support `.bind_targets(...)` or `.bind_queries(...)`, turning a search against a fixed reference or HMM library into a reusable single-input tool.
- **Process datasets larger than RAM:** call `.stream(source)` or `.to_store(source, "out.bacz")` to run any streamable tool or pipeline chunk by chunk in bounded memory, like `with pipe.to_store(BioIO.iter_batches("huge.fna.gz", Seqs), "proteins.bacz") as store:`.

> [!NOTE]
> **Zero-copy handoff to Polars, PyArrow, JAX, PyTorch, and MLX:** every `Batch` supports the [Apache Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html) (`__arrow_c_stream__`), so [Polars](https://pola.rs/) (`polars.from_arrow(genes)`) and [PyArrow](https://arrow.apache.org/docs/python/) (`pyarrow.table(genes)`) read columns directly without copying memory. Every `Struct` and `Batch` also converts straight to [JAX](https://docs.jax.dev/), [PyTorch](https://pytorch.org/), and [MLX](https://ml-explore.github.io/mlx/) tensors via `.to_jax()`, `.to_torch()`, and `.to_mlx()`, and back again via `Cls.from_tensors(...)` (see the [Machine Learning tutorial](https://tomdstanton.github.io/baclib/tutorials/ml/)).

## The `.bacz` File Format

[`.bacz`](https://tomdstanton.github.io/baclib/reference/baclib/io/bacz/) is baclib's single-file save format, tailored for microbial genomics.

It saves `Struct`s and large columnar datasets in their exact ready-to-use array layout, compressed in independent chunks with a table of contents at the end so you can jump straight to any record or column without unpacking the whole file.

Standard compressed files (like `.fasta.gz` or `.csv.gz`) are like a **rolled-up scroll**: to reach record #5,000,000, your computer has to unroll and read records 1 through 4,999,999 from the start, converting text back into numbers every single time.

A `.bacz` file is like a **book with an index in the back**:

```text
+---------------+-------------------------------------+--------------------+-------------------+
| Header + Meta | Independent Compressed Chapters     | Back-of-Book Index | Zstd Seek Table   |
| BACZ v2 + hdr | (Row Groups, 1 column per frame)    | row-group offsets  | frame byte map    |
+---------------+-------------------------------------+--------------------+-------------------+
```

- **Stream it or jump straight to any row:** because each `.bacz` file writes its column layout at the start and a lookup table at the end, you can stream it through [`BioIO`](https://tomdstanton.github.io/baclib/reference/baclib/io/auto/), pipes, or `stdin`/`stdout` in constant memory, or open the same file on disk with [`BatchStore.open`](https://tomdstanton.github.io/baclib/reference/baclib/io/store/) to grab one item (`store[42_000]`), look up an ID (`store[b"NC_000913.3_dnaA"]`), read a single column (`store.read_column("lengths")`), or loop through chunks (`store.iter_batches()`) without loading the whole file.
- **No slow text re-parsing:** unlike FASTA, [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md), or CSV, where loading means splitting lines and turning text characters back into numbers, `.bacz` stores the exact binary arrays `Struct` and Rust already use. If saved uncompressed (`compress=False`), the operating system can [memory-map](https://en.wikipedia.org/wiki/Memory-mapped_file) it almost instantly in place without copying bytes into RAM.
- **Safe to share (no pickle):** Python's built-in [pickle](https://docs.python.org/3/library/pickle.html) (`.pkl`) files can execute hidden malicious code when loaded and often break when code moves around. `.bacz` stores only raw array data and a plain field table, so opening an untrusted file can never execute code.
- **Small files using standard Zstandard:** compressed `.bacz` files use standard multi-frame [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) ([Zstandard](https://facebook.github.io/zstd/)) under the hood, giving you smaller files and much faster decompression than `.gz` whilst keeping random access intact.

```python
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczWriter
from baclib.io.store import BatchStore
from baclib.seq.models import Seqs

seqs = BioIO.read("cohort.fna.gz", Seqs)

# Save and reload a single batch in one line
seqs.save("cohort.bacz")
reloaded = Seqs.load("cohort.bacz")

# Or write large datasets in chunks and query them straight from disk
with BaczWriter("big_cohort.bacz", Seqs, row_group_size=10_000) as writer:
    writer.write(seqs)

with BatchStore.open("big_cohort.bacz", Seqs) as store:
    lengths = store.read_column("lengths")  # reads only the lengths column
    one_seq = store[b"NC_000913.3_dnaA"]  # instant lookup by sequence ID
    window = store[100:200]  # unpacks only the touched chunk
```

| Feature | `.bacz` (baclib) | `.fasta.gz` / `.gff.gz` | pickle (`.pkl`) | [Parquet](https://parquet.apache.org/) | [HDF5](https://www.hdfgroup.org/solutions/hdf5/) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random row access while compressed | **Yes** | No | No | Yes | Partial |
| Read a single column without full unpack | **Yes** | No | No | Yes | Yes |
| Native ragged seqs, graphs & `Struct`s | **Yes** | Text only | Fragile | Manual | Manual |
| Safe to open untrusted files | **Yes** | Yes | **No** | Yes | Yes |
| Extra Python dependencies | **None** (NumPy only) | None | None | PyArrow | h5py + C lib |

## What You Can Build

### Automatic file format detection and streaming

[`BioIO`](https://tomdstanton.github.io/baclib/reference/baclib/io/auto/) inspects the leading bytes of a file to handle `.gz`, `.zst`, `.bz2`, or `.xz` compression and detect `.bacz`, FASTA, [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format), [GenBank](https://www.ncbi.nlm.nih.gov/genbank/), GFF3, [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md), [BED](https://samtools.github.io/hts-specs/BEDv1.pdf), [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf), [TSV](https://en.wikipedia.org/wiki/Tab-separated_values), [GFA](https://gfa-spec.github.io/GFA-spec/), HMMER, [MEME](https://meme-suite.org/), [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC), and [Newick](https://en.wikipedia.org/wiki/Newick_format) files automatically. Pair a streaming reader with a `|` pipeline to process files larger than RAM directly into `.bacz`:

```python
from baclib.io.auto import BioIO
from baclib.seq.gene import GeneFinder
from baclib.seq.models import Seqs
from baclib.seq.orf import Translator

# Detect format and compression automatically from the file contents
seqs = BioIO.read("assembly.fna.gz", Seqs)

# Stream a large genome collection through gene calling and translation straight to .bacz
pipe = GeneFinder(meta=True) | Translator()
chunks = BioIO.iter_batches("huge_cohort.fna.gz", Seqs, batch_size=256)
with pipe.to_store(chunks, "all_proteins.bacz") as store:
    print(f"Saved {len(store)} proteins into all_proteins.bacz")
```

### Read trimming, mapping, variant calling, and genome assembly

Load short or long sequencing reads with [Phred quality](https://en.wikipedia.org/wiki/Phred_quality_score) scores (or simulate realistic reads with `ReadSimulator` and platform `ErrorModel` presets), trim low-quality bases, map against an indexed reference, call variants (exportable to VCF), polish draft contigs, or assemble genomes from short reads (`Assembler`) or long reads (`SeederAssembler`):

```python
from baclib.graph.walks import SafeWalker
from baclib.io.auto import BioIO
from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.assembly import Assembler, WalkSpeller
from baclib.seq.models import Seqs
from baclib.seq.reads.models import Reads
from baclib.seq.reads.qc import ReadTrimmer
from baclib.seq.variants import Polisher, Variants

reads = BioIO.read("sample_R1.fq.gz", Reads, r2="sample_R2.fq.gz")
clean_reads = ReadTrimmer(min_mean_qual=20.0)(reads)

# Index a reference genome, map paired reads, and call variants
ref = BioIO.read("reference.fna.gz", Seqs)
mappings = ReadMapper()(clean_reads, MapIndexer()(ref))
variants = Variants.from_alignments(clean_reads, ref, mappings)

# Or assemble reads into contigs and polish them with the cleaned reads
draft = (Assembler(k=31, min_count=2, max_tip_len=62) | WalkSpeller(walker=SafeWalker()))(clean_reads)
polished = Polisher(rounds=2)(clean_reads, draft)
```

### Fast genome similarity (ANI), strain mixtures, and evolutionary trees

Estimate pairwise [Average Nucleotide Identity](https://en.wikipedia.org/wiki/Average_nucleotide_identity) ([sourmash](https://sourmash.readthedocs.io/)-style FracMinHash or Mash-style [MinHash](https://en.wikipedia.org/wiki/MinHash)), quantify mixed-strain abundances with `Pseudoaligner` and `Deconvolver`, or pipe straight from raw sequences to a phylogenetic tree with [Neighbor-Joining](https://en.wikipedia.org/wiki/Neighbor_joining) or [UPGMA](https://en.wikipedia.org/wiki/UPGMA) (with optional replicate branch support via `PhyloSupport`):

```python
from baclib.io.auto import BioIO
from baclib.phylo.inference import NeighborJoining
from baclib.seq.kmers.sketches import FracMinHashSketcher, SketchDistancer
from baclib.seq.models import Seqs

genomes = BioIO.read("genomes.fna.gz", Seqs)
sketcher = FracMinHashSketcher(k=15, scaled=50)
sketches = sketcher(genomes)
ani_matrix = sketches.ani(k=15)

# Or chain sketching, distance calculation, and tree building into one pipeline
tree_pipe = sketcher | SketchDistancer(k=15) | NeighborJoining()
trees = tree_pipe(genomes)
```

### Sequence alignment, protein family search, and motif scanning

Align DNA or protein sequences ([Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm), [block-aligner](https://github.com/Daniel-Liu-c0deb0t/block-aligner), and [WFA2](https://github.com/smarco/WFA2-lib)), search protein families with built-in HMMER 3.4 profile models, and scan sequences for binding-site motifs ([FIMO](https://meme-suite.org/meme/doc/fimo.html)-style [position weight matrices](https://en.wikipedia.org/wiki/Position_weight_matrix)) from the same `Seqs` batch:

```python
from baclib.seq.align.hmm import HmmAligner, HmmProfiles
from baclib.seq.align.motif import MotifScanner
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.score import SubstitutionMatrix

# Pairwise DNA alignment with CIGAR strings across both strands
alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, mode="wfa", emit_cigar=True, both_strands=True)(queries, targets)

# Search proteins against profile-HMM models and extract non-overlapping domains
hmms = HmmProfiles.from_seqs(seed_proteins)
hmm_hits = HmmAligner(max_evalue=1e-5)(hmms, proteins)
domains = hmm_hits.to_domains(len(proteins))

# Scan contigs on both strands for binding-site motifs
motif_hits = MotifScanner(max_pvalue=1e-4, both_strands=True)(motifs, contigs)
```

### Gene and protein clustering

Group related genes or proteins into families (in the style of [CD-HIT](https://sites.google.com/view/cd-hit) and [MMseqs2](https://github.com/soedinglab/MMseqs2)) by combining fast prefiltering, [BLOSUM62](https://en.wikipedia.org/wiki/BLOSUM) alignment checks, and either greedy representative clustering or [Leiden](https://en.wikipedia.org/wiki/Leiden_algorithm) graph communities:

```python
from baclib.graph.clustering import LeidenClusterer
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.clustering import AlignerClusterer

clusterer = AlignerClusterer(
    aligner=PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62),
    graph_clusterer=LeidenClusterer(resolution=1.0),
    min_identity=0.85,
    min_coverage=0.80,
)
clusters = clusterer(proteins)
print(f"Grouped {len(proteins)} proteins into {len(clusters)} gene families")
```

### Public database clients and zero-copy Polars / Arrow tables

Pull bacterial assemblies, plasmids, or annotations directly from [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/), [Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/), [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/), [Pathogenwatch](https://pathogen.watch/), [BIGSdb](https://bigsdb.readthedocs.io/), [DSMZ BacDive](https://bacdive.dsmz.de/), [KEGG](https://www.genome.jp/kegg/), [UniProt](https://www.uniprot.org/), [InterPro](https://www.ebi.ac.uk/interpro/), [PRODORIC](https://www.prodoric.de/), or [SeqHub](https://seqhub.org/) into ready-to-use baclib batches, then convert any batch straight to Polars or PyArrow with zero copies:

```python
import numpy as np
import polars as pl
from baclib.client.ncbi import NcbiDatasetsClient
from baclib.client.plsdb import PlsdbClient

with NcbiDatasetsClient() as ncbi:
    accs = np.array([b"GCF_000005845.2"], dtype="S")
    reports = ncbi.fetch_reports(accs)
    k12_genome = ncbi.fetch_seqs(accs)

with PlsdbClient() as plsdb:
    plasmids = plsdb.fetch_plasmids(np.array([b"NZ_CP031107.1"], dtype="S"))

# Convert any flat or ragged Batch straight to a Polars DataFrame without copying memory
df = pl.from_arrow(reports)
```

## Where to Go Next

- **[baclib: The Sharp Bits](https://tomdstanton.github.io/baclib/tutorials/sharp-bits/):** coming from [Biopython](https://biopython.org/) or standard Python? Start here to learn how to think in columns, ASCII byte arrays, and batches.
- **[Architecture](https://tomdstanton.github.io/baclib/architecture/):** how `Struct`, `Batch`, `View`, `.bacz`, and the Rust core fit together under the hood.
- **[Performance Benchmarks](https://tomdstanton.github.io/baclib/benchmarks/):** interactive speed and memory benchmarks across baclib's core operations.
- **[Machine Learning with baclib](https://tomdstanton.github.io/baclib/tutorials/ml/):** sequence tokenizers, batch data loaders, graph inputs, and zero-copy JAX, PyTorch, and Apple MLX tensor conversion.
- **[Python API Reference](https://tomdstanton.github.io/baclib/reference/baclib/)** and **[Rust Core API (`baclib_core`)](https://tomdstanton.github.io/baclib/rust/baclib_core/index.html):** full auto-generated module documentation.
- **[Contributing](https://tomdstanton.github.io/baclib/contributing/)** and **[Releases](https://tomdstanton.github.io/baclib/releases/):** local dev setup and changelog.
- **Using baclib with AI agents:** the repository ships an agent skill in `skills/baclib/` with verified API maps and runnable idioms; run `just skill-install` from a local checkout to symlink it into `~/.agents/skills/baclib`.
