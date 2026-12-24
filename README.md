<div align="center">
  <h1>baclib</h1>
  <p><b>High-performance Python library for bacterial genomics</b></p>
  <p>
    <a href="https://github.com/tomdstanton/baclib/actions/workflows/ci.yml"><img
    src="https://github.com/tomdstanton/baclib/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="https://pypi.org/project/baclib/"><img src="https://img.shields.io/pypi/v/baclib" alt="PyPI"></a>
    <a href="https://pypi.org/project/baclib/"><img src="https://img.shields.io/pypi/pyversions/baclib" alt="Python
    3.14+"></a>
    <a href="https://tomdstanton.github.io/baclib/"><img src="https://img.shields.io/badge/docs-online-blue"
    alt="Docs"></a>
    <a href="https://github.com/tomdstanton/baclib/blob/main/LICENSE"><img
    src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="License: GPL-3.0"></a>
  </p>
</div>

---

> [!CAUTION]
> `baclib` is currently under alpha-phase construction, whilst everything is tested before commit,
> the API may experience frequent breaking changes before `1.0`.

Writing microbial genomics tools in Python has usually forced an annoying trade-off:

- **Pure-Python bioinformatics libraries** (like Biopython) wrap every sequence, base, and feature in its own heavy Python object. That is fine for a handful of genes, yet it burns gigabytes of RAM and slows to a crawl once you load a few thousand bacterial genomes.
- **Subprocess glue scripts** stitch together external command-line tools (`prodigal`, `hmmer`, `minimap2`, `mash`, `mcl`), dumping temporary FASTA and TSV files to disk and re-parsing text back into Python at every step.

`baclib` gives you both speed and clean Python ergonomics in a single install. Your data stays in compact, read-only `numpy` columns, while all the heavy lifting (gene prediction, sequence alignment, Profile-HMM searches, k-mer sketching, motif scanning, sparse graphs, phylogenetics, and compressed streaming I/O) runs inside compiled Rust and C engines across all your CPU cores. Even better, `numpy` is the **only** runtime Python dependency.

## Quickstart

Requires **Python 3.14+**. Install `baclib` from PyPI:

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
> **Explicit submodule imports:** `baclib` keeps every `__init__.py` file empty (`0` bytes) on purpose, so importing one class never drags in the whole library on startup. Import classes directly from their defining module, like `from baclib.seq.models import Seqs` or `from baclib.io.auto import BioIO`.

## Core Concepts, Plain and Simple

<img align="right" src="https://i.imgflip.com/b8ax0h.jpg" alt="arrays everywhere" width="360">

`baclib` is designed around a batched, **array-first** architecture. Think of every dataset as an immutable collection of columns, implemented as plain `numpy` arrays.

This lets us run the same operation across thousands of sequences, genes, or graphs at once, a trick called **vectorisation**. It fits microbial genomics like a glove, because most analyses run the exact same calculation over thousands of small chromosomes, plasmids, or coding sequences rather than one giant genome at a time.

Everything in `baclib` is built from four simple ideas.

<br clear="right"/>

### 1. `Struct`, frozen array containers that talk straight to Rust

Think of [`Struct`](https://tomdstanton.github.io/baclib/reference/baclib/struct/) as a supercharged, read-only Python `@dataclass` made for `numpy` arrays. When you build one, `baclib` checks its array types and shapes, lays the bytes out contiguously, and locks every array against accidental mutation. Because the memory is guaranteed not to move or change under its feet, Python can hand the raw pointer straight into our Rust kernels with **zero copying**. Every `Struct` also knows how to save and reload itself via `.save()`, `.load()`, `.to_bytes()`, and `.from_bytes()`.

### 2. `Batch` and `RaggedBatch`, spreadsheets and tapes instead of millions of tiny boxes

Instead of storing 100,000 intervals or genes as a Python `list` of 100,000 tiny objects, a `Batch` (like `Intervals` or `Features`) stores one contiguous `numpy` column per field, just like a spreadsheet.

Biological sequences have different lengths, so a `RaggedBatch` (like `Seqs`, `Reads`, `Genes`, or `Sketches`) packs all the letters end-to-end onto one long byte tape alongside two bookmark columns, `offsets` and `lengths`:

```python
# Contiguous slices share the underlying tape without copying a single base
subset = contigs[100:500]
long_contigs = contigs.filter(contigs.lengths >= 1_000)
```

### 3. `View`, a tiny window into a single row

Indexing one record (`seq = contigs[0]` or `gene = genes[42]`) does **not** copy bytes out into a fresh Python object. Instead, it hands you a tiny 48-byte `View` cursor pointing straight at row `42` of the parent `Batch`, so you still get friendly per-record properties (`seq.id`, `len(seq)`, `gene.interval`) without paying per-record memory overhead.

### 4. `Tool` and `Pipeline`, snap-together engines that stream past RAM

Every algorithm in `baclib` (`GeneFinder`, `PairwiseAligner`, `HmmAligner`, `MotifScanner`, `FracMinHashSketcher`, `LeidenClusterer`, `UPGMA`) is an immutable, callable `Tool` that takes a `Batch` in and returns a `Batch` out.

- **Chain stages with `|`:** `pipe = GeneFinder(meta=True) | Translator()` checks that stage outputs match the next stage's inputs before touching a single sequence.
- **Pin a reference database:** two-input tools support `.bind_targets(...)` or `.bind_queries(...)`, turning a search against a fixed reference or HMM library into a reusable single-input tool.
- **Process datasets larger than RAM:** call `.stream(source)` or `.to_store(source, "out.bacz")` to run any streamable tool or pipeline chunk by chunk in bounded memory, like `pipe.to_store(BioIO.iter_batches("huge.fna.gz", Seqs), "proteins.bacz")`.

> [!NOTE]
> **Zero-copy handoff to Polars, PyArrow, JAX, PyTorch, and MLX:** every `Batch` implements the Apache Arrow C Stream protocol (`__arrow_c_stream__`), so `polars.from_arrow(genes)` and `pyarrow.table(genes)` work out of the box without copying columns. Every `Struct` and `Batch` also exports cached `NamedTuple` PyTrees via `.to_jax()`, `.to_torch()`, and `.to_mlx()` and imports DLPack tensors back via `Cls.from_tensors(...)` (see the [Machine Learning tutorial](https://tomdstanton.github.io/baclib/tutorials/ml/)).

## The `.bacz` File Format

[`.bacz`](https://tomdstanton.github.io/baclib/reference/baclib/io/bacz/) is `baclib`'s single-file save format, tailored for microbial genomics.

It saves `Struct`s and large columnar datasets in their exact ready-to-use array layout, compressed in independent chunks with a table of contents at the end so you can jump straight to any record or column without unpacking the whole file.

Standard compressed files (like `.fasta.gz` or `.csv.gz`) are like a **rolled-up scroll**: to reach record #5,000,000, your computer has to unroll and read records 1 through 4,999,999 from the start, converting text back into numbers every single time.

A `.bacz` file is like a **book with an index in the back**:

```text
+---------------+-------------------------------------+--------------------+-------------------+
| Header (8 B)  | Independent Compressed Chapters     | Back-of-Book Index | Zstd Seek Table   |
| BACZ v1 magic | (Row Groups, 1 column per frame)    | schema + offsets   | frame byte map    |
+---------------+-------------------------------------+--------------------+-------------------+
```

- **Works on datasets bigger than your RAM:** open a 50 GB archive on a normal laptop with [`BatchStore.open`](https://tomdstanton.github.io/baclib/reference/baclib/io/store/), grab a single item (`store[42_000]`), look up by ID (`store[b"NC_000913.3_cirA"]`), pull just one column (`store.read_column("lengths")`), or loop through manageable chunks (`store.iter_batches()`) without ever loading the whole file into memory.
- **No slow text re-parsing:** unlike FASTA, GFF, or CSV, where loading means splitting lines and turning text characters back into numbers, `.bacz` stores the exact binary arrays `Struct` and Rust already use. If saved uncompressed (`compress=False`), the operating system can memory-map it almost instantly in place without copying bytes into RAM.
- **Safe to share (no pickle):** Python's built-in `.pkl` files can execute hidden malicious code when loaded and often break when code moves around. `.bacz` stores only raw array data and a plain field table, so opening an untrusted file can never execute code.
- **Small files using standard Zstandard:** compressed `.bacz` files use standard multi-frame Zstandard (`zstd`) under the hood, giving you smaller files and much faster decompression than `.gz` whilst keeping random access intact.

```python
from baclib.io.store import BatchStore, BatchWriter
from baclib.seq.models import Seqs

# Simple one-liner for a single batch in memory
seqs.save("cohort.bacz")
reloaded = Seqs.load("cohort.bacz")

# Or stream arbitrarily large cohorts into an indexed, out-of-core store
with BatchWriter("big_cohort.bacz", Seqs, row_group_size=10_000) as writer:
    writer.write(seqs)

with BatchStore.open("big_cohort.bacz", Seqs) as store:
    lengths = store.read_column("lengths")  # reads only the lengths column
    one_seq = store[b"NC_000913.3_dnaA"]  # instant lookup by sequence ID
    window = store[100:200]  # decompresses only touched chunks
```

| Feature | `.bacz` (`baclib`) | `.fasta.gz` / `.gff.gz` | `pickle` (`.pkl`) | Parquet | HDF5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random row access while compressed | **Yes** | No | No | Yes | Partial |
| Read a single column without full unpack | **Yes** | No | No | Yes | Yes |
| Native ragged seqs, graphs & `Struct`s | **Yes** | Text only | Fragile | Manual | Manual |
| Safe to open untrusted files | **Yes** | Yes | **No** | Yes | Yes |
| Extra Python dependencies | **None** (`numpy` only) | None | None | `pyarrow` | `h5py` + C lib |

## What You Can Build

### 1. Auto-sniffing file I/O and out-of-core streaming

[`BioIO`](https://tomdstanton.github.io/baclib/reference/baclib/io/auto/) peeks magic bytes to strip `.gz`, `.zst`, `.bz2`, or `.xz` compression and auto-detects FASTA, FASTQ, GenBank, GFF, PAF, VCF, GFA, HMM, MEME, and Newick files automatically. Pair a streaming reader with a `|` pipeline to process files larger than RAM directly into `.bacz`:

```python
from baclib.io.auto import BioIO
from baclib.seq.gene import GeneFinder
from baclib.seq.models import Seqs
from baclib.seq.orf import Translator

# Auto-detect format and compression from file bytes
seqs = BioIO.read("assembly.fna.gz", Seqs)

# Stream a huge multi-FASTA through gene calling + translation straight to .bacz
pipe = GeneFinder(meta=True) | Translator()
chunks = BioIO.iter_batches("huge_cohort.fna.gz", Seqs, batch_size=256)
with pipe.to_store(chunks, "all_proteins.bacz") as store:
    print(f"Streamed {len(store)} proteins into all_proteins.bacz")
```

### 2. Fast k-mer sketching, ANI, and phylogenetic trees

Estimate pairwise Average Nucleotide Identity (`sourmash`-style FracMinHash or `Mash`-style MinHash) and pipe straight from raw sequences to a phylogenetic tree in three chained stages:

```python
from baclib.phylo.inference import UPGMA
from baclib.seq.kmers.sketches import FracMinHashSketcher, SketchDistancer

sketcher = FracMinHashSketcher(k=15, scaled=50)
sketches = sketcher(genomes)
ani_matrix = sketches.ani(k=15)

# Or snap sketching, distance calculation, and tree inference into one pipeline
tree_pipe = sketcher | SketchDistancer(k=15) | UPGMA()
trees = tree_pipe(genomes)
```

### 3. SIMD sequence alignment, Profile-HMMs, and motif scanning

Run exact gap-affine wavefront alignment (`WFA2`), adaptive `block-aligner`, striped Smith-Waterman searches, vendored HMMER 3.4 Plan-7 Profile-HMM domain annotation, and two-strand `FIMO`-grade PWM motif scanning from the same `Seqs` batch:

```python
from baclib.seq.align.hmm import HmmAligner, HmmProfiles
from baclib.seq.align.motif import MotifScanner
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.score import SubstitutionMatrix

# Exact gap-affine pairwise alignment with CIGARs across both strands
alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, mode="wfa", emit_cigar=True)(queries, targets)

# Vendored HMMER 3.4 Profile-HMM domain search
hmms = HmmProfiles.from_seqs(seed_proteins)
hmm_hits = HmmAligner(max_evalue=1e-5)(hmms, proteins)
domains = hmm_hits.to_domains(len(proteins))

# Two-strand SIMD PWM motif scanning with exact TFM-PVALUE thresholds and BH q-values
motif_hits = MotifScanner(pvalue=1e-4, both_strands=True)(contigs, motifs)
```

### 4. Pan-genome protein clustering and graph communities

Cluster homologous genes or proteins (in the style of CD-HIT and MMseqs2) by combining fast prefiltering, `BLOSUM62` SIMD alignment verification, and either parallel greedy cover or multi-level Leiden graph clustering:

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

### 5. Public database clients and zero-copy Polars / Arrow handoff

Pull bacterial assemblies, plasmids, or annotations directly from NCBI Datasets, Entrez, PLSDB 2025, Pathogenwatch, KEGG, UniProt, or InterPro into ready-to-use `baclib` batches, then hand any batch straight to Polars or PyArrow with zero copies:

```python
import polars as pl
from baclib.client.ncbi import NcbiDatasetsClient
from baclib.client.plsdb import PlsdbClient

with NcbiDatasetsClient() as ncbi:
    k12_genome = ncbi.fetch_seqs("GCF_000005845.2")

with PlsdbClient() as plsdb:
    plasmids = plsdb.fetch_plasmids(["NZ_CP009273.1"])

# Hand any Batch straight to Polars via __arrow_c_stream__ without copying memory
df = pl.from_arrow(genes)
```

## Where to Go Next

- **[Architecture & Invariants](https://tomdstanton.github.io/baclib/architecture/):** how `Struct`, `Batch`, `View`, and the Rust C-ABI fit together under the hood.
- **[Performance Benchmarks](https://tomdstanton.github.io/baclib/benchmarks/):** interactive throughput, latency, and shallow wrapper memory footprint benchmarks across all 17 core kernels.
- **[Machine Learning with `baclib`](https://tomdstanton.github.io/baclib/tutorials/ml/):** out-of-core sequence tokenizers, DataLoaders, strobemer bags, synteny GNNs, and zero-copy JAX, PyTorch, and Apple MLX bridges.
- **[Python API Reference](https://tomdstanton.github.io/baclib/reference/baclib/)** and **[Rust Core API (`baclib_core`)](https://tomdstanton.github.io/baclib/rust/baclib_core/index.html):** full auto-generated module documentation.
- **[Contributing](https://tomdstanton.github.io/baclib/contributing/)** and **[Releases](https://tomdstanton.github.io/baclib/releases/):** local dev setup and changelog.
