# IO, Biological Formats, TSV & `.bacz` Stores

baclib parses and serializes biological files directly into read-only [NumPy](https://numpy.org/) [Structure of Arrays (SoA)](https://en.wikipedia.org/wiki/AoS_and_SoA) `Batch` containers via [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) and [Rayon](https://github.com/rayon-rs/rayon) kernels. Use `baclib.io.auto.BioIO` for format-agnostic reads, streaming, and writes, and use `.bacz` v2 archives with `baclib.io.store.BatchStore` for cohort-scale random access.

## Unified Auto-Sniffing I/O (`BioIO`)

`baclib.io.auto.BioIO` is a static namespace dispatching to all registered readers and writers by header magic or file extension (`baclib.io.base.BioFormat`):

- **Primary entrypoints**: `BioIO.read(source, as_type=None, *, r2=None, fmt=None, limit=None, **kwargs)`, `BioIO.iter_batches(source, as_type=None, *, r2=None, batch_size=4096, fmt=None, **kwargs)`, `BioIO.write(dest, data, *, fmt=None, compression=None, **kwargs)`, and `BioIO.to_bytes(data, *, fmt=None, compression=None, **kwargs)`.
- **No `read_<type>()` shortcuts**: Pass the target `Batch` class as the second positional argument (for example `BioIO.read(path, Seqs)` or `BioIO.read(path, Features)`). Passing `as_type=None` returns the format's native batch type; specifying a compatible `as_type` coerces across formats (for example `Seqs` from [GenBank](https://www.ncbi.nlm.nih.gov/genbank/), [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md), or [GFA](https://gfa-spec.github.io/GFA-spec/)).
- **Paired-end FASTQ**: Pass `r2` to load or stream synchronized mate pairs directly via `BioIO.read(r1, Reads, r2=r2)` or `BioIO.iter_batches(r1, Reads, r2=r2, batch_size=4096)`.
- **Format sniffing & handle control**: Call `BioIO.sniff(source)` or `BioIO.sniff_bytes(peek)` to inspect `BioFormat` non-destructively, or use `BioIO.open(target, mode="r")`, `BioIO.open_reader(source)`, and `BioIO.open_writer(dest)` as context managers.
- **Transparent compression**: Reading automatically detects and peels [gzip](https://www.gnu.org/software/gzip/) (`.gz`), [bzip2](https://sourceware.org/bzip2/) (`.bz2`), [XZ](https://tukaani.org/xz/) (`.xz`), and [Zstandard](https://facebook.github.io/zstd/) (`.zst`) from magic bytes while keeping zero-copy memory mapping for uncompressed files and parallel frame decoding for seekable `.zst`. Writing infers compression from the destination suffix or accepts `compression="gz"`, `"bz2"`, `"xz"`, or `"zst"`.
- **Standard streams**: Pass `"-"` or `"/dev/stdin"` as a source (`BioIO.is_stdin`) and `"-"` or `"/dev/stdout"` as a destination (`BioIO.is_stdout`, supplying `fmt=` explicitly when writing to stdout).

## Format Reader & Writer Catalog

| Format | Reader / Writer Symbols | Native `Batch` | Key Notes |
| :--- | :--- | :--- | :--- |
| [FASTA](https://en.wikipedia.org/wiki/FASTA_format) | `baclib.io.fasta.FastaReader` / `baclib.io.fasta.FastaWriter` | `Seqs` | `truncate_id=True`, `uppercase=True`; writer accepts `use_indices=True`. |
| [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) | `baclib.io.fastq.FastqReader` / `baclib.io.fastq.FastqWriter` | `Reads` | `interleaved="auto"` peeks 64 KiB; `from_paired(r1, r2)` reads dual streams; `bloom=` (plus optional `seeder=`, `min_hits=`, `pair_mode="any"` or `"both"`) runs in-Rust [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) sieving; `FastqWriter.to_paired_files` splits R1, R2, and unpaired reads. |
| [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) | `baclib.io.genbank.GenBankReader` (read-only) | `AnnotatedSeqs` | Extracts topology (`circular`), sequences, features, and qualifiers; serialize via `GffWriter`. |
| [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) / GTF | `baclib.io.gff.GffReader` / `baclib.io.gff.GffWriter` | `AnnotatedSeqs` / `Features` | `load_features()` and `iter_feature_batches()` stream features without sequences; supports embedded `##FASTA` blocks. |
| [GFA](https://gfa-spec.github.io/GFA-spec/) | `baclib.io.gfa.GfaReader` / `baclib.io.gfa.GfaWriter` | `Assemblies` | Preserves unitig sequences, overlap links, paths/walks, and `expand_twins`. |
| [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) | `baclib.io.bed.BedReader` / `baclib.io.bed.BedWriter` | `Features` / `Intervals` | `BedReader.parse_intervals` and `BedReader.parse_with_chroms`; BED3 or BED6 writing. |
| [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) | `baclib.io.paf.PafReader` / `baclib.io.paf.PafWriter` | `PairwiseAlignments` | Parses and writes alignment coordinates, `mapq`, and `cg:Z:` CIGAR tags. |
| [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) | `baclib.io.vcf.VcfReader` / `baclib.io.vcf.VcfWriter` | `Variants` | Columnar variant records, alleles, depth, and quality scores. |
| [HMMER](http://hmmer.org/) v3 | `baclib.io.hmm.HmmReader` / `baclib.io.hmm.HmmWriter` | `HmmProfiles` | Plan-7 profile HMMs (`.hmm`) for `HmmAligner`. |
| [MEME](https://meme-suite.org/) / [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC) | `baclib.io.motif.MemeReader`, `baclib.io.motif.MemeWriter`, `baclib.io.motif.TransfacReader`, `baclib.io.motif.TransfacWriter` | `Motifs` | Position probability and frequency matrices for `MotifScanner`. |
| [Newick](https://en.wikipedia.org/wiki/Newick_format) | `baclib.io.newick.NewickReader` / `baclib.io.newick.NewickWriter` | `PhyloTrees` | Parenthetic phylogenetic trees with branch lengths and support values. |
| `.npy` / `.npy.zst` | `baclib.io.array.NpyReader` / `baclib.io.array.NpyWriter` | NumPy `ndarray` | O(1)-RAM streaming axis-0 appends (`compress=True` writes seekable `.npy.zst`) and random access (`read_slice`, `gather_rows`, `iter_chunks`). |
| Delimited table | `baclib.io.tabular.TabularReader` (abstract) / `baclib.io.tabular.TabularWriter` | Any `Batch` | Rayon-parallel columnar TSV/CSV parser (`parse_columns`, `parse_grid`) and formatter backing `BedReader`/`BedWriter`, `PafReader`/`PafWriter`, and `VcfWriter`. |
| `.bacz` v2 | `baclib.io.bacz.BaczReader` / `baclib.io.bacz.BaczWriter` | Any columnar `Batch` | Forward-only Row-Group streaming; random access via `baclib.io.store.BatchStore`. |

## Delimited I/O with `TabularReader` & `TabularWriter`

`baclib.io.tabular.TabularWriter` formats any `Batch` or `RaggedBatch` directly in Rust by auto-discovering 1D columns and recursively flattening nested non-ragged `Batch` fields (skipping raw ragged tapes and shared metadata):

- **Classmethod shortcuts**: `TabularWriter.to_bytes(data, ...)`, `TabularWriter.to_file(dest, data, *, compression=None, ...)`, and `TabularWriter.from_store(source, dest, *, compression=None, ...)` (streams a `.bacz` path or open `BatchStore` directly to delimited text in bounded RAM).
- **Formatting options**: `columns=` (ordered column subset), `sep=` (default `b"\t"`, accepts `bytes` or `str`), `float_precision=` (0 to 15, default 6), `header=` (default `True`), and `na_rep=` (default `b"NA"`).
- **Custom domain writers**: Subclass `TabularWriter`, declare `COLUMNS`, override `_extract_columns(batch, names)`, and emit derived columns with `TabularWriter.const_column`, `TabularWriter.ragged_column`, `TabularWriter.optional_trailing`, and `TabularWriter.format_flags`.
- **Parallel delimited parsing (`TabularReader`)**: Call `TabularReader.parse_columns(raw, specs, sep=b"\t", skip_header=False, min_cols=1, comment_prefixes=(b"#",), limit=None)` with `TabularSpec.col(...)` / `TabularSpec.tag(...)` (including zero-copy `TabularSpec.SPANS`) or `TabularReader.parse_grid(raw, sep=b"\t", has_header=True, has_row_ids=True, as_float=False)` for 2D rectangular matrices. Subclass `TabularReader`, set `SPECS`, and implement `_build_batch(raw_u8, n_rows, cols)` for streaming domain formats.

## `.bacz` v2 Persistence, `BatchStore` & Seekable Zstandard

`.bacz` v2 is a single-file, 8-byte-aligned columnar archive layered over [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) (with an RFC 8878 0x8F92EAB1 seek table). Choose the access layer by workload:

- **One-shot snapshots**: Call `batch.save(path, *, compress=True, level=3, frame_size=65_536, row_group_size=65_536)` (`baclib.struct.Struct.save`) and `BatchCls.load(path)` (`baclib.struct.Struct.load`) for atomic persistence of any `Struct` or `Batch` (writing to a sibling temporary file and committing via `os.replace`).
- **Out-of-core streaming**: Use `baclib.io.bacz.BaczWriter(dest, batch_cls=None, *, row_group_size=65_536, compress=True)` to flush bounded Row Groups to disk or stdout, and `baclib.io.bacz.BaczReader` to stream Row Groups sequentially via `iter_batches(batch_size=None)` with zero backward seeks.
- **Random-access columnar store**: Open any `.bacz` archive in O(1) RAM with `baclib.io.store.BatchStore.open(path, batch_cls=None)` (or `BatchStore.from_batch(...)` / `BatchStore.from_bytes(...)`) for [Apache Parquet](https://parquet.apache.org/)-style access:
  - `store.read_column(name)`: projects a single column across all Row Groups without decompressing unrelated payload streams.
  - `store.read_range(start, count)` and `store[a:b]`: locates touched Row Groups in O(log R) time and decodes only overlapping slices.
  - `store.key_index()`, `store.index(key_or_keys)`, `b"id" in store`, `store[b"id"]`, and `store[[b"a", b"b"]]`: lazily indexes the primary byte-key column in O(1) without touching sequence or graph payloads.
  - `store.iter_batches(batch_size=None)`: yields complete Row Groups (when `batch_size=None`) or fixed-size windows; `store.to_batch()` materializes the full archive.
- **Low-level Seekable Zstandard**: Use `baclib.io.zstd.SeekableZstd` (`open`, `compress`, `decompress`, `decompress_file`) and `baclib.io.zstd.SeekableZstdFile` (`seek`, `read_ranges`, `flush_frame`) for arbitrary multi-frame random-access byte streams.

## Examples

### Paired FASTQ Loading, Bloom Sieving, Compressed FASTA & TSV Export

```python
from pathlib import Path
from baclib.hashing import BloomFilter
from baclib.io.auto import BioIO
from baclib.io.base import BioFormat
from baclib.io.fastq import FastqReader
from baclib.io.tabular import TabularReader, TabularSpec, TabularWriter
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads.models import Reads

# Write compressed paired FASTQ files and load lockstep via BioIO.read(..., Reads, r2=...)
r1_path, r2_path = Path("sample_R1.fq.gz"), Path("sample_R2.fq.gz")
r1_raw = b"@r1/1\nATGCGTACGTAGCTAGCTAG\n+\nIIIIIIIIIIIIIIIIIIII\n@r2/1\nCCCCCCCCCCCCCCCCCCCC\n+\nIIIIIIIIIIIIIIIIIIII\n"
r2_raw = b"@r1/2\nCTAGCTAGCTACGTACGCAT\n+\nHHHHHHHHHHHHHHHHHHHH\n@r2/2\nGGGGGGGGGGGGGGGGGGGG\n+\nHHHHHHHHHHHHHHHHHHHH\n"
BioIO.write(r1_path, BioIO.read(r1_raw, Reads))
BioIO.write(r2_path, BioIO.read(r2_raw, Reads))

assert BioIO.sniff(r1_path) is BioFormat.FASTQ
paired = BioIO.read(r1_path, Reads, r2=r2_path)
assert len(paired) == 4 and paired.n_pairs == 2

# Pre-sieve paired FASTQ directly inside Rust using a minimizer BloomFilter
target = Seqs.from_parts([b"NC_000913.3_wzy"], [b"ATGCGTACGTAGCTAGCTAG"])
seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=7, w=3, canonical=True)
bf = BloomFilter.from_hashes(seeder(target).hashes, fpr=0.001)
with FastqReader.from_paired(r1_path, r2_path, bloom=bf, seeder=seeder, pair_mode="any") as reader:
    recruited = reader.load()
assert recruited.n_pairs == 1 and recruited[0].id == b"r1"

# Export flat metadata columns to CSV via to_bytes and to_file, then parse back in Rust
csv_bytes = TabularWriter.to_bytes(recruited, columns=("ids", "lengths"), sep=",", float_precision=3, header=True)
assert csv_bytes == b"ids,lengths\nr1,20\nr1,20\n"
n_rows, _, (parsed_ids, parsed_lens) = TabularReader.parse_columns(
    csv_bytes,
    (TabularSpec.col(0, bytes), TabularSpec.col(1, "int32")),
    sep=b",",
    skip_header=True,
)
assert n_rows == 2 and parsed_ids.tolist() == [b"r1", b"r1"] and parsed_lens.tolist() == [20, 20]
TabularWriter.to_file(Path("recruited.tsv"), recruited, columns=("ids", "lengths"), header=False)
assert Path("recruited.tsv").read_bytes() == b"r1\t20\nr1\t20\n"
```

### Multi-Row-Group `.bacz` v2, `BatchStore`, `NpyWriter` & `SeekableZstd`

```python
from pathlib import Path
import numpy as np
from baclib.io.array import NpyReader, NpyWriter
from baclib.io.bacz import BaczReader, BaczWriter
from baclib.io.store import BatchStore
from baclib.io.tabular import TabularWriter
from baclib.io.zstd import SeekableZstd
from baclib.seq.models import Seqs

# Stream two Row Groups (row_group_size=2) atomically into a Seekable Zstandard .bacz archive
archive = Path("contigs.bacz")
chunk_a = Seqs.from_parts([b"dnaA", b"recA", b"rpoB"], [b"ATGTCACTTTCG", b"ATGGCTATCGAC", b"ATGGTTTACTCC"])
chunk_b = Seqs.from_parts([b"wzy"], [b"ATGAACAAACCATAA"])

with BaczWriter(archive, Seqs, row_group_size=2, compress=True) as writer:
    writer.write(chunk_a)
    writer.write(chunk_b)
    assert writer.n_rows == 4

# Forward-only streaming via BaczReader aligns yields with Row Groups
with BaczReader.from_file(archive) as reader:
    rg_sizes = [len(rg) for rg in reader.iter_batches(batch_size=None)]
assert rg_sizes == [2, 2]

# Open in O(1) RAM via BatchStore for column projection, range reads, and O(1) key lookup
with BatchStore.open(archive, Seqs) as store:
    assert store.n_rows == 4 and store.n_row_groups == 2 and store.is_compressed
    assert store.read_column("lengths").tolist() == [12, 12, 12, 15]
    assert store.read_range(1, 2).ids.tolist() == [b"recA", b"rpoB"]
    assert store.key_index().get(b"wzy") == 3 and store.index(b"wzy") == 3 and b"dnaA" in store
    assert store[b"wzy"].seq.tobytes() == b"ATGAACAAACCATAA"
    assert store[[b"rpoB", b"dnaA"]].ids.tolist() == [b"rpoB", b"dnaA"]
    full = store.to_batch()
    assert len(full) == 4

    # Stream directly from BatchStore into a compressed TSV file
    tsv_path = Path("contigs.tsv.zst")
    TabularWriter.from_store(store, tsv_path, columns=("ids", "lengths"))
    assert b"dnaA\t12\n" in SeekableZstd.decompress(tsv_path.read_bytes())

# One-shot Struct.save / Batch.load and streaming seekable .npy.zst arrays
snap_path = Path("snapshot.bacz")
full.save(snap_path, row_group_size=2)
assert Seqs.load(snap_path).ids.tolist() == [b"dnaA", b"recA", b"rpoB", b"wzy"]

npy_path = Path("gc.npy.zst")
with NpyWriter(npy_path, compress=True) as nw:
    nw.write(full.gc_contents())
with NpyReader(npy_path) as nr:
    assert nr.shape == (4,) and np.allclose(nr.read_slice(0, 4), full.gc_contents())
```
