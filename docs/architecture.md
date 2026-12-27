---
title: Architecture
description: How Struct, Batch, RaggedBatch, View, BitPacked, Tool, .bacz, and the zero-copy Rust C-ABI fit together in baclib.
author: Tom Stanton
icon: lucide/layers
---

# How baclib Works Under the Hood

Most bioinformatics code spends far more time allocating tiny Python objects, parsing text, and copying memory than doing actual biology. baclib avoids that overhead by keeping every dataset in flat, read-only [NumPy](https://numpy.org/) columns ([Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA)) and passing raw pointers straight into compiled [Rust](https://www.rust-lang.org/) kernels with zero copies.

## Structure of Arrays (`Struct`, `Batch`, `RaggedBatch`, `Graphs`)

Every data container in baclib inherits from [`Struct`][baclib.struct.Struct]. Defining a subclass automatically turns it into a frozen, slotted dataclass and normalizes every array field on construction so it is native-endian, C-contiguous, rank-checked, and read-only (`writeable = False`). Because the bytes cannot move or mutate underneath you, slicing is safe and handing arrays to Rust never requires defensive copies.

- **[`Batch`][baclib.struct.Batch]** holds fixed-width columns of length $N$ (such as [`Intervals`][baclib.interval.Intervals] or [`Features`][baclib.seq.models.Features]), like a lightweight typed table.
- **[`RaggedBatch`][baclib.struct.RaggedBatch]** stores variable-length records (such as [`Seqs`][baclib.seq.models.Seqs], [`Reads`][baclib.seq.reads.models.Reads], [`Cigars`][baclib.seq.align.cigar.Cigars], or [`Sketches`][baclib.seq.kmers.sketches.Sketches]) by concatenating all values onto one flat tape alongside integer `offsets` and `lengths` columns. Contiguous slices like `seqs[100:500]` reuse the underlying tape without copying a byte, while boolean masks and index arrays gather selected spans into a freshly compacted tape.
- **[`Graphs`][baclib.graph.models.Graphs]** packs batches of sparse or bidirected graphs (like [`Assemblies`][baclib.seq.assembly.Assemblies] or [`Genomes`][baclib.seq.genome.Genomes]) in [Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) (CSR) layout so whole cohorts travel in one flat batch.

Because every column is already a standard contiguous NumPy array, every `Batch` exchanges columns zero-copy with [Apache Arrow](https://arrow.apache.org/) via `__arrow_c_stream__` (for [Polars](https://pola.rs/) and [PyArrow](https://arrow.apache.org/docs/python/)) and exports cached `NamedTuple` PyTrees for [JAX](https://docs.jax.dev/), [PyTorch](https://pytorch.org/), and [Apple MLX](https://ml-explore.github.io/mlx/) with [DLPack](https://dmlc.github.io/dlpack/latest/) round-trips via [`Struct.from_tensors`][baclib.struct.Struct.from_tensors].

## Cursors and Bit-Packed Words (`View`, `Column`, `BitPacked`)

Working with raw columns everywhere can get tedious when you just want to inspect a single record. Indexing a `Batch` (`seq = contigs[42]`) returns a lightweight 48-byte [`View`][baclib.struct.View] cursor storing only `(batch, index)`. Properties declared with [`Column`][baclib.struct.Column] descriptors read straight from the parent columns without copying bytes into a fresh Python object.

When each record needs several small flags or small integers (such as read pairing, chemistry, and run IDs in [`ReadInfo`][baclib.seq.reads.models.ReadInfo], CIGAR operations and lengths in [`CigarStep`][baclib.seq.align.cigar.CigarStep], or graph node/edge metadata), baclib packs them into a single 32-bit or 64-bit integer word using [`BitPacked`][baclib.bitfield.BitPacked] and [`BitField`][baclib.bitfield.BitField]. The exact same bit layout is shared between Python and Rust so flags never burn extra columns or cache lines.

## Composable Engines (`Tool` and `Pipeline`)

Every batch algorithm in baclib subclasses [`Tool`][baclib.pipeline.Tool] or [`Pipeline`][baclib.pipeline.Pipeline]:

- **One callable interface:** configure an immutable engine once, then call it directly (`genes = GeneFinder(meta=True)(contigs)`).
- **Checked composition with `|`:** chaining `GeneFinder(meta=True) | Translator() | Tokenizer()` checks input and output `Batch` types up front before running a single record.
- **Database binding:** two-input tools support `.bind_targets(...)` and `.bind_queries(...)` so searches against a pre-built [`MapIndex`][baclib.seq.align.mapper.MapIndex] or [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] behave like single-input stages.
- **Out-of-core streaming:** streamable tools and pipelines expose `.stream(source)` and `.to_store(source, "out.bacz")` to run chunk by chunk in bounded memory.

## Zero-Copy Rust C-ABI Bridge (`baclib_core`)

All heavy loops (gene calling, pairwise and Profile-HMM alignment, k-mer hashing, read mapping, de Bruijn assembly, sparse matrix algebra, graph clustering, phylogenetics, and file parsing) live in the compiled `baclib_core` Rust extension.

```mermaid
flowchart LR
    A["Python Batch (Read-Only Contiguous NumPy)"] --> B["Zero-Copy C-ABI Borrow (BlSeqsView / BlRaggedView / BlCsrView)"]
    B --> C["baclib_core Rust SIMD & Rayon Pool (AVX2 / NEON)"]
    C --> D["BlBuf Ownership Transfer (PEP 688 Zero-Copy NumPy Batch)"]
```

- **Zero-copy input borrows:** Python passes lightweight `#[repr(C)]` pointer-and-length views directly into Rust without copying sequence or matrix buffers.
- **Parallelism and SIMD:** kernels run across CPU cores via a shared [Rayon](https://github.com/rayon-rs/rayon) work-stealing thread pool (tunable with `BACLIB_THREADS`) and hardware [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) (`AVX2` on x86_64, `NEON` on Apple Silicon / ARM64).
- **Zero-copy output transfer:** Rust returns owned buffers wrapped in `BlBuf` via Python's buffer protocol, which NumPy wraps directly and locks read-only with no intermediate copy.

## The `.bacz` v2 Wire Format

`.bacz` (`BACZ\x02`) is baclib's single-file binary container implemented across [`BaczCodec`][baclib.io.codec.BaczCodec], [`BaczReader`][baclib.io.bacz.BaczReader], [`BaczWriter`][baclib.io.bacz.BaczWriter], and [`BatchStore`][baclib.io.store.BatchStore]. Rather than forcing a split between a streaming format and a random-access file format, every `.bacz` v2 archive supports both at once.

```text
+------------------+--------------------------+------------------------+-------------------------+------------------+
| Magic (8 B)      | Inline Header (at 8)     | Row Group 0..G-1       | EOF Index Footer        | Trailer (16 B)   |
| BACZ\x02\0\0\0   | TAG_BATCH_HEADER (1)     | TAG_ROW_GROUP (2)      | TAG_BATCH_FOOTER (3)    | <Q footer_off    |
|                  | class, schema, metadata  | n_rows, counts, cols   | rg_starts, stream_table | <I footer_len    |
+------------------+--------------------------+------------------------+-------------------------+------------------+
```

- **Forward streaming with zero backward seeks:** byte 8 opens with `TAG_BATCH_HEADER`, giving any reader the concrete `Batch` class, column schema, and shared metadata immediately. Each Row Group starts with `TAG_ROW_GROUP`, its row count, and per-stream item counts followed by 8-byte-aligned column blocks. [`BaczReader`][baclib.io.bacz.BaczReader] and [`BioIO`][baclib.io.auto.BioIO] stream live pipes and `stdin`/`stdout` in $O(\text{row\_group\_size})$ RAM without ever seeking backward.
- **$O(1)$ random access and column projection:** on `close()`, [`BaczWriter`][baclib.io.bacz.BaczWriter] appends `TAG_BATCH_FOOTER` containing `rg_row_starts` and `stream_table` (byte offset and item count for every `(row_group, column)` pair) plus a 16-byte `<QI4s` trailer. Opening the file with [`BatchStore.open`][baclib.io.store.BatchStore.open] reads only the footer and inline header in $O(1)$ RAM, then fetches only the touched column frames via multi-threaded [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) ([Zstandard](https://facebook.github.io/zstd/)) or zero-copy OS [`mmap`](https://en.wikipedia.org/wiki/Memory-mapped_file) when `compress=False`.
- **Safe atomic writes:** writing to a regular file path via [`BaczWriter`][baclib.io.bacz.BaczWriter] or [`Struct.save`][baclib.struct.Struct.save] writes into a sibling `.tmp` file and commits with `os.replace` on close, unlinking the temp file if anything fails so partial archives are never left on disk.
- **No pickle:** `.bacz` stores raw little-endian arrays and a small tagged metadata table, so loading untrusted archives cannot execute arbitrary code.
