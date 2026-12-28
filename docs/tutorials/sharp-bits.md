---
title: The Sharp Bits
subtitle: Thinking in Columns, Bytes, and Batches
description: A practical guide for Biopython users and new bioinformaticians on thinking in columns, ASCII byte arrays, immutable batches, 0-based coordinates, and streaming pipelines in baclib.
author: Tom Stanton
icon: lucide/scissors
---

# 🔪 baclib: The Sharp Bits 🔪

If you have read [JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html), you already know the spirit of this page. baclib is designed to feel like plain Python at the surface, yet a few familiar habits from [Biopython](https://biopython.org/) or everyday Python will bite you if you expect sequences to behave like mutable strings inside Python lists.

Here is the bargain baclib makes: instead of wrapping every sequence, base, and feature in its own tiny Python object, baclib keeps whole datasets inside flat, read-only [NumPy](https://numpy.org/) columns ([Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA)). That layout lets Python hand raw memory pointers straight into parallel [Rust](https://www.rust-lang.org/) kernels across all your CPU cores with zero copying.

Every quirk on this page exists to protect that bargain. Once you learn these seven sharp bits, writing fast microbial genomics code feels natural.

## `Batch`es Do the Work, `View`s Only Look

### Why

When you index a [`Batch`][baclib.struct.Batch] (`seq = seqs[0]`), baclib does not copy that sequence into a fresh Python object. It hands you a tiny 48-byte [`View`][baclib.struct.View] cursor storing only `(batch, index)`.

By design, `View` subclasses have **zero compute methods**. There is no `seq.translate()`, no `seq.reverse_complement()`, and no `seq.gc_content()`. If those methods lived on `Seq`, it would be far too tempting to write `[s.translate() for s in seqs]`, turning one multi-core Rust sweep into 100,000 tiny Python-to-Rust round trips.

### The Sharp Bit

```python
# Attempting to call a compute method on a single View cursor:
first = seqs[0]
first.translate()
# -> AttributeError: 'Seq' object has no attribute 'translate'
```

### The baclib Way

Run computations on the whole [`Batch`][baclib.struct.Batch] (or filter it with a boolean mask first), and only index into a `View` when you want to inspect one row. If you genuinely need to transform a single record, take a 1-element zero-copy slice `seqs[0:1]` so you stay in batch land:

=== ":lucide-worm: Biopython / Python Loop"

    ```python
    from Bio import SeqIO
    from Bio.SeqUtils import gc_fraction

    proteins = []
    for rec in SeqIO.parse("genes.fna", "fasta"):
        if len(rec.seq) >= 12 and gc_fraction(rec.seq) >= 0.45:
            proteins.append(rec.seq.translate(table=11))
    ```

=== ":lucide-germ: baclib"

    ```python exec="on" source="material-block" session="sharp-bits"
    from baclib.seq.models import Seqs

    seqs = Seqs.from_parts(
        [b"dnaA", b"recA", b"gyrB"],
        [b"ATGTCACTTCCGCTTTGG", b"ATGGCTATCGCCGAAAAC", b"ATGTCGAATTCTTATGAC"],
    )

    # Compute GC content across every sequence in one parallel Rust call
    gc = seqs.gc_contents()
    kept = seqs[(seqs.lengths >= 12) & (gc >= 0.45)]
    proteins = kept.translate()

    # Need to transform just one record? Slice a 1-element batch, then view row 0
    first_protein = seqs[0:1].translate()[0]

    assert len(proteins) == 2
    assert len(first_protein) == 6
    ```

## ASCII `bytes` and `uint8` Tapes Instead of Python `str`

### Why

Python's `str` is a [Unicode](https://en.wikipedia.org/wiki/Unicode) text object: every string carries a 48+ byte object header and variable-width encoding (1, 2, or 4 bytes per character depending on its code points). A compiled [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) kernel cannot load 32 DNA bases at once out of a Python `list[str]` without looping, decoding, and copying every character.

Biological sequences and identifiers are plain [ASCII](https://en.wikipedia.org/wiki/ASCII), so baclib stores them as raw bytes:

- **Identifiers (`ids`, `accessions`)** are fixed-width byte columns (`dtype="|S..."`), like `b"dnaA"`.
- **Sequences (`seqs`, `quals`)** are 1D `uint8` NumPy arrays storing ASCII byte values (`65` for `'A'`, `67` for `'C'`, `71` for `'G'`, `84` for `'T'`).

### The Sharp Bit

Three everyday Python habits will surprise you until `b"..."` and `uint8` become second nature:

```python
# 1. Looking up a record by Python str instead of bytes
seqs["dnaA"]
# -> TypeError: Unsupported index type: str

# 2. Comparing a View's uint8 sequence array against a str or bytes literal
seqs[0].seq == "ATGTCACTTCCGCTTTGG"
# -> False   (seqs[0].seq is array([65, 84, 71, ...], dtype=uint8))

# 3. Checking membership with a str character instead of its ASCII byte value
"N" in seqs[0].seq
# -> False   (always False on a uint8 array!)
```

Why does `seqs["dnaA"]` refuse to coerce `"dnaA"` automatically? Because in Python a `str` is itself a `Sequence` of 1-character strings, and silently encoding Unicode on every lookup hides encoding mistakes and adds overhead in hot paths.

### The baclib Way

Keep keys as `bytes` (`b"dnaA"`), keep sequence math in `uint8` (or compact alphabet codes via [`Alphabet.DNA.kmer_lut`][baclib.seq.alphabet.Alphabet]), and decode to `str` only at the edge when printing or formatting human-readable output:

=== ":lucide-worm: Biopython / str"

    ```python
    by_id = {rec.id: rec for rec in records}
    dna_a = by_id["dnaA"]
    has_ambiguous = "N" in str(dna_a.seq)
    print(dna_a.id, str(dna_a.seq))
    ```

=== ":lucide-germ: baclib"

    ```python exec="on" source="material-block" session="sharp-bits"
    import numpy as np
    from baclib.seq.alphabet import Alphabet

    # O(1) hash lookup by bytes key on any KeyedBase batch (or multi-key gather)
    dna_a = seqs[b"dnaA"]
    pair = seqs[[b"dnaA", b"gyrB"]]

    # Vectorized base checks use ASCII byte values via ord(...)
    has_ambiguous = bool(np.any(dna_a.seq == ord("N")))

    # Map every ASCII letter on the tape to compact 0..3 DNA codes in one lookup
    codes = Alphabet.DNA.kmer_lut[seqs.seqs]

    # Convert to bytes or Python str only at the display boundary
    raw_bytes = bytes(dna_a.seq)
    text_seq = dna_a.seq.tobytes().decode("ascii")
    text_id = dna_a.id.decode("ascii")

    assert pair.ids.tolist() == [b"dnaA", b"gyrB"]
    assert not has_ambiguous
    assert int(codes[0]) == int(Alphabet.DNA.kmer_lut[ord("A")])
    assert raw_bytes == b"ATGTCACTTCCGCTTTGG"
    assert text_id == "dnaA" and text_seq == "ATGTCACTTCCGCTTTGG"
    ```

## Everything Is Immutable (`writeable = False`)

### Why

Just like JAX arrays, every [`Struct`][baclib.struct.Struct] and [`Batch`][baclib.struct.Batch] freezes its attributes and sets `arr.flags.writeable = False` on every NumPy column at construction time.

That single rule buys you two huge guarantees: contiguous slices can share memory without defensive copying, and multi-threaded Rust kernels can read columns concurrently with zero locks or race conditions.

### The Sharp Bit

```python
# In-place array mutation raises ValueError
seqs.lengths[0] = 0
# -> ValueError: assignment destination is read-only

seqs[0].seq[0] = ord("C")
# -> ValueError: assignment destination is read-only

# Rebinding a field on a Struct raises FrozenInstanceError
seqs.ids = seqs.ids[::-1]
# -> dataclasses.FrozenInstanceError: cannot assign to field 'ids'
```

There is a second, subtler trap when people switch from Python lists to immutable batches: **growing a batch one record at a time inside a loop**:

```python
# Anti-pattern: copies the entire growing tape on every iteration (O(N^2))
out = Seqs.empty()
for rec_id, rec_seq in incoming_rows:
    out = Seqs.concat([out, Seqs.from_parts([rec_id], [rec_seq])])
```

### The baclib Way

Build batches once from collected parts (or stream chunks into [`BaczWriter`][baclib.io.bacz.BaczWriter]), and produce updated batches declaratively via filtering, `concat`, [`KeyedBase.upsert`][baclib.hashing.KeyedBase.upsert] / [`KeyedBase.drop`][baclib.hashing.KeyedBase.drop], `dataclasses.replace`, or [`Variants.apply`][baclib.seq.variants.Variants.apply]:

```python exec="on" source="material-block" session="sharp-bits"
from dataclasses import replace
import numpy as np
from baclib.seq.models import Seqs
from baclib.seq.variants import Variant, Variants

# Replace existing keyed records and append new ones in one call
updated = seqs.upsert(Seqs.from_parts([b"recA", b"rpoB"], [b"ATGGCTATCGACGAAAAG", b"ATGGTTTACTCCTATACC"]))
pruned = updated.drop([b"gyrB"])

# Swap a column cleanly via dataclasses.replace (re-validates and locks arrays)
renamed = replace(pruned, ids=np.array([b"gene_1", b"gene_2", b"gene_3"], dtype="S"))

# Combine chunks once in O(N) instead of looping concat
merged = Seqs.concat([seqs[:1], seqs[1:]])

# Patch sequence edits in parallel Rust instead of mutating bases in place
edits = Variants.from_list([Variant(0, 3, b"T", b"C")])
patched = edits.apply(seqs[:1])

assert pruned.ids.tolist() == [b"dnaA", b"recA", b"rpoB"]
assert renamed.ids.tolist() == [b"gene_1", b"gene_2", b"gene_3"]
assert merged == seqs
assert bytes(patched[0].seq[:6]) == b"ATGCCA"
```

## Ragged Tapes and Zero-Copy Slicing (Contiguous Slices vs Masks)

### Why

Bacterial contigs and reads have wildly different lengths. Rather than allocating a separate NumPy array per sequence, every [`RaggedBatch`][baclib.struct.RaggedBatch] (`Seqs`, `Reads`, `Genes`, `Sketches`, `Cigars`) lays all elements end-to-end onto one flat tape alongside `offsets` and `lengths`:

```text
seqs.seqs:  [ A T G ... T G G | A T G ... A A C | A T G ... G A C ]
              ^                 ^                 ^
offsets:      0                 18                36
lengths:      18                18                18

sub = seqs[1:3]  ->  reuses the EXACT same backing tape!
                     sub.offsets = [18, 36], sub.lengths = [18, 18]
```

### The Sharp Bit

This zero-copy tape layout causes two classic surprises:

- **`len(seqs.seqs)` is the tape length, not the record count**: `len(seqs)` is 3 sequences, while `len(seqs.seqs)` is 54 bases.
- **Contiguous slices keep the entire parent tape alive**: taking `sub = seqs[1:3]` costs $O(1)$ time and zero memory allocation, so `sub.seqs` still points to all 54 bases of `seqs.seqs`. If you load a 4 GB genome dataset, keep `tiny = big_seqs[0:5]`, and delete `big_seqs`, Python cannot free the 4 GB tape while `tiny` still borrows it. Likewise, running NumPy math straight on `sub.seqs` touches bases outside `sub`!

### The baclib Way

- Whenever you operate directly on the raw backing tape of a `RaggedBatch`, slice it with `sub.active_bounds` (and map each active byte back to its record index `0..len(sub) - 1` via `sub.segment_ids`).
- Whenever you want a small, independent copy that drops the parent tape (for example before discarding a huge batch), gather with an index array or boolean mask (`seqs[[1, 2]]` or `seqs[mask]`). Both allocate a freshly compacted tape with `offsets[0] == 0`.

```python exec="on" source="material-block" session="sharp-bits"
import numpy as np

sub = seqs[1:3]
assert len(sub) == 2
assert len(sub.seqs) == len(seqs.seqs)  # still borrows the full 54-base parent tape
assert int(sub.offsets[0]) == 18

# Always respect active_bounds when running raw NumPy ops on a ragged tape
start, end = sub.active_bounds
active_tape = sub.seqs[start:end]
assert len(active_tape) == 36
assert sub.segment_ids.tolist() == [0] * 18 + [1] * 18

# Fancy index lists and boolean masks gather into a freshly compacted tape
trimmed = seqs[[1, 2]]
masked = seqs[np.array([False, True, True])]
assert len(trimmed.seqs) == 36 and int(trimmed.offsets[0]) == 0
assert len(masked.seqs) == 36 and int(masked.offsets[0]) == 0
```

## 0-Based Half-Open `[start, end)` Coordinates and Numeric `Strand`s

### Why

Bioinformatics text formats disagree on coordinates: [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md), [GenBank](https://www.ncbi.nlm.nih.gov/genbank/), [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf), and BLAST use **1-based inclusive** `[1, L]` ranges (where length is `end - start + 1` and slicing Python arrays requires `[start - 1 : end]`), whereas [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) and [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) use **0-based half-open** `[0, L)`.

baclib normalizes **every** format on ingest into Python-slice-native **0-based half-open `[start, end)`** [`Intervals`][baclib.interval.Intervals] with signed `int8` [`Strand`][baclib.interval.Strand] values (`Strand.FORWARD == 1`, `Strand.REVERSE == -1`, `Strand.UNSTRANDED == 0`). Writers convert back to 1-based coordinates automatically on export.

### The Sharp Bit

```python
# Reading a GFF3 feature at 1..9 on the minus strand:
# feat.interval.start is 0 (not 1), and feat.interval.strand is Strand.REVERSE (-1, not "-")
feats.strands == "-"
# -> False   (strands is an int8 array of +1, -1, 0)
```

### The baclib Way

Lengths are always `ends - starts` with zero `+ 1` guesswork, Python array slicing `seq.seq[iv.start:iv.end]` lines up directly, and [`LocusBase.extract_sequences`][baclib.interval.LocusBase.extract_sequences] slices and reverse-complements minus-strand intervals across an entire batch in parallel:

```python exec="on" source="material-block" session="sharp-bits"
from baclib.interval import Strand
from baclib.io.gff import GffReader, GffWriter

gff = b"##gff-version 3\nNC_000913.3\tPGAP\tCDS\t1\t9\t.\t-\t0\tID=g1;gene=dnaA\n##FASTA\n>NC_000913.3\nTTAGCGATGCCC\n"
ann = GffReader.parse_bytes(gff)
feat = ann.features[0]

# GFF3 1..9 (-) becomes 0-based [0, 9) with Strand.REVERSE (-1)
assert (int(feat.interval.start), int(feat.interval.end)) == (0, 9)
assert feat.interval.strand is Strand.REVERSE
assert int(ann.features.ends[0] - ann.features.starts[0]) == 9

# Vectorized strand filtering and reverse-complement sequence extraction
rev_feats = ann.features[ann.features.strands == Strand.REVERSE]
extracted = rev_feats.extract_sequences(ann.seqs)
assert bytes(extracted[0].seq) == b"CATCGCTAA"

# Exporting back to GFF3 automatically restores 1-based closed coordinates (1..9)
assert b"\t1\t9\t.\t-\t" in GffWriter.to_bytes(ann)
```

## Relational Index Columns (`contig_indices` / `seq_indices`) Instead of Nested Object Trees

### Why

In [Biopython](https://biopython.org/), features hang off each `SeqRecord` as a nested Python `record.features` list. That tree structure prevents vectorized operations across a whole genome cohort.

In baclib, downstream tables like [`Orfs`][baclib.seq.orf.Orfs], [`Genes`][baclib.seq.gene.Genes], [`Variants`][baclib.seq.variants.Variants], [`MotifHits`][baclib.seq.align.motif.MotifHits], and [`ReadMappings`][baclib.seq.align.mapper.ReadMappings] are **flat batches** holding a 32-bit integer column pointing back to the parent batch's row index (`contig_indices` on `Orfs` and `Genes`, `seq_indices` on `Variants` and `MotifHits`, `query_indices` / `target_indices` on alignments, and `.locus_seq_indices` uniformly across any [`LocusBase`][baclib.interval.LocusBase] batch). Think of it like a foreign key in a database table.

### The Sharp Bit

Two traps show up here:

- Looking for `contigs[0].genes` (it does not exist!) or writing nested Python loops to attach parent contig IDs back to genes.
- **The manual chunk-loop offset trap**: if you manually loop `for chunk in chunks: out = finder(chunk)`, each call only sees `0..len(chunk) - 1`, so `out.contig_indices` resets to 0 on every chunk and no longer matches global contig numbers!

### The baclib Way

Join child columns back to parents with NumPy fancy indexing or `np.bincount`, and always stream multi-chunk inputs through [`Tool.stream`][baclib.pipeline.Tool.stream] (or `Tool.to_store`) so baclib shifts parent index columns by the cumulative record offset automatically:

=== ":lucide-worm: Biopython Nested Loop"

    ```python
    gene_counts = []
    for contig in contigs:
        contig_genes = [f for f in contig.features if f.type == "CDS"]
        gene_counts.append(len(contig_genes))
        for g in contig_genes:
            nt = g.extract(contig.seq)
    ```

=== ":lucide-germ: baclib Column Join"

    ```python exec="on" source="material-block" session="sharp-bits"
    import numpy as np
    from baclib.seq.models import Seqs
    from baclib.seq.orf import OrfFinder

    # Two contigs: c0 has 2 ORFs (forward + reverse), c1 has 1 ORF
    orf_fwd = b"ATGGCTGCTGCTGCTGCTTAA"
    orf_rev = b"TCAGTAGTAGTAGTAGTACAT"
    contigs = Seqs.from_parts([b"c0", b"c1"], [orf_fwd + orf_rev, orf_fwd])

    finder = OrfFinder(min_length=21, include_partial=False)
    orfs = finder(contigs)

    # Vectorized foreign-key join and per-contig counts in one line each
    parent_ids = contigs.ids[orfs.contig_indices]
    orfs_per_contig = np.bincount(orfs.contig_indices, minlength=len(contigs))
    orf_seqs = orfs.extract_sequences(contigs)

    # Tool.stream(...) automatically shifts contig_indices across chunks!
    streamed = list(finder.stream([contigs[:1], contigs[1:]]))
    assert streamed[0].contig_indices.tolist() == [0, 0]
    assert streamed[1].contig_indices.tolist() == [1]  # shifted from 0 -> 1 automatically!

    assert parent_ids.tolist() == [b"c0", b"c0", b"c1"]
    assert orfs_per_contig.tolist() == [2, 1]
    assert len(orf_seqs) == 3
    ```

## Empty `__init__.py` Files and Callable `Tool` Pipelines

### Why

Every `__init__.py` file in baclib is **0 bytes** on purpose. Importing one lightweight module like `baclib.interval` never drags in alignment, HMM, phylogeny, and HTTP client modules at startup.

Likewise, every batch algorithm subclasses [`Tool`][baclib.pipeline.Tool] or [`Pipeline`][baclib.pipeline.Pipeline]: an immutable, `.bacz`-serializable configuration whose single primary entrypoint is `__call__`. Keeping one verb-free entrypoint lets stages snap together with `|` and validate input/output `Batch` types up front before running a single base.

### The Sharp Bit

```python
# 1. Importing from a package root instead of the defining submodule
from baclib.seq import Seqs
# -> ImportError: cannot import name 'Seqs' from 'baclib.seq'

# 2. Guessing verb method names on Tools
OrfFinder(min_length=90).find(contigs)
# -> AttributeError: 'OrfFinder' object has no attribute 'find'

# 3. Piping a two-input Tool directly without binding its reference side
ReadTrimmer(min_mean_qual=20.0) | ReadMapper()
# -> TypeError: ReadMapper requires unary Batch input to compose with '|'
```

### The baclib Way

Import classes directly from their defining submodule, configure a `Tool` with keyword arguments and call it like a function, and pin one side of any two-input tool with `.bind_targets(...)` (or `.bind_queries(...)`) to create a single-input [`BoundTool`][baclib.pipeline.BoundTool] that snaps straight into `|` pipelines and `.stream(...)`:

```python exec="on" source="material-block" session="sharp-bits"
from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.seq.reads.models import Reads
from baclib.seq.reads.qc import ReadTrimmer

# Configure immutable Tools once, then call them directly
ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=240, seed=7)
reads = Reads.from_parts([b"r0"], [bytes(ref[0].seq[20:140])], qual_parts=[bytes([35] * 120)])
index = MapIndexer()(ref)

# Pin the reference index with .bind_targets(...) so ReadMapper snaps into '|'
map_pipe = ReadTrimmer(min_mean_qual=20.0) | ReadMapper().bind_targets(index)
mappings = map_pipe(reads)

assert len(mappings) == 1
assert int(mappings.target_intervals.starts[0]) == 20
```

## Quick-Reference Cheat Sheet

| Python / Biopython Instinct | Why It Bites in baclib | The baclib Way |
| :--- | :--- | :--- |
| `[s.translate() for s in seqs]` | `View` cursors have zero compute methods (`AttributeError`). | Call batch methods (`seqs.translate()`, `seqs.gc_contents()`) or slice `seqs[0:1]`. |
| `seqs["dnaA"]` or `seq.seq == "ATG"` | IDs are `bytes` (`TypeError` on `str`); `seq.seq` is a `uint8` array. | Use `seqs[b"dnaA"]`, `seq.seq == ord("N")`, `Alphabet.DNA.kmer_lut`, or `bytes(seq.seq)`. |
| `seqs.lengths[0] = 0` or loop `concat` | All `Struct` arrays are locked (`writeable = False`); loop `concat` is $O(N^2)$. | Collect once (`from_parts`, `concat`), or use `upsert`, `drop`, `replace`, `Variants.apply`. |
| `sub = seqs[0:5]` then work on `sub.seqs` | Contiguous slices share the full parent tape zero-copy. | Slice `sub.seqs[s:e]` via `s, e = sub.active_bounds`; gather via masks or `seqs[[...]]` to free RAM. |
| 1-based `[start, end]` and `strand == "-"` | Every format is normalized to 0-based half-open `[start, end)` and `int8` `Strand`. | Use `ends - starts`, `Strand.REVERSE` (-1), and `extract_sequences(contigs)`. |
| `contig.genes` or manual chunk loops | Child batches store flat index columns (`contig_indices` / `seq_indices`); manual loops reset to 0. | Join with `contigs.ids[genes.contig_indices]`, `np.bincount`, and `tool.stream(chunks)`. |
| `from baclib.seq import Seqs` / `.find()` | All `__init__.py` files are 0 bytes; `Tool`s expose `__call__` only. | Import from concrete submodules (`baclib.seq.models`), call `Tool()(x)`, pin with `.bind_targets()`. |
