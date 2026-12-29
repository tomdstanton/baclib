# ML Tokenization, DLPack Tensors & Arrow Interop

baclib moves columnar genomic containers into [JAX](https://docs.jax.dev/), [PyTorch](https://pytorch.org/), [Apple MLX](https://ml-explore.github.io/mlx/), [Polars](https://pola.rs/), [DuckDB](https://duckdb.org/), and [PyArrow](https://arrow.apache.org/docs/python/) without adding any of those libraries as runtime dependencies, relying exclusively on [NumPy](https://numpy.org/), [DLPack](https://dmlc.github.io/dlpack/latest/), and the [Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html).

## Static-Shape Tokenization & Ragged Padding (`Tokenizer`, `Padded`)

- `baclib.seq.tokenize.Tokenizer` is a `Tool[Seqs, Padded]` that runs a fused [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) + [Rayon](https://github.com/rayon-rs/rayon) pass mapping canonical symbols in `alphabet` to indices 0 through `K - 1`, unknown or ambiguous residues (`N`, `X`) to `K`, and right-padded columns to `pad_value` (defaulting to `len(alphabet) + 1`, i.e., 5 for DNA/RNA and 21 for amino acids).
- `baclib.struct.Padded` (row cursor `baclib.struct.PaddedRow`) stores dense 2D `values` of shape `(B, W)`, boolean attention/validity `mask` of shape `(B, W)`, and clipped valid `lengths` of shape `(B,)`, with `.width` exposing `W`.
- Setting a fixed `max_len` makes `Tokenizer.is_streamable == True`, allowing out-of-core pipelines (`OrfFinder | Translator | Tokenizer(alphabet=Alphabet.AMINO, max_len=512)`) to stream directly into a seekable [Zstandard](https://facebook.github.io/zstd/) `.bacz` `baclib.io.store.BatchStore` via `.to_store(...)`. Setting `max_len=None` pads dynamically to each batch's maximum length and disables `.stream()` / `.to_store()`.
- For non-sequence ragged containers (such as Phred qualities on `Reads` or numeric tracks on custom `RaggedBatch` subclasses), call `baclib.struct.RaggedBatch.pad` (`batch.pad(field=None, *, max_len=None, pad_value=0)`) to produce a `Padded` batch directly in Rust.

### Example 1: Chained ORF Tokenization, Out-of-Core `.to_store()`, and `RaggedBatch.pad()`

```python
from pathlib import Path
import numpy as np
from baclib.io.store import BatchStore
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.seq.orf import OrfFinder, Translator
from baclib.seq.reads.models import Reads
from baclib.seq.tokenize import Tokenizer

contigs = Seqs.from_parts(
    [b"NC_000913.3_r1", b"NC_000913.3_r2"],
    [b"CCATGGCTGCTGCTGCTTAACC", b"GGATGAAATTTGGGTAATT"],
)
pipe = (
    OrfFinder(min_length=15, include_partial=False)
    | Translator(to_stop=True, init_met=True)
    | Tokenizer(alphabet=Alphabet.AMINO, max_len=8)
)
assert pipe.is_streamable and Tokenizer(alphabet=Alphabet.DNA, max_len=None).is_streamable is False

# Stream chunks directly into a seekable .bacz BatchStore of Padded batches
store_path = Path("protein_tokens.bacz")
with pipe.to_store([contigs[:1], contigs[1:]], store_path, row_group_size=1) as store:
    assert isinstance(store, BatchStore) and len(store) == 2
    toks = store[:]
    assert toks.values.shape == (2, 8) and toks.width == 8
    assert toks.lengths.tolist() == [5, 4]
    assert toks.mask[0, :5].all() and not toks.mask[0, 5:].any()
    assert int(toks.values[0, 5]) == len(Alphabet.AMINO) + 1  # default pad_value = 21

# Pad a non-sequence ragged field (Phred qualities on Reads) into Padded
reads = Reads.from_parts(
    [b"r1", b"r2"],
    [b"ACGTAC", b"TGCA"],
    [np.array([35, 36, 37, 38, 39, 40], dtype=np.uint8), np.array([30, 31, 32, 33], dtype=np.uint8)],
)
q_pad = reads.pad("quals", max_len=6, pad_value=0)
assert q_pad.values.shape == (2, 6) and q_pad.lengths.tolist() == [6, 4]
assert q_pad.values[1].tolist() == [30, 31, 32, 33, 0, 0] and q_pad.mask[1].tolist() == [
    True,
    True,
    True,
    True,
    False,
    False,
]
```

## Zero-Dependency DLPack & `NamedTuple` PyTree Bridge (`Tensors`)

- Every `Struct`, `Batch`, `RaggedBatch`, and `Graphs` container exposes `.to_jax(device=None)`, `.to_torch(device=None)`, `.to_mlx(device=None)`, and `Cls.from_tensors(tree)`, delegating to `baclib.tensor.Tensors`.
- `baclib.tensor.Tensors.tuple_type` (`Tensors.tuple_type(struct_cls)`) caches a `NamedTuple` [PyTree](https://docs.jax.dev/en/latest/pytrees.html) mirror (`f"{struct_cls.__name__}Tensors"`) over all `init=True` fields (skipping `init=False` caches). JAX (`@jax.jit`, `@jax.vmap`, `jax.tree.map`) and PyTorch (`torch.compile`, `DataLoader`) treat `NamedTuple` subclasses natively as PyTrees, and `._asdict()` feeds `mlx.utils.tree_map`.
- Before exporting sliced `RaggedBatch` or `Graphs` objects, `baclib.tensor.Tensors.compact_for_export` trims inactive tape slack automatically.
- `baclib.tensor.Tensors.to_numpy` ingests CPU DLPack tensors (device type kDLCPU) zero-copy via `np.from_dlpack` and falls back to host transfer for CUDA, MPS, TPU, and autograd tensors.

| Backend / Bridge | Export Method | Lossless Dtype Conversions & Reversal on `from_tensors` |
| :--- | :--- | :--- |
| All backends (`BytesArray`) | `.to_jax()`, `.to_torch()`, `.to_mlx()` | Fixed-width `\|S{k}` byte columns view zero-copy as `(*shape, k)` `uint8` on export and restore back to `\|S{k}` on `from_tensors`. |
| JAX | `batch.to_jax(device=None)` | When `jax_enable_x64=False`, `uint64` columns (such as 64-bit k-mer hashes) view zero-copy as `(*shape, 2)` little-endian `uint32` pairs to avoid truncation; restored seamlessly on `from_tensors`. |
| PyTorch | `batch.to_torch(device=None)` | `uint16` widens to `int32`, `uint32` widens to `int64` (`torch.long` index-ready), and `uint64` bit-preserves via `.view(np.int64)`; CPU arrays copy only if read-only to avoid non-writable warnings. |
| Apple MLX | `batch.to_mlx(device=None)` | Preserves unsigned integer widths natively on unified memory; downcasts `float64` to `float32` by default for Metal GPU compatibility (pass `device="cpu"` to keep `float64`). |

### Example 2: `Tensors.tuple_type`, Lossless `BytesArray`/`uint64` Round-Trip & DLPack Ingestion

```python
import importlib.util
import numpy as np
from baclib.interval import Intervals, Strand
from baclib.seq.models import Seqs
from baclib.struct import Batch, View
from baclib.tensor import Tensors
from baclib.types import Types


class HashRow(View["HashBatch"]):
    __slots__ = ()


class HashBatch(Batch[HashRow]):
    ids: Types.BytesArray
    hashes: Types.UInt64Array


hb = HashBatch(
    ids=np.array([b"dnaA", b"recA"], dtype="S4"),
    hashes=np.array([0xDEADBEEFCAFEBABE, 0x0123456789ABCDEF], dtype=np.uint64),
)

# 1. Inspect cached NamedTuple PyTree type and simulate 32-bit JAX / PyTorch lossless encodings
nt_cls = Tensors.tuple_type(HashBatch)
assert nt_cls is Tensors.tuple_type(HashBatch) and nt_cls._fields == ("ids", "hashes")

ids_u8 = hb.ids.view(np.uint8).reshape(len(hb), 4)
jax32_tree = nt_cls(ids=ids_u8, hashes=hb.hashes.view(np.uint32).reshape(len(hb), 2))
torch_tree = nt_cls(ids=ids_u8, hashes=hb.hashes.view(np.int64))
assert HashBatch.from_tensors(jax32_tree) == hb
assert HashBatch.from_tensors(torch_tree._asdict()) == hb

# 2. Compact sliced RaggedBatch slack prior to device export and round-trip Intervals via DLPack
seqs = Seqs.from_parts([b"c0", b"c1", b"c2"], [b"AAAA", b"CCGG", b"TTTT"])
compacted = Tensors.compact_for_export(seqs[1:2])
assert compacted.offsets.tolist() == [0] and len(compacted.seqs) == 4

iv = Intervals(
    starts=np.array([100, 500], dtype=np.int32),
    ends=np.array([400, 900], dtype=np.int32),
    strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
)
iv_nt = Tensors.tuple_type(Intervals)
raw_tree = iv_nt(
    starts=Tensors.to_numpy(iv.starts),
    ends=Tensors.to_numpy(iv.ends),
    strands=Tensors.to_numpy(iv.strands),
)
assert Tensors.from_tensors(Intervals, raw_tree) == iv and Intervals.from_tensors(raw_tree) == iv

# Optional accelerator dispatch when a backend is installed
if importlib.util.find_spec("torch") is not None:
    t_tree = iv.to_torch(device="cpu")
    assert Intervals.from_tensors(t_tree) == iv
```

## Zero-Copy Arrow C Stream Interop (`__arrow_c_stream__`, `Arrow`)

- Every `Batch`, `RaggedBatch`, and `Graphs` implements `__arrow_c_stream__(requested_schema=None)` returning a `b"arrow_array_stream"` PyCapsule backed by `baclib.arrow.Arrow.export_stream`, and `Cls.from_arrow(source)` backed by `Arrow.import_columns` and `Arrow.from_columns`.
- Numeric columns share read-only memory zero-copy across the C ABI; backing Python buffers stay pinned in `Arrow._LIVE_EXPORTS` until the consumer invokes the Arrow C `release` callback.
- Third-party Arrow consumers ingest any baclib batch directly with zero boilerplate:
  - Polars: `pl.from_arrow(batch)` and `Intervals.from_arrow(df)`
  - PyArrow: `pa.RecordBatchReader.from_stream(batch)` (or `pa.table(batch)`) and `Seqs.from_arrow(table)`
  - DuckDB: `duckdb.from_arrow(batch)` and `Intervals.from_arrow(rel)`
- For custom low-level interchange, use `baclib.arrow.Arrow.to_columns`, `baclib.arrow.Arrow.export_stream`, `baclib.arrow.Arrow.import_columns`, `baclib.arrow.Arrow.from_columns`, and `baclib.arrow.Arrow.Column`.

### Example 3: Zero-Copy Arrow C Stream PyCapsule Export & Round-Trip

```python
import importlib.util
import numpy as np
from baclib.arrow import Arrow
from baclib.interval import Intervals, Strand
from baclib.seq.models import Seqs

# 1. Round-trip fixed-width Batch and RaggedBatch directly via __arrow_c_stream__ / from_arrow
iv = Intervals(
    starts=np.array([10, 250, 900], dtype=np.int32),
    ends=np.array([120, 480, 1300], dtype=np.int32),
    strands=np.array([Strand.FORWARD, Strand.REVERSE, Strand.UNSTRANDED], dtype=np.int8),
)
capsule = iv.__arrow_c_stream__()
assert type(capsule).__name__ == "PyCapsule"
assert Intervals.from_arrow(capsule) == iv

seqs = Seqs.from_parts([b"NC_000913.3_dnaA", b"NC_000913.3_recA"], [b"ATGTCACTTTCG", b"ATGGCTATCGAC"])
assert Seqs.from_arrow(seqs) == seqs

# 2. Build and import a custom Arrow C Stream dictionary with numeric + variable-length binary columns
col_ids = Arrow.Column(
    offsets=np.array([0, 4], dtype=np.int32),
    lengths=np.array([4, 4], dtype=np.int32),
    values=np.frombuffer(b"dnaArecA", dtype=np.uint8),
    binary=True,
)
custom_stream = Arrow.export_stream({"gene": col_ids, "bp": np.array([1404, 1062], dtype=np.int32)})
imported = Arrow.import_columns(custom_stream)
assert imported["bp"].tolist() == [1404, 1062] and not imported["bp"].flags.writeable
assert Arrow.coerce_column(imported["gene"], "S").tolist() == [b"dnaA", b"recA"]

# Optional DataFrame round-trips when Polars or PyArrow are installed
if importlib.util.find_spec("polars") is not None:
    import polars as pl  # type: ignore[import-not-found]

    assert Intervals.from_arrow(pl.from_arrow(iv)) == iv
if importlib.util.find_spec("pyarrow") is not None:
    import pyarrow as pa  # type: ignore[import-not-found]

    reader = pa.RecordBatchReader.from_stream(seqs)
    assert Seqs.from_arrow(reader.read_all()) == seqs
```
