# Extending baclib in Downstream Repositories

Downstream microbial genomics tools can subclass baclib's immutable [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) (SoA) primitives, bit-packed word types, composable pipeline engines, and [Rust](https://www.rust-lang.org/)-backed tabular writers directly while inheriting read-only [NumPy](https://numpy.org/) array normalization, [Zstandard](https://facebook.github.io/zstd/)-compressed `.bacz` persistence, [Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html) interop, and out-of-core streaming.

## Bit-Packed Integer Words (`BitPacked` & `BitField`)

- Subclass `baclib.bitfield.BitPacked` (`total_bits=32` or `total_bits=64`), `baclib.graph.models.Node` (32-bit), or `baclib.graph.models.Edge` (64-bit) to pack discrete flags, `IntEnum` values, and compact IDs into a single unsigned word stored in `Types.UInt32Array` or `Types.UInt64Array` columns.
- Declare non-overlapping slices via `baclib.bitfield.BitField` (`BitField(shift=..., width=...)`). Subclass creation validates bit bounds and disjoint masks automatically and inherits non-overlapping parent fields (such as `Edge.DIRECTED`, `Edge.SOURCE`, and `Edge.TARGET`).
- Use `BitField.extract` / `BitField.extract_array` / `BitField.extract_bool`, `BitField.pack` / `BitField.pack_array`, `BitField.encode`, and `Cls.pack(**kwargs)` instead of hand-rolled shift/mask literals.

## Defining Custom `Struct`, `Batch`, `RaggedBatch`, and `Graphs`

- **Never decorate any `Struct`, `Batch`, `RaggedBatch`, or `Graphs` subclass with `@dataclass`.** `baclib.struct.Struct` uses `@dataclass_transform` and `_StructMeta` to synthesize `@dataclass(frozen=True, slots=True)` automatically.
- **Annotate array fields directly with `baclib.types.Types` aliases** (`Types.Int32Array`, `Types.UInt32Array`, `Types.Float32Array`, `Types.BytesArray`, `Types.Float64Array[int, int]`). `_StructMeta` parses annotations via `baclib.types.Types.extract_array_specs` to enforce native endianness, C-contiguity, exact rank, and `flags.writeable = False` automatically without manual `__post_init__` boilerplate.
- **Bind pure `View` cursors (`baclib.struct.View`)**: Declare `__slots__ = ()`, scalar `baclib.struct.Column` descriptors (`Column("col_name", cast_fn)`), and zero-copy slice properties only. Keep `View` cursors free of compute kernels or `.to_batch().<op>()[0]` wrappers. Parameterizing `Batch[MyView]` automatically wires `_view_type` and `MyView._batch_type`.

| Container Base / Mixin | Key ClassVars & Contracts |
| :--- | :--- |
| `baclib.struct.Batch` | Declare fixed-length 1-to-1 `Types` array columns or nested `Batch` fields; list batch-wide metadata arrays/structs in `_shared_fields = (...)` and foreign-key parent index columns in `_input_index_fields = (...)` (auto-shifted during `.stream()`). |
| `baclib.struct.RaggedBatch` | Declare `offsets: Types.Int32Array`, `lengths: Types.Int32Array`, and flat tape fields in `_ragged_fields = ("values", ...)`. Contiguous slices `batch[a:b]` are zero-copy over `active_bounds`; fancy indexing compacts in Rust. |
| `baclib.graph.models.Graphs` | Subclass `Graphs[MyGraph]` (with `MyGraph(Graph[MyGraphs])`), registering subclass columns in `_node_fields`, `_edge_fields`, `_record_fields`, `_shared_fields`, and optional `_aux_indptr_fields = (("offsets_col", "child_batch_col"),)`. |
| `baclib.hashing.KeyedBase` | Mix into `Batch`, `RaggedBatch`, or `Graphs` with a `Types.BytesArray` key column named by `_key_field` (default `"ids"`) for O(1) `batch[b"key"]`, `b"key" in batch`, `batch.index(...)`, `batch.drop(...)`, and `batch.upsert(...)`. |
| `baclib.interval.LocusBase` | Mix into genomic locus batches exposing an `intervals: Intervals` field (or `@property`) and optional `_seq_index_field` / `_score_field` to inherit `overlaps`, `overlapping`, and `select_non_overlapping`. |
| `baclib.coloring.ColoredBase` | Mix into batches pairing `color_ids: Types.UInt32Array` with `color_sets: ColorSets` (in `_shared_fields`) to inherit `is_colored`, `num_colors`, `color_names`, and `active_color_ids`. |

## Authoring Custom `Tool`, `Pipeline`, `TabularReader`, and `TabularWriter` Subclasses

- Subclass `baclib.pipeline.Tool` (`Tool[In, Out]`) for configured `Batch`-to-`Batch` engines. `Tool` defaults to `kw_only=True`, frozen, and slotted. Parameterize `In` with a concrete `Batch`, union (`Seqs | Orfs`), or binary 2-tuple (`tuple[QueryBatch, TargetBatch]`), and `Out` with a concrete `Batch`.
- Implement `__call__` with concrete `Batch` annotations and a Google-style docstring as the single canonical entrypoint (avoid redundant verb aliases). Set `streamable: ClassVar[bool] = False` on global all-vs-all engines.
- Unary tools chain eagerly via `tool_a | tool_b` (`baclib.pipeline.ChainPipeline`) or declarative `baclib.pipeline.Pipeline` subclasses with ordered `Tool` fields; binary tools bind one side via `.bind_targets(...)` or `.bind_queries(...)` (`baclib.pipeline.BoundTool`) to unlock `|`, `.stream()`, and `.to_store()`.
- Subclass `baclib.io.tabular.TabularReader` by declaring `SPECS: ClassVar[tuple[TabularSpec, ...]]` (plus optional `SEP`, `SKIP_HEADER`, `MIN_COLS`, `COMMENT_PREFIXES`) and implementing `_build_batch(self, raw_u8, n_rows, cols)` to decode streaming delimited files directly in Rust.
- Subclass `baclib.io.tabular.TabularWriter` by setting `COLUMNS: ClassVar[tuple[str, ...]]` and overriding `_extract_columns(self, batch, names)`. Use `baclib.io.tabular.TabularWriter.const_column`, `baclib.io.tabular.TabularWriter.ragged_column`, `baclib.io.tabular.TabularWriter.optional_trailing`, and `baclib.io.tabular.TabularWriter.format_flags` for fast columnar output.
- **`.bacz` persistence requirement**: `baclib.io.codec.BaczCodec.resolve_qualname` reconstructs persisted classes via `importlib.import_module` on `f"{cls.__module__}:{cls.__qualname__}"`. Define custom `Struct`, `Batch`, or `Tool` classes saved to `.bacz` at module top level in an importable package module (never inside local closures or ad-hoc `__main__` scripts).

### Example 1: Custom `BitPacked`, `Batch`, `RaggedBatch`, Mixins, and Pure `View` Cursors

```python
from enum import IntEnum
import numpy as np
from baclib.bitfield import BitField, BitPacked
from baclib.hashing import KeyedBase
from baclib.interval import Intervals, LocusBase, Strand
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types


class RepliconKind(IntEnum):
    CHROMOSOME = 0
    PLASMID = 1


class LocusTagWord(BitPacked, total_bits=32):
    locus_num = BitField(shift=0, width=24)
    kind = BitField(shift=24, width=4)
    is_core = BitField(shift=28, width=1)


class LocusCall(View["LocusCalls"]):
    __slots__ = ()
    _batch: "LocusCalls"
    id: Column[bytes] = Column("ids", bytes)
    contig_index: Column[int] = Column("contig_indices", int)
    meta_word: Column[int] = Column("meta_words", int)
    score: Column[float] = Column("scores", float)


class LocusCalls(Batch[LocusCall], KeyedBase, LocusBase):
    _key_field = "ids"
    _seq_index_field = "contig_indices"
    _score_field = "scores"
    _input_index_fields = ("contig_indices",)

    ids: Types.BytesArray
    intervals: Intervals
    contig_indices: Types.UInt32Array
    meta_words: Types.UInt32Array
    scores: Types.Float32Array


class KmerTrace(View["KmerTraces"]):
    __slots__ = ()
    _batch: "KmerTraces"
    id: Column[bytes] = Column("ids", bytes)

    @property
    def depths(self) -> Types.UInt16Array:
        off = int(self._batch.offsets[self._index])
        return self._batch.depths[off : off + int(self._batch.lengths[self._index])]


class KmerTraces(RaggedBatch[KmerTrace], KeyedBase):
    _ragged_fields = ("depths",)

    ids: Types.BytesArray
    depths: Types.UInt16Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array


words = np.array(
    [
        LocusTagWord.pack(locus_num=1, kind=int(RepliconKind.CHROMOSOME), is_core=1),
        LocusTagWord.pack(locus_num=2, kind=int(RepliconKind.PLASMID), is_core=0),
    ],
    dtype=np.uint32,
)
calls = LocusCalls(
    ids=np.array([b"NC_000913.3_dnaA", b"pK12_repA"], dtype="S16"),
    intervals=Intervals(
        starts=np.array([100, 150], dtype=np.int32),
        ends=np.array([500, 650], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    ),
    contig_indices=np.array([0, 0], dtype=np.uint32),
    meta_words=words,
    scores=np.array([98.5, 72.0], dtype=np.float32),
)
assert not calls.scores.flags.writeable
assert b"NC_000913.3_dnaA" in calls and calls[b"NC_000913.3_dnaA"].contig_index == 0
assert LocusTagWord.kind.extract_array(calls.meta_words).tolist() == [0, 1]
assert calls.select_non_overlapping().ids.tolist() == [b"NC_000913.3_dnaA"]

traces = KmerTraces(
    ids=np.array([b"u0", b"u1"], dtype="S2"),
    depths=np.array([30, 32, 31, 15, 14], dtype=np.uint16),
    offsets=np.array([0, 3], dtype=np.int32),
    lengths=np.array([3, 2], dtype=np.int32),
)
assert traces[b"u1"].depths.tolist() == [15, 14]
```

### Example 2: Custom `Tool`, `.bind_targets()`, `|` Chaining & Custom `TabularWriter`

```python
from collections.abc import Mapping
from enum import IntFlag
from typing import Any, ClassVar
import numpy as np
from baclib.interval import Intervals, Strand
from baclib.io.tabular import TabularWriter
from baclib.pipeline import Pipeline, Tool


class CallFlag(IntFlag):
    HIGH_CONF = 1
    FORWARD = 2


class IntervalOverlapTool(Tool[tuple[Intervals, Intervals], Intervals]):
    strand_aware: bool = False

    def __call__(self, queries: Intervals, targets: Intervals) -> Intervals:
        """Return unique query intervals overlapping `targets`.

        Args:
            queries: Query intervals batch.
            targets: Target intervals batch.

        Returns:
            Filtered `Intervals` containing overlapping queries.
        """
        q_idx, _ = queries.overlaps(targets, strand_aware=self.strand_aware)
        return queries[np.unique(q_idx)]


class MinSpanTool(Tool[Intervals, Intervals]):
    min_bp: int = 100

    def __call__(self, batch: Intervals) -> Intervals:
        """Retain intervals with length at least `self.min_bp`.

        Args:
            batch: Input intervals batch.

        Returns:
            Filtered `Intervals` batch.
        """
        return batch.filter(batch.lengths >= self.min_bp)


class SpanFilterPipeline(Pipeline):
    min_span: MinSpanTool = MinSpanTool(min_bp=100)


class LocusReportWriter(TabularWriter):
    COLUMNS: ClassVar[tuple[str, ...]] = ("accession", "tag", "start", "length", "flags")

    def _extract_columns(self, batch: Intervals, names: tuple[str, ...]) -> Mapping[str, Any]:
        n = len(batch)
        out: dict[str, Any] = {}
        for col in names:
            if col == "accession":
                out[col] = self.const_column(b"NC_000913.3", n)
            elif col == "tag":
                out[col] = self.ragged_column(
                    np.frombuffer(b"dnaArecA", dtype=np.uint8),
                    np.arange(n, dtype=np.int32) * 4,
                    np.full(n, 4, dtype=np.int32),
                )
            elif col == "start":
                out[col] = batch.starts
            elif col == "length":
                out[col] = batch.lengths
            elif col == "flags":
                fwd = int(CallFlag.HIGH_CONF | CallFlag.FORWARD)
                masks = np.where(batch.strands == int(Strand.FORWARD), fwd, int(CallFlag.HIGH_CONF))
                out[col] = self.format_flags(masks.astype(np.uint8), CallFlag)
        return out


targets = Intervals(
    starts=np.array([50, 800], dtype=np.int32),
    ends=np.array([450, 1200], dtype=np.int32),
    strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
)
queries = Intervals(
    starts=np.array([100, 380, 900], dtype=np.int32),
    ends=np.array([300, 420, 1150], dtype=np.int32),
    strands=np.array([Strand.FORWARD, Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
)
pipe = IntervalOverlapTool().bind_targets(targets) | SpanFilterPipeline()
assert pipe.input_type is Intervals and pipe.output_type is Intervals and pipe.is_streamable
kept = pipe(queries)
assert kept.starts.tolist() == [100, 900] and Intervals.concat(pipe.stream([queries[:2], queries[2:]])) == kept
assert LocusReportWriter.to_bytes(kept) == (
    b"accession\ttag\tstart\tlength\tflags\n"
    b"NC_000913.3\tdnaA\t100\t200\tHIGH_CONF|FORWARD\n"
    b"NC_000913.3\trecA\t900\t250\tHIGH_CONF\n"
)
```
