r"""Composable callable engines (`Tool`), partial batch binding (`BoundTool`), and multi-stage `Pipeline` workflows.

Defines the execution algebra shared across baclib
[`Batch`][baclib.struct.Batch]-to-[`Batch`][baclib.struct.Batch] compute engines (gene prediction,
motif scanning, [Profile-HMM](https://en.wikipedia.org/wiki/Hidden_Markov_model) search,
[k-mer](https://en.wikipedia.org/wiki/K-mer) sketching, sequence alignment, and interval
coalescing):

- [`Tool[In, Out]`][baclib.pipeline.Tool]: Immutable, keyword-only (`kw_only=True`)
  [`Struct`][baclib.struct.Struct] engine parameterized by concrete input and output `Batch` types
  (`In` may be a `Batch`, union of `Batch`es, or binary 2-tuple `tuple[QueryBatch, TargetBatch]`).
  Class creation validates and records `input_type` and `output_type`, and `__call__` is the single
  canonical execution entrypoint.
- [`BoundTool[In, Out]`][baclib.pipeline.BoundTool]: Produced by
  [`bind_queries`][baclib.pipeline.Tool.bind_queries] or
  [`bind_targets`][baclib.pipeline.Tool.bind_targets] to freeze one side of a binary `Tool` (such
  as a reference genome or HMM database) into a `.bacz`-savable, streamable unary tool.
- [`Pipeline[In, Out]`][baclib.pipeline.Pipeline] and
  [`ChainPipeline[In, Out]`][baclib.pipeline.ChainPipeline]: Compose compatible unary tools using
  the pipe operator `tool_a | tool_b`, [`Pipeline.chain`][baclib.pipeline.Pipeline.chain], or
  declarative subclasses, verifying stage-to-stage type compatibility
  ($T_k^{\text{out}} \subseteq T_{k+1}^{\text{in}}$) eagerly before processing data.
- **Out-of-core chunked streaming**: [`stream`][baclib.pipeline.Tool.stream] and
  [`to_store`][baclib.pipeline.Tool.to_store] process [`BaseReader`][baclib.io.base.BaseReader]
  files, [`BatchStore`][baclib.io.store.BatchStore] archives, or `Batch` iterables in bounded
  memory while shifting output `_input_index_fields` by cumulative global record offsets.

Examples:
    Build two custom `Tool` engines over `Intervals`, compose them with `|`, execute in memory,
    stream across chunks, and persist directly to a seekable `.bacz` `BatchStore`:

    ```python
    import numpy as np
    from baclib.interval import Intervals, Strand
    from baclib.pipeline import Tool


    class MinLengthFilter(Tool[Intervals, Intervals]):
        min_bp: int = 100

        def __call__(self, batch: Intervals) -> Intervals:
            return batch.filter(batch.lengths >= self.min_bp)


    class OperonMerger(Tool[Intervals, Intervals]):
        max_gap: int = 50

        def __call__(self, batch: Intervals) -> Intervals:
            return batch.merge(max_gap=self.max_gap)


    pipe = MinLengthFilter(min_bp=100) | OperonMerger(max_gap=50)
    loci = Intervals(
        starts=np.array([10, 100, 320, 900], dtype=np.int32),
        ends=np.array([60, 300, 500, 1200], dtype=np.int32),
        strands=np.array([Strand.FORWARD] * 4, dtype=np.int8),
    )

    out = pipe(loci)
    assert out.starts.tolist() == [100, 900] and out.ends.tolist() == [500, 1200]

    # Stream independent chunks directly into a seekable .bacz BatchStore
    with pipe.to_store([loci[:2], loci[2:]], "operons.bacz") as store:
        assert len(store) == 3
    ```
"""

import inspect
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import field, fields
from pathlib import Path
from types import GenericAlias, UnionType
from typing import (
    Any,
    ClassVar,
    Literal,
    TypeAliasType,
    TypeVar,
    Union,
    cast,
    dataclass_transform,
    get_args,
    get_origin,
)

from baclib.io.bacz import BaczWriter
from baclib.io.base import BaseReader
from baclib.io.store import BatchStore
from baclib.struct import Batch, RaggedBatch, Struct


# Callable Tool Operators ----------------------------------------------------------------------------------------------
class _ToolIOAttr:
    r"""Non-data descriptor unifying class-level (`Cls.input_type`) and dynamic instance-level (`tool.input_type`) I/O reflection."""

    __slots__ = ("_class_attr", "_method_name")

    def __init__(self, class_attr: str, method_name: str) -> None:
        self._class_attr = class_attr
        self._method_name = method_name

    def __get__(self, instance: Any, owner: type[Any]) -> Any:
        if instance is None:
            return getattr(owner, self._class_attr, None)
        return getattr(instance, self._method_name)()


@dataclass_transform(frozen_default=True, kw_only_default=True, field_specifiers=(field,))
class Tool[In = Any, Out: Batch[Any] = Batch[Any]](Struct, ABC):
    r"""Abstract base class for immutable, keyword-only callable engines transforming `Batch` inputs into `Out`.

    Every concrete subclass parameterizes `Tool[In, Out]` with concrete [`Batch`][baclib.struct.Batch]
    subclasses (unary `In`, union `BatchA | BatchB`, or binary `tuple[QueryBatch, TargetBatch]`),
    automatically inheriting `@dataclass(frozen=True, slots=True, kw_only=True)`, runtime I/O type
    introspection, `.bacz` serialization, pipe composition (`|`), partial database binding
    (`.bind_queries` / `.bind_targets`), and out-of-core chunk streaming (`.stream` / `.to_store`).

    Attributes:
        streamable: Class-level flag indicating whether independent chunk execution produces valid
            concatenable outputs (set to `False` for global all-vs-all tools such as clustering or
            phylogeny inference).
        input_type: Runtime input `Batch` type specification extracted from `Tool[In, Out]`.
        output_type: Concrete output `Batch` subclass extracted from `Tool[In, Out]`.

    Examples:
        Implement a binary `Tool` accepting `(queries, targets)` and bind a fixed target batch for
        streaming:

        ```python
        import numpy as np
        from baclib.interval import Intervals, Strand
        from baclib.pipeline import Tool


        class OverlapFilter(Tool[tuple[Intervals, Intervals], Intervals]):
            strand_aware: bool = False

            def __call__(self, queries: Intervals, targets: Intervals) -> Intervals:
                q_idx, _ = queries.overlaps(targets, strand_aware=self.strand_aware)
                return queries[np.unique(q_idx)]


        targets = Intervals(
            starts=np.array([100], dtype=np.int32),
            ends=np.array([400], dtype=np.int32),
            strands=np.array([Strand.FORWARD], dtype=np.int8),
        )
        queries = Intervals(
            starts=np.array([200, 600], dtype=np.int32),
            ends=np.array([300, 700], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.FORWARD], dtype=np.int8),
        )
        bound = OverlapFilter().bind_targets(targets)
        assert bound.input_type is Intervals and bound.is_streamable
        assert bound(queries).starts.tolist() == [200]
        ```
    """

    __slots__ = ()
    _IS_TOOL: ClassVar[bool] = True
    _IS_DYNAMIC_WRAPPER: ClassVar[bool] = False
    _DEFAULT_KW_ONLY: ClassVar[bool] = True
    streamable: ClassVar[bool] = True
    _preserves_input_indices: ClassVar[bool] = False
    _input_type: ClassVar[Any] = None
    _output_type: ClassVar[type[Batch[Any]] | None] = None
    input_type: ClassVar[Any] = _ToolIOAttr("_input_type", "_resolve_input_type")
    output_type: ClassVar[type[Batch[Any]]] = cast(Any, _ToolIOAttr("_output_type", "_resolve_output_type"))
    _unary_in_types: ClassVar[tuple[type[Batch[Any]], ...]] = ()
    _binary_in_types: ClassVar[tuple[tuple[type[Batch[Any]], ...], tuple[type[Batch[Any]], ...]] | None] = None

    @staticmethod
    def _unwrap_concrete_batch(tp: Any) -> type[Batch[Any]] | None:
        while isinstance(tp, TypeAliasType):
            tp = tp.__value__
        cand = get_origin(tp) or tp
        if isinstance(cand, type) and issubclass(cand, Batch) and cand not in (Batch, RaggedBatch):
            return cand
        return None

    @classmethod
    def _unwrap_batch_union(cls, tp: Any) -> tuple[type[Batch[Any]], ...]:
        while isinstance(tp, TypeAliasType):
            tp = tp.__value__
        origin = get_origin(tp)
        arms = get_args(tp) if origin in (UnionType, Union) else (tp,)
        out: list[type[Batch[Any]]] = []
        for a in arms:
            b_cls = cls._unwrap_concrete_batch(a)
            if b_cls is None:
                return ()
            if b_cls not in out:
                out.append(b_cls)
        return tuple(out)

    @staticmethod
    def _format_union(types: tuple[type[Batch[Any]], ...]) -> Any:
        res: Any = types[0]
        for p in types[1:]:
            res = res | p
        return res

    @classmethod
    def _parse_input_spec(
        cls, tp: Any, owner_name: str
    ) -> tuple[
        tuple[type[Batch[Any]], ...],
        tuple[tuple[type[Batch[Any]], ...], tuple[type[Batch[Any]], ...]] | None,
    ]:
        while isinstance(tp, TypeAliasType):
            tp = tp.__value__
        origin = get_origin(tp)
        arms = get_args(tp) if origin in (UnionType, Union) else (tp,)
        unary: list[type[Batch[Any]]] = []
        binary: tuple[tuple[type[Batch[Any]], ...], tuple[type[Batch[Any]], ...]] | None = None
        for arm in arms:
            while isinstance(arm, TypeAliasType):
                arm = arm.__value__
            if get_origin(arm) is tuple:
                t_args = get_args(arm)
                if len(t_args) != 2:
                    raise TypeError(f"{owner_name} binary input tuple must have exactly 2 Batch types, got {arm!r}.")
                q_types = cls._unwrap_batch_union(t_args[0])
                t_types = cls._unwrap_batch_union(t_args[1])
                if not q_types or not t_types:
                    raise TypeError(f"{owner_name} binary input must contain concrete Batch subclasses, got {arm!r}.")
                if binary is not None:
                    raise TypeError(f"{owner_name} cannot declare multiple binary input tuples: {tp!r}.")
                binary = (q_types, t_types)
            else:
                b_cls = cls._unwrap_concrete_batch(arm)
                if b_cls is None:
                    raise TypeError(
                        f"{owner_name} input_type must consist solely of concrete Batch subclasses "
                        f"(or a 2-tuple thereof), got {tp!r}."
                    )
                if b_cls not in unary:
                    unary.append(b_cls)
        if not unary and binary is None:
            raise TypeError(f"{owner_name} must declare at least one concrete Batch input type, got {tp!r}.")
        return tuple(unary), binary

    @classmethod
    def _format_input_spec(
        cls,
        unary: tuple[type[Batch[Any]], ...],
        binary: tuple[tuple[type[Batch[Any]], ...], tuple[type[Batch[Any]], ...]] | None,
    ) -> Any:
        parts: list[Any] = list(unary)
        if binary is not None:
            parts.append(GenericAlias(tuple, (cls._format_union(binary[0]), cls._format_union(binary[1]))))
        if not parts:
            return None
        res = parts[0]
        for p in parts[1:]:
            res = res | p
        return res

    @classmethod
    def _bind_generic_io(cls: type[Any]) -> None:
        for base in getattr(cls, "__orig_bases__", ()):
            origin = get_origin(base)
            if not (isinstance(origin, type) and issubclass(origin, Tool)):
                continue
            args = get_args(base)
            if len(args) < 2:
                continue
            in_arg, out_arg = args[0], args[1]
            if not isinstance(in_arg, TypeVar) and in_arg is not Any:
                unary, binary = cls._parse_input_spec(in_arg, cls.__name__)
                cls._unary_in_types = unary
                cls._binary_in_types = binary
                cls._input_type = cls._format_input_spec(unary, binary)
            if not isinstance(out_arg, TypeVar) and out_arg is not Any:
                out_cls = cls._unwrap_concrete_batch(out_arg)
                if out_cls is None:
                    raise TypeError(f"{cls.__name__} output_type must be a concrete Batch subclass, got {out_arg!r}.")
                cls._output_type = out_cls
            break

    @classmethod
    def _resolve_derived_io(cls: type[Any]) -> None:
        return

    @classmethod
    def _validate_concrete_io(cls: type[Any]) -> None:
        if ABC in cls.__bases__ or inspect.isabstract(cls) or cls.__dict__.get("_IS_DYNAMIC_WRAPPER", False):
            return
        if getattr(cls, "_output_type", None) is None:
            raise TypeError(
                f"Concrete Tool subclass {cls.__name__} must parameterize a concrete Batch output_type "
                f"(e.g. Tool[Seqs, Genes])."
            )
        if not cls._unary_in_types and cls._binary_in_types is None:
            raise TypeError(
                f"Concrete Tool subclass {cls.__name__} must parameterize a concrete Batch input_type "
                f"(e.g. Tool[Seqs, Genes] or Tool[tuple[HmmProfiles, Seqs], HmmHits])."
            )

    @classmethod
    def _init_struct_metadata(cls: type[Any]) -> None:
        super()._init_struct_metadata()
        if cls is Tool:
            return
        cls._bind_generic_io()
        cls._resolve_derived_io()
        cls._validate_concrete_io()

    def _resolve_input_type(self) -> Any:
        return type(self)._input_type

    def _resolve_output_type(self) -> type[Batch[Any]]:
        out = type(self)._output_type
        assert out is not None
        return out

    @property
    def unary_input_types(self) -> tuple[type[Batch[Any]], ...]:
        r"""Concrete `Batch` subclasses accepted as single-argument unary input."""
        return type(self)._unary_in_types

    @property
    def is_streamable(self) -> bool:
        r"""Whether this tool safely executes chunk-by-chunk across out-of-core streams."""
        return bool(self.streamable) and len(self.unary_input_types) > 0

    def bind_queries(self, queries: Batch[Any], /) -> BoundTool[Any, Out]:
        r"""Bind a fixed query `Batch` to a binary `Tool`, producing a unary [`BoundTool`][baclib.pipeline.BoundTool].

        Fixes the first argument of a `Tool[tuple[QueryBatch, TargetBatch], Out]` (such as a panel
        of [Profile-HMMs](https://en.wikipedia.org/wiki/Hidden_Markov_model)) so the resulting
        unary engine accepts streaming target batches and can be piped with `|` or persisted to
        `.bacz`.

        Args:
            queries: Concrete query `Batch` matching the first element of this tool's binary input
                tuple.

        Returns:
            Immutable, streamable [`BoundTool`][baclib.pipeline.BoundTool] accepting target batches.

        Raises:
            TypeError: If this tool does not accept a binary input pair or `queries` has the wrong
                `Batch` type.
        """
        return BoundTool(tool=self, bound_batch=queries, side="queries")

    def bind_targets(self, targets: Batch[Any], /) -> BoundTool[Any, Out]:
        r"""Bind a fixed target `Batch` to a binary `Tool`, producing a unary [`BoundTool`][baclib.pipeline.BoundTool].

        Fixes the second argument of a `Tool[tuple[QueryBatch, TargetBatch], Out]` (such as a
        reference chromosome NC_000913.3 or protein database) so the resulting unary engine accepts
        streaming query batches and can be piped with `|` or saved to `.bacz`.

        Args:
            targets: Concrete target `Batch` matching the second element of this tool's binary
                input tuple.

        Returns:
            Immutable, streamable [`BoundTool`][baclib.pipeline.BoundTool] accepting query batches.

        Raises:
            TypeError: If this tool does not accept a binary input pair or `targets` has the wrong
                `Batch` type.
        """
        return BoundTool(tool=self, bound_batch=targets, side="targets")

    def __or__[NextOut: Batch[Any]](self, other: Tool[Any, NextOut]) -> ChainPipeline[In, NextOut]:
        r"""Compose `self` followed by `other` into a flattened, type-checked [`ChainPipeline`][baclib.pipeline.ChainPipeline].

        Validates eagerly that `self.output_type` is a subclass of at least one type in
        `other.unary_input_types` and flattens nested `ChainPipeline` operands into a single linear
        step tuple.

        Args:
            other: Downstream unary `Tool` or `Pipeline` consuming `self.output_type`.

        Returns:
            Flattened [`ChainPipeline`][baclib.pipeline.ChainPipeline] executing `self` then `other`.

        Raises:
            TypeError: If `self` or `other` lacks a compatible unary `Batch` boundary.
        """
        if not isinstance(other, Tool):
            return NotImplemented
        left = self.steps if isinstance(self, ChainPipeline) else (self,)
        right = other.steps if isinstance(other, ChainPipeline) else (other,)
        return ChainPipeline(steps=(*left, *right))

    def _init_stream_state(self) -> Any:
        return [0]

    def _run_chunk_with_offset(self, chunk: Batch[Any], rec_offset: int, state: Any) -> tuple[Out, int]:
        out = self(cast(In, chunk))
        cum_out = int(state[0])
        state[0] = cum_out + len(out)
        if self._preserves_input_indices:
            return out, cum_out
        idx_fields = out._input_index_fields
        if len(idx_fields) == 1 and rec_offset != 0:
            out = out._shift_index_fields({idx_fields[0]: rec_offset})
        return out, cum_out

    def _iter_input_chunks(
        self, source: Iterable[Any] | BatchStore[Any] | BaseReader[Any, Any], batch_size: int
    ) -> Iterator[Batch[Any]]:
        allowed = self.unary_input_types
        it: Iterator[Any]
        if isinstance(source, BatchStore):
            if not any(issubclass(source.batch_type, a) for a in allowed):
                raise TypeError(
                    f"{type(self).__name__} expects input in {allowed}, got BatchStore[{source.batch_type.__name__}]."
                )
            it = source.iter_batches()
        elif isinstance(source, BaseReader):
            it = source.iter_batches(batch_size=batch_size)
        else:
            it = iter(source)
        for chunk in it:
            if not isinstance(chunk, allowed):
                raise TypeError(
                    f"{type(self).__name__} stream expects chunks of type {allowed}, got {type(chunk).__name__}."
                )
            yield chunk

    def stream(
        self,
        source: Iterable[Any] | BatchStore[Any] | BaseReader[Any, Any],
        *,
        batch_size: int = 4096,
    ) -> Iterator[Out]:
        r"""Execute this tool lazily across chunked inputs with automatic global record-index shifting.

        Streams batches from an iterable, seekable `.bacz` [`BatchStore`][baclib.io.store.BatchStore],
        or streaming [`BaseReader`][baclib.io.base.BaseReader] in $O(\text{batch\_size})$ working
        memory. For tools emitting indexed outputs (such as `seq_indices` or `query_indices`), any
        `_input_index_fields` column is shifted by the cumulative input record count so concatenated
        outputs match single-batch execution.

        Args:
            source: Input `Batch` chunks, an open [`BatchStore`][baclib.io.store.BatchStore], or a
                [`BaseReader`][baclib.io.base.BaseReader] (such as a
                [FASTA](https://en.wikipedia.org/wiki/FASTA_format) or
                [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) reader).
            batch_size: Records per chunk when reading from a `BaseReader` (ignored for
                `BatchStore` and pre-chunked iterables).

        Yields:
            Transformed output `Batch` chunks with globally consistent index columns.

        Raises:
            TypeError: If `self.is_streamable` is `False` or `source` produces incompatible `Batch`
                types.
        """
        if not self.is_streamable:
            raise TypeError(
                f"{type(self).__name__} is not streamable across independent chunks; call it on a full Batch."
            )
        state = self._init_stream_state()
        in_offset = 0
        for chunk in self._iter_input_chunks(source, batch_size):
            out_chunk, _ = self._run_chunk_with_offset(chunk, in_offset, state)
            in_offset += len(chunk)
            yield out_chunk

    def to_store(
        self,
        source: Iterable[Any] | BatchStore[Any] | BaseReader[Any, Any],
        dest: str | Path,
        *,
        batch_size: int = 4096,
        row_group_size: int = 65_536,
        compress: bool = True,
        level: int = 3,
        frame_size: int = 65_536,
        overwrite: bool = True,
    ) -> BatchStore[Out]:
        r"""Stream `source` through this tool directly into a seekable `.bacz` [`BatchStore`][baclib.io.store.BatchStore].

        Combines [`stream`][baclib.pipeline.Tool.stream] with [`BaczWriter`][baclib.io.bacz.BaczWriter]
        to write large outputs incrementally to row-group-indexed
        [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
        disk storage and return a queryable `BatchStore[Out]`.

        Args:
            source: Input `Batch` chunks, an open `BatchStore`, or a `BaseReader`.
            dest: Destination filesystem path for the output `.bacz` store.
            batch_size: Input chunk size when pulling from a `BaseReader`.
            row_group_size: Target output records buffered per on-disk row group.
            compress: Whether to compress row groups with Seekable Zstandard.
            level: [Zstandard](https://facebook.github.io/zstd/) compression level.
            frame_size: Target uncompressed byte size per Seekable Zstandard frame.
            overwrite: Whether to replace an existing file at `dest`.

        Returns:
            Read-only [`BatchStore`][baclib.io.store.BatchStore] opened on `dest` yielding batches
            of type `Out`.

        Raises:
            TypeError: If `self.is_streamable` is `False` or `source` yields incompatible `Batch`
                types.
        """
        if not self.is_streamable:
            raise TypeError(
                f"{type(self).__name__} is not streamable across independent chunks; call it on a full Batch."
            )
        out_cls = cast(type[Out], self.output_type)
        with BaczWriter(
            dest,
            out_cls,
            row_group_size=row_group_size,
            compress=compress,
            level=level,
            frame_size=frame_size,
            overwrite=overwrite,
        ) as writer:
            for out_chunk in self.stream(source, batch_size=batch_size):
                writer.write(out_chunk)
        return cast(BatchStore[Out], BatchStore.open(dest))

    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Out:
        r"""Execute this tool on its input `Batch` (or `(queries, targets)` pair) and return `Out`.

        Args:
            *args: Concrete input `Batch` (unary) or `(queries, targets)` `Batch` pair (binary).
            **kwargs: Optional tool-specific keyword arguments defined by concrete subclasses.

        Returns:
            Computed output `Batch` container of type `output_type`.
        """
        ...


# Partially Bound Binary Tools -----------------------------------------------------------------------------------------
class BoundTool[In: Batch[Any] = Batch[Any], Out: Batch[Any] = Batch[Any]](Tool[In, Out]):
    r"""Immutable, `.bacz`-savable unary adapter fixing one side of a binary [`Tool`][baclib.pipeline.Tool].

    Created by [`Tool.bind_queries`][baclib.pipeline.Tool.bind_queries] or
    [`Tool.bind_targets`][baclib.pipeline.Tool.bind_targets]. Because `BoundTool` inherits from
    [`Tool`][baclib.pipeline.Tool], a pre-bound database search engine can be composed with `|`,
    streamed across chunks via `.stream()` / `.to_store()` (automatically shifting only the
    unbound side's index column), and saved/reloaded via `.save()` / `.load()`.

    Attributes:
        tool: Wrapped binary `Tool` accepting `(queries, targets)`.
        bound_batch: Fixed `Batch` passed on `side` for every invocation.
        side: Which operand of `tool` is fixed.
    """

    _IS_DYNAMIC_WRAPPER: ClassVar[bool] = True

    tool: Tool[Any, Out]
    bound_batch: Batch[Any]
    side: Literal["queries", "targets"] = "queries"

    def __post_init__(self) -> None:
        if not isinstance(self.tool, Tool):
            raise TypeError(f"BoundTool.tool must be a Tool instance, got {type(self.tool).__name__}.")
        if self.side not in ("queries", "targets"):
            raise ValueError(f"BoundTool.side must be 'queries' or 'targets', got {self.side!r}.")
        bin_types = type(self.tool)._binary_in_types
        if bin_types is None:
            raise TypeError(
                f"{type(self.tool).__name__} does not accept a binary (queries, targets) input pair and cannot be bound."
            )
        expected = bin_types[0] if self.side == "queries" else bin_types[1]
        if not isinstance(self.bound_batch, expected):
            exp_names = " | ".join(c.__name__ for c in expected)
            raise TypeError(
                f"{type(self.tool).__name__}.bind_{self.side} expects {exp_names}, "
                f"got {type(self.bound_batch).__name__}."
            )

    def _resolve_input_type(self) -> Any:
        return Tool._format_union(self.unary_input_types)

    @property
    def unary_input_types(self) -> tuple[type[Batch[Any]], ...]:
        r"""Concrete `Batch` subclasses accepted for the unbound operand."""
        bin_types = type(self.tool)._binary_in_types
        assert bin_types is not None
        return bin_types[1] if self.side == "queries" else bin_types[0]

    def _resolve_output_type(self) -> type[Batch[Any]]:
        return self.tool.output_type

    @property
    def is_streamable(self) -> bool:
        r"""Whether the wrapped binary `tool` supports chunked streaming against `bound_batch`."""
        return bool(self.tool.streamable)

    def _run_chunk_with_offset(self, chunk: Batch[Any], rec_offset: int, state: Any) -> tuple[Out, int]:
        out = self(cast(In, chunk))
        cum_out = int(state[0])
        state[0] = cum_out + len(out)
        idx_fields = out._input_index_fields
        if len(idx_fields) == 2 and rec_offset != 0:
            shift_col = idx_fields[1] if self.side == "queries" else idx_fields[0]
            out = out._shift_index_fields({shift_col: rec_offset})
        elif len(idx_fields) == 1 and rec_offset != 0:
            out = out._shift_index_fields({idx_fields[0]: rec_offset})
        return out, cum_out

    def __call__(self, batch: In, /) -> Out:
        r"""Execute the wrapped binary `tool` with `bound_batch` fixed on `self.side`.

        Args:
            batch: Unbound input `Batch` (targets when `side == "queries"`, queries when
                `side == "targets"`).

        Returns:
            Output `Batch` produced by the wrapped binary tool.
        """
        if self.side == "queries":
            return self.tool(self.bound_batch, batch)
        return self.tool(batch, self.bound_batch)


# Multi-Tool Composable Pipelines --------------------------------------------------------------------------------------
@dataclass_transform(frozen_default=True, kw_only_default=True, field_specifiers=(field,))
class Pipeline[In = Any, Out: Batch[Any] = Batch[Any]](Tool[In, Out], ABC):
    r"""Composable multi-tool [`Tool`][baclib.pipeline.Tool] for declarative sequential and branching workflows.

    Supports three composition patterns:

    - **Declarative sequential subclass**: Declare ordered `Tool` fields on a `Pipeline` subclass
      without overriding `__call__`. Class creation validates that consecutive stages type-match,
      derives `input_type` and `output_type` from the first and last stage, and propagates
      cumulative per-stage index offsets during `.stream()`.
    - **Custom branching subclass**: Declare child `Tool` fields (optionally `| None`) and override
      `__call__` to combine multiple analyses (such as gene calls with
      [Profile-HMM](https://en.wikipedia.org/wiki/Hidden_Markov_model) annotations).
    - **Ad-hoc linear chains**: Combine compatible unary tools with `tool_a | tool_b` or
      [`Pipeline.chain`][baclib.pipeline.Pipeline.chain], producing a
      [`ChainPipeline`][baclib.pipeline.ChainPipeline].

    Examples:
        Declare a reusable sequential `Pipeline` subclass whose I/O types are inferred automatically:

        ```python
        import numpy as np
        from baclib.interval import Intervals, Strand
        from baclib.pipeline import Pipeline, Tool


        class KeepForward(Tool[Intervals, Intervals]):
            def __call__(self, batch: Intervals) -> Intervals:
                return batch.filter(batch.strands == int(Strand.FORWARD))


        class MergeAdjacent(Tool[Intervals, Intervals]):
            def __call__(self, batch: Intervals) -> Intervals:
                return batch.merge(max_gap=0)


        class ForwardOperons(Pipeline):
            keep: KeepForward = KeepForward()
            merge: MergeAdjacent = MergeAdjacent()


        pipe = ForwardOperons()
        assert pipe.input_type is Intervals and pipe.output_type is Intervals and len(pipe.tools) == 2
        iv = Intervals(
            starts=np.array([0, 100, 100], dtype=np.int32),
            ends=np.array([100, 250, 300], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
        )
        res = pipe(iv)
        assert res.starts.tolist() == [0] and res.ends.tolist() == [250]
        ```
    """

    __slots__ = ()
    _IS_PIPELINE: ClassVar[bool] = True
    _tool_fields: ClassVar[tuple[str, ...]] = ()
    _is_auto_sequential: ClassVar[bool] = False

    @classmethod
    def _extract_tool_field_spec(
        cls, ann: Any
    ) -> tuple[type[Tool[Any, Any]], bool, tuple[type[Batch[Any]], ...], type[Batch[Any]] | None] | None:
        while isinstance(ann, TypeAliasType):
            ann = ann.__value__
        origin = get_origin(ann)
        optional = False
        candidate = ann
        if origin in (UnionType, Union):
            non_none = [a for a in get_args(ann) if a is not type(None)]
            optional = len(non_none) < len(get_args(ann))
            if len(non_none) != 1:
                return None
            candidate = non_none[0]
            while isinstance(candidate, TypeAliasType):
                candidate = candidate.__value__
        cand_origin = get_origin(candidate) or candidate
        if not (isinstance(cand_origin, type) and issubclass(cand_origin, Tool)):
            return None
        unary = cand_origin._unary_in_types
        out_cls: type[Batch[Any]] | None = getattr(cand_origin, "_output_type", None)
        if cand_origin._IS_DYNAMIC_WRAPPER and (t_args := get_args(candidate)) and len(t_args) >= 2:
            if not isinstance(t_args[0], TypeVar) and t_args[0] is not Any:
                unary, _ = cls._parse_input_spec(t_args[0], cls.__name__)
            if not isinstance(t_args[1], TypeVar) and t_args[1] is not Any:
                out_cls = cls._unwrap_concrete_batch(t_args[1])
        return cand_origin, optional, unary, out_cls

    @classmethod
    def _collect_tool_fields(
        cls: type[Any],
    ) -> list[tuple[str, type[Tool[Any, Any]], bool, tuple[type[Batch[Any]], ...], type[Batch[Any]] | None]]:
        if "__dataclass_fields__" not in cls.__dict__:
            return []
        hints = cls._collect_mro_hints()
        found: list[tuple[str, type[Tool[Any, Any]], bool, tuple[type[Batch[Any]], ...], type[Batch[Any]] | None]] = []
        for f in fields(cls):
            if not f.init:
                continue
            ann = hints.get(f.name, f.type)
            if (spec := cls._extract_tool_field_spec(ann)) is not None:
                found.append((f.name, *spec))
        return found

    @classmethod
    def _resolve_derived_io(cls: type[Any]) -> None:
        if cls is Pipeline:
            return
        tool_specs = cls._collect_tool_fields()
        cls._tool_fields = tuple(name for name, *_ in tool_specs)
        cls._is_auto_sequential = False
        if ABC in cls.__bases__ or cls.__dict__.get("_IS_DYNAMIC_WRAPPER", False):
            return
        uses_default_call = cls.__call__ is Pipeline.__call__
        if not uses_default_call:
            return
        if not tool_specs:
            raise TypeError(
                f"Concrete sequential Pipeline {cls.__name__} must declare at least one Tool field or override __call__."
            )
        for name, t_cls, optional, unary, out_cls in tool_specs:
            if optional:
                raise TypeError(
                    f"Sequential Pipeline {cls.__name__}.{name} cannot be optional (`| None`) without overriding __call__."
                )
            if not unary or out_cls is None:
                raise TypeError(
                    f"Sequential Pipeline {cls.__name__}.{name} ({t_cls.__name__}) must declare unary Batch input and output types."
                )
        for (n1, t1, _, _, out1), (n2, t2, _, unary2, _) in zip(tool_specs, tool_specs[1:], strict=False):
            assert out1 is not None
            if not any(issubclass(out1, u) for u in unary2):
                raise TypeError(
                    f"Incompatible sequential Pipeline {cls.__name__} stages: "
                    f"{n1} ({t1.__name__} -> {out1.__name__}) cannot feed {n2} ({t2.__name__} expecting {unary2})."
                )
        first_unary = tool_specs[0][3]
        last_out = tool_specs[-1][4]
        assert last_out is not None
        if cls._unary_in_types:
            if not all(any(issubclass(u, fu) for fu in first_unary) for u in cls._unary_in_types):
                raise TypeError(
                    f"Pipeline {cls.__name__} declared input {cls.input_type!r} incompatible with first stage "
                    f"{tool_specs[0][0]} expecting {first_unary}."
                )
        else:
            cls._unary_in_types = first_unary
            cls._input_type = cls._format_input_spec(first_unary, None)
        if (declared_out := getattr(cls, "_output_type", None)) is not None:
            if not issubclass(last_out, declared_out):
                raise TypeError(
                    f"Pipeline {cls.__name__} declared output {declared_out.__name__} incompatible with last stage "
                    f"{tool_specs[-1][0]} returning {last_out.__name__}."
                )
        else:
            cls._output_type = last_out
        cls._is_auto_sequential = True

    @property
    def tools(self) -> tuple[Tool[Any, Any], ...]:
        r"""Active child `Tool` instances owned by this pipeline in declaration order."""
        return tuple(v for f in self._tool_fields if isinstance(v := getattr(self, f), Tool))

    @property
    def is_streamable(self) -> bool:
        r"""Whether this pipeline and all of its active child tools support chunked streaming."""
        if not bool(self.streamable) or len(self.unary_input_types) == 0:
            return False
        if self._is_auto_sequential or isinstance(self, ChainPipeline):
            return all(t.is_streamable for t in self.tools)
        return True

    @classmethod
    def chain(cls, *steps: Tool[Any, Any]) -> ChainPipeline[Any, Any]:
        r"""Construct a flattened, type-checked [`ChainPipeline`][baclib.pipeline.ChainPipeline] from ordered tools.

        Args:
            *steps: One or more unary `Tool` or `Pipeline` instances executed left to right.

        Returns:
            Flattened [`ChainPipeline`][baclib.pipeline.ChainPipeline] chaining all stages.

        Raises:
            ValueError: If no steps are provided.
            TypeError: If any step is not a `Tool` or adjacent input/output `Batch` types are
                incompatible.
        """
        return ChainPipeline(steps=steps)

    def _init_stream_state(self) -> Any:
        if self._is_auto_sequential or isinstance(self, ChainPipeline):
            return [step._init_stream_state() for step in self.tools]
        return super()._init_stream_state()

    def _run_chunk_with_offset(self, chunk: Batch[Any], rec_offset: int, state: Any) -> tuple[Out, int]:
        if self._is_auto_sequential or isinstance(self, ChainPipeline):
            cur: Any = chunk
            cur_off = rec_offset
            for step, sub_state in zip(self.tools, state, strict=True):
                cur, cur_off = step._run_chunk_with_offset(cur, cur_off, sub_state)
            return cast(Out, cur), cur_off
        return super()._run_chunk_with_offset(chunk, rec_offset, state)

    def __call__(self, *args: Any, **kwargs: Any) -> Out:
        r"""Execute sequential child tools in declaration order (overridden by branching or binary pipelines).

        Args:
            *args: Single positional input `Batch` for auto-sequential unary pipelines, or
                subclass-defined `(queries, targets)` arguments on binary `Pipeline` subclasses.
            **kwargs: Optional pipeline-specific keyword arguments defined by concrete subclasses.

        Returns:
            Output `Batch` produced by the pipeline.
        """
        if len(args) != 1 or kwargs:
            raise TypeError(f"{type(self).__name__}.__call__ expects a single positional Batch argument.")
        cur: Any = args[0]
        for step in self.tools:
            cur = step(cur)
        return cast(Out, cur)


class ChainPipeline[In = Any, Out: Batch[Any] = Batch[Any]](Pipeline[In, Out]):
    r"""Flattened, type-checked linear [`Pipeline`][baclib.pipeline.Pipeline] created by `tool_a | tool_b` or `Pipeline.chain(...)`.

    Validates adjacent stage compatibility upon construction, flattens nested `ChainPipeline` steps
    associatively, and streams chunk-by-chunk whenever every constituent step is streamable.

    Attributes:
        steps: Flat non-empty tuple of constituent unary `Tool` stages in execution order.
    """

    _IS_DYNAMIC_WRAPPER: ClassVar[bool] = True

    steps: tuple[Tool[Any, Any], ...] = ()

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("ChainPipeline requires at least one Tool step.")
        flat: list[Tool[Any, Any]] = []
        for s in self.steps:
            if not isinstance(s, Tool):
                raise TypeError(f"ChainPipeline steps must be Tool instances, got {type(s).__name__}.")
            if isinstance(s, ChainPipeline):
                flat.extend(s.steps)
            else:
                flat.append(s)
        if not flat[0].unary_input_types:
            raise TypeError(
                f"ChainPipeline first step {type(flat[0]).__name__} requires binary inputs; "
                "bind one side via .bind_queries(...) or .bind_targets(...) first."
            )
        for prev, nxt in zip(flat, flat[1:], strict=False):
            prev_out = prev.output_type
            nxt_in = nxt.unary_input_types
            if not nxt_in:
                raise TypeError(
                    f"Cannot pipe {type(prev).__name__} (output {prev_out.__name__}) into binary tool "
                    f"{type(nxt).__name__}; bind one side via .bind_queries(...) or .bind_targets(...) first."
                )
            if not any(issubclass(prev_out, allowed) for allowed in nxt_in):
                allowed_str = " | ".join(c.__name__ for c in nxt_in)
                raise TypeError(
                    f"Cannot pipe {type(prev).__name__} (output {prev_out.__name__}) into "
                    f"{type(nxt).__name__} (expects {allowed_str})."
                )
        object.__setattr__(self, "steps", tuple(flat))

    @property
    def tools(self) -> tuple[Tool[Any, Any], ...]:
        r"""Flattened constituent `Tool` steps in execution order."""
        return self.steps

    def _resolve_input_type(self) -> Any:
        return self.steps[0].input_type

    @property
    def unary_input_types(self) -> tuple[type[Batch[Any]], ...]:
        r"""Concrete unary `Batch` subclasses accepted by the first step."""
        return self.steps[0].unary_input_types

    def _resolve_output_type(self) -> type[Batch[Any]]:
        return self.steps[-1].output_type

    def __call__(self, batch: In, /) -> Out:
        r"""Execute all chained `steps` sequentially on `batch` and return the final `Batch`.

        Args:
            batch: Input `Batch` matching `self.input_type`.

        Returns:
            Final transformed `Batch` of type `self.output_type`.
        """
        cur: Any = batch
        for step in self.steps:
            cur = step(cur)
        return cast(Out, cur)
