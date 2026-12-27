r"""[Rayon](https://github.com/rayon-rs/rayon)-accelerated [`Bootstrap`][baclib.math.resampling.Bootstrap] and [`Jackknife`][baclib.math.resampling.Jackknife] resampling pipelines.

Provides composable [`Pipeline`][baclib.pipeline.Pipeline] engines backed by deterministic
[Rust](https://www.rust-lang.org/) SplitMix64 / xorshift64* kernels for both direct batch
subsampling and wrapped estimator replication across four resampling axes:

- **`"records"`**: Resamples whole rows of any columnar [`Batch`][baclib.struct.Batch] or
  [`RaggedBatch`][baclib.struct.RaggedBatch] (such as isolates, reads, or intervals).
- **`"elements"`**: Resamples elements within each ragged record independently in parallel
  (using Knuth Algorithm S without replacement in [`Jackknife`][baclib.math.resampling.Jackknife]
  so sorted unique sets such as `Sketches` remain strictly sorted with zero re-sorting).
- **`"columns"`**: Draws one shared column index set per replicate and gathers synchronized
  positions across equal-length ragged sequences (such as multiple sequence alignments) or 2D
  [`Padded`][baclib.struct.Padded] tensors.
- **`"seeds"`**: Re-runs a wrapped `estimator` across independent deterministic hash or PRNG
  `seed` values (such as multi-seed [Mashtree](https://github.com/lskatz/mashtree) bootstrapping).

Examples:
    Subsample ragged batches without replacement via [Jackknife resampling](https://en.wikipedia.org/wiki/Jackknife_resampling)
    and resample alignment columns via [Bootstrapping](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)):

    ```python
    from baclib.math.resampling import Bootstrap, Jackknife
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.kmers.sketches import MinHashSketcher
    from baclib.seq.models import Seqs

    seqs = Seqs.random(Alphabet.DNA, n_seqs=3, length=1000, rng=7)
    sketches = MinHashSketcher(k=15, num_hashes=100)(seqs)

    # Order-preserving 50% hash jackknife keeps every sketch strictly sorted
    half = Jackknife(axis="elements", fraction=0.5, seed=42)(sketches)
    assert len(half) == 3 and half.lengths.tolist() == [50, 50, 50]
    assert all((half[i].hashes[:-1] < half[i].hashes[1:]).all() for i in range(3))

    # Synchronized column bootstrap across an equal-length alignment
    msa = Seqs.from_parts([b"s1", b"s2"], [b"ACGTACGT", b"ACGTTCGA"])
    boot_msa = Bootstrap(axis="columns", seed=11)(msa)
    assert len(boot_msa) == 2 and boot_msa.lengths.tolist() == [8, 8]
    ```
"""

import math
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal, cast, overload

import numpy as np

from baclib._native.math import NativeMath
from baclib.hashing import HasherBase, SplitMix64
from baclib.pipeline import BoundTool, ChainPipeline, Pipeline, Tool
from baclib.struct import Batch, Padded, RaggedBatch


class Resampler[In = Any, Out: Batch[Any] = Batch[Any]](Pipeline[In, Out], ABC):
    r"""Abstract [Rayon](https://github.com/rayon-rs/rayon)-accelerated resampling [`Pipeline`][baclib.pipeline.Pipeline] base class.

    Operates in two modes:

    - **Standalone mode (`estimator=None`)**: Transforms an input `Batch` or `RaggedBatch` directly
      along `axis`, defaulting to 1 replicate when `n_replicates=None`.
    - **Wrapped estimator mode (`estimator=Tool`)**: Evaluates `estimator` across `n_replicates`
      resampled inputs (or re-seeded clones when `axis="seeds"`), defaulting to 100 replicates when
      `n_replicates=None` and concatenating all replicate outputs. When `estimator` is a
      [`ChainPipeline`][baclib.pipeline.ChainPipeline] ending in streamable index-free stages (such
      as `SketchDistancer() | NeighborJoining()`), intermediate outputs are concatenated so trailing
      stages execute all replicates in a single parallel Rust call.

    Attributes:
        estimator: Optional unary `Tool` or `Pipeline` evaluated on every replicate.
        axis: Resampling dimension.
        n_replicates: Number of replicates to generate (`None` uses 1 standalone or 100 wrapped).
        seed: 64-bit deterministic master seed split across replicates via SplitMix64.
    """

    type Axis = Literal["records", "elements", "columns", "seeds"]

    _AXES: ClassVar[frozenset[str]] = frozenset({"records", "elements", "columns", "seeds"})
    _IS_DYNAMIC_WRAPPER: ClassVar[bool] = True
    streamable: ClassVar[bool] = False

    estimator: Tool[In, Out] | None = None
    axis: Resampler.Axis = "records"
    n_replicates: int | None = None
    seed: int = 0

    def _validate_base(self) -> None:
        if self.estimator is not None:
            if not isinstance(self.estimator, Tool):
                raise TypeError(f"Resampler.estimator must be a Tool instance, got {type(self.estimator).__name__}.")
            if not self.estimator.unary_input_types:
                raise TypeError(
                    f"Resampler.estimator {type(self.estimator).__name__} must accept a unary Batch input; "
                    "bind one side via .bind_queries(...) or .bind_targets(...) first."
                )
        if self.axis not in self._AXES:
            raise ValueError(f"Unsupported resampling axis={self.axis!r}; expected one of {sorted(self._AXES)}.")
        if self.axis == "seeds" and self.estimator is not None and not self._has_seed_field(self.estimator):
            raise ValueError(
                f"axis='seeds' requires a `seed` field on {type(self.estimator).__name__} or one of its stages."
            )
        if self.n_replicates is not None:
            if isinstance(self.n_replicates, bool) or int(self.n_replicates) < 1:
                raise ValueError(f"n_replicates must be an integer >= 1, got {self.n_replicates!r}.")

    @property
    @abstractmethod
    def _with_replacement(self) -> bool: ...

    @property
    @abstractmethod
    def _fraction_val(self) -> float: ...

    @property
    @abstractmethod
    def _drop_val(self) -> int: ...

    @property
    def effective_replicates(self) -> int:
        r"""Resolved replicate count (`n_replicates`, or 1 standalone / 100 with an `estimator`)."""
        if self.n_replicates is not None:
            return int(self.n_replicates)
        return 1 if self.estimator is None else 100

    @property
    def tools(self) -> tuple[Tool[Any, Any], ...]:
        r"""Wrapped `estimator` tool tuple (empty in standalone mode)."""
        return (self.estimator,) if self.estimator is not None else ()

    @property
    def unary_input_types(self) -> tuple[type[Batch[Any]], ...]:
        r"""Concrete unary `Batch` subclasses accepted by this resampler."""
        if self.estimator is not None:
            return self.estimator.unary_input_types
        if self.axis == "elements":
            return (RaggedBatch,)
        if self.axis == "columns":
            return (RaggedBatch, Padded)
        return (Batch,)

    @property
    def in_type(self) -> Any:
        r"""Runtime input `Batch` type specification accepted by this resampler."""
        if self.estimator is not None:
            return self.estimator.in_type
        return self._format_input_spec(self.unary_input_types, None)

    @property
    def out_type(self) -> type[Batch[Any]]:
        r"""Runtime output `Batch` subclass returned by this resampler."""
        if self.estimator is not None:
            return self.estimator.out_type
        return RaggedBatch if self.axis == "elements" else Batch

    def _target_len(self, m: int) -> int:
        if m <= 0:
            return 0
        if not self._with_replacement and self._drop_val > 0:
            return max(0, m - self._drop_val)
        k1 = max(1, round(m * self._fraction_val))
        return k1 if self._with_replacement else min(m, k1)

    def _rep_seed(self, rep: int) -> int:
        raw = (int(self.seed) + (rep + 1) * int(SplitMix64.GOLDEN_GAMMA)) & HasherBase.MASK64
        mixed = SplitMix64.hash(raw)
        return mixed if mixed != 0 else int(SplitMix64.GOLDEN_GAMMA)

    @classmethod
    def _has_seed_field(cls, tool: Tool[Any, Any]) -> bool:
        df = tool.__dataclass_fields__
        if "seed" in df and df["seed"].init:
            return True
        if isinstance(tool, ChainPipeline):
            return any(cls._has_seed_field(step) for step in tool.steps)
        if isinstance(tool, Pipeline) and tool._tool_fields:
            return any(isinstance(c := getattr(tool, f), Tool) and cls._has_seed_field(c) for f in tool._tool_fields)
        if isinstance(tool, BoundTool):
            return cls._has_seed_field(tool.tool)
        return False

    @classmethod
    def _reseed_tool(cls, tool: Tool[Any, Any], rep_seed: int) -> tuple[Tool[Any, Any], bool]:
        df = tool.__dataclass_fields__
        if "seed" in df and df["seed"].init:
            return tool.replace(seed=rep_seed), True
        if isinstance(tool, ChainPipeline):
            new_steps: list[Tool[Any, Any]] = []
            changed = False
            for idx, step in enumerate(tool.steps):
                sub = SplitMix64.hash((rep_seed + idx) & HasherBase.MASK64) or 1
                ns, hit = cls._reseed_tool(step, sub)
                new_steps.append(ns)
                changed = changed or hit
            return (ChainPipeline(steps=tuple(new_steps)), True) if changed else (tool, False)
        if isinstance(tool, Pipeline) and tool._tool_fields:
            updates: dict[str, Any] = {}
            for idx, fname in enumerate(tool._tool_fields):
                child = getattr(tool, fname)
                if isinstance(child, Tool):
                    sub = SplitMix64.hash((rep_seed + idx) & HasherBase.MASK64) or 1
                    nc, hit = cls._reseed_tool(child, sub)
                    if hit:
                        updates[fname] = nc
            return (tool.replace(**updates), True) if updates else (tool, False)
        if isinstance(tool, BoundTool):
            new_inner, hit = cls._reseed_tool(tool.tool, rep_seed)
            return (tool.replace(tool=new_inner), True) if hit else (tool, False)
        return tool, False

    @staticmethod
    def _rebuild_ragged(
        batch: RaggedBatch[Any],
        gather: Any,
        new_lens: Any,
    ) -> RaggedBatch[Any]:
        new_offs = RaggedBatch.lengths_to_offsets(new_lens)
        kwargs: dict[str, Any] = {"offsets": new_offs, "lengths": new_lens}
        has_g = len(gather) > 0
        for f in batch._ragged_array_fields:
            arr = getattr(batch, f)
            kwargs[f] = arr[gather] if has_g else np.empty((0, *arr.shape[1:]), dtype=arr.dtype)
        for f, child_cls in batch._ragged_nested_fields.items():
            kwargs[f] = getattr(batch, f)[gather] if has_g else child_cls.empty()
        for f in batch._record_fields:
            kwargs[f] = getattr(batch, f)
        for f in batch._record_nested_fields:
            kwargs[f] = getattr(batch, f)
        for f in batch._shared_fields:
            kwargs[f] = getattr(batch, f)
        return type(batch)(**kwargs)

    def _resample_one(self, batch: Batch[Any], rep_seed: int) -> Batch[Any]:
        n = len(batch)
        if n == 0:
            return batch
        if self.axis == "records":
            k = self._target_len(n)
            if k == 0:
                return batch._empty_preserving_shared()
            idx = NativeMath.resample_indices(n, k, self._with_replacement, rep_seed)
            return batch[idx]
        if self.axis == "elements":
            if not isinstance(batch, RaggedBatch):
                raise TypeError(f"axis='elements' requires a RaggedBatch input, got {type(batch).__name__}.")
            mode = (1 if self._with_replacement else 0) | (
                2 if (self._with_replacement and batch._requires_sorted_unique_elements) else 0
            )
            gather, new_lens = NativeMath.resample_ragged(
                batch.offsets, batch.lengths, self._fraction_val, self._drop_val, mode, rep_seed
            )
            return self._rebuild_ragged(batch, gather, new_lens)
        if self.axis == "columns":
            if isinstance(batch, RaggedBatch):
                if int(batch.lengths.min()) != int(batch.lengths.max()):
                    raise ValueError("axis='columns' requires all records in RaggedBatch to share an equal length.")
                mode = (1 if self._with_replacement else 0) | 4
                gather, new_lens = NativeMath.resample_ragged(
                    batch.offsets, batch.lengths, self._fraction_val, self._drop_val, mode, rep_seed
                )
                return self._rebuild_ragged(batch, gather, new_lens)
            cols_2d = [
                f
                for f in batch._all_fields
                if f not in batch._shared_fields_set and isinstance(v := getattr(batch, f), np.ndarray) and v.ndim >= 2
            ]
            if not cols_2d:
                raise TypeError(
                    f"axis='columns' requires an equal-length RaggedBatch or 2D Batch, got {type(batch).__name__}."
                )
            width = int(getattr(batch, cols_2d[0]).shape[1])
            if any(int(getattr(batch, f).shape[1]) != width for f in cols_2d[1:]):
                raise ValueError(f"2D array fields on {type(batch).__name__} must share a common column width.")
            k = self._target_len(width)
            cols_set = frozenset(cols_2d)
            if k <= 0:
                kwargs = {
                    f: getattr(batch, f)[:, :0] if f in cols_set else getattr(batch, f) for f in batch._all_fields
                }
            else:
                col_idx = NativeMath.resample_indices(width, k, self._with_replacement, rep_seed)
                kwargs = {
                    f: getattr(batch, f)[:, col_idx] if f in cols_set else getattr(batch, f) for f in batch._all_fields
                }
            if isinstance(batch, Padded):
                kwargs["lengths"] = np.sum(kwargs["mask"], axis=1, dtype=np.int32)
            return type(batch)(**kwargs)
        raise ValueError(f"Unsupported resampling axis={self.axis!r}.")

    def _split_batchable_suffix(self, est: Tool[Any, Any]) -> tuple[Tool[Any, Any], tuple[Tool[Any, Any], ...]]:
        if not isinstance(est, ChainPipeline) or len(est.steps) < 2:
            return est, ()
        split_idx = len(est.steps)
        while split_idx > 1:
            step = est.steps[split_idx - 1]
            if not step.is_streamable or step.out_type._input_index_fields:
                break
            if self.axis == "seeds" and self._has_seed_field(step):
                break
            split_idx -= 1
        if split_idx == len(est.steps):
            return est, ()
        prefix: Tool[Any, Any] = est.steps[0] if split_idx == 1 else ChainPipeline(steps=est.steps[:split_idx])
        return prefix, est.steps[split_idx:]

    @overload
    def __call__[B: Batch[Any]](self: Resampler[Any, Batch[Any]], batch: B, /) -> B: ...

    @overload
    def __call__(self, batch: In, /) -> Out: ...

    def __call__(self, batch: Any, /) -> Any:
        r"""Resample `batch` directly or evaluate `self.estimator` across `effective_replicates` replicates.

        Args:
            batch: Input `Batch` or `RaggedBatch` matching `self.in_type`.

        Returns:
            Resampled `Batch` (standalone mode) or concatenated replicate outputs of type
            `self.out_type` (wrapped estimator mode).

        Raises:
            ValueError: If `axis="seeds"` is invoked without an estimator exposing a `seed` field,
                or if `axis="columns"` receives unequal-length ragged records.
            TypeError: If `batch` does not satisfy the structural requirements of `self.axis`.
        """
        n_reps = self.effective_replicates
        in_batch = cast(Batch[Any], batch)
        if self.estimator is None:
            if self.axis == "seeds":
                raise ValueError("axis='seeds' requires an estimator Tool exposing a `seed` field.")
            if n_reps == 1:
                return self._resample_one(in_batch, self._rep_seed(0))
            return type(in_batch).concat(self._resample_one(in_batch, self._rep_seed(r)) for r in range(n_reps))

        if len(in_batch) == 0:
            return self.estimator(batch)

        prefix, suffix = self._split_batchable_suffix(self.estimator)
        mid_results: list[Batch[Any]] = []
        if self.axis == "seeds":
            for r in range(n_reps):
                seeded_prefix, found = self._reseed_tool(prefix, self._rep_seed(r))
                if not found:
                    raise ValueError(
                        f"axis='seeds' requires a `seed` field on {type(self.estimator).__name__} or one of its stages."
                    )
                mid_results.append(seeded_prefix(in_batch))
        else:
            for r in range(n_reps):
                sub = self._resample_one(in_batch, self._rep_seed(r))
                mid_results.append(prefix(sub))

        combined: Any = type(mid_results[0]).concat(mid_results)
        for step in suffix:
            combined = step(combined)
        return combined


class Bootstrap[In = Any, Out: Batch[Any] = Batch[Any]](Resampler[In, Out]):
    r"""[Bootstrapping](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)) resampler drawing with replacement or across independent seeds.

    Samples items with replacement along `"records"`, `"elements"`, or `"columns"`, or re-seeds
    a wrapped estimator along `"seeds"`. When `axis="elements"` is applied to a sorted unique set
    container (such as `Sketches`), drawn indices are sorted and deduplicated per record in
    [Rust](https://www.rust-lang.org/) to preserve set invariants.

    Attributes:
        fraction: Target replicate sample size relative to the input axis length (positive).

    Examples:
        Run multi-seed bootstrapping over a `MinHashSketcher`:

        ```python
        from baclib.math.resampling import Bootstrap
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.kmers.sketches import MinHashSketcher
        from baclib.seq.models import Seqs

        seqs = Seqs.random(Alphabet.DNA, n_seqs=2, length=500, rng=3)
        boot = Bootstrap(estimator=MinHashSketcher(k=15, num_hashes=64), axis="seeds", n_replicates=3, seed=5)
        reps = boot(seqs)
        assert len(reps) == 6
        ```
    """

    _IS_DYNAMIC_WRAPPER: ClassVar[bool] = True

    fraction: float = 1.0

    def __post_init__(self) -> None:
        self._validate_base()
        if not (math.isfinite(float(self.fraction)) and float(self.fraction) > 0.0):
            raise ValueError(f"Bootstrap.fraction must be finite and > 0.0, got {self.fraction!r}.")

    @property
    def _with_replacement(self) -> bool:
        return True

    @property
    def _fraction_val(self) -> float:
        return float(self.fraction)

    @property
    def _drop_val(self) -> int:
        return 0


class Jackknife[In = Any, Out: Batch[Any] = Batch[Any]](Resampler[In, Out]):
    r"""Order-preserving [Jackknife resampling](https://en.wikipedia.org/wiki/Jackknife_resampling) without replacement.

    Draws subsets without replacement via Knuth Algorithm S in [Rust](https://www.rust-lang.org/),
    emitting strictly ascending indices in $O(1)$ scratch memory per record. This preserves sorted
    sketch hashes, syntenic alignment column order, and record ordering without re-sorting.

    Attributes:
        fraction: Retained fraction in $(0, 1]$ per replicate when `drop` is `None`.
        drop: Optional exact delete-$d$ item count ($d \ge 1$) overriding `fraction`.

    Examples:
        Delete-2 jackknife over `Intervals` records preserving coordinate order:

        ```python
        import numpy as np
        from baclib.interval import Intervals, Strand
        from baclib.math.resampling import Jackknife

        iv = Intervals(
            starts=np.arange(0, 600, 100, dtype=np.int32),
            ends=np.arange(50, 650, 100, dtype=np.int32),
            strands=np.full(6, Strand.FORWARD, dtype=np.int8),
        )
        sub = Jackknife(axis="records", drop=2, seed=9)(iv)
        assert len(sub) == 4 and (sub.starts[:-1] < sub.starts[1:]).all()
        ```
    """

    _IS_DYNAMIC_WRAPPER: ClassVar[bool] = True

    fraction: float = 0.5
    drop: int | None = None

    def __post_init__(self) -> None:
        self._validate_base()
        if self.drop is not None:
            if isinstance(self.drop, bool) or int(self.drop) < 1:
                raise ValueError(f"Jackknife.drop must be an integer >= 1, got {self.drop!r}.")
        elif not (math.isfinite(float(self.fraction)) and 0.0 < float(self.fraction) <= 1.0):
            raise ValueError(f"Jackknife.fraction must lie in (0.0, 1.0], got {self.fraction!r}.")

    @property
    def _with_replacement(self) -> bool:
        return False

    @property
    def _fraction_val(self) -> float:
        return float(self.fraction)

    @property
    def _drop_val(self) -> int:
        return 0 if self.drop is None else int(self.drop)
