r"""Pre-indexed seed-chain-extend read mapping (`MapIndex`, `MapIndexer`, `ReadMapper`) and structural completeness batches.

Provides a [BWA-MEM](https://github.com/lh3/bwa) / [strobealign](https://github.com/ksahlin/strobealign) /
[Minimap2](https://github.com/lh3/minimap2)-style coordinate read mapper over pre-indexed
references (`MapIndex`), combining:

- **Reusable `.bacz`-persistent target index (`MapIndex` + `MapIndexer`)**: Bundles reference
  nucleotide [`Seqs`][baclib.seq.models.Seqs], colored positional
  [`ColoredSeeds`][baclib.seq.kmers.seeds.ColoredSeeds] (serving both
  [`Pseudoaligner`][baclib.seq.kmers.seeds.Pseudoaligner] and coordinate mapping), seeder
  configuration, pre-sorted target lookup tables (zero startup radix-sort on `.bacz` reload),
  repetitive-seed `max_occurrences` thresholds, and a cached `NtHash2.DNA`
  [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter)
  ([`BloomFilter`][baclib.hashing.BloomFilter]) for [`FastqReader`][baclib.io.fastq.FastqReader]
  pre-sieving.
- **Fused parallel read mapping pipeline (`ReadMapper` -> `ReadMappings`)**: Composes
  [`Chainer`][baclib.seq.align.chaining.Chainer] and optional
  [`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner] as child `Pipeline` tools while
  running seed lookup, collinear DP chaining, batch-wide paired-end insert-size $(\mu, \sigma)$
  calibration, joint concordant pair scoring,
  [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
  [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm) mate rescue
  ([block-aligner](https://github.com/Daniel-Liu-c0deb0t/block-aligner)), split-read supplementary
  detection, optional [WFA2](https://github.com/smarco/WFA2-lib)/block-aligner base-level
  extension, and multi-mapper softmax posterior weights in one fused
  [Rust](https://www.rust-lang.org/) kernel.
- **Structural completeness and anomaly primitives**:
  - [`ReadMappings.deconvolve`][baclib.seq.align.mapper.ReadMappings.deconvolve] and
    [`reweight`][baclib.seq.align.mapper.ReadMappings.reweight]:
    [EM](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm) abundance
    deconvolution over multi-mapping templates so shared genes (rmlA, galF) retain posterior
    coverage on active loci (KL1, KL2, OCL1).
  - [`PairMatchBase.interval_coverage`][baclib.seq.align.base.PairMatchBase.interval_coverage]:
    Posterior-weighted fractional interval depth and breadth with paired-end overlap deduplication
    returning [`IntervalCoverages`][baclib.seq.align.pileup.IntervalCoverages].
  - [`ReadMappings.junction_support`][baclib.seq.align.mapper.ReadMappings.junction_support]:
    Physical gene-boundary bridging support from spanning reads and concordant read pairs.
  - [`ReadMappings.breakpoints`][baclib.seq.align.mapper.ReadMappings.breakpoints]: Soft-clip and
    split-read structural breakpoint clustering for insertions, truncations, and recombination
    junctions.

Examples:
    Build a pre-sorted `MapIndex` for a reference locus, map a short read, and inspect weighted coverage:

    ```python
    import numpy as np
    from baclib.seq.align.chaining import Chainer
    from baclib.seq.align.mapper import MapIndexer, ReadMapper
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.models import Seqs

    ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=600, rng=np.random.default_rng(11))
    read = Seqs.from_parts([b"r0"], [ref[0].seq.tobytes()[100:250]])
    idx = MapIndexer()(ref)
    maps = ReadMapper(chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40)(read, idx).primary()
    assert len(maps) == 1 and int(maps.target_intervals.starts[0]) == 100
    cov = maps.interval_coverage(ref)
    assert float(cov.breadths[0]) > 0.2
    ```
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import field
from typing import Any, ClassVar, Self

import numpy as np

from baclib._native.mapper import BlReadMapCfg, NativeMapper
from baclib._native.seq import NativeSeq
from baclib.bitfield import BitField, BitPacked
from baclib.coloring import ColoredBase, ColorSets
from baclib.hashing import BloomFilter, FNV1a64, HasherBase, SplitMix64, Wang64
from baclib.interval import Interval, Intervals, LocusBase
from baclib.math.decomposition import DeconvolutionResult, DirichletModel
from baclib.math.sparse import CSRMatrix
from baclib.pipeline import Pipeline
from baclib.seq.align.base import AlignedBase, MappedBase
from baclib.seq.align.chaining import Chainer
from baclib.seq.align.cigar import Cigar, CigarOp, Cigars, CigarStep
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2, SeqHasherBase
from baclib.seq.kmers.seeds import (
    ColoredSeed,
    ColoredSeeds,
    MinimizerSeeder,
    RandstrobeSeeder,
    SeedColorer,
    SeederBase,
    Seeds,
    SyncmerSeeder,
)
from baclib.seq.models import Seq, Seqs
from baclib.seq.reads import ReadMate, Reads
from baclib.struct import Batch, Column, View
from baclib.types import Types


# Bit-Packed Mapping Flags ---------------------------------------------------------------------------------------------
class MappingInfo(BitPacked, total_bits=16):
    r"""16-bit bit-packed mapping provenance flags stored per record in [`ReadMappings.infos`][baclib.seq.align.mapper.ReadMappings].

    Bit layout is synchronized with `rust/src/seq/align/mapper.rs`.

    Attributes:
        IS_PRIMARY: Bit 0; primary placement for this read/template vs. secondary or supplementary.
        IS_SUPPLEMENTARY: Bit 1; chimeric split-read alignment spanning a disjoint query segment.
        IS_PROPER_PAIR: Bit 2; paired-end concordant strand orientation and insert size.
        IS_MATE_RESCUED: Bit 3; alignment recovered via
            [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
            [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm) mate
            rescue.
        IS_MATE_MAPPED: Bit 4; partner mate also produced at least one mapping.
        MATE: Bits 5 to 6; [`ReadMate`][baclib.seq.reads.ReadMate] role (`UNPAIRED`, `R1`, or `R2`).
    """

    __slots__ = ()
    IS_PRIMARY = BitField(shift=0, width=1)
    IS_SUPPLEMENTARY = BitField(shift=1, width=1)
    IS_PROPER_PAIR = BitField(shift=2, width=1)
    IS_MATE_RESCUED = BitField(shift=3, width=1)
    IS_MATE_MAPPED = BitField(shift=4, width=1)
    MATE = BitField(shift=5, width=2)

    @classmethod
    def encode(
        cls,
        *,
        is_primary: bool = True,
        is_supplementary: bool = False,
        is_proper_pair: bool = False,
        is_mate_rescued: bool = False,
        is_mate_mapped: bool = False,
        mate: ReadMate = ReadMate.UNPAIRED,
    ) -> Self:
        r"""Pack scalar mapping flags into a 16-bit `MappingInfo` word."""
        word = (
            cls.IS_PRIMARY.pack(int(bool(is_primary)))
            | cls.IS_SUPPLEMENTARY.pack(int(bool(is_supplementary)))
            | cls.IS_PROPER_PAIR.pack(int(bool(is_proper_pair)))
            | cls.IS_MATE_RESCUED.pack(int(bool(is_mate_rescued)))
            | cls.IS_MATE_MAPPED.pack(int(bool(is_mate_mapped)))
            | cls.MATE.pack(int(ReadMate(mate)))
        )
        return cls(word)

    @property
    def is_primary(self) -> bool:
        r"""Whether this mapping is the primary placement."""
        return bool(MappingInfo.IS_PRIMARY.extract(self))

    @property
    def is_supplementary(self) -> bool:
        r"""Whether this mapping is a non-overlapping split-read supplementary segment."""
        return bool(MappingInfo.IS_SUPPLEMENTARY.extract(self))

    @property
    def is_proper_pair(self) -> bool:
        r"""Whether this mapping belongs to a concordant paired-end template."""
        return bool(MappingInfo.IS_PROPER_PAIR.extract(self))

    @property
    def is_mate_rescued(self) -> bool:
        r"""Whether this alignment was recovered by [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm) mate rescue."""
        return bool(MappingInfo.IS_MATE_RESCUED.extract(self))

    @property
    def is_mate_mapped(self) -> bool:
        r"""Whether the partner mate also mapped."""
        return bool(MappingInfo.IS_MATE_MAPPED.extract(self))

    @property
    def mate(self) -> ReadMate:
        r"""[`ReadMate`][baclib.seq.reads.ReadMate] role encoded on this mapping."""
        return ReadMate(int(MappingInfo.MATE.extract(self)))


# Pre-Indexed Reference Containers & Indexer ---------------------------------------------------------------------------
class MapIndexEntry(View["MapIndex"]):
    r"""Immutable zero-copy cursor over one indexed reference contig in [`MapIndex`][baclib.seq.align.mapper.MapIndex]."""

    __slots__ = ()
    _batch: MapIndex
    target: Column[Seq] = Column("targets")
    seed: Column[ColoredSeed] = Column("seeds")
    color_id: Column[int] = Column("color_ids", int)

    def __init__(self, target: Seq, seed: ColoredSeed, color_id: int = 0) -> None:
        self._bind_row(targets=target.to_batch(), seeds=seed.to_batch(), color_ids=int(color_id))


class MapIndex(Batch[MapIndexEntry], ColoredBase):
    r"""Pre-indexed, `.bacz`-persistent reference container bundling target sequences, colored seeds, and sorted lookup tables.

    Each row represents one reference sequence in `targets`, paired 1-to-1 with its positional
    [`ColoredSeeds`][baclib.seq.kmers.seeds.ColoredSeeds] and contig-level `color_ids`
    ([`ColoredBase`][baclib.coloring.ColoredBase]). Pre-sorted target seed tables
    (`sorted_hashes`, `sorted_target_indices`, `sorted_positions`, `sorted_strands`) and seeder
    parameters (`config`) are stored as `_shared_fields`, so reloading a `.bacz` index requires no
    startup radix-sorting and ensures query seeding matches the index.

    Attributes:
        targets: Reference nucleotide [`Seqs`][baclib.seq.models.Seqs] batch.
        seeds: Positional [`ColoredSeeds`][baclib.seq.kmers.seeds.ColoredSeeds] batch aligned 1-to-1
            with `targets` (directly usable with [`Pseudoaligner`][baclib.seq.kmers.seeds.Pseudoaligner]).
        color_ids: Contig-level color indices into `color_sets`.
        color_sets: Shared [`ColorSets`][baclib.coloring.ColorSets] for target contig grouping.
        config: Shared 9-element seeder descriptor storing seeder kind, hasher code, $k$, $w$, $s$,
            $w_{\min}$, $w_{\max}$, canonical flag, and `max_occurrences`.
        sorted_hashes: Shared hash-sorted seed lookup table.
        sorted_target_indices: Shared target sequence indices aligned with `sorted_hashes`.
        sorted_positions: Shared 0-based target coordinates aligned with `sorted_hashes`.
        sorted_strands: Shared target seed strand signs aligned with `sorted_hashes`.
    """

    SEEDER_MINIMIZER: ClassVar[int] = 0
    SEEDER_SYNCMER: ClassVar[int] = 1
    SEEDER_RANDSTROBE: ClassVar[int] = 2

    _shared_fields: ClassVar[tuple[str, ...]] = (
        "color_sets",
        "config",
        "sorted_hashes",
        "sorted_target_indices",
        "sorted_positions",
        "sorted_strands",
    )

    targets: Seqs
    seeds: ColoredSeeds
    color_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    color_sets: ColorSets = field(default_factory=ColorSets.empty)
    config: Types.Int32Array = field(default_factory=lambda: np.zeros(9, dtype=np.int32))
    sorted_hashes: Types.UInt64Array = field(default_factory=lambda: Types.EMPTY_U64)
    sorted_target_indices: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    sorted_positions: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    sorted_strands: Types.Int8Array = field(default_factory=lambda: Types.EMPTY_I8)
    _bloom_cache: BloomFilter | None = field(default=None, init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        n = len(self.targets)
        if n > 0 and len(self.color_ids) == 0:
            object.__setattr__(self, "color_ids", np.zeros(n, dtype=np.uint32))
        if len(self.config) == 0:
            object.__setattr__(self, "config", np.zeros(9, dtype=np.int32))
        elif len(self.config) != 9:
            raise ValueError(f"MapIndex.config must have length 9, got {len(self.config)}.")
        if len(self.config) == 9:
            object.__setattr__(self.seeds, "_is_canonical", bool(int(self.config[7])))

    def _rebuild_sorted(self) -> Self:
        h, ti, pos, st = self.seeds.sorted_soa()
        return self.replace(
            sorted_hashes=h,
            sorted_target_indices=ti,
            sorted_positions=pos,
            sorted_strands=st,
        )

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        out = super()._get_slice(item)
        return out._rebuild_sorted()

    @classmethod
    def concat(cls, batches: Iterable[Self]) -> Self:
        r"""Concatenate compatible `MapIndex` batches and rebuild the joint hash-sorted seed table."""
        all_b = list(batches)
        non_empty = [b for b in all_b if len(b) > 0]
        if not non_empty:
            return cls.empty()
        if len(non_empty) == 1:
            return non_empty[0]
        ref_cfg = non_empty[0].config[:8]
        for b in non_empty[1:]:
            if not np.array_equal(b.config[:8], ref_cfg):
                raise ValueError("Cannot concatenate MapIndex batches built with incompatible seeder configurations.")
        out = super().concat(non_empty)
        merged_cfg = non_empty[0].config.copy()
        merged_cfg[8] = max(int(b.config[8]) for b in non_empty)
        return out.replace(config=merged_cfg)._rebuild_sorted()

    @property
    def seeder_kind(self) -> int:
        r"""Seeder kind (`SEEDER_MINIMIZER`, `SEEDER_SYNCMER`, or `SEEDER_RANDSTROBE`)."""
        return int(self.config[0]) if len(self.config) == 9 else 0

    @property
    def k(self) -> int:
        r"""Seed $k$-mer length used to construct this index."""
        return int(self.config[2]) if len(self.config) == 9 else 21

    @property
    def is_canonical(self) -> bool:
        r"""Whether target seeds encode strand-canonical hashes in a single pass."""
        return bool(int(self.config[7])) if len(self.config) == 9 else True

    @property
    def max_occurrences(self) -> int:
        r"""Repetitive-seed occurrence cap (0 disables filtering)."""
        return int(self.config[8]) if len(self.config) == 9 else 0

    @staticmethod
    def _decode_hasher(code: int) -> type[HasherBase] | SeqHasherBase:
        if code == NativeSeq.HASHER_SEQ:
            return NtHash2.DNA
        if code == NativeSeq.HASHER_WANG64:
            return Wang64
        if code == NativeSeq.HASHER_FNV1A64:
            return FNV1a64
        return SplitMix64

    @property
    def seeder(self) -> SeederBase:
        r"""Reconstruct the exact [`SeederBase`][baclib.seq.kmers.seeds.SeederBase] instance encoded in `config`."""
        kind, h_code, k, w, s, w_min, w_max, canon = (int(x) for x in self.config[:8])
        hasher = self._decode_hasher(h_code)
        if kind == self.SEEDER_RANDSTROBE:
            return RandstrobeSeeder(k=k, s=s, w_min=w_min, w_max=w_max, hasher=hasher)
        if kind == self.SEEDER_SYNCMER:
            return SyncmerSeeder(k=k, s=s, canonical=bool(canon), hasher=hasher)
        return MinimizerSeeder(k=k, w=max(1, w), canonical=bool(canon), hasher=hasher)

    def extract_query_seeds(self, queries: Seqs[Any], *, both_strands: bool = True) -> tuple[Seeds, Seeds | None]:
        r"""Extract query [`Seeds`][baclib.seq.kmers.seeds.Seeds] guaranteed to match this index's seeder.

        For non-canonical seeders (`SyncmerSeeder` or `RandstrobeSeeder`) with `both_strands=True`,
        returns `(forward_seeds, reverse_complement_seeds)` so reverse-strand read placements are
        evaluated identically to forward placements.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] or [`Reads`][baclib.seq.reads.Reads] batch.
            both_strands: Whether to also seed reverse-complement queries when `not self.is_canonical`.

        Returns:
            Two-tuple `(q_seeds, rc_seeds)` where `rc_seeds` is `None` for canonical indices or
            forward-only mapping.
        """
        sd = self.seeder
        q_seeds = sd(queries)
        if not self.is_canonical and both_strands:
            return q_seeds, sd(queries.reverse_complement())
        return q_seeds, None

    def bloom_filter(self, *, fpr: float = 0.01) -> BloomFilter:
        r"""Build and cache an `NtHash2.DNA`-compatible [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) for FASTQ pre-sieving.

        For canonical `NtHash2.DNA` minimizer indices, inserts `self.sorted_hashes` directly. For
        non-canonical syncmer, randstrobe, or integer-hashed indices, extracts canonical
        `NtHash2.DNA` minimizers at `k=self.k` so `FastqReader(..., bloom=index.bloom_filter(), k=index.k)`
        retains full recall.

        Args:
            fpr: Target false-positive probability in (0, 1); cached at the default rate.

        Returns:
            Cache-blocked [`BloomFilter`][baclib.hashing.BloomFilter] over reference $k$-mer hashes.
        """
        if fpr == 0.01 and (cached := self._bloom_cache) is not None:
            return cached
        h_code = int(self.config[1]) if len(self.config) == 9 else NativeSeq.HASHER_SEQ
        if self.seeder_kind == self.SEEDER_MINIMIZER and self.is_canonical and h_code == NativeSeq.HASHER_SEQ:
            bf = BloomFilter.from_hashes(self.sorted_hashes, fpr=fpr)
        else:
            w_eff = max(1, self.k - max(1, int(self.config[4])) + 1) if int(self.config[4]) > 0 else 1
            canon_seeds = MinimizerSeeder(k=self.k, w=w_eff, canonical=True, hasher=NtHash2.DNA)(self.targets)
            bf = BloomFilter.from_hashes(canon_seeds.hashes, fpr=fpr)
        if fpr == 0.01:
            object.__setattr__(self, "_bloom_cache", bf)
        return bf


class MapIndexer(Pipeline[Seqs, MapIndex]):
    r"""Reference indexing pipeline composing a `SeederBase` and optional `SeedColorer`.

    Extracts target seeds via `seeder`, optionally compiles seed-level color sets via `colorer` so
    one `.bacz` index serves both [`Pseudoaligner`][baclib.seq.kmers.seeds.Pseudoaligner] and
    [`ReadMapper`][baclib.seq.align.mapper.ReadMapper], radix-sorts the target lookup table once,
    and computes a repetitive-seed `max_occurrences` threshold.

    Attributes:
        seeder: Positional [`SeederBase`][baclib.seq.kmers.seeds.SeederBase] extractor
            (`MinimizerSeeder`, `SyncmerSeeder`, or `RandstrobeSeeder`).
        colorer: [`SeedColorer`][baclib.seq.kmers.seeds.SeedColorer] populating
            [`ColoredSeeds`][baclib.seq.kmers.seeds.ColoredSeeds] (fills `names=targets.ids` when
            empty; pass `None` to skip seed coloring).
        max_occurrences: Maximum target occurrences permitted per seed hash; 0 auto-computes the
            $1 - \mathrm{occ\_frac}$ quantile floored at 500 so shared multi-locus alleles such as
            rmlA remain indexed.
        occ_frac: Top fraction of repetitive unique hashes filtered when `max_occurrences == 0`.
    """

    _AUTO_MAX_OCC_FLOOR: ClassVar[int] = 500
    streamable: ClassVar[bool] = False

    seeder: SeederBase = MinimizerSeeder(k=21, w=11, canonical=True, hasher=NtHash2.DNA)
    colorer: SeedColorer | None = SeedColorer()
    max_occurrences: int = 0
    occ_frac: float = 1e-4

    @classmethod
    def _encode_config(cls, sd: SeederBase, max_occurrences: int) -> Types.Int32Array:
        is_canon = sd._is_canonical
        h_code, _ = sd._resolve_hasher(canonical=is_canon)
        if isinstance(sd, RandstrobeSeeder):
            vals = (MapIndex.SEEDER_RANDSTROBE, h_code, sd.k, 0, sd.s, sd.w_min, sd.w_max, 0, max_occurrences)
        elif isinstance(sd, SyncmerSeeder):
            vals = (MapIndex.SEEDER_SYNCMER, h_code, sd.k, 0, sd.s, 0, 0, int(is_canon), max_occurrences)
        elif isinstance(sd, MinimizerSeeder):
            vals = (MapIndex.SEEDER_MINIMIZER, h_code, sd.k, sd.w, 0, 0, 0, int(is_canon), max_occurrences)
        else:
            raise TypeError(f"Unsupported seeder type for MapIndexer: {type(sd).__name__}.")
        return np.array(vals, dtype=np.int32)

    @classmethod
    def _auto_max_occurrences(cls, sorted_hashes: Types.UInt64Array, occ_frac: float) -> int:
        n = len(sorted_hashes)
        if n == 0:
            return cls._AUTO_MAX_OCC_FLOOR
        breaks = np.flatnonzero(sorted_hashes[1:] != sorted_hashes[:-1]) + 1
        starts = np.empty(len(breaks) + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = breaks
        ends = np.empty_like(starts)
        ends[:-1] = breaks
        ends[-1] = n
        counts = ends - starts
        q = float(np.clip(1.0 - occ_frac, 0.5, 1.0))
        return max(cls._AUTO_MAX_OCC_FLOOR, int(np.quantile(counts, q)))

    def __call__(
        self,
        targets: Seqs[Any],
        *,
        color_ids: Types.UInt32Array | Sequence[int] | None = None,
        color_sets: ColorSets | None = None,
    ) -> MapIndex:
        r"""Build a pre-sorted, `.bacz`-ready [`MapIndex`][baclib.seq.align.mapper.MapIndex] from reference `targets`.

        Args:
            targets: Reference nucleotide [`Seqs`][baclib.seq.models.Seqs] batch (such as KL1, KL2,
                OCL1, or NC_000913.3).
            color_ids: Per-contig color IDs referencing `color_sets`.
            color_sets: Shared [`ColorSets`][baclib.coloring.ColorSets] for target contigs.

        Returns:
            Pre-sorted [`MapIndex`][baclib.seq.align.mapper.MapIndex] ready for
            [`ReadMapper`][baclib.seq.align.mapper.ReadMapper] and `.save()`.
        """
        raw_seeds = self.seeder(targets)
        if self.colorer is not None:
            eff_colorer = (
                self.colorer.replace(names=targets.ids)
                if len(self.colorer.names) == 0 and len(targets) > 0
                else self.colorer
            )
            c_seeds = eff_colorer(raw_seeds)
        else:
            c_seeds = ColoredSeeds(
                hashes=raw_seeds.hashes,
                positions=raw_seeds.positions,
                strands=raw_seeds.strands,
                offsets=raw_seeds.offsets,
                lengths=raw_seeds.lengths,
            )
        object.__setattr__(c_seeds, "_is_canonical", raw_seeds._is_canonical)
        t_hashes, t_seq_idx, t_pos, t_str = c_seeds.sorted_soa()
        eff_max_occ = (
            int(self.max_occurrences)
            if int(self.max_occurrences) > 0
            else self._auto_max_occurrences(t_hashes, self.occ_frac)
        )
        cfg = self._encode_config(self.seeder, eff_max_occ)
        c_ids = (
            np.zeros(len(targets), dtype=np.uint32)
            if color_ids is None
            else np.ascontiguousarray(color_ids, dtype=np.uint32).ravel()
        )
        c_sets = ColorSets.empty() if color_sets is None else color_sets
        return MapIndex(
            targets=targets,
            seeds=c_seeds,
            color_ids=c_ids,
            color_sets=c_sets,
            config=cfg,
            sorted_hashes=t_hashes,
            sorted_target_indices=t_seq_idx,
            sorted_positions=t_pos,
            sorted_strands=t_str,
        )


# Structural Completeness & Breakpoint Result Batches ------------------------------------------------------------------
class JunctionSupport(View["JunctionSupports"]):
    r"""Zero-copy cursor over physical bridging support across one `(left_interval, right_interval)` junction."""

    __slots__ = ()
    _batch: JunctionSupports
    target_index: Column[int] = Column("target_indices", int)
    left_interval: Column[Interval] = Column("left_intervals")
    right_interval: Column[Interval] = Column("right_intervals")
    spanning_reads: Column[int] = Column("spanning_reads", int)
    spanning_pairs: Column[int] = Column("spanning_pairs", int)
    template_count: Column[int] = Column("template_counts", int)
    weighted_support: Column[float] = Column("weighted_supports", float)

    def __init__(
        self,
        target_index: int,
        left_interval: Interval,
        right_interval: Interval,
        spanning_reads: int,
        spanning_pairs: int,
        template_count: int,
        weighted_support: float,
    ) -> None:
        self._bind_row(
            target_indices=int(target_index),
            left_intervals=left_interval.to_batch(),
            right_intervals=right_interval.to_batch(),
            spanning_reads=int(spanning_reads),
            spanning_pairs=int(spanning_pairs),
            template_counts=int(template_count),
            weighted_supports=float(weighted_support),
        )


class JunctionSupports(Batch[JunctionSupport]):
    r"""Batch of physical gene-junction bridging read and template counts."""

    target_indices: Types.UInt32Array
    left_intervals: Intervals
    right_intervals: Intervals
    spanning_reads: Types.UInt32Array
    spanning_pairs: Types.UInt32Array
    template_counts: Types.UInt32Array
    weighted_supports: Types.Float32Array


class Breakpoint(View["Breakpoints"]):
    r"""Zero-copy cursor over one clustered soft-clip and split-read structural breakpoint."""

    __slots__ = ()
    _batch: Breakpoints
    target_index: Column[int] = Column("target_indices", int)
    pos: Column[int] = Column("positions", int)
    left_clip_count: Column[int] = Column("left_clip_counts", int)
    right_clip_count: Column[int] = Column("right_clip_counts", int)
    split_count: Column[int] = Column("split_counts", int)
    local_depth: Column[float] = Column("local_depths", float)
    weighted_support: Column[float] = Column("weighted_supports", float)
    clip_fraction: Column[float] = Column("clip_fractions", float)

    def __init__(
        self,
        target_index: int,
        pos: int,
        left_clip_count: int,
        right_clip_count: int,
        split_count: int,
        local_depth: float,
        weighted_support: float,
        clip_fraction: float,
    ) -> None:
        self._bind_row(
            target_indices=int(target_index),
            positions=int(pos),
            left_clip_counts=int(left_clip_count),
            right_clip_counts=int(right_clip_count),
            split_counts=int(split_count),
            local_depths=float(local_depth),
            weighted_supports=float(weighted_support),
            clip_fractions=float(clip_fraction),
        )


class Breakpoints(Batch[Breakpoint], LocusBase):
    r"""Batch of clustered soft-clip and split-read structural breakpoints."""

    _input_index_fields: ClassVar[tuple[str, ...]] = ("target_indices",)
    _seq_index_field: ClassVar[str | None] = "target_indices"
    _score_field: ClassVar[str | None] = "weighted_supports"

    target_indices: Types.UInt32Array
    positions: Types.Int32Array
    left_clip_counts: Types.UInt32Array
    right_clip_counts: Types.UInt32Array
    split_counts: Types.UInt32Array
    local_depths: Types.Float32Array
    weighted_supports: Types.Float32Array
    clip_fractions: Types.Float32Array

    @property
    def intervals(self) -> Intervals:
        r"""Synthesized unstranded 1-bp target [`Intervals`][baclib.interval.Intervals] from `positions` to `positions + 1`."""
        return Intervals.unstranded(self.positions, self.positions + 1)


# Read Mapping Batch & Cursor ------------------------------------------------------------------------------------------
class ReadMapping(View["ReadMappings"]):
    r"""Immutable zero-copy cursor over one mapped sequencing read alignment in [`ReadMappings`][baclib.seq.align.mapper.ReadMappings]."""

    __slots__ = ()
    _batch: ReadMappings
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    score: Column[int] = Column("scores", int)
    matches: Column[int] = Column("matches", int)
    mismatches: Column[int] = Column("mismatches", int)
    gaps: Column[int] = Column("gaps", int)
    mapq: Column[int] = Column("mapq", int)
    info: Column[MappingInfo] = Column("infos", MappingInfo)
    pair_id: Column[int] = Column("pair_ids", int)
    template_length: Column[int] = Column("template_lengths", int)
    clip_left: Column[int] = Column("clip_lefts", int)
    clip_right: Column[int] = Column("clip_rights", int)
    weight: Column[float] = Column("weights", float)
    query_interval: Column[Interval] = Column("query_intervals")
    target_interval: Column[Interval] = Column("target_intervals")
    cigar: Column[Cigar] = Column("cigars")

    def __init__(
        self,
        query_index: int,
        target_index: int,
        score: int,
        matches: int,
        mismatches: int,
        gaps: int,
        query_interval: Interval,
        target_interval: Interval,
        cigar: Cigar | None = None,
        *,
        mapq: int = 60,
        info: MappingInfo | int = 1,
        pair_id: int = -1,
        template_length: int = 0,
        clip_left: int = 0,
        clip_right: int = 0,
        weight: float = 1.0,
    ) -> None:
        self._bind_row(
            query_indices=int(query_index),
            target_indices=int(target_index),
            scores=int(score),
            matches=int(matches),
            mismatches=int(mismatches),
            gaps=int(gaps),
            mapq=max(0, min(int(mapq), 255)),
            infos=int(info),
            pair_ids=int(pair_id),
            template_lengths=int(template_length),
            clip_lefts=max(0, min(int(clip_left), 65_535)),
            clip_rights=max(0, min(int(clip_right), 65_535)),
            weights=float(weight),
            query_intervals=query_interval.to_batch(),
            target_intervals=target_interval.to_batch(),
            cigars=Cigars.unannotated(1) if cigar is None else cigar.to_batch(),
        )


class ReadMappings(Batch[ReadMapping], MappedBase, AlignedBase):
    r"""Batch combining genomic read mapping provenance and base-level alignment.

    Composes [`MappedBase`][baclib.seq.align.base.MappedBase] (locus placement, `mapq`, primary /
    supplementary / proper-pair flags, `pair_ids`, signed `template_lengths`, soft-clip overhangs,
    and multi-mapper posterior `weights`) with [`AlignedBase`][baclib.seq.align.base.AlignedBase]
    (`matches`, `mismatches`, `gaps`, `cigars`, `pidents`, `edit_distances`, `left_normalize`, and
    overlap-deduplicated `pileup`). Accepted directly by [`PafWriter`][baclib.io.paf.PafWriter] and
    [`Variants.from_alignments`][baclib.seq.variants.Variants.from_alignments].
    """

    query_indices: Types.UInt32Array
    target_indices: Types.UInt32Array
    scores: Types.Int32Array
    matches: Types.Int32Array
    mismatches: Types.Int32Array
    gaps: Types.Int32Array
    mapq: Types.UInt8Array
    infos: Types.UInt16Array
    pair_ids: Types.Int32Array
    template_lengths: Types.Int32Array
    clip_lefts: Types.UInt16Array
    clip_rights: Types.UInt16Array
    weights: Types.Float32Array
    query_intervals: Intervals
    target_intervals: Intervals
    cigars: Cigars = field(default_factory=Cigars.empty)

    def __post_init__(self) -> None:
        n = len(self.scores)
        if n > 0 and len(self.cigars) == 0:
            object.__setattr__(self, "cigars", Cigars.unannotated(n))

    def _shift_index_fields(self, shifts: Mapping[str, int]) -> Self:
        out = super()._shift_index_fields(shifts)
        q_shift = int(shifts.get("query_indices", 0))
        if q_shift != 0 and len(out.pair_ids) > 0:
            shifted_pids = np.where(out.pair_ids >= 0, out.pair_ids + np.int32(q_shift), out.pair_ids).astype(
                np.int32, copy=False
            )
            return out.replace(pair_ids=shifted_pids)
        return out

    @property
    def is_primary(self) -> Types.BoolArray:
        r"""Mask selecting primary placements."""
        return MappingInfo.IS_PRIMARY.extract_array(self.infos).astype(np.bool_, copy=False)

    @property
    def is_supplementary(self) -> Types.BoolArray:
        r"""Mask selecting chimeric split-read supplementary placements."""
        return MappingInfo.IS_SUPPLEMENTARY.extract_array(self.infos).astype(np.bool_, copy=False)

    @property
    def is_proper_pair(self) -> Types.BoolArray:
        r"""Mask selecting concordant paired-end placements."""
        return MappingInfo.IS_PROPER_PAIR.extract_array(self.infos).astype(np.bool_, copy=False)

    @property
    def is_mate_rescued(self) -> Types.BoolArray:
        r"""Mask selecting alignments recovered via [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm) mate rescue."""
        return MappingInfo.IS_MATE_RESCUED.extract_array(self.infos).astype(np.bool_, copy=False)

    @property
    def is_mate_mapped(self) -> Types.BoolArray:
        r"""Mask selecting mappings whose partner mate also mapped."""
        return MappingInfo.IS_MATE_MAPPED.extract_array(self.infos).astype(np.bool_, copy=False)

    def proper_pairs(self) -> Self:
        r"""Filter `self` to concordant paired-end mappings (`self[self.is_proper_pair]`)."""
        return self[self.is_proper_pair]

    def supplementary(self) -> Self:
        r"""Filter `self` to split-read supplementary mappings (`self[self.is_supplementary]`)."""
        return self[self.is_supplementary]

    def sam_cigars(self) -> Cigars:
        r"""Synthesize SAM-convention [`Cigars`][baclib.seq.align.cigar.Cigars] prepending and appending `CigarOp.S` clips.

        `self.cigars` follows PAF/pileup convention spanning only the aligned query span without
        soft-clip operations; this method prepends `clip_lefts` and appends `clip_rights` as
        `CigarOp.S` [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) steps
        in target orientation whenever soft-clipping is present.

        Returns:
            New [`Cigars`][baclib.seq.align.cigar.Cigars] batch including explicit leading and
            trailing soft-clip steps.
        """
        n = len(self)
        if n == 0 or not self.has_cigars:
            return self.cigars
        ops_parts: list[Types.UInt32Array] = []
        lens = np.empty(n, dtype=np.int32)
        src_ops = self.cigars.ops
        src_offs = self.cigars.offsets
        src_lens = self.cigars.lengths
        for i in range(n):
            o = int(src_offs[i])
            ln = int(src_lens[i])
            if ln == 0:
                lens[i] = 0
                continue
            cl = int(self.clip_lefts[i])
            cr = int(self.clip_rights[i])
            body = src_ops[o : o + ln]
            segs: list[Types.UInt32Array] = []
            if cl > 0:
                segs.append(np.array([int(CigarStep(cl, CigarOp.S))], dtype=np.uint32))
            segs.append(body)
            if cr > 0:
                segs.append(np.array([int(CigarStep(cr, CigarOp.S))], dtype=np.uint32))
            merged = segs[0] if len(segs) == 1 else np.concatenate(segs)
            ops_parts.append(merged)
            lens[i] = len(merged)
        flat = np.concatenate(ops_parts) if ops_parts else Types.EMPTY_U32
        return Cigars(ops=flat, offsets=Cigars.lengths_to_offsets(lens), lengths=lens)

    def _template_keys(self) -> Types.Int64Array:
        r"""Template identifier per mapping (`pair_id` for pairs, `-(query_index + 1)` for singletons)."""
        return np.where(
            self.pair_ids >= 0,
            self.pair_ids.astype(np.int64),
            -(self.query_indices.astype(np.int64) + 1),
        )

    def reweight(self, target_priors: Types.Float64Array | Types.Float32Array | Sequence[float]) -> Self:
        r"""Re-weight multi-mapper alignments by target abundance priors $\pi_t$ and re-normalize per template.

        Computes $w'_{r,a} \propto w_{r,a} \cdot \pi_{\mathrm{target}[a]}$ normalized across each
        template's non-supplementary placements (supplementary segments inherit their template's
        primary target weight), allowing shared genes (rmlA, galF) to receive posterior weight on
        active deconvolved loci.

        Args:
            target_priors: Non-negative prior abundance vector of length exceeding
                `max(target_indices)`.

        Returns:
            New `ReadMappings` batch with updated posterior `weights`.
        """
        n = len(self)
        if n == 0:
            return self
        priors = np.maximum(np.ascontiguousarray(target_priors, dtype=np.float64).ravel(), 0.0)
        max_t = int(self.target_indices.max())
        if len(priors) <= max_t:
            raise ValueError(f"target_priors length ({len(priors)}) must exceed max target_index ({max_t}).")
        raw = self.weights.astype(np.float64) * priors[self.target_indices]
        is_supp = self.is_supplementary
        t_keys = self._template_keys()
        # Group non-supplementary records by (template_key, target_index) so mate pairs share one denominator.
        non_supp_idx = np.flatnonzero(~is_supp)
        if len(non_supp_idx) == 0:
            return self.replace(weights=raw.astype(np.float32))
        ns_keys = t_keys[non_supp_idx]
        ns_targets = self.target_indices[non_supp_idx]
        ns_raw = raw[non_supp_idx]

        # Collapse mate pairs hitting the same target before computing template normalization sum.
        order = np.lexsort((ns_targets, ns_keys))
        sk = ns_keys[order]
        st = ns_targets[order]
        sr = ns_raw[order]
        pair_start = np.empty(len(order), dtype=np.bool_)
        pair_start[0] = True
        pair_start[1:] = (sk[1:] != sk[:-1]) | (st[1:] != st[:-1])
        pair_ids_local = np.cumsum(pair_start) - 1
        pair_max = np.maximum.reduceat(sr, np.flatnonzero(pair_start))
        pair_tkey = sk[pair_start]

        uniq_tkeys, inv_tkey = np.unique(pair_tkey, return_inverse=True)
        denom_per_tmpl = np.zeros(len(uniq_tkeys), dtype=np.float64)
        np.add.at(denom_per_tmpl, inv_tkey, pair_max)

        new_w = np.zeros(n, dtype=np.float64)
        norm_pair_w = np.divide(
            pair_max, denom_per_tmpl[inv_tkey], out=np.zeros_like(pair_max), where=denom_per_tmpl[inv_tkey] > 0.0
        )
        new_w[non_supp_idx[order]] = norm_pair_w[pair_ids_local]

        if np.any(is_supp):
            supp_idx = np.flatnonzero(is_supp)
            pos_map = np.searchsorted(uniq_tkeys, t_keys[supp_idx])
            valid = (pos_map < len(uniq_tkeys)) & (
                uniq_tkeys[np.minimum(pos_map, len(uniq_tkeys) - 1)] == t_keys[supp_idx]
            )
            supp_raw = raw[supp_idx]
            supp_den = np.where(valid, denom_per_tmpl[np.minimum(pos_map, len(uniq_tkeys) - 1)], 0.0)
            new_w[supp_idx] = np.divide(supp_raw, supp_den, out=np.zeros_like(supp_raw), where=supp_den > 0.0)
        return self.replace(weights=new_w.astype(np.float32))

    def deconvolve(
        self,
        n_targets: int,
        *,
        target_lengths: Types.Int32Array | Sequence[int] | None = None,
        prior: float = 1.0,
        solver: DirichletModel.Solver = "em",
        max_iter: int = 200,
        tol: float = 1e-7,
        min_weight: float = 0.0,
        min_llr: float = 0.0,
        bic_prune: bool = False,
    ) -> tuple[Self, DeconvolutionResult]:
        r"""Estimate exposure-normalized target abundances over multi-mapping templates and re-weight `self`.

        Constructs the sparse `(n_templates, n_targets)` likelihood matrix from non-supplementary
        mappings (collapsing concordant mate pairs into one template row), fits a fixed-reference
        [`DirichletModel`][baclib.math.decomposition.DirichletModel] with `exposures=target_lengths`,
        and re-weights alignments using the deconvolved exposure-normalized rates `res.rates`.

        Args:
            n_targets: Total number of reference targets $T$.
            target_lengths: Target effective lengths for exposure-normalized inference.
            prior: Symmetric Dirichlet concentration parameter $\alpha > 0$.
            solver: Inference method selecting SQUAREM
                [EM](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm) or
                sparse variational Bayes.
            max_iter: Maximum solver iterations.
            tol: Relative abundance convergence tolerance.
            min_weight: Post-convergence block-local floor zeroing negligible non-essential targets.
            min_llr: Minimum log-likelihood (or ELBO) drop for backward mosaic pruning.
            bic_prune: If `True`, prune weakly supported targets by block-local $\Delta\mathrm{BIC}$.

        Returns:
            Two-tuple `(reweighted_mappings, deconvolution_result)`.
        """
        eff_lens = None if target_lengths is None else np.ascontiguousarray(target_lengths, dtype=np.float64).ravel()
        if len(self) == 0 or n_targets <= 0:
            empty_model = DirichletModel.from_reference(
                CSRMatrix.empty(0, max(0, int(n_targets))),
                exposures=eff_lens if n_targets > 0 else None,
                doc_topic_prior=prior,
            )
            return self, empty_model.deconvolve(Types.EMPTY_F64, solver=solver, max_iter=max_iter, tol=tol)
        ns_idx = np.flatnonzero(~self.is_supplementary & (self.weights > 0.0))
        if len(ns_idx) == 0:
            empty_model = DirichletModel.from_reference(
                CSRMatrix.empty(0, int(n_targets)),
                exposures=eff_lens,
                doc_topic_prior=prior,
            )
            return self, empty_model.deconvolve(Types.EMPTY_F64, solver=solver, max_iter=max_iter, tol=tol)
        t_keys = self._template_keys()[ns_idx]
        t_ids = self.target_indices[ns_idx].astype(np.int32, copy=False)
        w_vals = self.weights[ns_idx].astype(np.float64, copy=False)
        order = np.lexsort((t_ids, t_keys))
        sk, st, sw = t_keys[order], t_ids[order], w_vals[order]
        uniq_mask = np.empty(len(order), dtype=np.bool_)
        uniq_mask[0] = True
        uniq_mask[1:] = (sk[1:] != sk[:-1]) | (st[1:] != st[:-1])
        starts = np.flatnonzero(uniq_mask)
        u_keys = sk[starts]
        u_targets = st[starts]
        u_weights = np.maximum.reduceat(sw, starts)
        _, row_ids = np.unique(u_keys, return_inverse=True)
        n_rows = int(row_ids[-1]) + 1 if len(row_ids) > 0 else 0
        row_counts = np.bincount(row_ids, minlength=n_rows)
        indptr = np.empty(n_rows + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(row_counts, out=indptr[1:])
        csr = CSRMatrix(
            n_rows=n_rows,
            n_cols=int(n_targets),
            indptr=indptr,
            indices=u_targets.astype(np.int32, copy=False),
            values=u_weights,
        )
        counts = np.ones(n_rows, dtype=np.float64)
        res = DirichletModel.from_reference(
            csr,
            exposures=eff_lens,
            doc_topic_prior=prior,
        ).deconvolve(
            counts,
            solver=solver,
            max_iter=max_iter,
            tol=tol,
            min_weight=min_weight,
            min_llr=min_llr,
            bic_prune=bic_prune,
        )
        return self.reweight(res.rates), res

    def junction_support(
        self,
        left_intervals: Intervals,
        right_intervals: Intervals,
        *,
        target_indices: Types.UInt32Array | Sequence[int] | None = None,
        min_anchor_bp: int = 12,
        min_mapq: int = 0,
    ) -> JunctionSupports:
        r"""Count physical single-read and paired-end templates bridging `(left_intervals, right_intervals)`.

        Measures physical linkage across adjacent gene or cassette boundaries (such as galF-wzy or
        wzx-rmlA) by counting both spanning individual alignments and concordant proper-pair
        template spans overlapping both intervals by at least `min_anchor_bp`, deduplicated per
        template.

        Args:
            left_intervals: Upstream [`Intervals`][baclib.interval.Intervals] of each junction.
            right_intervals: Downstream [`Intervals`][baclib.interval.Intervals] paired 1-to-1 with
                `left_intervals`.
            target_indices: Target index per junction; 0 for all junctions when `None`.
            min_anchor_bp: Minimum overlap in base pairs required on both left and right sides.
            min_mapq: Inclusive minimum `mapq` required for a mapping to contribute support.

        Returns:
            [`JunctionSupports`][baclib.seq.align.mapper.JunctionSupports] batch aligned 1-to-1
            with `left_intervals`.
        """
        n_j = len(left_intervals)
        if len(right_intervals) != n_j:
            raise ValueError(f"right_intervals length ({len(right_intervals)}) must match left_intervals ({n_j}).")
        j_t = (
            np.zeros(n_j, dtype=np.uint32)
            if target_indices is None
            else np.ascontiguousarray(target_indices, dtype=np.uint32).ravel()
        )
        if len(j_t) != n_j:
            raise ValueError(f"target_indices length ({len(j_t)}) must match len(left_intervals) ({n_j}).")
        return NativeMapper.read_mappings_junctions(
            self,
            j_t,
            left_intervals,
            right_intervals,
            int(min_anchor_bp),
            int(min_mapq),
            JunctionSupports,
        )

    def breakpoints(
        self,
        targets: Seqs[Any] | Types.Int32Array | Sequence[int],
        *,
        min_clip_len: int = 12,
        min_support: int = 2,
        merge_window: int = 8,
        min_mapq: int = 0,
    ) -> Breakpoints:
        r"""Cluster soft-clip (`clip_lefts`/`clip_rights`) and split-read structural breakpoints per target.

        Identifies target coordinates where aligned reads terminate abruptly with unaligned query
        overhangs of at least `min_clip_len` bases (balanced left+right clusters flag insertion
        target-site duplications; unilateral clusters flag truncations or chimeric locus
        boundaries).

        Args:
            targets: Reference [`Seqs`][baclib.seq.models.Seqs] batch or target sequence lengths.
            min_clip_len: Minimum soft-clip overhang length in base pairs.
            min_support: Minimum total left+right clipped read count required to emit a breakpoint.
            merge_window: Maximum base-pair spacing between clipped endpoints merged into one peak.
            min_mapq: Inclusive minimum `mapq` required for clipped alignments to vote.

        Returns:
            [`Breakpoints`][baclib.seq.align.mapper.Breakpoints] batch sorted by `(target_index, pos)`.
        """
        t_lens = self._coerce_target_lengths(targets)
        return NativeMapper.read_mappings_breakpoints(
            t_lens,
            self,
            int(min_clip_len),
            int(min_support),
            int(merge_window),
            int(min_mapq),
            Breakpoints,
        )


# Fused Read Mapper Pipeline -------------------------------------------------------------------------------------------
class ReadMapper(Pipeline[tuple[Seqs, MapIndex], ReadMappings]):
    r"""Pre-indexed coordinate read mapping pipeline.

    Composes [`Chainer`][baclib.seq.align.chaining.Chainer] and optional
    [`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner] as child `Pipeline` tools while
    seeding incoming queries with `index.seeder` so queries match the pre-built
    [`MapIndex`][baclib.seq.align.mapper.MapIndex]. All stages run inside one fused
    [Rayon](https://github.com/rayon-rs/rayon)-parallel [Rust](https://www.rust-lang.org/) kernel
    covering single-end reads, paired-end [`Reads`][baclib.seq.reads.Reads] (insert-size
    calibration, concordant pair scoring, signed `template_lengths`, and
    [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
    [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm) mate rescue),
    and long reads. Bind a reference index via `mapper.bind_targets(index)` to stream chunked FASTQ
    files out-of-core or save to `.bacz`.

    Attributes:
        chainer: [`Chainer`][baclib.seq.align.chaining.Chainer] controlling collinear anchor DP.
        aligner: [`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner] governing
            base-level DP extension; pass `PairwiseAligner(..., emit_cigar=False)` for DP edit
            verification without [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)
            storage, or `None` for chain-level coordinate mapping without base-level DP.
        min_aln_score: Minimum base-level alignment score required when `aligner is not None`.
        max_occurrences: Query-time override for repetitive-seed filtering; inherits
            `index.max_occurrences` when `None`.
        both_strands: Strand-search override; inherits `aligner.both_strands` when `aligner` is set
            or `True` otherwise when `None`.
        max_secondary: Maximum secondary multi-mappings retained per read/template (0 keeps only
            primary hits).
        secondary_ratio: Minimum score fraction relative to the primary hit required to retain
            secondary multi-mappings.
        softmax_temp: Temperature $T > 0$ converting score gaps into posterior softmax weights.
        min_insert: Minimum concordant paired-end fragment span in base pairs.
        max_insert: Maximum concordant paired-end fragment span in base pairs.
        mate_rescue: When `True` and `aligner is not None`, rescue an unmapped mate via SIMD
            Smith-Waterman inside the expected insert window of a confidently mapped partner.
        rescue_min_mapq: Minimum anchor `mapq` required to trigger SIMD Smith-Waterman mate rescue.
        split_reads: When `True`, emit non-overlapping chimeric split segments tagged
            `MappingInfo.IS_SUPPLEMENTARY`.
    """

    chainer: Chainer = Chainer()
    aligner: PairwiseAligner | None = PairwiseAligner(
        matrix=SubstitutionMatrix.DNA,
        gap_open=4,
        gap_extend=2,
        block_size=64,
        z_drop=200,
        emit_cigar=True,
        both_strands=True,
    )
    min_aln_score: int = 30
    max_occurrences: int | None = None
    both_strands: bool | None = None
    max_secondary: int = 5
    secondary_ratio: float = 0.8
    softmax_temp: float = 4.0
    min_insert: int = 0
    max_insert: int = 1000
    mate_rescue: bool = True
    rescue_min_mapq: int = 10
    split_reads: bool = True

    def __call__(self, queries: Seqs[Any], index: MapIndex) -> ReadMappings:
        r"""Map query `Seqs` or paired/long `Reads` against a pre-built `MapIndex`.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] or [`Reads`][baclib.seq.reads.Reads]
                batch (paired `Reads` enable insert-size calibration, concordant pair scoring,
                signed `template_lengths`, and
                [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
                [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm)
                mate rescue).
            index: Pre-indexed [`MapIndex`][baclib.seq.align.mapper.MapIndex] built by
                [`MapIndexer`][baclib.seq.align.mapper.MapIndexer].

        Returns:
            [`ReadMappings`][baclib.seq.align.mapper.ReadMappings] batch containing mapped
            intervals, scores, `mapq`, bit-packed `infos`, `pair_ids`, `template_lengths`,
            soft-clip overhangs, posterior `weights`, and optional left-normalized `cigars`.

        Raises:
            ValueError: If `both_strands` is enabled with a non-complementable alphabet.
        """
        if len(queries) == 0 or len(index) == 0 or len(index.sorted_hashes) == 0:
            return ReadMappings.empty()
        aln = self.aligner
        ch = self.chainer
        run_align = aln is not None
        emit_cigar = bool(aln.emit_cigar) if aln is not None else False
        eff_both = (
            (bool(aln.both_strands) if aln is not None else True)
            if self.both_strands is None
            else bool(self.both_strands)
        )
        mat = aln.effective_matrix if aln is not None else SubstitutionMatrix.DNA
        alph = mat.alphabet
        if eff_both and not alph.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")
        comp_lut = alph.complement_lut if alph.supports_canonical else Alphabet.DNA.complement_lut

        q_seeds, rc_seeds = index.extract_query_seeds(queries, both_strands=eff_both)
        read_infos = queries.infos if isinstance(queries, Reads) and len(queries.infos) == len(queries) else None
        eff_max_occ = index.max_occurrences if self.max_occurrences is None else max(0, int(self.max_occurrences))
        cfg = BlReadMapCfg(
            k=int(index.k),
            max_occ=max(0, int(eff_max_occ)),
            is_canonical=int(index.is_canonical),
            both_strands=int(eff_both),
            run_align=int(run_align),
            emit_cigar=int(emit_cigar),
            mate_rescue=int(bool(self.mate_rescue) and run_align),
            split_reads=int(bool(self.split_reads)),
            rescue_min_mapq=max(0, min(int(self.rescue_min_mapq), 255)),
            gap_open=max(0, int(aln.gap_open if aln is not None else 4)),
            gap_extend=max(1, int(aln.gap_extend if aln is not None else 2)),
            block_size=max(32, int(aln.block_size if aln is not None else 64)),
            z_drop=max(0, int(aln.z_drop if aln is not None else 200)),
            max_dist_x=int(ch.max_dist_x),
            max_dist_y=int(ch.max_dist_y),
            max_band=int(ch.max_band),
            min_cnt=max(1, int(ch.min_cnt)),
            min_chain_score=max(1, int(ch.min_score)),
            min_aln_score=max(1, int(self.min_aln_score)),
            max_skip=max(1, int(ch.max_skip)),
            max_secondary=max(0, int(self.max_secondary)),
            min_insert=max(0, int(self.min_insert)),
            max_insert=max(int(self.min_insert), int(self.max_insert)),
            gap_scale=float(ch.gap_scale),
            mask_level=float(ch.mask_level),
            secondary_ratio=float(self.secondary_ratio),
            softmax_temp=max(1e-3, float(self.softmax_temp)),
        )
        return NativeMapper.map_reads(
            queries,
            read_infos,
            q_seeds,
            rc_seeds,
            index.targets,
            index.sorted_hashes,
            index.sorted_target_indices,
            index.sorted_positions,
            index.sorted_strands,
            cfg,
            mat.lut,
            comp_lut,
            ReadMappings,
        )
