r"""Lossless immutable-keyframe 6-bit codon-delta compression and Modified Nei-Gojobori $d_N / d_S$ divergence.

Large bacterial pan-genomes routinely accumulate tens of thousands of homologous alleles per core
gene (e.g., `dnaA`, `recA`, `rpoB`, `gyrA`) that differ at only a tiny fraction of nucleotide sites.
Storing every allele as raw ASCII text inflates memory $10\times\text{–}100\times$ and forces $O(L)$
scans for every pairwise comparison. [`CodonDeltas`][baclib.seq.codons.CodonDeltas] elects immutable
representative keyframe sequences ($\ge \text{min\_aa\_identity}$ under SIMD global BLOSUM62
alignment) and encodes each allele as a lossless binary delta: sparse 6-bit codon substitutions, an
optional presence bitmask (elided when `CodonDeltaFlags.ALL_PRESENT` holds), and escape records for
insertions or non-ACGT/lowercase codons.

Because alleles sharing a keyframe inhabit the same codon coordinate system,
[`CodonDeltas.pairwise_divergence`][baclib.seq.codons.CodonDeltas.pairwise_divergence] evaluates
exact Modified Nei-Gojobori $d_N / d_S$ directly over compressed deltas in $O(k_{\mathrm{diff}})$
time, proportional only to the number of differing codons $k_{\mathrm{diff}} \ll L/3$, falling back
transparently to amino-acid-guided SIMD codon alignment whenever a pair spans different keyframes.

Mathematical model (Nei & Gojobori, 1986; Zhang, Rosenberg & Nei, 1998):
    - Under Kimura's transition/transversion rate ratio $\kappa = 2R$, each transition (`A<->G`,
      `C<->T`) receives relative probability $\frac{\kappa}{\kappa + 2}$ and each transversion
      receives $\frac{1}{\kappa + 2}$ when counting expected synonymous ($S$) and nonsynonymous ($N$)
      sites per sense codon (`kappa=2.0` default corresponds to $R = 1.0$; `kappa=1.0` recovers
      classic unweighted Nei-Gojobori 1986).
    - Averaging sites across the two aligned coding sequences gives $S = \frac{1}{2}(S_1 + S_2)$ and
      $N = \frac{1}{2}(N_1 + N_2)$; multi-hit codon changes are pathway-averaged across shortest
      single-nucleotide mutation paths into synonymous ($S_d$) and nonsynonymous ($N_d$) differences,
      yielding proportions $p_S = S_d / S$ and $p_N = N_d / N$.
    - Applying the Jukes-Cantor multiple-hit correction (`jukes_cantor=True`) produces evolutionary
      rates and the selection ratio $\omega$:

      $$
      d_S = -\frac{3}{4} \ln\!\left(1 - \frac{4}{3} p_S\right), \qquad
      d_N = -\frac{3}{4} \ln\!\left(1 - \frac{4}{3} p_N\right), \qquad
      \omega = \frac{d_N}{d_S}
      $$

      where $\omega < 1$ signals purifying selection (typical of bacterial housekeeping genes),
      $\omega \approx 1$ neutral drift, and $\omega > 1$ diversifying selection (e.g., surface-exposed
      or envelope loci such as `wzy`).

References:
    - Nei, M., & Gojobori, T. (1986). Simple methods for estimating the numbers of synonymous and
      nonsynonymous nucleotide substitutions. *Molecular Biology and Evolution*, 3(5), 418–426.
    - Zhang, J., Rosenberg, H. F., & Nei, M. (1998). Positive Darwinian selection after gene
      duplication in primate ribonuclease genes. *PNAS*, 95(7), 3708–3713.

Examples:
    Compress homologous bacterial coding alleles into `CodonDeltas`, verify byte-exact lossless
    reconstruction, and compute pairwise Modified Nei-Gojobori $d_N / d_S$:

    ```python
    from baclib.seq.codons import CodonDeltas
    from baclib.seq.models import Seqs

    wt = b"ATGGCTGAAGGTAAACGTCTGAACCTGGCTGAATAA"
    syn = b"ATGGCAGAAGGCAAACGTCTGAACCTGGCTGAATAA"   # GCT->GCA (A), GGT->GGC (G): 2 synonymous SNPs
    nsyn = b"ATGGTTGAAGGCAAACGTCTGAACCTGGCTGAATAA"  # GCT->GTT (A->V), GGT->GGC (G): 1 nonsyn + 1 syn
    alleles = Seqs.from_parts([b"wt", b"syn", b"nsyn"], [wt, syn, nsyn])

    deltas = CodonDeltas.from_seqs(alleles)
    assert len(deltas.keyframes) == 1
    assert [bytes(s.seq) for s in deltas.to_seqs()] == [wt, syn, nsyn]

    div = deltas.pairwise_divergence([0, 0], [1, 2], kappa=2.0)
    assert float(div.dn[0]) == 0.0 and float(div.ds[0]) > 0.0  # purely synonymous
    assert float(div.dn[1]) > 0.0 and float(div.ds[1]) > 0.0   # mixed syn + nonsyn
    ```
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import field, replace
from enum import IntFlag
from typing import Any, ClassVar, Self, overload

import numpy as np

from baclib._native.codons import NativeCodons
from baclib.arrow import Arrow
from baclib.hashing import BytesIndex
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.models import Seqs
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class CodonDeltaFlags(IntFlag):
    r"""Per-allele binary encoding flags stored in [`CodonDeltas.flags`][baclib.seq.codons.CodonDeltas].

    Indicates whether the presence bitmask is elided (`ALL_PRESENT`), whether codon column indices use
    32-bit rather than 16-bit little-endian integers for CDS $> 65{,}535$ codons (`LONG_COLS`), and
    whether the payload carries insertion or raw-codon escape records (`HAS_ESCAPES`).
    """

    NONE = 0
    ALL_PRESENT = 1 << 0
    LONG_COLS = 1 << 1
    HAS_ESCAPES = 1 << 2


# Pairwise Codon Divergence Container ----------------------------------------------------------------------------------
class CodonDivergenceItem(View["CodonDivergence"]):
    r"""Immutable zero-copy cursor over a single pairwise divergence row in [`CodonDivergence`][baclib.seq.codons.CodonDivergence].

    Exposes `query_index`, `target_index`, `aligned_codons`, `nt_diffs`, `indel_bp`, synonymous and
    nonsynonymous differences/sites (`syn_diffs`, `nonsyn_diffs`, `syn_sites`, `nonsyn_sites`), and
    evolutionary rates (`dn`, `ds`).
    """

    __slots__ = ()
    _batch: CodonDivergence
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    aligned_codons: Column[int] = Column("aligned_codons", int)
    nt_diffs: Column[int] = Column("nt_diffs", int)
    indel_bp: Column[int] = Column("indel_bp", int)
    syn_diffs: Column[float] = Column("syn_diffs", float)
    nonsyn_diffs: Column[float] = Column("nonsyn_diffs", float)
    syn_sites: Column[float] = Column("syn_sites", float)
    nonsyn_sites: Column[float] = Column("nonsyn_sites", float)
    dn: Column[float] = Column("dn", float)
    ds: Column[float] = Column("ds", float)


class CodonDivergence(Batch[CodonDivergenceItem]):
    r"""Structure-of-Arrays (SoA) batch of pairwise Modified Nei-Gojobori codon divergence statistics.

    Returned by [`CodonDeltas.pairwise_divergence`][baclib.seq.codons.CodonDeltas.pairwise_divergence]
    with 1-to-1 arrays of aligned sense-codon counts, nucleotide differences, indel lengths,
    pathway-averaged synonymous/nonsynonymous differences ($S_d, N_d$), expected synonymous/nonsynonymous
    sites ($S, N$), and Jukes-Cantor-corrected (or raw proportional) substitution rates ($d_N, d_S$).

    Attributes:
        query_indices: 1D `uint32` query allele indices into the source `CodonDeltas` batch.
        target_indices: 1D `uint32` target allele indices into the source `CodonDeltas` batch.
        aligned_codons: 1D `uint32` count of aligned unambiguous sense-codon pairs per comparison.
        nt_diffs: 1D `uint32` count of unambiguous nucleotide substitutions across aligned codons.
        indel_bp: 1D `uint32` total inserted/deleted coding bases between the aligned pair.
        syn_diffs: 1D `float32` pathway-averaged synonymous substitution count $S_d$.
        nonsyn_diffs: 1D `float32` pathway-averaged nonsynonymous substitution count $N_d$.
        syn_sites: 1D `float32` average expected synonymous site count $S = \frac{1}{2}(S_1 + S_2)$.
        nonsyn_sites: 1D `float32` average expected nonsynonymous site count $N = \frac{1}{2}(N_1 + N_2)$.
        dn: 1D `float32` nonsynonymous substitution rate $d_N$ (`NaN` if no aligned codons or
            Jukes-Cantor saturation $p_N \ge 3/4$).
        ds: 1D `float32` synonymous substitution rate $d_S$ (`NaN` if no aligned codons or
            Jukes-Cantor saturation $p_S \ge 3/4$).
    """

    query_indices: Types.UInt32Array
    target_indices: Types.UInt32Array
    aligned_codons: Types.UInt32Array
    nt_diffs: Types.UInt32Array
    indel_bp: Types.UInt32Array
    syn_diffs: Types.Float32Array
    nonsyn_diffs: Types.Float32Array
    syn_sites: Types.Float32Array
    nonsyn_sites: Types.Float32Array
    dn: Types.Float32Array
    ds: Types.Float32Array

    @property
    def omega(self) -> Types.Float32Array:
        r"""Selection ratio $\omega = d_N / d_S$ (`NaN` wherever $d_S \le 0$ or either rate is non-finite)."""
        if len(self) == 0:
            return Types.EMPTY_F32
        valid = np.isfinite(self.dn) & np.isfinite(self.ds) & (self.ds > np.float32(0.0))
        out = np.full(len(self), np.nan, dtype=np.float32)
        if np.any(valid):
            out[valid] = (self.dn[valid] / self.ds[valid]).astype(np.float32, copy=False)
        return out


# Lossless Keyframe Codon-Delta Store ----------------------------------------------------------------------------------
class CodonDelta(View["CodonDeltas"]):
    r"""Immutable zero-copy cursor over a single compressed CDS allele in [`CodonDeltas`][baclib.seq.codons.CodonDeltas].

    Exposes allele metadata (`id`, `keyframe_id`, `seq_length`, `n_subs`, `flags`) and a zero-copy
    `uint8` view of its compressed binary delta `payload`.
    """

    __slots__ = ()
    _batch: CodonDeltas
    id: Column[bytes] = Column("ids", bytes)
    keyframe_id: Column[int] = Column("keyframe_ids", int)
    seq_length: Column[int] = Column("seq_lengths", int)
    n_subs: Column[int] = Column("n_subs", int)
    flags: Column[CodonDeltaFlags] = Column("flags", lambda v: CodonDeltaFlags(int(v)))

    @property
    def payload(self) -> Types.UInt8Array:
        r"""Zero-copy 1D `uint8` slice of the compressed binary delta payload for this allele."""
        off = int(self._batch.offsets[self._index])
        return self._batch.payload[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the exact uncompressed coding sequence length in nucleotides (bp)."""
        return int(self._batch.seq_lengths[self._index])


class CodonDeltas(RaggedBatch[CodonDelta]):
    r"""Lossless immutable-keyframe 6-bit codon-delta `RaggedBatch` with $O(k_{\mathrm{diff}})$ $d_N / d_S$ queries.

    Compresses homologous coding sequences against an append-only catalog of immutable representative
    `keyframes` (`Seqs`). Each allele stores only its differing 6-bit codons (`0..63`), an optional
    deletion bitmask, and lossless escape records (for insertions, lowercase/ambiguous bases, and
    trailing partial nucleotides), guaranteeing 100% byte-exact round-trip reconstruction via
    [`to_seqs`][baclib.seq.codons.CodonDeltas.to_seqs]. Supports incremental
    [`append`][baclib.seq.codons.CodonDeltas.append] without invalidating existing allele indices or
    keyframes, Arrow/store serialization preserving the bound `genetic_code`, empirical transition/transversion
    estimation via [`estimate_kappa`][baclib.seq.codons.CodonDeltas.estimate_kappa], and vectorized
    Modified Nei-Gojobori divergence via
    [`pairwise_divergence`][baclib.seq.codons.CodonDeltas.pairwise_divergence].

    Attributes:
        ids: 1D byte-string array of allele identifiers (indexed in $O(1)$ via cached `BytesIndex`).
        keyframe_ids: 1D `uint32` array mapping each allele to its 0-based reference index in `keyframes`.
        seq_lengths: 1D `int32` array of exact uncompressed nucleotide lengths (bp) per allele.
        n_subs: 1D `uint32` array counting strict 6-bit codon substitutions stored per allele.
        flags: 1D `uint8` array of [`CodonDeltaFlags`][baclib.seq.codons.CodonDeltaFlags] bitmasks.
        payload: Flat contiguous 1D `uint8` buffer holding concatenated compressed binary delta records.
        offsets: 1D `int32` start offsets into `payload` per allele.
        lengths: 1D `int32` compressed byte lengths in `payload` per allele.
        keyframes: Shared [`Seqs`][baclib.seq.models.Seqs] catalog of immutable representative CDS alleles.

    Examples:
        Build a codon-delta catalog, incrementally append a new bacterial allele without mutating
        prior rows, and verify byte-exact decoding:

        ```python
        from baclib.seq.codons import CodonDeltas
        from baclib.seq.models import Seqs

        s0 = Seqs.from_parts([b"a0", b"a1"], [b"ATGGCTAAAGGTGAATAA", b"ATGGCAAAAGGTGAATAA"])
        store = CodonDeltas.from_seqs(s0)
        s1 = Seqs.from_parts([b"a2"], [b"ATGGCTAAAGGCGAATAA"])
        extended = store.append(s1)
        assert len(extended) == 3 and extended.index(b"a2") == 2
        assert bytes(extended.to_seqs([2])[0].seq) == b"ATGGCTAAAGGCGAATAA"
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("payload",)
    _shared_fields: ClassVar[tuple[str, ...]] = ("keyframes",)

    ids: Types.BytesArray
    keyframe_ids: Types.UInt32Array
    seq_lengths: Types.Int32Array
    n_subs: Types.UInt32Array
    flags: Types.UInt8Array
    payload: Types.UInt8Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array
    keyframes: Seqs[Any] = field(default_factory=Seqs.empty)
    _lookup_cache: BytesIndex | None = field(default=None, init=False, repr=False, compare=False, hash=False)
    _genetic_code: GeneticCode = field(default=GeneticCode.BACTERIAL, init=False, repr=False, compare=False, hash=False)

    @property
    def genetic_code(self) -> GeneticCode:
        r"""Genetic code used for translation and Nei-Gojobori $d_N / d_S$ scoring."""
        return self._genetic_code

    def with_genetic_code(self, code: GeneticCode) -> Self:
        r"""Return a shallow copy of this `CodonDeltas` batch bound to `code`.

        Args:
            code: [`GeneticCode`][baclib.seq.alphabet.GeneticCode] used for translation,
                $\hat{\kappa}$ estimation, and Nei-Gojobori scoring.

        Returns:
            Shallow copy of `self` bound to `code` (or `self` unchanged if `code is self.genetic_code`).
        """
        if code is self._genetic_code:
            return self
        out = replace(self)
        object.__setattr__(out, "_genetic_code", code)
        return out

    def _container_eq(self, other: object) -> bool:
        if not super()._container_eq(other):
            return False
        assert isinstance(other, CodonDeltas)
        a_gc, b_gc = self._genetic_code, other._genetic_code
        return a_gc is b_gc or (np.array_equal(a_gc.codons, b_gc.codons) and np.array_equal(a_gc.starts, b_gc.starts))

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        return super()._get_slice(item).with_genetic_code(self._genetic_code)

    @classmethod
    def concat(cls, batches: Iterable[Self]) -> Self:
        r"""Concatenate `CodonDeltas` batches, merging distinct `keyframes` catalogs and rebasing `keyframe_ids`.

        When all non-empty input batches share an equal `keyframes` catalog, concatenates payloads
        directly; otherwise deduplicates `keyframes` incrementally via `Seqs.deduplicate(base=...)`
        and remaps every allele's `keyframe_ids` to the unified catalog.

        Args:
            batches: Iterable of `CodonDeltas` batches to concatenate.

        Returns:
            Unified `CodonDeltas` batch preserving `genetic_code` from the first non-empty input.
        """
        all_b = list(batches)
        if not (non_empty := [b for b in all_b if len(b) > 0]):
            return (
                all_b[0]._empty_preserving_shared().with_genetic_code(all_b[0]._genetic_code) if all_b else cls.empty()
            )
        if len(non_empty) == 1:
            return non_empty[0]
        first = non_empty[0]
        if all(b.keyframes is first.keyframes or b.keyframes == first.keyframes for b in non_empty[1:]):
            return super().concat(non_empty).with_genetic_code(first._genetic_code)

        merged_kf = first.keyframes
        remapped_kf_ids: list[Types.UInt32Array] = [first.keyframe_ids]
        for b in non_empty[1:]:
            merged_kf, inv, _ = b.keyframes.deduplicate(base=merged_kf)
            remapped_kf_ids.append(inv[b.keyframe_ids])

        all_lengths = np.concatenate([b.lengths for b in non_empty]).astype(np.int32, copy=False)
        spans = [b.active_bounds for b in non_empty]
        payload_parts = [b.payload[s:e] for b, (s, e) in zip(non_empty, spans, strict=True) if e > s]
        merged_payload = np.concatenate(payload_parts) if payload_parts else Types.EMPTY_U8
        return cls(
            ids=np.concatenate([b.ids for b in non_empty]),
            keyframe_ids=np.concatenate(remapped_kf_ids),
            seq_lengths=np.concatenate([b.seq_lengths for b in non_empty]),
            n_subs=np.concatenate([b.n_subs for b in non_empty]),
            flags=np.concatenate([b.flags for b in non_empty]),
            payload=merged_payload,
            offsets=cls.lengths_to_offsets(all_lengths),
            lengths=all_lengths,
            keyframes=merged_kf,
        ).with_genetic_code(first._genetic_code)

    def _to_arrow_columns(self, prefix: str = "") -> dict[str, Any]:
        cols = Arrow._ragged_to_columns(self, prefix=prefix)
        n_rec = len(self)
        cols[f"{prefix}_code_codons"] = Arrow.wrap_shared_column(n_rec, self._genetic_code.codons)
        cols[f"{prefix}_code_starts"] = Arrow.wrap_shared_column(n_rec, self._genetic_code.starts)
        cols[f"{prefix}_code_table_id"] = Arrow.wrap_shared_column(
            n_rec, np.array([self._genetic_code.table_id], dtype=np.int32)
        )
        return cols

    @classmethod
    def _from_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> Self:
        out: Self = Arrow._ragged_from_columns(cls, cols, prefix=prefix)
        tid_k = f"{prefix}_code_table_id"
        cod_k = f"{prefix}_code_codons"
        st_k = f"{prefix}_code_starts"
        if tid_k not in cols:
            return out
        raw_tid = cols[tid_k]
        tid_arr = Arrow.coerce_column(
            raw_tid.values if isinstance(raw_tid, Arrow.Column) and not raw_tid.binary else raw_tid,
            np.dtype(np.int32),
        )
        if len(tid_arr) == 0:
            return out
        tid = int(tid_arr[0])
        cod_arr = (
            Arrow.coerce_column(
                cols[cod_k].values if isinstance(cols[cod_k], Arrow.Column) and not cols[cod_k].binary else cols[cod_k],
                np.dtype(np.uint8),
            )
            if cod_k in cols
            else None
        )
        st_arr = (
            Arrow.coerce_column(
                cols[st_k].values if isinstance(cols[st_k], Arrow.Column) and not cols[st_k].binary else cols[st_k],
                np.dtype(np.uint8),
            )
            if st_k in cols
            else None
        )
        if tid in (1, 4, 11):
            canon = GeneticCode.from_table(tid)
            if cod_arr is None or (
                np.array_equal(cod_arr, canon.codons) and (st_arr is None or np.array_equal(st_arr, canon.starts))
            ):
                return out.with_genetic_code(canon)
        if cod_arr is not None and len(cod_arr) > 0:
            starts = st_arr if (st_arr is not None and len(st_arr) > 0) else GeneticCode.DEFAULT_START_CODONS
            return out.with_genetic_code(GeneticCode(codons=cod_arr, starts=starts, table_id=tid))
        return out

    @overload
    def index(self, key_or_keys: bytes | np.bytes_) -> int: ...

    @overload
    def index(self, key_or_keys: Types.BytesArray | Iterable[bytes]) -> Types.Int32Array: ...

    def index(
        self,
        key_or_keys: bytes | np.bytes_ | Types.BytesArray | Iterable[bytes],
    ) -> int | Types.Int32Array:
        r"""Resolve byte identifier(s) to 0-based allele index or `int32` index array in $O(1)$ amortized time.

        Args:
            key_or_keys: Single allele byte identifier or array/iterable of byte identifiers.

        Returns:
            Scalar `int` index for a single identifier, or 1D `int32` array of indices for batch queries.

        Raises:
            KeyError: If any requested identifier is absent from `self.ids`.
        """
        if (cache := self._lookup_cache) is None:
            cache = BytesIndex.build(self.ids)
            object.__setattr__(self, "_lookup_cache", cache)
        resolved = cache.resolve_batch(key_or_keys, label="CodonDelta identifier")
        if isinstance(key_or_keys, (bytes, np.bytes_)):
            return int(resolved[0])
        return resolved

    @overload
    def __getitem__(self, item: int | np.integer[Any] | bytes | np.bytes_) -> CodonDelta: ...

    @overload
    def __getitem__(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self: ...

    @overload
    def __getitem__(
        self,
        item: int | np.integer[Any] | slice | np.ndarray[Any, Any] | list[Any] | bytes | np.bytes_,
    ) -> CodonDelta | Self: ...

    def __getitem__(
        self,
        item: int | np.integer[Any] | slice | np.ndarray[Any, Any] | list[Any] | bytes | np.bytes_,
    ) -> CodonDelta | Self:
        r"""Retrieve a [`CodonDelta`][baclib.seq.codons.CodonDelta] view or sliced `CodonDeltas` sub-batch.

        Args:
            item: Integer index or byte ID (returns a `CodonDelta` cursor), or a slice, boolean mask,
                integer index array, or sequence of byte IDs (returns a sliced `CodonDeltas` batch).

        Returns:
            Single [`CodonDelta`][baclib.seq.codons.CodonDelta] cursor or sliced `CodonDeltas` batch
            preserving `keyframes` and `genetic_code`.
        """
        if isinstance(item, (bytes, np.bytes_)):
            return self._get_view(self.index(item))
        if (isinstance(item, np.ndarray) and item.dtype.kind in ("S", "a")) or (
            isinstance(item, list) and len(item) > 0 and isinstance(item[0], (bytes, np.bytes_))
        ):
            return self._get_slice(self.index(item))
        return super().__getitem__(item)

    @staticmethod
    def _validate_hints(keyframe_hints: Types.Int32Array | Sequence[int] | None, n_new: int) -> Types.Int32Array | None:
        if keyframe_hints is None:
            return None
        arr = np.ascontiguousarray(keyframe_hints, dtype=np.int32).ravel()
        if len(arr) != n_new:
            raise ValueError(f"keyframe_hints length ({len(arr)}) must match sequence count ({n_new}).")
        return arr

    @classmethod
    def from_seqs(
        cls,
        seqs: Seqs[Any],
        *,
        keyframe_hints: Types.Int32Array | Sequence[int] | None = None,
        genetic_code: GeneticCode = GeneticCode.BACTERIAL,
        min_aa_identity: float = 0.80,
    ) -> Self:
        r"""Compress coding nucleotide `seqs` into lossless codon deltas against immutable keyframes.

        Each sequence is aligned in amino-acid space against a candidate keyframe (guided by
        `keyframe_hints` when provided, or clustered automatically in Rust); sequences reaching
        $\ge \text{min\_aa\_identity}$ amino-acid identity are encoded as sparse 6-bit codon deltas
        against that keyframe, while more divergent sequences are promoted to new immutable keyframes.

        Args:
            seqs: Coding nucleotide [`Seqs`][baclib.seq.models.Seqs] batch to compress.
            keyframe_hints: Optional 1D integer array of length `len(seqs)` suggesting an initial
                representative sequence index per allele (negative values disable the hint).
            genetic_code: [`GeneticCode`][baclib.seq.alphabet.GeneticCode] used for protein-guided
                keyframe alignment and downstream $d_N / d_S$ calculations. Defaults to
                `GeneticCode.BACTERIAL`.
            min_aa_identity: Minimum amino-acid identity in `[0.0, 1.0]` required to encode an
                allele against an existing keyframe instead of electing a new keyframe.
                Defaults to `0.80`.

        Returns:
            Compressed [`CodonDeltas`][baclib.seq.codons.CodonDeltas] batch bound to `genetic_code`.

        Raises:
            ValueError: If `min_aa_identity` lies outside `[0.0, 1.0]` or `len(keyframe_hints) != len(seqs)`.
        """
        if not (0.0 <= min_aa_identity <= 1.0):
            raise ValueError(f"min_aa_identity must be in [0.0, 1.0]; got {min_aa_identity}.")
        if len(seqs) == 0:
            return cls.empty().with_genetic_code(genetic_code)
        hints_arr = cls._validate_hints(keyframe_hints, len(seqs))
        app_kf, kf_ids, seq_lens, n_subs, flags, payload, offsets, lengths = NativeCodons.encode(
            Seqs.empty(),
            0,
            None,
            seqs,
            hints_arr,
            Alphabet.DNA.kmer_lut,
            genetic_code.codon_map,
            SubstitutionMatrix.BLOSUM62.lut,
            float(min_aa_identity),
        )
        keyframes = seqs[app_kf] if len(app_kf) > 0 else Seqs.empty()
        return cls(
            ids=seqs.ids,
            keyframe_ids=kf_ids,
            seq_lengths=seq_lens,
            n_subs=n_subs,
            flags=flags,
            payload=payload,
            offsets=offsets,
            lengths=lengths,
            keyframes=keyframes,
        ).with_genetic_code(genetic_code)

    def append(
        self,
        new_seqs: Seqs[Any],
        *,
        keyframe_hints: Types.Int32Array | Sequence[int] | None = None,
        min_aa_identity: float = 0.80,
    ) -> Self:
        r"""Append `new_seqs` while keeping existing rows `0 .. len(self) - 1` and `keyframes` immutable.

        Encodes newly arriving coding alleles against `self.keyframes` first and appends any newly
        elected divergent keyframes strictly at the end of the catalog, preserving every existing
        allele index and `keyframe_id` for incremental pan-genome database updates.

        Args:
            new_seqs: New coding nucleotide [`Seqs`][baclib.seq.models.Seqs] batch to encode and append.
            keyframe_hints: Optional 1D integer array of length `len(new_seqs)` hinting candidate
                keyframe/allele indices.
            min_aa_identity: Minimum amino-acid identity in `[0.0, 1.0]` required to reuse an
                existing keyframe. Defaults to `0.80`.

        Returns:
            Extended [`CodonDeltas`][baclib.seq.codons.CodonDeltas] batch containing `self` followed
            by `new_seqs`.

        Raises:
            ValueError: If `min_aa_identity` lies outside `[0.0, 1.0]` or `len(keyframe_hints) != len(new_seqs)`.
        """
        if not (0.0 <= min_aa_identity <= 1.0):
            raise ValueError(f"min_aa_identity must be in [0.0, 1.0]; got {min_aa_identity}.")
        if len(new_seqs) == 0:
            return self
        if len(self) == 0 and len(self.keyframes) == 0:
            return type(self).from_seqs(
                new_seqs,
                keyframe_hints=keyframe_hints,
                genetic_code=self._genetic_code,
                min_aa_identity=min_aa_identity,
            )
        hints_arr = self._validate_hints(keyframe_hints, len(new_seqs))
        app_kf, kf_ids, seq_lens, n_subs, flags, new_payload, _, new_lengths = NativeCodons.encode(
            self.keyframes,
            len(self),
            self.keyframe_ids,
            new_seqs,
            hints_arr,
            Alphabet.DNA.kmer_lut,
            self._genetic_code.codon_map,
            SubstitutionMatrix.BLOSUM62.lut,
            float(min_aa_identity),
        )
        merged_kfs = Seqs.concat((self.keyframes, new_seqs[app_kf])) if len(app_kf) > 0 else self.keyframes
        if len(self) == 0:
            return type(self)(
                ids=new_seqs.ids,
                keyframe_ids=kf_ids,
                seq_lengths=seq_lens,
                n_subs=n_subs,
                flags=flags,
                payload=new_payload,
                offsets=self.lengths_to_offsets(new_lengths),
                lengths=new_lengths,
                keyframes=merged_kfs,
            ).with_genetic_code(self._genetic_code)

        s, e = self.active_bounds
        old_payload = self.payload[s:e]
        merged_payload = (
            np.concatenate([old_payload, new_payload])
            if len(old_payload) > 0 and len(new_payload) > 0
            else (old_payload if len(old_payload) > 0 else new_payload)
        )
        all_lengths = np.concatenate([self.lengths, new_lengths]).astype(np.int32, copy=False)
        return type(self)(
            ids=np.concatenate([self.ids, new_seqs.ids]),
            keyframe_ids=np.concatenate([self.keyframe_ids, kf_ids]),
            seq_lengths=np.concatenate([self.seq_lengths, seq_lens]),
            n_subs=np.concatenate([self.n_subs, n_subs]),
            flags=np.concatenate([self.flags, flags]),
            payload=merged_payload,
            offsets=self.lengths_to_offsets(all_lengths),
            lengths=all_lengths,
            keyframes=merged_kfs,
        ).with_genetic_code(self._genetic_code)

    def to_seqs(
        self,
        indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
    ) -> Seqs[Any]:
        r"""Losslessly decode all alleles (or a requested index subset) back into byte-exact `Seqs`.

        Reconstructs every nucleotide byte, including lowercase characters, IUPAC wildcards, codon
        insertions, and trailing incomplete codons, in parallel across Rayon workers in
        $O(\sum_i L_i / P)$ time.

        Args:
            indices: Optional 1D sequence/array of integer indices (supporting negative Python
                indexing) selecting specific alleles to decode. Defaults to `None` (decode all).

        Returns:
            Decoded [`Seqs`][baclib.seq.models.Seqs] batch matching original input bytes exactly.

        Raises:
            IndexError: If any requested index in `indices` is out of bounds for `len(self)`.
        """
        n = len(self)
        if indices is None:
            if n == 0:
                return Seqs.empty()
            raw, offs, lens = NativeCodons.decode(self, None)
            return Seqs(ids=self.ids, seqs=raw, offsets=offs, lengths=lens)

        idx_i64 = np.ascontiguousarray(indices, dtype=np.int64).ravel()
        if len(idx_i64) == 0:
            return Seqs.empty()
        neg = idx_i64 < 0
        if np.any(neg):
            idx_i64 = np.where(neg, idx_i64 + n, idx_i64)
        if np.any((idx_i64 < 0) | (idx_i64 >= n)):
            raise IndexError(f"CodonDeltas.to_seqs index out of bounds for length {n}.")
        idx_u32 = idx_i64.astype(np.uint32, copy=False)
        raw, offs, lens = NativeCodons.decode(self, idx_u32)
        return Seqs(ids=self.ids[idx_u32], seqs=raw, offsets=offs, lengths=lens)

    def estimate_kappa(self, *, default: float = 2.0) -> float:
        r"""Estimate the empirical transition/transversion rate ratio $\hat{\kappa} = 2 N_{\mathrm{ti}} / N_{\mathrm{tv}}$ across `self`.

        Counts single-nucleotide substitutions against each allele's keyframe specifically at 4-fold
        degenerate 3rd codon positions (where all nucleotide changes are synonymous and largely free
        of amino-acid selection), falling back to all single-nucleotide codon substitutions and then
        to `default` when transition or transversion counts are zero.

        Args:
            default: Positive finite fallback $\kappa$ returned when `self` is empty or substitution
                counts are insufficient to form a finite positive ratio. Defaults to `2.0`.

        Returns:
            Empirical Kimura transition/transversion rate ratio $\hat{\kappa} > 0$.

        Raises:
            ValueError: If `default` is not a finite positive float.
        """
        if not (math.isfinite(default) and default > 0.0):
            raise ValueError(f"default kappa must be a finite positive float; got {default}.")
        if len(self) == 0:
            return float(default)
        return NativeCodons.estimate_kappa(self, self._genetic_code.codon_map, float(default))

    def pairwise_divergence(
        self,
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int],
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int],
        *,
        kappa: float | None = 2.0,
        jukes_cantor: bool = True,
    ) -> CodonDivergence:
        r"""Compute vectorized Modified Nei-Gojobori (1998) divergence ($d_N, d_S$, SNPs, indels) across pairs.

        Pairs sharing the same immutable keyframe are scored directly in $O(k_{\mathrm{diff}})$ time
        by merging their sorted sparse codon-override lists against pre-accumulated keyframe site
        totals; cross-keyframe pairs automatically fall back to amino-acid-guided SIMD codon alignment.
        When `jukes_cantor=True`, raw proportions $p_S = S_d / S$ and $p_N = N_d / N$ are corrected via
        $d = -\frac{3}{4} \ln(1 - \frac{4}{3} p)$ (returning `NaN` at Jukes-Cantor saturation $p \ge 3/4$).

        Args:
            query_indices: 1D sequence/array of 0-based query allele indices into `self`.
            target_indices: 1D sequence/array of 0-based target allele indices into `self`
                (must match `len(query_indices)`).
            kappa: Kimura transition/transversion rate ratio $\kappa = 2R$: `kappa=2.0` (default)
                sets $R = 1.0$; `kappa=1.0` recovers unweighted Classic Nei-Gojobori (1986);
                `kappa=None` estimates empirical $\hat{\kappa}$ deterministically across `self` via
                [`estimate_kappa`][baclib.seq.codons.CodonDeltas.estimate_kappa].
            jukes_cantor: If `True`, apply the Jukes-Cantor multiple-hit correction to `dn` and `ds`;
                if `False`, return raw uncorrected proportions $p_N$ and $p_S$. Defaults to `True`.

        Returns:
            [`CodonDivergence`][baclib.seq.codons.CodonDivergence] SoA batch aligned 1-to-1 with
            the input `(query_indices, target_indices)` pairs.

        Raises:
            ValueError: If `kappa` is non-finite or $\le 0$, or if `query_indices` and `target_indices`
                lengths mismatch or indices fall out of bounds.

        References:
            - Nei, M., & Gojobori, T. (1986). Simple methods for estimating the numbers of synonymous
              and nonsynonymous nucleotide substitutions. *Molecular Biology and Evolution*, 3(5), 418–426.
            - Zhang, J., Rosenberg, H. F., & Nei, M. (1998). Positive Darwinian selection after gene
              duplication in primate ribonuclease genes. *PNAS*, 95(7), 3708–3713.

        Examples:
            Compare Classic Nei-Gojobori (`kappa=1.0`) against Modified Nei-Gojobori (`kappa=2.0`)
            and verify `omega = dN / dS`:

            ```python
            import numpy as np
            from baclib.seq.codons import CodonDeltas
            from baclib.seq.models import Seqs

            a = b"ATGGCTGCTGCTGCTGAAGGTAAACGTTAA"
            b = b"ATGGCCGCAGCTGCTGAAGGTCAACGTTAA"  # 2 syn transitions + 1 nonsyn transversion
            cd = CodonDeltas.from_seqs(Seqs.from_parts([b"a", b"b"], [a, b]))
            ng_mod = cd.pairwise_divergence([0], [1], kappa=2.0, jukes_cantor=True)
            ng_raw = cd.pairwise_divergence([0], [1], kappa=1.0, jukes_cantor=False)
            assert int(ng_mod.nt_diffs[0]) == 3 and int(ng_mod.indel_bp[0]) == 0
            assert float(ng_mod.dn[0]) > 0.0 and float(ng_mod.ds[0]) > 0.0
            assert np.isfinite(ng_mod.omega[0]) and float(ng_mod.ds[0]) >= float(ng_raw.ds[0])
            ```
        """
        if kappa is None:
            eff_kappa = self.estimate_kappa()
        else:
            eff_kappa = float(kappa)
            if not (math.isfinite(eff_kappa) and eff_kappa > 0.0):
                raise ValueError(f"kappa must be a finite positive float or None; got {kappa}.")
        n = len(self)
        q_arr, t_arr = SubstitutionMatrix.validate_pairs(query_indices, target_indices, n, n)
        if len(q_arr) == 0:
            return CodonDivergence.empty()
        return NativeCodons.divergence(
            self,
            q_arr,
            t_arr,
            Alphabet.DNA.kmer_lut,
            self._genetic_code.codon_map,
            SubstitutionMatrix.BLOSUM62.lut,
            eff_kappa,
            bool(jukes_cantor),
            CodonDivergence,
        )
