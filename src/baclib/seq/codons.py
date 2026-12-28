r"""Lossless immutable-keyframe 6-bit codon-delta compression and Modified Nei-Gojobori [$d_N / d_S$](https://en.wikipedia.org/wiki/Ka/Ks_ratio) divergence.

Bacterial pan-genomes routinely accumulate tens of thousands of homologous alleles per core gene
(e.g., dnaA, recA, rpoB, gyrA) that differ at a small fraction of nucleotide sites. Storing every
allele as raw ASCII text inflates memory 10x to 100x and forces $O(L)$ scans for every pairwise
comparison. [`CodonDeltas`][baclib.seq.codons.CodonDeltas] elects immutable representative
keyframe sequences (at least `min_aa_identity` under
[SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) global
[BLOSUM62](https://en.wikipedia.org/wiki/BLOSUM) alignment) and encodes each allele as a lossless
binary delta: sparse 6-bit codon substitutions, an optional presence bitmask (elided when
`CodonDeltaFlags.ALL_PRESENT` holds), and escape records for insertions or non-ACGT/lowercase
codons.

Because alleles sharing a keyframe inhabit the same codon coordinate system,
[`CodonDeltas.pairwise_divergence`][baclib.seq.codons.CodonDeltas.pairwise_divergence] evaluates
exact Modified Nei-Gojobori $d_N / d_S$ directly over compressed deltas in $O(k_{\mathrm{diff}})$
time, proportional only to the number of differing codons $k_{\mathrm{diff}} \ll L/3$, falling back
to amino-acid-guided SIMD codon alignment whenever a pair spans different keyframes.

Mathematical model (Nei & Gojobori, 1986; Zhang, Rosenberg & Nei, 1998):
    - Under [Kimura](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#K80_model_(Kimura_1980))'s
      transition/transversion rate ratio $\kappa = 2R$, each transition (A/G, C/T) receives
      relative probability $\kappa / (\kappa + 2)$ and each transversion receives $1 / (\kappa + 2)$
      when counting expected synonymous ($S$) and nonsynonymous ($N$) sites per sense codon
      (`kappa=2.0` corresponds to $R = 1.0$; `kappa=1.0` recovers unweighted Nei-Gojobori 1986).
    - Averaging sites across the two aligned coding sequences gives $S = (S_1 + S_2) / 2$ and
      $N = (N_1 + N_2) / 2$; multi-hit codon changes are pathway-averaged across shortest
      single-nucleotide mutation paths into synonymous ($S_d$) and nonsynonymous ($N_d$) differences,
      yielding proportions $p_S = S_d / S$ and $p_N = N_d / N$.
    - Applying the [Jukes-Cantor](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#JC69_model_(Jukes_and_Cantor_1969))
      multiple-hit correction (`jukes_cantor=True`) produces evolutionary rates
      $d_S = -\frac{3}{4} \ln(1 - \frac{4}{3} p_S)$,
      $d_N = -\frac{3}{4} \ln(1 - \frac{4}{3} p_N)$, and selection ratio $\omega = d_N / d_S$,
      where $\omega < 1$ signals purifying selection (typical of housekeeping genes),
      $\omega \approx 1$ neutral drift, and $\omega > 1$ diversifying selection (e.g.,
      surface-exposed or envelope loci such as wzy).

References:
    - Nei, M., & Gojobori, T. (1986). Simple methods for estimating the numbers of synonymous and
      nonsynonymous nucleotide substitutions. *Molecular Biology and Evolution*, 3(5), 418-426.
    - Zhang, J., Rosenberg, H. F., & Nei, M. (1998). Positive Darwinian selection after gene
      duplication in primate ribonuclease genes. *PNAS*, 95(7), 3708-3713.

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
from dataclasses import field
from enum import IntFlag
from typing import Any, ClassVar, Self

import numpy as np

from baclib._native.codons import NativeCodons
from baclib.arrow import Arrow
from baclib.hashing import KeyedBase
from baclib.math.sparse import PairHitsBase
from baclib.seq.align.cigar import Cigars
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


class CodonDivergence(Batch[CodonDivergenceItem], PairHitsBase):
    r"""Structure-of-Arrays (SoA) batch of pairwise Modified Nei-Gojobori codon divergence statistics.

    Returned by [`CodonDeltas.pairwise_divergence`][baclib.seq.codons.CodonDeltas.pairwise_divergence]
    with 1-to-1 arrays of aligned sense-codon counts, nucleotide differences, indel lengths,
    pathway-averaged synonymous/nonsynonymous differences ($S_d, N_d$), expected
    synonymous/nonsynonymous sites ($S, N$), and
    [Jukes-Cantor](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#JC69_model_(Jukes_and_Cantor_1969))-corrected
    (or raw proportional) substitution rates ($d_N, d_S$).

    Attributes:
        query_indices: Query allele indices into the source `CodonDeltas` batch.
        target_indices: Target allele indices into the source `CodonDeltas` batch.
        aligned_codons: Count of aligned unambiguous sense-codon pairs per comparison.
        nt_diffs: Count of unambiguous nucleotide substitutions across aligned codons.
        indel_bp: Total inserted/deleted coding bases between the aligned pair.
        syn_diffs: Pathway-averaged synonymous substitution count $S_d$.
        nonsyn_diffs: Pathway-averaged nonsynonymous substitution count $N_d$.
        syn_sites: Average expected synonymous site count $S = (S_1 + S_2) / 2$.
        nonsyn_sites: Average expected nonsynonymous site count $N = (N_1 + N_2) / 2$.
        dn: Nonsynonymous substitution rate $d_N$ (NaN if no aligned codons or Jukes-Cantor
            saturation $p_N \ge 3/4$).
        ds: Synonymous substitution rate $d_S$ (NaN if no aligned codons or Jukes-Cantor
            saturation $p_S \ge 3/4$).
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
    def scores(self) -> Types.Float32Array:
        r"""Selection ratios (`self.omega`) used as default hit scores by [`PairHitsBase`][baclib.math.sparse.PairHitsBase]."""
        return self.omega

    @property
    def omega(self) -> Types.Float32Array:
        r"""Selection ratio $\omega = d_N / d_S$ (NaN wherever $d_S \le 0$ or either rate is non-finite)."""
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
    byte view of its compressed binary delta `payload`.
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
        r"""Zero-copy slice of the compressed binary delta payload for this allele."""
        off = int(self._batch.offsets[self._index])
        return self._batch.payload[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the exact uncompressed coding sequence length in nucleotides (bp)."""
        return int(self._batch.seq_lengths[self._index])


class CodonDeltas(RaggedBatch[CodonDelta], KeyedBase):
    r"""Lossless immutable-keyframe 6-bit codon-delta `RaggedBatch` with $O(k_{\mathrm{diff}})$ [$d_N / d_S$](https://en.wikipedia.org/wiki/Ka/Ks_ratio) queries.

    Compresses homologous coding sequences against an append-only catalog of immutable representative
    `keyframes` (`Seqs`). Each allele stores only its differing 6-bit codons (0 to 63), an optional
    deletion bitmask, and lossless escape records (for insertions, lowercase/ambiguous bases, and
    trailing partial nucleotides), guaranteeing byte-exact round-trip reconstruction via
    [`to_seqs`][baclib.seq.codons.CodonDeltas.to_seqs]. Supports incremental
    [`append`][baclib.seq.codons.CodonDeltas.append] without invalidating existing allele indices or
    keyframes, [Apache Arrow](https://arrow.apache.org/)/store serialization preserving the bound
    `genetic_code`, empirical transition/transversion estimation via
    [`estimate_kappa`][baclib.seq.codons.CodonDeltas.estimate_kappa], and vectorized Modified
    Nei-Gojobori divergence via
    [`pairwise_divergence`][baclib.seq.codons.CodonDeltas.pairwise_divergence].

    Attributes:
        ids: Allele identifiers indexed in $O(1)$ via cached `BytesIndex`.
        keyframe_ids: 0-based reference index in `keyframes` per allele.
        seq_lengths: Exact uncompressed nucleotide lengths (bp) per allele.
        n_subs: Count of strict 6-bit codon substitutions stored per allele.
        flags: Per-allele [`CodonDeltaFlags`][baclib.seq.codons.CodonDeltaFlags] bitmasks.
        payload: Flat contiguous buffer holding concatenated compressed binary delta records.
        offsets: Start offsets into `payload` per allele.
        lengths: Compressed byte lengths in `payload` per allele.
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
    _shared_fields: ClassVar[tuple[str, ...]] = ("keyframes", "genetic_code")

    ids: Types.BytesArray
    keyframe_ids: Types.UInt32Array
    seq_lengths: Types.Int32Array
    n_subs: Types.UInt32Array
    flags: Types.UInt8Array
    payload: Types.UInt8Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array
    keyframes: Seqs[Any] = field(default_factory=Seqs.empty)
    genetic_code: GeneticCode = field(default=GeneticCode.BACTERIAL, kw_only=True)

    @classmethod
    def empty(cls) -> Self:
        r"""Return an empty 0-record `CodonDeltas` batch bound to `GeneticCode.BACTERIAL`."""
        return cls(
            ids=Types.EMPTY_BYTES,
            keyframe_ids=Types.EMPTY_U32,
            seq_lengths=Types.EMPTY_I32,
            n_subs=Types.EMPTY_U32,
            flags=Types.EMPTY_U8,
            payload=Types.EMPTY_U8,
            offsets=Types.EMPTY_I32,
            lengths=Types.EMPTY_I32,
        )

    @classmethod
    def from_row(cls, **scalars: Any) -> Self:
        r"""Construct a 1-record `CodonDeltas` batch from scalar fields, defaulting `genetic_code` to `GeneticCode.BACTERIAL`."""
        scalars.setdefault("genetic_code", GeneticCode.BACTERIAL)
        return super().from_row(**scalars)

    def with_genetic_code(self, code: GeneticCode) -> Self:
        r"""Return a shallow copy of this `CodonDeltas` batch bound to `code`.

        Args:
            code: [`GeneticCode`][baclib.seq.alphabet.GeneticCode] used for translation,
                $\hat{\kappa}$ estimation, and Nei-Gojobori scoring.

        Returns:
            Shallow copy of `self` bound to `code` (or `self` unchanged if `code is self.genetic_code`).
        """
        return self if code is self.genetic_code else self.replace(genetic_code=code)

    def _container_eq(self, other: object) -> bool:
        if type(self) is not type(other):
            return False
        assert isinstance(other, CodonDeltas)
        return self.genetic_code.same_as(other.genetic_code) and super()._container_eq(
            other.with_genetic_code(self.genetic_code)
        )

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
            return all_b[0]._empty_preserving_shared() if all_b else cls.empty()
        if len(non_empty) == 1:
            return non_empty[0]
        first = non_empty[0]
        if all(b.keyframes is first.keyframes or b.keyframes == first.keyframes for b in non_empty[1:]):
            return super().concat(non_empty)

        merged_kf = first.keyframes
        remapped: list[Self] = [first]
        for b in non_empty[1:]:
            merged_kf, inv, _ = b.keyframes.deduplicate(base=merged_kf)
            remapped.append(b.replace(keyframe_ids=inv[b.keyframe_ids]))
        remapped[0] = first.replace(keyframes=merged_kf)
        return super().concat(remapped)

    def _to_arrow_columns(self, prefix: str = "") -> dict[str, Any]:
        s, e = self.active_bounds
        norm_offs = (
            np.ascontiguousarray(self.offsets - s, dtype=np.int32) if len(self.offsets) > 0 and s != 0 else self.offsets
        )
        n_rec = len(self)
        cols: dict[str, Any] = {f"{prefix}{f}": getattr(self, f) for f in self._record_fields}
        cols[f"{prefix}payload"] = Arrow.Column(norm_offs, self.lengths, self.payload[s:e], binary=True)
        for ck, cv in Arrow.to_columns(self.keyframes).items():
            cols[f"{prefix}keyframes.{ck}"] = Arrow.wrap_shared_column(n_rec, cv)
        cols.update(self.genetic_code.pack_arrow_columns(n_rec, prefix=prefix))
        return cols

    @classmethod
    def _from_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> Self:
        kwargs: dict[str, Any] = {}
        for f in cls._record_fields:
            key = f"{prefix}{f}"
            if key not in cols:
                raise KeyError(f"Missing required Arrow record column {key!r} for {cls.__name__}")
            kwargs[f] = Arrow.coerce_column(cols[key], cls._field_dtypes[f])
        p_key = f"{prefix}payload"
        if p_key not in cols:
            raise KeyError(f"Missing required Arrow ragged column {p_key!r} for {cls.__name__}")
        raw_p = cols[p_key]
        if isinstance(raw_p, Arrow.Column):
            kwargs["offsets"] = raw_p.offsets
            kwargs["lengths"] = raw_p.lengths
            kwargs["payload"] = raw_p.values if raw_p.binary else Arrow.coerce_column(raw_p.values, np.dtype(np.uint8))
        else:
            kwargs["offsets"] = (
                Arrow.coerce_column(cols[f"{prefix}offsets"], np.dtype(np.int32))
                if f"{prefix}offsets" in cols
                else Types.EMPTY_I32
            )
            kwargs["lengths"] = (
                Arrow.coerce_column(cols[f"{prefix}lengths"], np.dtype(np.int32))
                if f"{prefix}lengths" in cols
                else Types.EMPTY_I32
            )
            kwargs["payload"] = Arrow.coerce_column(raw_p, np.dtype(np.uint8))
        kf_pfx = f"{prefix}keyframes."
        kf_cols = {
            ck[len(kf_pfx) :]: (cv.values if isinstance(cv, Arrow.Column) and not cv.binary else cv)
            for ck, cv in cols.items()
            if ck.startswith(kf_pfx)
        }
        kwargs["keyframes"] = Arrow.from_columns(Seqs, kf_cols) if kf_cols else Seqs.empty()
        if (code := GeneticCode.unpack_arrow_columns(cols, prefix=prefix)) is not None:
            kwargs["genetic_code"] = code
        return cls(**kwargs)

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
        `keyframe_hints` when provided, or clustered automatically in
        [Rust](https://www.rust-lang.org/)); sequences reaching at least `min_aa_identity`
        amino-acid identity are encoded as sparse 6-bit codon deltas against that keyframe, while
        more divergent sequences are promoted to new immutable keyframes.

        Args:
            seqs: Coding nucleotide [`Seqs`][baclib.seq.models.Seqs] batch to compress.
            keyframe_hints: Integer indices of length `len(seqs)` suggesting an initial
                representative sequence index per allele (negative values disable the hint).
            genetic_code: [`GeneticCode`][baclib.seq.alphabet.GeneticCode] used for protein-guided
                keyframe alignment and downstream $d_N / d_S$ calculations.
            min_aa_identity: Minimum amino-acid identity in [0, 1] required to encode an allele
                against an existing keyframe instead of electing a new keyframe.

        Returns:
            Compressed [`CodonDeltas`][baclib.seq.codons.CodonDeltas] batch bound to `genetic_code`.

        Raises:
            ValueError: If `min_aa_identity` lies outside [0, 1] or `len(keyframe_hints) != len(seqs)`.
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
            genetic_code=genetic_code,
        )

    def append(
        self,
        new_seqs: Seqs[Any],
        *,
        keyframe_hints: Types.Int32Array | Sequence[int] | None = None,
        min_aa_identity: float = 0.80,
    ) -> Self:
        r"""Append `new_seqs` while keeping existing rows 0 to `len(self) - 1` and `keyframes` immutable.

        Encodes newly arriving coding alleles against `self.keyframes` first and appends any newly
        elected divergent keyframes strictly at the end of the catalog, preserving every existing
        allele index and `keyframe_id` for incremental pan-genome database updates.

        Args:
            new_seqs: New coding nucleotide [`Seqs`][baclib.seq.models.Seqs] batch to encode and append.
            keyframe_hints: Integer indices of length `len(new_seqs)` hinting candidate
                keyframe/allele indices.
            min_aa_identity: Minimum amino-acid identity in [0, 1] required to reuse an existing
                keyframe.

        Returns:
            Extended [`CodonDeltas`][baclib.seq.codons.CodonDeltas] batch containing `self` followed
            by `new_seqs`.

        Raises:
            ValueError: If `min_aa_identity` lies outside [0, 1] or `len(keyframe_hints) != len(new_seqs)`.
        """
        if not (0.0 <= min_aa_identity <= 1.0):
            raise ValueError(f"min_aa_identity must be in [0.0, 1.0]; got {min_aa_identity}.")
        if len(new_seqs) == 0:
            return self
        if len(self) == 0 and len(self.keyframes) == 0:
            return type(self).from_seqs(
                new_seqs,
                keyframe_hints=keyframe_hints,
                genetic_code=self.genetic_code,
                min_aa_identity=min_aa_identity,
            )
        hints_arr = self._validate_hints(keyframe_hints, len(new_seqs))
        app_kf, kf_ids, seq_lens, n_subs, flags, new_payload, new_offsets, new_lengths = NativeCodons.encode(
            self.keyframes,
            len(self),
            self.keyframe_ids,
            new_seqs,
            hints_arr,
            Alphabet.DNA.kmer_lut,
            self.genetic_code.codon_map,
            SubstitutionMatrix.BLOSUM62.lut,
            float(min_aa_identity),
        )
        merged_kfs = Seqs.concat((self.keyframes, new_seqs[app_kf])) if len(app_kf) > 0 else self.keyframes
        new_batch = type(self)(
            ids=new_seqs.ids,
            keyframe_ids=kf_ids,
            seq_lengths=seq_lens,
            n_subs=n_subs,
            flags=flags,
            payload=new_payload,
            offsets=new_offsets,
            lengths=new_lengths,
            keyframes=merged_kfs,
            genetic_code=self.genetic_code,
        )
        if len(self) == 0:
            return new_batch
        return type(self).concat((self.replace(keyframes=merged_kfs), new_batch))

    def to_seqs(
        self,
        indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
    ) -> Seqs[Any]:
        r"""Losslessly decode all alleles (or a requested index subset) back into byte-exact `Seqs`.

        Reconstructs every nucleotide byte, including lowercase characters,
        [IUPAC](https://en.wikipedia.org/wiki/Nucleic_acid_notation) wildcards, codon insertions,
        and trailing incomplete codons, in parallel across [Rayon](https://github.com/rayon-rs/rayon)
        workers in $O(\sum_i L_i / P)$ time.

        Args:
            indices: Integer indices (supporting negative Python indexing) selecting specific
                alleles to decode (`None` decodes all alleles).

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
        r"""Estimate the empirical [Kimura](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#K80_model_(Kimura_1980)) transition/transversion rate ratio $\hat{\kappa} = 2 N_{\mathrm{ti}} / N_{\mathrm{tv}}$ across `self`.

        Counts single-nucleotide substitutions against each allele's keyframe specifically at 4-fold
        degenerate 3rd codon positions (where all nucleotide changes are synonymous and largely free
        of amino-acid selection), falling back to all single-nucleotide codon substitutions and then
        to `default` when transition or transversion counts are zero.

        Args:
            default: Positive finite fallback $\kappa$ returned when `self` is empty or substitution
                counts are insufficient to form a finite positive ratio.

        Returns:
            Empirical Kimura transition/transversion rate ratio $\hat{\kappa} > 0$.

        Raises:
            ValueError: If `default` is not a finite positive float.
        """
        if not (math.isfinite(default) and default > 0.0):
            raise ValueError(f"default kappa must be a finite positive float; got {default}.")
        if len(self) == 0:
            return float(default)
        return NativeCodons.estimate_kappa(self, self.genetic_code.codon_map, float(default))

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
        totals; cross-keyframe pairs fall back to amino-acid-guided
        [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) codon alignment.
        When `jukes_cantor=True`, raw proportions $p_S = S_d / S$ and $p_N = N_d / N$ are corrected
        with the [Jukes-Cantor](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#JC69_model_(Jukes_and_Cantor_1969))
        formula $d = -\frac{3}{4} \ln(1 - \frac{4}{3} p)$ (returning NaN at saturation $p \ge 3/4$).

        Args:
            query_indices: 0-based query allele indices into `self`.
            target_indices: 0-based target allele indices into `self` (must match
                `len(query_indices)`).
            kappa: [Kimura](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#K80_model_(Kimura_1980))
                transition/transversion rate ratio $\kappa = 2R$: `kappa=2.0` sets $R = 1.0$;
                `kappa=1.0` recovers unweighted Classic Nei-Gojobori (1986); `kappa=None` estimates
                empirical $\hat{\kappa}$ across `self` via
                [`estimate_kappa`][baclib.seq.codons.CodonDeltas.estimate_kappa].
            jukes_cantor: If `True`, apply the Jukes-Cantor multiple-hit correction to `dn` and
                `ds`; if `False`, return raw uncorrected proportions $p_N$ and $p_S$.

        Returns:
            [`CodonDivergence`][baclib.seq.codons.CodonDivergence] SoA batch aligned 1-to-1 with
            the input `(query_indices, target_indices)` pairs.

        Raises:
            ValueError: If `kappa` is non-finite or $\le 0$, or if `query_indices` and `target_indices`
                lengths mismatch or indices fall out of bounds.

        References:
            - Nei, M., & Gojobori, T. (1986). Simple methods for estimating the numbers of synonymous
              and nonsynonymous nucleotide substitutions. *Molecular Biology and Evolution*, 3(5), 418-426.
            - Zhang, J., Rosenberg, H. F., & Nei, M. (1998). Positive Darwinian selection after gene
              duplication in primate ribonuclease genes. *PNAS*, 95(7), 3708-3713.

        Examples:
            Compare Classic Nei-Gojobori (`kappa=1.0`) against Modified Nei-Gojobori (`kappa=2.0`)
            and verify `omega` ($d_N / d_S$):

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
        q_arr, t_arr = Cigars.validate_pairs(query_indices, target_indices, n, n)
        if len(q_arr) == 0:
            return CodonDivergence.empty()
        return NativeCodons.divergence(
            self,
            q_arr,
            t_arr,
            Alphabet.DNA.kmer_lut,
            self.genetic_code.codon_map,
            SubstitutionMatrix.BLOSUM62.lut,
            eff_kappa,
            bool(jukes_cantor),
            CodonDivergence,
        )
