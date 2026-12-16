r"""Lossless immutable-keyframe 6-bit codon-delta compression (`CodonDeltas`) and Modified Nei-Gojobori $d_N / d_S$ (`CodonDivergence`)."""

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
    r"""Per-allele encoding bitflags stored in [`CodonDeltas.flags`][baclib.seq.codons.CodonDeltas]."""

    NONE = 0
    ALL_PRESENT = 1 << 0
    LONG_COLS = 1 << 1
    HAS_ESCAPES = 1 << 2


# Pairwise Codon Divergence Container ----------------------------------------------------------------------------------
class CodonDivergenceItem(View["CodonDivergence"]):
    r"""Zero-copy cursor over a single pairwise Nei-Gojobori codon divergence result."""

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
    r"""Structure-of-Arrays (SoA) batch of pairwise Nei-Gojobori codon divergence statistics ($d_N, d_S, \omega$)."""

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
        r"""Selection ratio $\omega = d_N / d_S$ (`NaN` where $d_S \le 0$ or either rate is `NaN`)."""
        if len(self) == 0:
            return Types.EMPTY_F32
        valid = np.isfinite(self.dn) & np.isfinite(self.ds) & (self.ds > np.float32(0.0))
        out = np.full(len(self), np.nan, dtype=np.float32)
        if np.any(valid):
            out[valid] = (self.dn[valid] / self.ds[valid]).astype(np.float32, copy=False)
        return out


# Lossless Keyframe Codon-Delta Store ----------------------------------------------------------------------------------
class CodonDelta(View["CodonDeltas"]):
    r"""Zero-copy cursor over a single compressed coding sequence allele in [`CodonDeltas`][baclib.seq.codons.CodonDeltas]."""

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
        r"""Exact uncompressed biological sequence length in nucleotides (bp)."""
        return int(self._batch.seq_lengths[self._index])


class CodonDeltas(RaggedBatch[CodonDelta]):
    r"""Lossless immutable-keyframe 6-bit codon-delta `RaggedBatch` with fast bitwise Nei-Gojobori $d_N / d_S$ queries."""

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
        r"""Return a shallow copy of this `CodonDeltas` batch bound to `code`."""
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
        r"""Concatenate `CodonDeltas` batches, merging distinct `keyframes` catalogs and rebasing `keyframe_ids`."""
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
        r"""Resolve byte identifier(s) to 0-based integer index or `Types.Int32Array` of indices."""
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
        r"""Access compressed alleles by index, slice, boolean mask, or byte identifier(s)."""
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
        r"""Compress coding nucleotide `seqs` against immutable $\ge \text{min\_aa\_identity}$ keyframes."""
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
        r"""Append `new_seqs` leaving existing allele rows `0 .. len(self) - 1` and `keyframes` 100% immutable."""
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
        r"""Losslessly decode all alleles (or the requested `indices`) back into exact byte-for-byte `Seqs`."""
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
        r"""Estimate empirical transition/transversion rate ratio $\hat{\kappa} = 2 N_{\text{ti}} / N_{\text{tv}}$ across `self`.

        Uses 1-nucleotide substitutions at 4-fold degenerate 3rd codon positions (falling back to all 1-nt
        substitutions and then `default` when counts are sparse).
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
        r"""Compute vectorized Modified Nei-Gojobori (1998) divergence (`dN`, `dS`, SNPs, indels) across pairs.

        Args:
            query_indices: Query allele indices into `self`.
            target_indices: Target allele indices into `self`.
            kappa: Kimura transition/transversion rate ratio $\kappa = 2R$ (`kappa=2.0` default corresponds to
                $R = 1.0$; `kappa=1.0` recovers Classic Nei-Gojobori 1986; `kappa=None` estimates empirical
                $\hat{\kappa}$ deterministically across `self` via [`estimate_kappa`][baclib.seq.codons.CodonDeltas.estimate_kappa]).
            jukes_cantor: If `True` (default), apply Jukes-Cantor multiple-hit correction to `dn` and `ds`.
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
