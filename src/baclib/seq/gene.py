r"""Prokaryotic gene prediction containers (`Gene`, `Genes`, `TrainingInfo`) and parallel SIMD `GeneFinder`."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

import numpy as np

from baclib.arrow import Arrow
from baclib.interval import Interval, Intervals
from baclib.native.loader import Native
from baclib.native.orf import NativeOrf
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.models import FeatureKey, Features, Qualifiers, Seq, Seqs
from baclib.seq.orf import Orf, Orfs
from baclib.struct import Column, Struct
from baclib.types import Types


class Gene(Orf["Genes"]):
    r"""Zero-copy scalar cursor over a single predicted prokaryotic coding gene in [`Genes`][baclib.seq.gene.Genes]."""

    __slots__ = ()
    score: Column[float] = Column("scores", float)
    translation_table: Column[int] = Column("translation_tables", int)

    def __init__(
        self,
        interval: Interval,
        seq: Seq,
        contig_index: int = 0,
        is_partial: bool = False,
        *,
        partial_5p: bool = False,
        partial_3p: bool = False,
        score: float = 0.0,
        translation_table: int = 11,
    ) -> None:
        self._bind_row(
            intervals=interval.to_batch(),
            seqs=seq.to_batch(),
            contig_index=contig_index,
            is_partial=bool(is_partial or partial_5p or partial_3p),
            partial_5p=partial_5p,
            partial_3p=partial_3p,
            score=score,
            translation_table=translation_table,
        )


@dataclass(slots=True, frozen=True)
class Genes(Orfs[Gene]):
    r"""Structure-of-Arrays (SoA) batch container for predicted prokaryotic coding genes."""

    scores: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    translation_tables: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)

    def __post_init__(self) -> None:
        if (n := len(self.intervals)) > 0:
            if len(self.scores) == 0:
                object.__setattr__(self, "scores", np.zeros(n, dtype=np.float32))
            if len(self.translation_tables) == 0:
                object.__setattr__(self, "translation_tables", np.full(n, self._genetic_code.table_id, dtype=np.uint8))
        super().__post_init__()

    def translate(
        self,
        code: GeneticCode | None = None,
        *,
        to_stop: bool = True,
        init_met: bool = True,
    ) -> Seqs:
        r"""Translate predicted gene sequences into protein [`Seqs`][baclib.seq.models.Seqs]."""
        if code is not None or len(self) == 0:
            return super().translate(code=code, to_stop=to_stop, init_met=init_met)
        uniq_tables = np.unique(self.translation_tables)
        if len(uniq_tables) == 1:
            tbl = int(uniq_tables[0])
            eff_code = GeneticCode.from_table(tbl) if tbl in (1, 4, 11) else self._genetic_code
            return super().translate(code=eff_code, to_stop=to_stop, init_met=init_met)

        idx_parts: list[Types.Int32Array] = []
        seq_parts: list[Types.UInt8Array] = []
        len_parts: list[Types.Int32Array] = []
        for tbl_u8 in uniq_tables:
            idx = np.flatnonzero(self.translation_tables == tbl_u8).astype(np.int32)
            tbl = int(tbl_u8)
            t_code = GeneticCode.from_table(tbl) if tbl in (1, 4, 11) else self._genetic_code
            sub_orfs = Orfs(
                intervals=self.intervals[idx],
                seqs=self.seqs[idx],
                contig_indices=self.contig_indices[idx],
                is_partial=self.is_partial[idx],
                partial_5p=self.partial_5p[idx],
                partial_3p=self.partial_3p[idx],
            ).with_genetic_code(t_code)
            sub_prots = sub_orfs.translate(code=t_code, to_stop=to_stop, init_met=init_met)
            idx_parts.append(idx)
            seq_parts.append(sub_prots.seqs)
            len_parts.append(sub_prots.lengths)

        inv_perm = np.argsort(np.concatenate(idx_parts)).astype(np.int32)
        cat_seqs = np.concatenate(seq_parts)
        cat_lens = np.concatenate(len_parts)
        cat_offs = Seqs.lengths_to_offsets(cat_lens)
        new_lens = cat_lens[inv_perm]
        new_offs = Seqs.lengths_to_offsets(new_lens)
        total = int(new_offs[-1] + new_lens[-1])
        out_buf = Native.ragged_gather(cat_seqs, cat_offs, new_offs, new_lens, inv_perm, total)
        return Seqs(ids=self.seqs.ids, seqs=out_buf, offsets=new_offs, lengths=new_lens)

    def to_features(self, *, prefix: bytes = b"cds") -> Features:
        r"""Convert `Genes` into a [`Features`][baclib.seq.models.Features] batch of `CDS` annotations."""
        if (n := len(self)) == 0:
            return Features.empty()
        id_arr = self._resolve_orf_ids(self.seqs.ids, n, prefix, pad_width=5)
        id_offs, id_lens, id_data = Native.arrow_unpack_fixed_bytes(id_arr)
        sc_data, sc_offs, sc_lens = Native.format_f32_fixed(self.scores, decimals=2)

        part = self.is_partial
        f_lens = (2 + part.astype(np.int32)).astype(np.int32)
        f_offs = Features.lengths_to_offsets(f_lens)
        m = int(f_offs[-1] + f_lens[-1])

        pool = np.concatenate((id_data, sc_data, np.frombuffer(b"00011011", dtype=np.uint8)))
        base_sc = len(id_data)
        base_pt = base_sc + len(sc_data)
        src_offs = np.empty(2 * n + 4, dtype=np.int32)
        src_offs[:n] = id_offs
        src_offs[n : 2 * n] = sc_offs + np.int32(base_sc)
        src_offs[2 * n :] = np.array([base_pt, base_pt + 2, base_pt + 4, base_pt + 6], dtype=np.int32)

        src_lens = np.empty(2 * n + 4, dtype=np.int32)
        src_lens[:n] = id_lens
        src_lens[n : 2 * n] = sc_lens
        src_lens[2 * n :] = 2

        q_keys = np.empty(m, dtype="|S7" if m > 2 * n else "|S5")
        q_keys[f_offs] = b"ID"
        q_keys[f_offs + 1] = b"score"

        src_idx = np.empty(m, dtype=np.int32)
        ar = np.arange(n, dtype=np.int32)
        src_idx[f_offs] = ar
        src_idx[f_offs + 1] = ar + np.int32(n)
        if m > 2 * n:
            part_q = f_offs[part] + np.int32(2)
            q_keys[part_q] = b"partial"
            pt_code = (self.partial_5p[part].astype(np.int32) << 1) | self.partial_3p[part].astype(np.int32)
            src_idx[part_q] = np.int32(2 * n) + pt_code

        q_lens = src_lens[src_idx]
        q_offs = Qualifiers.lengths_to_offsets(q_lens)
        tot_bytes = int(q_offs[-1] + q_lens[-1])
        q_vals = Native.ragged_gather(pool, src_offs, q_offs, q_lens, src_idx, tot_bytes)
        quals = Qualifiers(keys=q_keys, values=q_vals, offsets=q_offs, lengths=q_lens)
        return Features(
            keys=np.full(n, int(FeatureKey.CDS), dtype=np.uint8),
            intervals=self.intervals,
            qualifiers=quals,
            offsets=f_offs,
            lengths=f_lens,
        )

    def _to_arrow_columns(self, prefix: str = "") -> dict[str, Any]:
        cols = super()._to_arrow_columns(prefix=prefix)
        cols[f"{prefix}scores"] = self.scores
        cols[f"{prefix}translation_tables"] = self.translation_tables
        return cols

    @classmethod
    def _from_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> Self:
        p5_key = f"{prefix}partial_5p"
        p3_key = f"{prefix}partial_3p"
        tt_key = f"{prefix}translation_tables"
        p5 = Arrow.coerce_column(cols[p5_key], np.dtype(np.bool_)) if p5_key in cols else np.empty(0, dtype=np.bool_)
        p3 = Arrow.coerce_column(cols[p3_key], np.dtype(np.bool_)) if p3_key in cols else np.empty(0, dtype=np.bool_)
        tt = Arrow.coerce_column(cols[tt_key], np.dtype(np.uint8)) if tt_key in cols else np.empty(0, dtype=np.uint8)
        return cls(
            intervals=Intervals._from_arrow_columns(cols, prefix=f"{prefix}intervals."),
            seqs=Seqs._from_arrow_columns(cols, prefix=f"{prefix}seqs."),
            contig_indices=Arrow.coerce_column(cols[f"{prefix}contig_indices"], np.dtype(np.uint32)),
            is_partial=Arrow.coerce_column(cols[f"{prefix}is_partial"], np.dtype(np.bool_)),
            partial_5p=p5,
            partial_3p=p3,
            scores=Arrow.coerce_column(cols[f"{prefix}scores"], np.dtype(np.float32)),
            translation_tables=tt,
        )


@dataclass(frozen=True, slots=True)
class TrainingInfo(Struct):
    r"""Immutable single-genome Prodigal training profile serializable via `.save()` / `TrainingInfo.load()`.

    Args:
        translation_table (int): NCBI genetic code translation table (`1` or `11`).
        gc (float): Fractional GC content (`[0.0, 1.0]`) of the training sequence batch.
        uses_sd (bool): Whether the trained start model uses Shine-Dalgarno RBS motifs.
        start_weight (float): Start score weight used during training.
        force_nonsd (bool): Whether non-SD motif discovery was forced during training.
        weights (Types.UInt8Array): Raw binary snapshot of Prodigal's `struct _training` parameters.
    """

    translation_table: int
    gc: float
    uses_sd: bool
    start_weight: float
    force_nonsd: bool
    weights: Types.UInt8Array

    def __post_init__(self) -> None:
        if self.translation_table not in (1, 11):
            raise ValueError(f"translation_table must be 1 or 11, got {self.translation_table}.")
        w = np.ascontiguousarray(self.weights, dtype=np.uint8).ravel()
        if len(w) == 0:
            raise ValueError("TrainingInfo.weights cannot be empty.")
        w.flags.writeable = False
        object.__setattr__(self, "weights", w)


@dataclass(frozen=True, slots=True)
class GeneFinder(Struct):
    r"""Parallel SIMD-accelerated prokaryotic gene caller powered by Prodigal v2.6.3.

    Args:
        meta (bool): Run in metagenomic mode using pre-trained profiles instead of single-genome training.
        closed (bool): Consider sequence ends closed, preventing genes from running off contig edges.
        mask (bool): Prevent genes from running across runs of unknown nucleotides (Ns).
        min_mask (int): Minimum mask length in nucleotides when region masking (`mask=True`) is enabled.
        min_gene (int): Minimum gene length in nucleotides.
        min_edge_gene (int): Minimum gene length in nucleotides for partial genes at contig edges.
        max_overlap (int): Maximum number of nucleotides allowed to overlap between two same-strand genes.
        min_train_length (int): Minimum total input bases before auto-falling back to `meta` (`0` disables fallback).
        translation_table (int): NCBI genetic code translation table (`1` or `11`).
        force_nonsd (bool): Bypass Shine-Dalgarno RBS motif detection heuristic during training.
        start_weight (float): Start score weight used during single-genome training.
    """

    _MIN_TRAIN_FLOOR_BP: ClassVar[int] = 2_500

    meta: bool = False
    closed: bool = False
    mask: bool = False
    min_mask: int = 50
    min_gene: int = 90
    min_edge_gene: int = 60
    max_overlap: int = 60
    min_train_length: int = 0
    translation_table: int = 11
    force_nonsd: bool = False
    start_weight: float = 4.35

    def __post_init__(self) -> None:
        if self.translation_table not in (1, 11):
            raise ValueError(f"translation_table must be 1 or 11, got {self.translation_table}.")
        if self.min_gene < 3:
            raise ValueError(f"min_gene must be >= 3 bp, got {self.min_gene}.")
        if self.min_edge_gene < 3:
            raise ValueError(f"min_edge_gene must be >= 3 bp, got {self.min_edge_gene}.")
        if self.min_mask < 1:
            raise ValueError(f"min_mask must be >= 1 bp, got {self.min_mask}.")
        if self.max_overlap < 0:
            raise ValueError(f"max_overlap must be >= 0 bp, got {self.max_overlap}.")
        if self.min_train_length < 0:
            raise ValueError(f"min_train_length must be >= 0 bp, got {self.min_train_length}.")
        if self.start_weight <= 0.0:
            raise ValueError(f"start_weight must be > 0, got {self.start_weight}.")

    def train(self, seqs: Seqs[Any]) -> TrainingInfo:
        r"""Train an immutable single-genome [`TrainingInfo`][baclib.seq.gene.TrainingInfo] profile across `seqs`."""
        if self.meta:
            raise RuntimeError("Cannot call GeneFinder.train() when meta=True.")
        total_bp = int(np.sum(seqs.lengths)) if len(seqs) > 0 else 0
        min_req = max(self._MIN_TRAIN_FLOOR_BP, self.min_train_length)
        if total_bp < min_req:
            raise ValueError(
                f"Training sequence batch is too short ({total_bp} bp < {min_req} bp minimum); use meta=True instead."
            )
        ok, uses_sd, gc, weights = NativeOrf.prodigal_train(
            seqs,
            self.closed,
            self.mask,
            self.min_mask,
            self.translation_table,
            self.min_gene,
            self.min_edge_gene,
            self.max_overlap,
            self.force_nonsd,
            self.start_weight,
        )
        if not ok or len(weights) == 0:
            raise ValueError("Prodigal single-genome training failed to converge on the provided sequences.")
        return TrainingInfo(
            translation_table=self.translation_table,
            gc=gc,
            uses_sd=uses_sd,
            start_weight=self.start_weight,
            force_nonsd=self.force_nonsd,
            weights=weights,
        )

    def find(
        self,
        seqs: Seqs[Any],
        *,
        meta: bool | None = None,
        training_info: TrainingInfo | None = None,
        prefix: bytes = b"cds",
    ) -> Genes:
        r"""Predict prokaryotic coding [`Genes`][baclib.seq.gene.Genes] across `seqs` in parallel."""
        eff_meta = self.meta if meta is None else bool(meta)
        if training_info is not None and eff_meta:
            raise ValueError("Cannot provide training_info when running in metagenomic (meta=True) mode.")
        eff_table = training_info.translation_table if training_info is not None else self.translation_table
        code = GeneticCode.from_table(eff_table)
        if len(seqs) == 0:
            return Genes.empty().with_genetic_code(code)

        if not eff_meta and training_info is None and self.min_train_length > 0:
            if int(np.sum(seqs.lengths)) < self.min_train_length:
                eff_meta = True

        (
            ok,
            starts,
            ends,
            strands,
            c_idx,
            part_5p,
            part_3p,
            tt_arr,
            scores,
            cds_buf,
            cds_offs,
            cds_lens,
        ) = NativeOrf.find_prodigal(
            seqs,
            Alphabet.DNA.complement_lut,
            eff_meta,
            self.closed,
            self.mask,
            self.min_mask,
            eff_table,
            self.min_gene,
            self.min_edge_gene,
            self.max_overlap,
            self.force_nonsd,
            self.start_weight,
            None if training_info is None else training_info.weights,
        )
        if not ok:
            raise ValueError(
                "Prodigal single-genome training failed on input sequences (use meta=True or set min_train_length)."
            )
        n = len(starts)
        if n == 0:
            return Genes.empty().with_genetic_code(code)
        ids = Native.format_prefixed_ids(prefix + b"_", n, pad_width=5, start=1)
        return Genes(
            intervals=Intervals(starts, ends, strands),
            seqs=Seqs(ids=ids, seqs=cds_buf, offsets=cds_offs, lengths=cds_lens),
            contig_indices=c_idx,
            is_partial=part_5p | part_3p,
            partial_5p=part_5p,
            partial_3p=part_3p,
            scores=scores,
            translation_tables=tt_arr,
        ).with_genetic_code(code)

    def __call__(
        self,
        seqs: Seqs[Any],
        *,
        meta: bool | None = None,
        training_info: TrainingInfo | None = None,
        prefix: bytes = b"cds",
    ) -> Genes:
        return self.find(seqs, meta=meta, training_info=training_info, prefix=prefix)
