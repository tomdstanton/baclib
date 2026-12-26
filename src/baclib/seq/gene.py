r"""Unsupervised prokaryotic gene prediction containers and parallel [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) [Prodigal](https://github.com/hyattpd/Prodigal) v2.6.3 engine.

Bacterial and archaeal genomes exhibit ~85-90% coding density, polycistronic operons with short
same-strand gene overlaps, alternative start codons (ATG, GTG, TTG), and upstream
[Shine-Dalgarno](https://en.wikipedia.org/wiki/Shine%E2%80%93Dalgarno_sequence) ribosome-binding
site (RBS) motifs (AGGAGG variants) located 4-15 bp upstream of translation initiation. This module
wraps a SIMD-accelerated, [Rayon](https://github.com/rayon-rs/rayon)-parallelized
[Rust](https://www.rust-lang.org/)/C implementation of the Prodigal v2.6.3 two-pass unsupervised
[dynamic programming](https://en.wikipedia.org/wiki/Dynamic_programming) algorithm (Hyatt et al.,
2010), exposing zero-copy SoA [`Gene`][baclib.seq.gene.Gene] and [`Genes`][baclib.seq.gene.Genes]
containers, serializable [`TrainingInfo`][baclib.seq.gene.TrainingInfo] models, and the
[`GeneFinder`][baclib.seq.gene.GeneFinder] tool.

Single-genome algorithm stages:
    1. **Dicodon hexamer coding potential**: Trains a 4,096-entry in-frame hexamer (dicodon)
       log-likelihood table from GC-frame-biased long
       [ORFs](https://en.wikipedia.org/wiki/Open_reading_frame) to score candidate coding spans.
    2. **Translation initiation scoring**: Estimates genome-specific start-codon priors (ATG, GTG,
       TTG), upstream base composition, and either a 28-bin Shine-Dalgarno RBS motif model or an
       unsupervised non-SD upstream motif model (`force_nonsd=True`), combining coding and weighted
       initiation log-odds scores.
    3. **Global dynamic programming**: Finds the maximum-scoring chain of non-conflicting genes
       across both strands in $O(L)$ per contig (permitting operon-style same-strand overlaps up to
       `max_overlap` bp) and unwraps circular replicons (`circular=True`) so origin-spanning genes
       (such as oriC-adjacent loci) are called without contig-edge truncation.

In metagenomic mode (`meta=True`), the engine evaluates 50 pre-trained bacterial and archaeal
profiles spanning diverse GC compositions and both
[NCBI genetic code tables](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
11 and 4, selecting the highest-scoring model per contig so short fragments and mixed metagenomes
can run in streaming batches.

References:
    - Hyatt, D., Chen, G.-L., LoCascio, P. F., Land, M. L., Larimer, F. W., & Hauser, L. J. (2010).
      Prodigal: prokaryotic gene recognition and translation initiation site identification.
      *BMC Bioinformatics*, 11, 119.

Examples:
    Call coding genes on a bacterial contig with a Shine-Dalgarno motif in metagenomic mode and
    translate the predicted genes into proteins:

    ```python
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs

    # Upstream Shine-Dalgarno (AGGAGG) + 7 bp spacer + 336 bp bacterial-like CDS + TAA stop
    cds_body = b"GCTGAACTGAAAGGTATCCGCGATACCGTTCTGGCGAAAGCG" * 8
    contig = Seqs.from_parts(
        [b"NC_000913.3_frag"],
        [b"TTTTAGGAGGTTACATTATG" + cds_body + b"TAATTTT"],
    )
    genes = GeneFinder(meta=True, closed=True)(contig)
    assert len(genes) == 1
    assert float(genes.scores[0]) > 0.0
    assert int(genes.translation_tables[0]) in (4, 11)
    prots = genes.translate()
    assert len(prots) == 1 and bytes(prots[0].seq).startswith(b"MAEL")
    ```
"""

from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar

import numpy as np

from baclib._native.loader import Native
from baclib._native.orf import NativeOrf
from baclib.interval import Interval, Intervals
from baclib.pipeline import Tool
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.models import FeatureKey, Features, Qualifiers, Seq, Seqs
from baclib.seq.orf import Orf, OrfFinder, Orfs
from baclib.struct import Column, Struct
from baclib.types import Types


class Gene(Orf["Genes"]):
    r"""Zero-copy scalar cursor over a single predicted coding gene in [`Genes`][baclib.seq.gene.Genes].

    Extends [`Orf`][baclib.seq.orf.Orf] with [Prodigal](https://github.com/hyattpd/Prodigal) total
    log-odds `score` and the selected
    [NCBI translation table](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
    (`translation_table`).
    """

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


class Genes(Orfs[Gene]):
    r"""Structure-of-Arrays (SoA) batch container for predicted prokaryotic coding genes.

    Subclasses [`Orfs`][baclib.seq.orf.Orfs] with per-gene
    [Prodigal](https://github.com/hyattpd/Prodigal) log-odds `scores` and per-gene
    [NCBI genetic code](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
    `translation_tables`, supporting mixed Table 11 and Table 4 metagenomic batches with grouped
    per-table translation dispatch.

    Attributes:
        scores: Per-gene Prodigal total coding and initiation log-odds scores.
        translation_tables: Per-gene NCBI translation table IDs.

    Examples:
        Export predicted bacterial genes to [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md)-ready
        CDS [`Features`][baclib.seq.models.Features] with `b"ID"`, `b"score"`, and `b"partial"`
        qualifiers:

        ```python
        from baclib.seq.gene import GeneFinder
        from baclib.seq.models import Seqs

        cds_body = b"GCTGAACTGAAAGGTATCCGCGATACCGTTCTGGCGAAAGCG" * 8
        contig = Seqs.from_parts([b"c1"], [b"TTTTAGGAGGTTACATTATG" + cds_body + b"TAATTTT"])
        genes = GeneFinder(meta=True, closed=True)(contig)
        feats = genes.to_features(prefix=b"cds")
        assert len(feats) == len(genes) == 1
        assert feats[0].qualifiers.get(b"ID") == b"cds_00001"
        assert feats[0].qualifiers.get(b"score") is not None
        ```
    """

    _score_field: ClassVar[str | None] = "scores"
    _score_shift_positive: ClassVar[bool] = True

    scores: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    translation_tables: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)

    def __post_init__(self) -> None:
        r"""Backfill omitted `scores` and `translation_tables` arrays before delegating to `Orfs.__post_init__`."""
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
        r"""Translate predicted gene sequences into protein [`Seqs`][baclib.seq.models.Seqs] in parallel.

        When `code` is `None`, dispatches genes under their assigned
        [NCBI genetic code](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
        in `self.translation_tables`. Mixed-table metagenomic batches are grouped by table,
        translated under each [`GeneticCode`][baclib.seq.alphabet.GeneticCode], and reassembled in
        original row order.

        Args:
            code: Explicit [`GeneticCode`][baclib.seq.alphabet.GeneticCode] overriding per-gene
                `self.translation_tables`.
            to_stop: If `True`, terminate translation before the first stop codon (*).
            init_met: If `True`, rewrite N-terminal residues of 5'-complete alternative start codons
                (such as GTG and TTG) to M.

        Returns:
            Translated protein [`Seqs`][baclib.seq.models.Seqs] aligned 1-to-1 with `self`.
        """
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
        r"""Convert `Genes` into a [`Features`][baclib.seq.models.Features] batch of CDS annotations.

        Attaches `b"ID"` and 2-decimal `b"score"` qualifiers to every gene, plus the 2-bit
        [Prodigal](https://github.com/hyattpd/Prodigal) `b"partial"` qualifier (`b"01"` for
        3'-partial, `b"10"` for 5'-partial, `b"11"` for both ends partial) whenever `is_partial` is
        `True`.

        Args:
            prefix: Byte prefix for synthesized fallback `b"ID"` qualifiers when `self.seqs.ids`
                contains empty entries.

        Returns:
            [`Features`][baclib.seq.models.Features] batch of `FeatureKey.CDS` records aligned
            1-to-1 with `self`.
        """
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


class TrainingInfo(Struct):
    r"""Immutable single-genome [Prodigal](https://github.com/hyattpd/Prodigal) training profile serializable via `.save()` and `TrainingInfo.load()`.

    Captures Prodigal's learned 4,096-entry dicodon hexamer log-likelihood table, start-codon usage
    priors, upstream base composition, and
    [Shine-Dalgarno](https://en.wikipedia.org/wiki/Shine%E2%80%93Dalgarno_sequence) or non-SD
    initiation motif weights from [`GeneFinder.train`][baclib.seq.gene.GeneFinder.train]. Reusing
    one profile trained on a reference assembly (such as NC_000913.3) across conspecific isolates
    produces consistent gene calls without repeated training passes.

    Attributes:
        translation_table: [NCBI genetic code](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
            translation table identifier.
        gc: Fractional GC content in [0.0, 1.0] measured across the training batch.
        uses_sd: Whether the learned initiation model uses Shine-Dalgarno RBS motifs.
        start_weight: Initiation-score weight applied during training.
        force_nonsd: Whether non-SD upstream motif discovery was forced during training.
        weights: Read-only binary snapshot of Prodigal's serialized training parameters.
    """

    translation_table: int
    gc: float
    uses_sd: bool
    start_weight: float
    force_nonsd: bool
    weights: Types.UInt8Array

    def __post_init__(self) -> None:
        r"""Validate `translation_table` and ensure `weights` is non-empty.

        Raises:
            ValueError: If `translation_table` is unsupported or `weights` is empty.
        """
        if self.translation_table not in (1, 11):
            raise ValueError(f"translation_table must be 1 or 11, got {self.translation_table}.")
        if len(self.weights) == 0:
            raise ValueError("TrainingInfo.weights cannot be empty.")


class GeneFinder(Tool[Seqs, Genes]):
    r"""Parallel [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) prokaryotic gene caller implementing [Prodigal](https://github.com/hyattpd/Prodigal) v2.6.3.

    Predicts protein-coding genes across bacterial and archaeal chromosomes, plasmids, draft
    assemblies, and metagenomic contigs using unsupervised dicodon hexamer log-likelihood scoring,
    [Shine-Dalgarno](https://en.wikipedia.org/wiki/Shine%E2%80%93Dalgarno_sequence) (or non-SD) RBS
    motif recognition, start-codon usage priors (ATG, GTG, TTG), and $O(L)$ global dynamic
    programming parallelized across [Rayon](https://github.com/rayon-rs/rayon) threads. Composes
    with [`Translator`][baclib.seq.orf.Translator] via `GeneFinder(meta=True) | Translator()`.

    Attributes:
        meta: If `True`, evaluate 50 pre-trained metagenomic profiles (covering Table 11 and
            Table 4) per contig instead of single-genome unsupervised training.
        closed: If `True`, disallow partial genes running off linear contig ends.
        mask: If `True`, prevent predicted genes from spanning runs of N bases of length at least
            `min_mask`.
        min_mask: Minimum consecutive N-run length in bp masked when `mask=True` (at least 1).
        min_gene: Minimum complete gene length in nucleotides (at least 3).
        min_edge_gene: Minimum partial gene length in nucleotides at contig edges (at least 3).
        max_overlap: Maximum permitted same-strand overlap in nucleotides between adjacent operon
            genes (non-negative).
        min_train_length: Minimum total input bases required for single-genome training before
            falling back to `meta=True` (0 disables auto-fallback).
        translation_table: [NCBI genetic code](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
            table used in single-genome mode.
        force_nonsd: If `True`, bypass the Shine-Dalgarno heuristic and force generic upstream
            motif discovery during single-genome training.
        start_weight: Positive weight scaling translation initiation scores relative to dicodon
            coding scores.

    References:
        - Hyatt, D., Chen, G.-L., LoCascio, P. F., Land, M. L., Larimer, F. W., & Hauser, L. J.
          (2010). Prodigal: prokaryotic gene recognition and translation initiation site
          identification. *BMC Bioinformatics*, 11, 119.

    Examples:
        Run metagenomic gene calling and stream directly into protein translation:

        ```python
        from baclib.seq.gene import GeneFinder
        from baclib.seq.models import Seqs
        from baclib.seq.orf import Translator

        cds_body = b"GCTGAACTGAAAGGTATCCGCGATACCGTTCTGGCGAAAGCG" * 8
        contigs = Seqs.from_parts([b"c1"], [b"TTTTAGGAGGTTACATTATG" + cds_body + b"TAATTTT"])
        pipe = GeneFinder(meta=True, closed=True) | Translator(to_stop=True, init_met=True)
        prots = pipe(contigs)
        assert len(prots) == 1 and len(prots[0]) == 113
        ```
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
        r"""Validate gene-calling configuration bounds.

        Raises:
            ValueError: If `translation_table` is unsupported, lengths or overlaps are out of
                bounds, or `start_weight <= 0`.
        """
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

    @property
    def is_streamable(self) -> bool:
        r"""Whether the finder can stream chunks (`True` when `meta=True`; single-genome training requires the full batch)."""
        return bool(self.meta)

    def train(
        self,
        seqs: Seqs[Any],
        *,
        circular: bool | Sequence[bool] | np.ndarray[Any, Any] = False,
    ) -> TrainingInfo:
        r"""Train an immutable single-genome [Prodigal](https://github.com/hyattpd/Prodigal) `TrainingInfo` model on `seqs`.

        Concatenates training contigs with 12 bp TTAATTAATTAA stop-in-all-frames linkers (up to
        32 Mbp, unwrapping circular replicons when flagged) and runs Prodigal's unsupervised dicodon
        and RBS/start-codon expectation pass. Requires at least `max(2500, self.min_train_length)` bp
        of input sequence (at least 20 kb is recommended for stable hexamer statistics).

        Args:
            seqs: Reference genome [`Seqs`][baclib.seq.models.Seqs] batch for unsupervised training.
            circular: Whether contigs are circular replicons (scalar or per-contig mask).

        Returns:
            Trained [`TrainingInfo`][baclib.seq.gene.TrainingInfo] snapshot ready for
            [`__call__`][baclib.seq.gene.GeneFinder.__call__] or `.save()`.

        Raises:
            RuntimeError: If called when `meta=True`.
            ValueError: If `circular` length mismatches `len(seqs)`, total sequence length falls
                below `max(2500, self.min_train_length)` bp, or training fails to converge.
        """
        if self.meta:
            raise RuntimeError("Cannot call GeneFinder.train() when meta=True.")
        circ_arr = OrfFinder._coerce_circular(circular, len(seqs))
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
            circular=circ_arr,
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

    def __call__(
        self,
        seqs: Seqs[Any],
        *,
        circular: bool | Sequence[bool] | np.ndarray[Any, Any] = False,
        meta: bool | None = None,
        training_info: TrainingInfo | None = None,
        prefix: bytes = b"cds",
    ) -> Genes:
        r"""Predict prokaryotic coding genes across `seqs` in parallel via [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) [Prodigal](https://github.com/hyattpd/Prodigal) dynamic programming.

        Runs in $O(\sum_i L_i / P)$ parallel time across [Rayon](https://github.com/rayon-rs/rayon)
        workers. In single-genome mode (`meta=False` and `training_info=None`), trains a
        genome-specific model across `seqs`, falling back to `meta=True` when
        `min_train_length > 0` and total input length is shorter than `min_train_length`. For
        circular replicons, origin-spanning genes are padded, scored across the junction, and
        returned with $0 \le \mathrm{start} < L < \mathrm{end}$ and contiguous unwrapped CDS bytes.

        Args:
            seqs: Input [`Seqs`][baclib.seq.models.Seqs] batch of bacterial or archaeal contigs.
            circular: Whether contigs are circular replicons (scalar or per-contig mask).
            meta: Per-call override for metagenomic mode (`None` uses `self.meta`).
            training_info: Pre-trained [`TrainingInfo`][baclib.seq.gene.TrainingInfo] profile
                (incompatible with `meta=True`).
            prefix: Byte prefix for generated gene IDs.

        Returns:
            Predicted [`Genes`][baclib.seq.gene.Genes] batch bound to the effective
            [`GeneticCode`][baclib.seq.alphabet.GeneticCode].

        Raises:
            ValueError: If `training_info` is passed while `meta=True`, if `circular` length
                mismatches `len(seqs)`, or if single-genome training fails to converge.
        """
        eff_meta = self.meta if meta is None else bool(meta)
        if training_info is not None and eff_meta:
            raise ValueError("Cannot provide training_info when running in metagenomic (meta=True) mode.")
        circ_arr = OrfFinder._coerce_circular(circular, len(seqs))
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
            circular=circ_arr,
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
