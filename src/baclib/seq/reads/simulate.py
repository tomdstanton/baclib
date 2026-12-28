r"""Deterministic Rayon-parallel short-read, paired-end, and long-read simulator (`ReadSimulator`).

Generates realistic [`Reads`][baclib.seq.reads.models.Reads] batches directly from linear
[`Seqs`][baclib.seq.models.Seqs], circular/linear
[`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs], or GFA
[`Assemblies`][baclib.seq.assembly.Assemblies] replicons using any
[`ErrorModel`][baclib.seq.reads.error.ErrorModel]. Supports circular origin wrap-around for
bacterial chromosomes and plasmids, per-replicon copy-number `weights`, paired-end insert
distributions, Gamma and log-normal long-read length distributions, Markov quality/stall regimes,
chimeras, junk reads, 5'/3' adapters (including short-read insert read-through), and exact
ground-truth [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] emission via
[`with_truth`][baclib.seq.reads.simulate.ReadSimulator.with_truth].

Examples:
    Simulate paired-end Illumina reads and unpaired ONT long reads from a synthetic 5 kb circular
    plasmid:

    ```python
    from baclib.seq.annotated import AnnotatedSeqs
    from baclib.seq.models import Seqs
    from baclib.seq.reads.error import ErrorModel
    from baclib.seq.reads.models import ReadChemistry
    from baclib.seq.reads.simulate import ReadSimulator

    plasmid = AnnotatedSeqs.from_parts(Seqs.random(n_seqs=1, length=5000, rng=7), circular=True)
    pe = ReadSimulator(error_model=ErrorModel.ILLUMINA, coverage=10.0, seed=11)(plasmid)
    assert pe.n_pairs > 0 and pe[0].info.chemistry is ReadChemistry.ILLUMINA

    ont = ReadSimulator(error_model=ErrorModel.ONT, coverage=5.0, read_length=1200, length_std=300.0, seed=11)(plasmid)
    assert ont.n_pairs == 0 and ont[0].info.is_long and ont[0].info.chemistry is ReadChemistry.ONT
    ```
"""

import math
from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import numpy as np

from baclib._native.reads import NativeReads
from baclib.interval import Intervals, Strand
from baclib.pipeline import Tool
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.pairwise import PairwiseAlignments
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.assembly import Assemblies
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import PairOrientation, ReadChemistry, Reads
from baclib.types import Types


class ReadSimulator(Tool[Seqs | AnnotatedSeqs | Assemblies, Reads]):
    r"""Deterministic [Rayon](https://github.com/rayon-rs/rayon)-parallel sequencing read simulator.

    Accepts plain [`Seqs`][baclib.seq.models.Seqs], circularity-annotated
    [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs], or GFA
    [`Assemblies`][baclib.seq.assembly.Assemblies] (automatically inheriting circular replicon
    flags and contig depths as copy-number weights). When `orientation`, `read_length`, or
    `length_std` are omitted (`None`), adapts defaults automatically from `error_model.chemistry`
    (inward paired `FR` 150 bp reads with Normal $350 \pm 50$ bp inserts for short-read models;
    unpaired Gamma $10\,000 \pm 6\,000$ bp reads for long-read models).

    Attributes:
        error_model: [`ErrorModel`][baclib.seq.reads.error.ErrorModel] governing Markov quality and
            stall regimes, substitution spectrum, indel rates, homopolymer stutter, and positional
            Phred profiles.
        coverage: Target mean sequencing depth per template (used when `n_fragments is None`).
        n_fragments: Exact total number of fragments (pairs when paired, reads when unpaired) to
            sample across templates; overrides `coverage` when provided.
        read_length: Mean read length in bp (`None` defaults to 150 for short-read models and
            10,000 for long-read models).
        length_std: Read-length standard deviation in bp (`None` defaults to 0.0 for short-read
            models and 6,000.0 for long-read models).
        length_dist: Long-read length distribution family (`"gamma"` or `"lognormal"`).
        orientation: Mate pairing orientation (`None` defaults to `PairOrientation.NONE` for
            long-read models and `PairOrientation.FR` for short-read models).
        insert_mean: Mean paired fragment insert length in bp (used when paired).
        insert_std: Paired fragment insert-length standard deviation in bp (used when paired).
        min_length: Minimum allowed simulated read/insert length in bp ($\ge 1$).
        max_length: Maximum allowed simulated read/insert length in bp ($\ge \text{min\_length}$).
        chimera_rate: Fraction of fragments ligated from two independently sampled template
            segments in $[0.0, 1.0)$.
        junk_rate: Fraction of fragments emitted as untemplated random low-quality sequences in
            $[0.0, 1.0)$.
        adapters: Optional `(adapter_5p, adapter_3p)` sequences flanking unpaired/long molecules
            and providing 3' adapter read-through on paired short reads when `insert_len < read_length`.
        chemistry: Explicit [`ReadChemistry`][baclib.seq.reads.models.ReadChemistry] stamped onto
            output `ReadInfo` words (`None` uses `error_model.chemistry`).
        is_long: Explicit `ReadInfo.IS_LONG` override (`None` uses `eff_chemistry.is_long_default`).
        seed: 64-bit deterministic PRNG seed (independent per fragment via `SplitMix64`, guaranteeing
            identical output across thread counts).
    """

    streamable: ClassVar[bool] = False

    error_model: ErrorModel = ErrorModel.ILLUMINA
    coverage: float | None = 30.0
    n_fragments: int | None = None
    read_length: int | None = None
    length_std: float | None = None
    length_dist: Literal["gamma", "lognormal"] = "gamma"
    orientation: PairOrientation | None = None
    insert_mean: float = 350.0
    insert_std: float = 50.0
    min_length: int = 30
    max_length: int = 200_000
    chimera_rate: float = 0.0
    junk_rate: float = 0.0
    adapters: tuple[bytes | str, bytes | str] | None = None
    chemistry: ReadChemistry | None = None
    is_long: bool | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.error_model, ErrorModel):
            raise TypeError(f"ReadSimulator error_model must be an ErrorModel, got {type(self.error_model).__name__}.")
        if self.n_fragments is None and self.coverage is None:
            raise ValueError("ReadSimulator requires either coverage or n_fragments to be set.")
        if self.coverage is not None and (not math.isfinite(float(self.coverage)) or float(self.coverage) <= 0.0):
            raise ValueError(f"ReadSimulator coverage must be finite and > 0.0, got {self.coverage}.")
        if self.n_fragments is not None and int(self.n_fragments) < 0:
            raise ValueError(f"ReadSimulator n_fragments must be >= 0, got {self.n_fragments}.")
        if self.read_length is not None and int(self.read_length) < 1:
            raise ValueError(f"ReadSimulator read_length must be >= 1, got {self.read_length}.")
        if self.length_std is not None and (not math.isfinite(float(self.length_std)) or float(self.length_std) < 0.0):
            raise ValueError(f"ReadSimulator length_std must be finite and >= 0.0, got {self.length_std}.")
        if self.length_dist not in ("gamma", "lognormal"):
            raise ValueError(f"ReadSimulator length_dist must be 'gamma' or 'lognormal', got {self.length_dist!r}.")
        if not math.isfinite(float(self.insert_mean)) or float(self.insert_mean) < 1.0:
            raise ValueError(f"ReadSimulator insert_mean must be finite and >= 1.0, got {self.insert_mean}.")
        if not math.isfinite(float(self.insert_std)) or float(self.insert_std) < 0.0:
            raise ValueError(f"ReadSimulator insert_std must be finite and >= 0.0, got {self.insert_std}.")
        if int(self.min_length) < 1:
            raise ValueError(f"ReadSimulator min_length must be >= 1, got {self.min_length}.")
        if int(self.max_length) < int(self.min_length):
            raise ValueError(f"ReadSimulator max_length ({self.max_length}) must be >= min_length ({self.min_length}).")
        for rname, rval in (("chimera_rate", self.chimera_rate), ("junk_rate", self.junk_rate)):
            if not (math.isfinite(float(rval)) and 0.0 <= float(rval) < 1.0):
                raise ValueError(f"ReadSimulator {rname} must be finite and in [0.0, 1.0), got {rval}.")
        if self.adapters is not None:
            if not (isinstance(self.adapters, tuple) and len(self.adapters) == 2):
                raise ValueError("ReadSimulator adapters must be None or a 2-tuple (adapter_5p, adapter_3p).")
            ad5, ad3 = self.adapters
            if not isinstance(ad5, (bytes, str)) or not isinstance(ad3, (bytes, str)):
                raise TypeError("ReadSimulator adapters elements must be bytes or str.")
            object.__setattr__(
                self,
                "adapters",
                (
                    ad5.encode("ascii") if isinstance(ad5, str) else bytes(ad5),
                    ad3.encode("ascii") if isinstance(ad3, str) else bytes(ad3),
                ),
            )
        super().__post_init__()

    def _run(
        self,
        templates: Seqs[Any] | AnnotatedSeqs | Assemblies,
        *,
        weights: Types.Float64Array | Sequence[float] | None,
        circular: bool | Types.BoolArray | Sequence[bool] | None,
        run_name: bytes | str | None,
        want_truth: bool,
    ) -> tuple[Reads, PairwiseAlignments | None]:
        rn = Reads.coerce_run_names(run_name)
        default_w: Types.Float64Array | None = None
        if isinstance(templates, Assemblies):
            seqs: Seqs[Any] = templates.active_contigs
            default_circ: Types.BoolArray | None = templates.is_circular_nodes
            if len(templates.node_offsets) > 1:
                n_s, n_e = int(templates.node_offsets[0]), int(templates.node_offsets[-1])
                default_w = templates.depths[n_s:n_e].astype(np.float64)
        elif isinstance(templates, AnnotatedSeqs):
            seqs = templates.seqs
            default_circ = templates.circular
        else:
            seqs = templates
            default_circ = None

        n_tpls = len(seqs)
        if n_tpls == 0:
            return Reads.empty().replace(run_names=rn), (PairwiseAlignments.empty() if want_truth else None)

        if circular is None:
            circ_bool = (
                np.ascontiguousarray(default_circ, dtype=np.bool_)
                if default_circ is not None
                else np.zeros(n_tpls, dtype=np.bool_)
            )
        elif isinstance(circular, (bool, np.bool_)):
            circ_bool = np.full(n_tpls, bool(circular), dtype=np.bool_)
        else:
            circ_arr = np.asarray(circular, dtype=np.bool_).ravel()
            if len(circ_arr) != n_tpls:
                raise ValueError(f"circular length ({len(circ_arr)}) must match templates length ({n_tpls}).")
            circ_bool = np.ascontiguousarray(circ_arr, dtype=np.bool_)

        if weights is None:
            w_arr = np.ones(n_tpls, dtype=np.float64) if default_w is None else default_w
        else:
            w_arr = np.asarray(weights, dtype=np.float64).ravel()
            if len(w_arr) != n_tpls:
                raise ValueError(f"weights length ({len(w_arr)}) must match templates length ({n_tpls}).")
            if not bool(np.all(np.isfinite(w_arr))) or bool(np.any(w_arr < 0.0)):
                raise ValueError("weights must be finite and non-negative.")

        eff_chem = self.error_model.chemistry if self.chemistry is None else ReadChemistry(self.chemistry)
        eff_long = eff_chem.is_long_default if self.is_long is None else bool(self.is_long)
        eff_orient = (
            (PairOrientation.NONE if eff_long else PairOrientation.FR)
            if self.orientation is None
            else PairOrientation(self.orientation)
        )
        eff_rlen = (10_000.0 if eff_long else 150.0) if self.read_length is None else float(self.read_length)
        eff_rstd = (6_000.0 if eff_long else 0.0) if self.length_std is None else float(self.length_std)
        eff_min = (
            min(int(self.min_length), max(1, int(round(eff_rlen))))
            if self.read_length is not None
            else int(self.min_length)
        )

        lens = seqs.lengths.astype(np.float64)
        eligible = (lens > 0.0) & (circ_bool | (lens >= float(eff_min)))
        eff_w = np.where(eligible, w_arr, 0.0)
        mass = eff_w * lens
        tot_mass = float(mass.sum())
        if tot_mass <= 0.0:
            return Reads.empty().replace(run_names=rn), (PairwiseAlignments.empty() if want_truth else None)
        tpl_cdf = np.cumsum(mass / tot_mass, dtype=np.float64)
        tpl_cdf[-1] = 1.0

        rng = np.random.default_rng(int(self.seed) & 0xFFFFFFFFFFFFFFFF)
        if self.n_fragments is not None:
            n_req = int(self.n_fragments)
            if n_req == 0:
                return Reads.empty().replace(run_names=rn), (PairwiseAlignments.empty() if want_truth else None)
            counts = rng.multinomial(n_req, mass / tot_mass).astype(np.uint64)
        else:
            assert self.coverage is not None
            bp_per_frag = (2.0 * eff_rlen) if eff_orient != PairOrientation.NONE else eff_rlen
            expected = (float(self.coverage) * mass) / max(bp_per_frag, 1.0)
            base_c = np.floor(expected)
            extra = (rng.random(n_tpls) < (expected - base_c)).astype(np.float64)
            counts = (base_c + extra).astype(np.uint64)

        frag_offsets = np.empty(n_tpls + 1, dtype=np.uint64)
        frag_offsets[0] = 0
        np.cumsum(counts, dtype=np.uint64, out=frag_offsets[1:])
        if int(frag_offsets[-1]) == 0:
            return Reads.empty().replace(run_names=rn), (PairwiseAlignments.empty() if want_truth else None)

        if self.adapters is None:
            ad5, ad3 = b"", b""
        else:
            raw5, raw3 = self.adapters
            ad5 = raw5.encode("ascii") if isinstance(raw5, str) else bytes(raw5)
            ad3 = raw3.encode("ascii") if isinstance(raw3, str) else bytes(raw3)
        ids, out_seqs, out_quals, out_offs, out_lens, out_infos, raw_truth = NativeReads.reads_simulate(
            seqs,
            circ_bool.astype(np.uint8),
            frag_offsets,
            self.error_model,
            seed=int(self.seed),
            length_mean=eff_rlen,
            length_std=eff_rstd,
            insert_mean=float(self.insert_mean),
            insert_std=float(self.insert_std),
            min_length=eff_min,
            max_length=int(self.max_length),
            chemistry=int(eff_chem),
            orientation=int(eff_orient),
            is_long=eff_long,
            run_id=0,
            chimera_rate=float(self.chimera_rate),
            junk_rate=float(self.junk_rate),
            adapter_5p=ad5,
            adapter_3p=ad3,
            tpl_cdf=tpl_cdf,
            length_dist=0 if self.length_dist == "gamma" else 1,
            want_truth=want_truth,
        )
        reads = Reads(
            ids=ids,
            seqs=out_seqs,
            offsets=out_offs,
            lengths=out_lens,
            quals=out_quals,
            infos=out_infos,
            run_names=rn,
        )
        if not want_truth or raw_truth is None:
            return reads, None
        rows, cops, clens = raw_truth
        n_alns = len(rows)
        if n_alns == 0:
            return reads, PairwiseAlignments.empty()
        am, ax, ag = (
            np.ascontiguousarray(rows[:, 2]),
            np.ascontiguousarray(rows[:, 3]),
            np.ascontiguousarray(rows[:, 4]),
        )
        scores = (am * 2 - ax * 4 - ag * 2).astype(np.int32)
        truth = PairwiseAlignments(
            query_indices=np.ascontiguousarray(rows[:, 0], dtype=np.uint32),
            target_indices=np.ascontiguousarray(rows[:, 1], dtype=np.uint32),
            scores=scores,
            matches=am,
            mismatches=ax,
            gaps=ag,
            mapq=np.full(n_alns, 60, dtype=np.uint8),
            query_intervals=Intervals(
                np.ascontiguousarray(rows[:, 5]),
                np.ascontiguousarray(rows[:, 6]),
                np.ascontiguousarray(rows[:, 7], dtype=np.int8),
            ),
            target_intervals=Intervals(
                np.ascontiguousarray(rows[:, 8]),
                np.ascontiguousarray(rows[:, 9]),
                np.full(n_alns, int(Strand.FORWARD), dtype=np.int8),
            ),
            cigars=Cigars(ops=cops, offsets=Cigars.lengths_to_offsets(clens), lengths=clens),
        )
        return reads, truth

    def __call__(
        self,
        templates: Seqs[Any] | AnnotatedSeqs | Assemblies,
        /,
        *,
        weights: Types.Float64Array | Sequence[float] | None = None,
        circular: bool | Types.BoolArray | Sequence[bool] | None = None,
        run_name: bytes | str | None = None,
    ) -> Reads:
        r"""Simulate sequencing reads from `templates` under `self.error_model`.

        Args:
            templates: Reference [`Seqs`][baclib.seq.models.Seqs],
                [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs], or
                [`Assemblies`][baclib.seq.assembly.Assemblies] replicons (circular replicons wrap
                seamlessly across coordinate 0; `Assemblies` automatically forwards circular flags
                and contig depths when `circular`/`weights` are omitted).
            weights: Optional non-negative per-template abundance or plasmid copy-number weights
                aligned with `templates`.
            circular: Optional scalar boolean or per-template boolean mask overriding replicon
                circularity (`None` uses `templates.circular` / `templates.is_circular_nodes`, else
                `False`).
            run_name: Optional run label stored in `Reads.run_names`.

        Returns:
            Deterministic [`Reads`][baclib.seq.reads.models.Reads] batch carrying simulated
            sequences, Phred qualities, and synchronized `ReadInfo` metadata.

        Raises:
            ValueError: If `weights` or `circular` has mismatched length or invalid values.
        """
        return self._run(templates, weights=weights, circular=circular, run_name=run_name, want_truth=False)[0]

    def with_truth(
        self,
        templates: Seqs[Any] | AnnotatedSeqs | Assemblies,
        /,
        *,
        weights: Types.Float64Array | Sequence[float] | None = None,
        circular: bool | Types.BoolArray | Sequence[bool] | None = None,
        run_name: bytes | str | None = None,
    ) -> tuple[Reads, PairwiseAlignments]:
        r"""Simulate reads alongside exact ground-truth [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments].

        Produces the exact same [`Reads`][baclib.seq.reads.models.Reads] batch as `__call__` plus a
        PAF/pileup/variant-compatible ground-truth alignment table with split rows for circular
        origin wraps and chimeras, `[q_start, q_end)` excluding 5'/3' adapters, and zero rows for
        unmappable junk reads.

        Args:
            templates: Reference `Seqs`, `AnnotatedSeqs`, or `Assemblies` replicons.
            weights: Optional per-template abundance or plasmid copy-number weights.
            circular: Optional replicon circularity override.
            run_name: Optional run label stored in `Reads.run_names`.

        Returns:
            Tuple `(reads, truth_alignments)`.
        """
        reads, truth = self._run(templates, weights=weights, circular=circular, run_name=run_name, want_truth=True)
        assert truth is not None
        return reads, truth
