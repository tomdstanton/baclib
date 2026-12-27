r"""Deterministic Rayon-parallel short-read, paired-end, and long-read simulator (`ReadSimulator`).

Generates realistic [`Reads`][baclib.seq.reads.models.Reads] batches directly from linear
[`Seqs`][baclib.seq.models.Seqs] or circular/linear
[`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] replicons using any
[`ErrorModel`][baclib.seq.reads.error.ErrorModel]. Supports circular origin wrap-around for
bacterial chromosomes and plasmids, per-replicon abundance or copy-number `weights`, paired-end
insert-size distributions, log-normal long-read length distributions, 5'-to-3' positional
[Phred](https://en.wikipedia.org/wiki/Phred_quality_score) quality profiles, base-specific
substitution spectra, and homopolymer stutter indels.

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
from typing import Any, ClassVar

import numpy as np

from baclib._native.reads import NativeReads
from baclib.pipeline import Tool
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import PairOrientation, ReadChemistry, Reads
from baclib.types import Types


class ReadSimulator(Tool[Seqs | AnnotatedSeqs, Reads]):
    r"""Deterministic [Rayon](https://github.com/rayon-rs/rayon)-parallel sequencing read simulator.

    Accepts either plain [`Seqs`][baclib.seq.models.Seqs] or circularity-annotated
    [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] templates. When `orientation`,
    `read_length`, or `length_std` are omitted (`None`), adapts defaults automatically from
    `error_model.chemistry` (inward paired `FR` 150 bp reads with Normal $350 \pm 50$ bp inserts for
    short-read models; unpaired log-normal $10\,000 \pm 6\,000$ bp reads for long-read models).

    Attributes:
        error_model: [`ErrorModel`][baclib.seq.reads.error.ErrorModel] governing substitution
            spectrum, indel rates, homopolymer stutter, and positional Phred quality generation.
        coverage: Target mean sequencing depth per template (used when `n_fragments is None`).
        n_fragments: Exact total number of fragments (pairs when paired, reads when unpaired) to
            sample across templates; overrides `coverage` when provided.
        read_length: Mean read length in bp (`None` defaults to 150 for short-read models and
            10,000 for long-read models).
        length_std: Read-length standard deviation in bp (`None` defaults to 0.0 for short-read
            models and 6,000.0 log-normal std for long-read models).
        orientation: Mate pairing orientation (`None` defaults to `PairOrientation.NONE` for
            long-read models and `PairOrientation.FR` for short-read models).
        insert_mean: Mean paired fragment insert length in bp (used when paired).
        insert_std: Paired fragment insert-length standard deviation in bp (used when paired).
        min_length: Minimum allowed simulated read/insert length in bp ($\ge 1$).
        max_length: Maximum allowed simulated read/insert length in bp ($\ge \text{min\_length}$).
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
    orientation: PairOrientation | None = None
    insert_mean: float = 350.0
    insert_std: float = 50.0
    min_length: int = 30
    max_length: int = 200_000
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
        if not math.isfinite(float(self.insert_mean)) or float(self.insert_mean) < 1.0:
            raise ValueError(f"ReadSimulator insert_mean must be finite and >= 1.0, got {self.insert_mean}.")
        if not math.isfinite(float(self.insert_std)) or float(self.insert_std) < 0.0:
            raise ValueError(f"ReadSimulator insert_std must be finite and >= 0.0, got {self.insert_std}.")
        if int(self.min_length) < 1:
            raise ValueError(f"ReadSimulator min_length must be >= 1, got {self.min_length}.")
        if int(self.max_length) < int(self.min_length):
            raise ValueError(f"ReadSimulator max_length ({self.max_length}) must be >= min_length ({self.min_length}).")
        super().__post_init__()

    def __call__(
        self,
        templates: Seqs[Any] | AnnotatedSeqs,
        /,
        *,
        weights: Types.Float64Array | Sequence[float] | None = None,
        circular: bool | Types.BoolArray | Sequence[bool] | None = None,
        run_name: bytes | str | None = None,
    ) -> Reads:
        r"""Simulate sequencing reads from `templates` under `self.error_model`.

        Args:
            templates: Reference [`Seqs`][baclib.seq.models.Seqs] or
                [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] replicons (circular replicons
                wrap seamlessly across coordinate 0).
            weights: Optional non-negative per-template abundance or plasmid copy-number weights
                aligned with `templates`. In `coverage` mode, multiplies target depth per replicon;
                in `n_fragments` mode, scales length-weighted fragment sampling probabilities.
            circular: Optional scalar boolean or per-template boolean mask overriding replicon
                circularity (`None` uses `templates.circular` for `AnnotatedSeqs`, else `False`).
            run_name: Optional run label stored in `Reads.run_names`.

        Returns:
            Deterministic [`Reads`][baclib.seq.reads.models.Reads] batch carrying simulated
            sequences, Phred qualities, and synchronized `ReadInfo` metadata.

        Raises:
            ValueError: If `weights` or `circular` has mismatched length or invalid values.
        """
        rn = Reads.coerce_run_names(run_name)
        if isinstance(templates, AnnotatedSeqs):
            seqs: Seqs[Any] = templates.seqs
            default_circ = templates.circular
        else:
            seqs = templates
            default_circ = None

        n_tpls = len(seqs)
        if n_tpls == 0:
            return Reads.empty().replace(run_names=rn)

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
            w_arr = np.ones(n_tpls, dtype=np.float64)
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

        rng = np.random.default_rng(int(self.seed) & 0xFFFFFFFFFFFFFFFF)
        if self.n_fragments is not None:
            n_req = int(self.n_fragments)
            mass = eff_w * lens
            tot_mass = float(mass.sum())
            if n_req == 0 or tot_mass <= 0.0:
                return Reads.empty().replace(run_names=rn)
            counts = rng.multinomial(n_req, mass / tot_mass).astype(np.uint64)
        else:
            assert self.coverage is not None
            bp_per_frag = (2.0 * eff_rlen) if eff_orient != PairOrientation.NONE else eff_rlen
            expected = (float(self.coverage) * eff_w * lens) / max(bp_per_frag, 1.0)
            base_c = np.floor(expected)
            frac = expected - base_c
            extra = (rng.random(n_tpls) < frac).astype(np.float64)
            counts = (base_c + extra).astype(np.uint64)

        frag_offsets = np.empty(n_tpls + 1, dtype=np.uint64)
        frag_offsets[0] = 0
        np.cumsum(counts, dtype=np.uint64, out=frag_offsets[1:])
        if int(frag_offsets[-1]) == 0:
            return Reads.empty().replace(run_names=rn)

        ids, out_seqs, out_quals, out_offs, out_lens, out_infos = NativeReads.reads_simulate(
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
        )
        return Reads(
            ids=ids,
            seqs=out_seqs,
            offsets=out_offs,
            lengths=out_lens,
            quals=out_quals,
            infos=out_infos,
            run_names=rn,
        )
