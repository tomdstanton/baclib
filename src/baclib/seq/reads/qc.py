r"""Fused SIMD read quality trimming and QC filtering (`ReadTrimmer`).

Provides [`ReadTrimmer`][baclib.seq.reads.qc.ReadTrimmer], a streamable
[`Tool[Reads, Reads]`][baclib.pipeline.Tool] engine executing fixed end crops, 2-color dark-cycle
poly-G stripping, ambiguous N trimming, Mott/sliding-window/tail quality cutting, and post-trim
QC filtering in a single parallel [Rust](https://www.rust-lang.org/) pass while maintaining
paired-end [`ReadInfo`][baclib.seq.reads.models.ReadInfo] integrity.

Examples:
    Trim low-quality 3' tails and 2-color poly-G artifacts while filtering poor fragments:

    ```python
    from baclib.seq.reads.models import Reads
    from baclib.seq.reads.qc import ReadTrimmer

    reads = Reads.from_parts(
        [b"r_clean", b"r_poly_g", b"r_poor"],
        [b"ACGTACGTACGT", b"ACGTACGTACGTGGGGGGGGGG", b"ACGTACGTACGT"],
        [b"IIIIIIIIIIII", b"IIIIIIIIIIIIIIIIIIIIII", b"############"],
        phred_offset=33,
    )
    trimmer = ReadTrimmer(mode="mott", trim_qual=20.0, poly_g_min_len=10, min_length=8)
    out = trimmer(reads)
    assert len(out) == 2
    assert bytes(out[0].seq) == b"ACGTACGTACGT"
    assert bytes(out[1].seq) == b"ACGTACGTACGT"
    ```
"""

from typing import ClassVar, Literal

import numpy as np

from baclib._native.reads import NativeReads
from baclib.pipeline import Tool
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import ReadInfo, Reads


class ReadTrimmer(Tool[Reads, Reads]):
    r"""Fused [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) read quality trimmer and QC filter.

    Performs per-read coordinate trimming and post-trim quality filtering in a single parallel
    [Rayon](https://github.com/rayon-rs/rayon)/SIMD pass while preserving paired-end
    [`ReadInfo`][baclib.seq.reads.models.ReadInfo] provenance (clearing `PAIR_TAG` on surviving
    orphans when `keep_orphans=True`, or dropping both mates of incomplete pairs when
    `keep_orphans=False`). When every read passes unchanged, returns the original
    [`Reads`][baclib.seq.reads.models.Reads] batch zero-copy without allocating new buffers.

    Per-read trimming stages execute in deterministic order:
        1. Fixed hard crops (`crop_front`, `crop_tail`, `max_crop_length`).
        2. 2-color dark-cycle 3' poly-G tail stripping (`poly_g_min_len > 0`).
        3. Leading and trailing ambiguous N stripping (`trim_n=True`).
        4. Quality coordinate trimming (`mode` using `"mott"`, `"window"`, `"tails"`, or `"none"`).
        5. Post-trim length (`min_length`, `max_length`), mean
           [Phred quality](https://en.wikipedia.org/wiki/Phred_quality_score) (`min_mean_qual`),
           expected error (`max_expected_errors`, evaluated via `error_model.phred_err_lut`), and
           internal N count (`max_n_count`) filtering.

    Attributes:
        mode: Quality trimming algorithm (`"mott"`, `"window"`, `"tails"`, or `"none"`).
        trim_qual: Phred quality cutoff for quality trimming (0.0 disables quality trimming).
        window_size: Sliding window width in base pairs for `mode="window"`.
        cut_front: Whether to trim the 5' end in `"window"` and `"tails"` modes.
        cut_tail: Whether to trim the 3' end in `"window"` and `"tails"` modes.
        crop_front: Fixed number of 5' bases removed before quality trimming.
        crop_tail: Fixed number of 3' bases removed before quality trimming.
        max_crop_length: Hard cap on read length after front/tail cropping (`None` disables).
        trim_n: If `True`, strip leading and trailing N bases prior to quality trimming.
        poly_g_min_len: Minimum 3' poly-G tail length (0 disables).
        min_length: Minimum surviving trimmed length in base pairs ($\ge 1$).
        max_length: Maximum surviving trimmed length (`None` disables).
        min_mean_qual: Minimum post-trim arithmetic mean Phred quality.
        max_expected_errors: Maximum post-trim expected error sum (`None` disables).
        max_n_count: Maximum internal N base count after trimming (`None` disables).
        keep_orphans: If `True`, a passing mate whose partner fails QC survives as an unpaired
            singleton with `PAIR_TAG` cleared; if `False`, both mates are dropped.
        error_model: [`ErrorModel`][baclib.seq.reads.error.ErrorModel] supplying the Phred-to-error
            lookup table (`phred_err_lut`) used for Mott trimming and `max_expected_errors`.
    """

    type Mode = Literal["mott", "window", "tails", "none"]
    _MODE_CODES: ClassVar[dict[str, int]] = {"none": 0, "mott": 1, "window": 2, "tails": 3}
    streamable: ClassVar[bool] = True

    mode: ReadTrimmer.Mode = "mott"
    trim_qual: float = 20.0
    window_size: int = 4
    cut_front: bool = True
    cut_tail: bool = True
    crop_front: int = 0
    crop_tail: int = 0
    max_crop_length: int | None = None
    trim_n: bool = True
    poly_g_min_len: int = 0
    min_length: int = 1
    max_length: int | None = None
    min_mean_qual: float = 0.0
    max_expected_errors: float | None = None
    max_n_count: int | None = None
    keep_orphans: bool = True
    error_model: ErrorModel = ErrorModel.PHRED

    def __post_init__(self) -> None:
        if self.mode not in self._MODE_CODES:
            raise ValueError(f"Unsupported ReadTrimmer mode={self.mode!r}; expected one of {tuple(self._MODE_CODES)}.")
        if float(self.trim_qual) < 0.0 or not np.isfinite(float(self.trim_qual)):
            raise ValueError(f"ReadTrimmer trim_qual must be finite and >= 0.0, got {self.trim_qual}.")
        if int(self.window_size) < 1:
            raise ValueError(f"ReadTrimmer window_size must be >= 1, got {self.window_size}.")
        if int(self.crop_front) < 0 or int(self.crop_tail) < 0:
            raise ValueError("ReadTrimmer crop_front and crop_tail must be >= 0.")
        if self.max_crop_length is not None and int(self.max_crop_length) < 1:
            raise ValueError(f"ReadTrimmer max_crop_length must be >= 1, got {self.max_crop_length}.")
        if int(self.poly_g_min_len) < 0:
            raise ValueError(f"ReadTrimmer poly_g_min_len must be >= 0, got {self.poly_g_min_len}.")
        if int(self.min_length) < 1:
            raise ValueError(f"ReadTrimmer min_length must be >= 1, got {self.min_length}.")
        if self.max_length is not None and int(self.max_length) < int(self.min_length):
            raise ValueError(f"ReadTrimmer max_length ({self.max_length}) must be >= min_length ({self.min_length}).")
        if float(self.min_mean_qual) < 0.0 or not np.isfinite(float(self.min_mean_qual)):
            raise ValueError(f"ReadTrimmer min_mean_qual must be finite and >= 0.0, got {self.min_mean_qual}.")
        if self.max_expected_errors is not None and (
            float(self.max_expected_errors) < 0.0 or not np.isfinite(float(self.max_expected_errors))
        ):
            raise ValueError(
                f"ReadTrimmer max_expected_errors must be finite and >= 0.0, got {self.max_expected_errors}."
            )
        if self.max_n_count is not None and int(self.max_n_count) < 0:
            raise ValueError(f"ReadTrimmer max_n_count must be >= 0, got {self.max_n_count}.")
        if not isinstance(self.error_model, ErrorModel):
            raise TypeError(f"ReadTrimmer error_model must be an ErrorModel, got {type(self.error_model).__name__}.")
        super().__post_init__()

    def __call__(self, reads: Reads, /) -> Reads:
        r"""Trim and filter `reads` in a single parallel [Rust](https://www.rust-lang.org/) pass.

        Args:
            reads: Input quality-scored [`Reads`][baclib.seq.reads.models.Reads] batch.

        Returns:
            Trimmed and QC-filtered [`Reads`][baclib.seq.reads.models.Reads] batch preserving
            `run_names` and synchronized `ReadInfo` pairing metadata (returning `reads` zero-copy
            when every read passes unmodified).
        """
        if len(reads) == 0:
            return reads
        status, n_kept, kept_idx, out_seqs, out_quals, out_offs, out_lens = NativeReads.reads_trim(
            reads,
            self.error_model.phred_err_lut,
            mode_code=self._MODE_CODES[self.mode],
            trim_qual=float(self.trim_qual),
            window_size=int(self.window_size),
            cut_front=bool(self.cut_front),
            cut_tail=bool(self.cut_tail),
            crop_front=int(self.crop_front),
            crop_tail=int(self.crop_tail),
            max_crop_length=0 if self.max_crop_length is None else int(self.max_crop_length),
            trim_n=bool(self.trim_n),
            poly_g_min_len=int(self.poly_g_min_len),
            min_length=int(self.min_length),
            max_length=0 if self.max_length is None else int(self.max_length),
            min_mean_qual=float(self.min_mean_qual),
            max_ee=-1.0 if self.max_expected_errors is None else float(self.max_expected_errors),
            max_n_count=-1 if self.max_n_count is None else int(self.max_n_count),
            keep_orphans=bool(self.keep_orphans),
        )
        if status == 1:
            return reads
        if n_kept == 0:
            return reads._empty_preserving_shared()
        out_ids = reads.ids[kept_idx]
        out_infos = ReadInfo.clear_orphaned_pair_tags(reads.infos, kept_idx)
        return Reads(
            ids=out_ids,
            seqs=out_seqs,
            offsets=out_offs,
            lengths=out_lens,
            quals=out_quals,
            infos=out_infos,
            run_names=reads.run_names,
        )
