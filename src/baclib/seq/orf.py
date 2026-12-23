r"""Exact 6-frame open reading frame containers, circular-aware scanner, and streamable translator.

This module pairs compact Structure-of-Arrays (SoA) ORF containers ([`Orf`][baclib.seq.orf.Orf],
[`Orfs`][baclib.seq.orf.Orfs]) with two composable [`Tool`][baclib.pipeline.Tool] engines:
[`OrfFinder`][baclib.seq.orf.OrfFinder] for deterministic 6-frame Rust SIMD scanning and
[`Translator`][baclib.seq.orf.Translator] for streamable 1-to-1 protein translation.

In microbial genomics, intronless bacterial and archaeal replicons pack coding sequences at ~85–90%
density across both strands, rely on alternative initiator codons (`ATG`, `GTG`, `TTG` under NCBI
Translation Table 11), and frequently carry circular chromosomes and plasmids where origin-proximal
genes (such as `dnaA` or plasmid `repA`) cross the linearized assembly breakpoint (`oriC`). Setting
`circular=True` on [`OrfFinder`][baclib.seq.orf.OrfFinder] scans seamlessly across the wrap-around
junction in $O(\sum_i L_i / P)$ parallel time, emitting 0-based half-open intervals `[start, end)`
with `end > contig_length` alongside contiguous, already-unwrapped 5'$\to$3' CDS sequences.

Examples:
    Scan a circular bacterial plasmid for an origin-spanning ORF and chain directly into `Translator`:

    ```python
    from baclib.seq.models import Seqs
    from baclib.seq.orf import OrfFinder, Translator

    # 36 bp circular plasmid where an ATG...TAA ORF wraps across the 36 -> 0 boundary
    body = b"GCTGCTGCTGCTGCTGCT" + b"TAA" + b"CCCCCC" + b"ATGGCTGCT"
    plasmid = Seqs.from_parts([b"p01"], [body])
    orfs = OrfFinder(min_length=24, include_partial=False)(plasmid, circular=True)
    assert len(orfs) == 1
    assert int(orfs.intervals.ends[0]) > len(body)  # spans origin breakpoint
    assert bytes(Translator(to_stop=True, init_met=True)(orfs)[0].seq) == b"MAAAAAAAA"

    # Linear contigs compose directly via the | pipeline operator
    linear = Seqs.from_parts([b"c1"], [b"CCGTGGCTGCTGCTGCTTAACC"])
    pipe = OrfFinder(min_length=15, include_partial=False) | Translator(to_stop=True, init_met=True)
    assert bytes(pipe(linear)[0].seq) == b"MAAAA"
    ```
"""

from collections.abc import Iterable, Sequence
from dataclasses import field, replace
from typing import Any, ClassVar, Self

import numpy as np

from baclib._native.loader import Native
from baclib._native.orf import NativeOrf
from baclib.interval import Interval, Intervals, LocusBase
from baclib.pipeline import Tool
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.genome import Genomes
from baclib.seq.models import FeatureKey, Features, Qualifiers, Seq, Seqs
from baclib.struct import Batch, Column, View
from baclib.types import Types


class Orf[B: Orfs[Any] = Any](View[B]):
    r"""Immutable zero-copy cursor over a single open reading frame in an [`Orfs`][baclib.seq.orf.Orfs] batch.

    Exposes genomic coordinates (`interval`), oriented 5'$\to$3' CDS bytes (`seq`), parent sequence
    index (`contig_index`), and edge-truncation flags (`is_partial`, `partial_5p`, `partial_3p`).
    """

    __slots__ = ()
    _batch: B
    interval: Column[Interval] = Column("intervals")
    seq: Column[Seq] = Column("seqs")
    contig_index: Column[int] = Column("contig_indices", int)
    is_partial: Column[bool] = Column("is_partial", bool)
    partial_5p: Column[bool] = Column("partial_5p", bool)
    partial_3p: Column[bool] = Column("partial_3p", bool)

    def __init__(
        self,
        interval: Interval,
        seq: Seq,
        contig_index: int = 0,
        is_partial: bool = False,
        *,
        partial_5p: bool = False,
        partial_3p: bool = False,
    ) -> None:
        self._bind_row(
            intervals=interval.to_batch(),
            seqs=seq.to_batch(),
            contig_index=contig_index,
            is_partial=bool(is_partial or partial_5p or partial_3p),
            partial_5p=partial_5p,
            partial_3p=partial_3p,
        )

    def __len__(self) -> int:
        r"""Return the nucleotide span length `interval.end - interval.start` in base pairs."""
        return int(self._batch.intervals.ends[self._index] - self._batch.intervals.starts[self._index])


class Orfs[T: Orf[Any] = Orf](Batch[T], LocusBase):
    r"""Structure-of-Arrays (SoA) batch container for extracted 6-frame open reading frames.

    Stores 1-to-1 genomic coordinates (`intervals`), oriented 5'$\to$3' coding nucleotide sequences
    (`seqs`), parent contig indices (`contig_indices`), and 5'/3' edge-truncation masks, while
    carrying the associated [`GeneticCode`][baclib.seq.alphabet.GeneticCode] across slicing and
    concatenation. On circular replicons, origin-spanning ORFs encode their wrapped extent via
    0-based half-open intervals with `intervals.ends[i] > contig_length` while `seqs[i]` holds the
    contiguous unwrapped CDS sequence.

    Attributes:
        intervals: 1-to-1 [`Intervals`][baclib.interval.Intervals] batch of 0-based half-open
            coordinates and strands (`Strand.FORWARD` / `Strand.REVERSE`).
        seqs: 1-to-1 [`Seqs`][baclib.seq.models.Seqs] batch of oriented 5'$\to$3' CDS nucleotide bytes.
        contig_indices: 1D `uint32` array mapping each ORF to its 0-based parent contig index.
        is_partial: 1D boolean mask flagging ORFs truncated at either the 5' or 3' contig edge
            (`partial_5p | partial_3p`).
        partial_5p: 1D boolean mask flagging ORFs missing an upstream in-frame start codon at a contig edge.
        partial_3p: 1D boolean mask flagging ORFs missing a downstream in-frame stop codon at a contig edge.

    Examples:
        Translate bacterial ORFs with alternative `GTG` start-codon patching and export `CDS` features:

        ```python
        from baclib.seq.models import Seqs
        from baclib.seq.orf import OrfFinder

        contig = Seqs.from_parts([b"c1"], [b"CCGTGGCTGCTGCTGCTTAACC"])
        orfs = OrfFinder(min_length=15, include_partial=False)(contig)
        assert len(orfs) == 1
        assert bytes(orfs.translate(init_met=True)[0].seq) == b"MAAAA"
        assert bytes(orfs.translate(init_met=False)[0].seq) == b"VAAAA"
        feats = orfs.to_features(prefix=b"orf")
        assert len(feats) == 1 and feats[0].qualifiers.get(b"ID") == b"orf_00001"
        ```
    """

    _input_index_fields: ClassVar[tuple[str, ...]] = ("contig_indices",)
    _seq_index_field: ClassVar[str | None] = "contig_indices"

    intervals: Intervals = field(default_factory=Intervals.empty)
    seqs: Seqs = field(default_factory=Seqs.empty)
    contig_indices: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    is_partial: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    partial_5p: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    partial_3p: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    _genetic_code: GeneticCode = field(default=GeneticCode.BACTERIAL, init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        r"""Backfill omitted auxiliary columns and enforce `is_partial == (is_partial | partial_5p | partial_3p)`."""
        if (n := len(self.intervals)) > 0:
            if len(self.seqs) == 0:
                object.__setattr__(
                    self,
                    "seqs",
                    Seqs(
                        ids=np.zeros(n, dtype="S1"),
                        seqs=np.empty(0, dtype=np.uint8),
                        offsets=np.zeros(n, dtype=np.int32),
                        lengths=np.zeros(n, dtype=np.int32),
                    ),
                )
            if len(self.contig_indices) == 0:
                object.__setattr__(self, "contig_indices", np.zeros(n, dtype=np.uint32))
            if len(self.partial_5p) == 0:
                object.__setattr__(self, "partial_5p", np.zeros(n, dtype=np.bool_))
            if len(self.partial_3p) == 0:
                object.__setattr__(self, "partial_3p", np.zeros(n, dtype=np.bool_))
            if len(self.is_partial) == 0:
                object.__setattr__(self, "is_partial", self.partial_5p | self.partial_3p)
            elif bool(np.any(self.partial_5p)) or bool(np.any(self.partial_3p)):
                merged = self.is_partial | self.partial_5p | self.partial_3p
                if not np.array_equal(merged, self.is_partial):
                    object.__setattr__(self, "is_partial", merged)

    def _container_eq(self, other: object) -> bool:
        if not super()._container_eq(other):
            return False
        assert isinstance(other, Orfs)
        a_gc, b_gc = self._genetic_code, other._genetic_code
        return a_gc is b_gc or (np.array_equal(a_gc.codons, b_gc.codons) and np.array_equal(a_gc.starts, b_gc.starts))

    @property
    def genetic_code(self) -> GeneticCode:
        r"""[`GeneticCode`][baclib.seq.alphabet.GeneticCode] bound to this ORF batch (defaults to `GeneticCode.BACTERIAL`)."""
        return self._genetic_code

    def with_genetic_code(self, code: GeneticCode) -> Self:
        r"""Return a shallow copy of this batch bound to `code` without copying underlying arrays.

        Args:
            code: [`GeneticCode`][baclib.seq.alphabet.GeneticCode] to associate with this batch.

        Returns:
            Shallow copy of `self` bound to `code` (or `self` unchanged if `code is self.genetic_code`).
        """
        if code is self._genetic_code:
            return self
        out = replace(self)
        object.__setattr__(out, "_genetic_code", code)
        return out

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        return super()._get_slice(item).with_genetic_code(self._genetic_code)

    @classmethod
    def concat(cls, batches: Iterable[Self]) -> Self:
        r"""Concatenate multiple `Orfs` batches into one contiguous batch, preserving the first non-empty genetic code.

        Args:
            batches: Iterable of `Orfs` batches to concatenate.

        Returns:
            Concatenated `Orfs` batch inheriting `genetic_code` from the first non-empty input.
        """
        batches_list = [b for b in batches if len(b) > 0]
        out = super().concat(batches_list)
        return out.with_genetic_code(batches_list[0]._genetic_code) if batches_list else out

    def translate(
        self,
        code: GeneticCode | None = None,
        *,
        to_stop: bool = True,
        init_met: bool = True,
    ) -> Seqs:
        r"""Translate ORF nucleotide sequences into protein [`Seqs`][baclib.seq.models.Seqs] in parallel.

        When `init_met=True`, any 5'-complete ORF beginning with an alternative start codon in `code`
        (such as `GTG` or `TTG` under Table 11) has its N-terminal amino acid patched to `M` via
        [`GeneticCode.patch_initiator_met`][baclib.seq.alphabet.GeneticCode.patch_initiator_met],
        while 5'-partial ORFs (`partial_5p=True`) remain unpatched.

        Args:
            code: Optional [`GeneticCode`][baclib.seq.alphabet.GeneticCode] override. Defaults to
                `None` (uses `self.genetic_code`).
            to_stop: If `True`, terminate translation before the first stop codon (`*`). Defaults to `True`.
            init_met: If `True`, rewrite N-terminal residues of 5'-complete alternative initiator
                codons to `M`. Defaults to `True`.

        Returns:
            Translated protein [`Seqs`][baclib.seq.models.Seqs] batch aligned 1-to-1 with `self`.
        """
        eff_code = self._genetic_code if code is None else code
        prots = self.seqs.translate(code=eff_code, to_stop=to_stop)
        if not init_met:
            return prots
        return eff_code.patch_initiator_met(self.seqs, prots, self.partial_5p)

    def to_genomes(
        self,
        contigs: Seqs[Any] | None = None,
        *,
        names: Sequence[bytes] | Types.BytesArray | None = None,
        ids: Any | None = None,
        n_contigs: int | None = None,
        circular: bool | Sequence[bool] | np.ndarray[Any, Any] = False,
        contig_lengths: Sequence[int] | np.ndarray[Any, Any] | None = None,
        per_contig: bool = False,
        genome_offsets: Sequence[int] | np.ndarray[Any, Any] | None = None,
        expand_twins: bool = True,
    ) -> Genomes:
        r"""Compile `Orfs` directly into a CSR [`Genomes`][baclib.seq.genome.Genomes] synteny graph batch.

        Orders ORFs into directed genomic adjacency graphs suitable for bacterial pan-genome synteny,
        operon neighborhood queries, and gene-order comparison.

        Args:
            contigs: Optional source [`Seqs`][baclib.seq.models.Seqs] batch supplying default
                `contig_lengths`, `n_contigs`, and `names`.
            names: Optional contig/genome byte names. Defaults to `contigs.ids` when `contigs` is given.
            ids: Optional integer/byte gene family or locus IDs attached to each ORF node.
            n_contigs: Explicit contig count override when `contigs` is omitted.
            circular: Scalar boolean or per-contig boolean sequence flagging circular replicons so
                terminal genes link across the origin breakpoint. Defaults to `False`.
            contig_lengths: Optional per-contig lengths in base pairs. Defaults to `contigs.lengths`.
            per_contig: If `True` and `genome_offsets` is omitted, treat each contig as a separate
                genome in the CSR batch; otherwise group all contigs into one genome. Defaults to `False`.
            genome_offsets: Optional explicit CSR `uint32` offset array partitioning ORFs into genomes.
            expand_twins: If `True`, expand overlapping/twin loci into parallel synteny graph branches.
                Defaults to `True`.

        Returns:
            Compiled [`Genomes`][baclib.seq.genome.Genomes] synteny graph batch.
        """
        if contigs is not None:
            if contig_lengths is None:
                contig_lengths = contigs.lengths
            if n_contigs is None:
                n_contigs = len(contigs)
            if names is None:
                names = contigs.ids
        n = len(self)
        eff_nc = (
            int(n_contigs)
            if n_contigs is not None
            else (
                len(contig_lengths)
                if contig_lengths is not None
                else (
                    int(np.max(self.contig_indices)) + 1
                    if n > 0
                    else (
                        max(len(genome_offsets) - 1, 0)
                        if genome_offsets is not None
                        else (len(names) if (names is not None and per_contig) else 0)
                    )
                )
            )
        )
        if n == 0 and eff_nc == 0 and genome_offsets is None:
            return Genomes.empty()
        c_lens_arr = (
            np.zeros(eff_nc, dtype=np.int64)
            if contig_lengths is None
            else np.ascontiguousarray(contig_lengths, dtype=np.int64).ravel()
        )
        if genome_offsets is not None:
            g_offs = np.ascontiguousarray(genome_offsets, dtype=np.uint32).ravel()
        elif per_contig:
            counts = (
                np.bincount(self.contig_indices, minlength=eff_nc).astype(np.uint32, copy=False)
                if n > 0
                else np.zeros(eff_nc, dtype=np.uint32)
            )
            g_offs = np.zeros(eff_nc + 1, dtype=np.uint32)
            np.cumsum(counts, out=g_offs[1:])
        else:
            g_offs = np.array([0, n], dtype=np.uint32)
        return Genomes._from_linear_inputs(
            self.intervals,
            None,
            seqs=self.seqs,
            names=names,
            ids=ids,
            contig_indices=self.contig_indices,
            genome_offsets=g_offs,
            circular=circular,
            contig_lengths=c_lens_arr,
            is_partial=self.is_partial,
            expand_twins=expand_twins,
        )

    @staticmethod
    def _resolve_orf_ids(ids: Types.BytesArray, n: int, prefix: bytes, *, pad_width: int = 5) -> Types.BytesArray:
        id_arr = ids if len(ids) == n else np.zeros(n, dtype="S1")
        empty_id = np.flatnonzero(id_arr == b"")
        if len(empty_id) == 0:
            return id_arr
        all_fb = Native.format_prefixed_ids(prefix + b"_", n, pad_width=pad_width, start=1)
        if len(empty_id) == n:
            return all_fb
        fb_ids = all_fb[empty_id]
        id_w = max(id_arr.dtype.itemsize, fb_ids.dtype.itemsize)
        out = id_arr.astype(f"|S{id_w}", copy=True)
        out[empty_id] = fb_ids
        return out

    def to_features(self, *, prefix: bytes = b"orf") -> Features:
        r"""Convert `Orfs` into a [`Features`][baclib.seq.models.Features] batch of `CDS` annotations.

        Attaches an `ID` qualifier (preserving non-empty `self.seqs.ids` or formatting fallback IDs
        with `prefix`) plus a `partial=true` qualifier on any ORF where `is_partial` is `True`.

        Args:
            prefix: Byte prefix used to synthesize fallback `ID` qualifiers (`{prefix}_0001`, ...)
                for ORFs with empty sequence IDs. Defaults to `b"orf"`.

        Returns:
            [`Features`][baclib.seq.models.Features] batch of `FeatureKey.CDS` records aligned 1-to-1
            with `self`.
        """
        if (n := len(self)) == 0:
            return Features.empty()
        id_arr = self._resolve_orf_ids(self.seqs.ids, n, prefix, pad_width=4)
        id_offs, id_lens, id_data = Native.arrow_unpack_fixed_bytes(id_arr)
        part = self.is_partial
        n_part = int(np.count_nonzero(part))
        if n_part == 0:
            quals = Qualifiers(
                keys=np.full(n, b"ID", dtype="|S2"),
                values=id_data,
                offsets=id_offs,
                lengths=id_lens,
            )
            f_offs = np.arange(n, dtype=np.int32)
            f_lens = np.ones(n, dtype=np.int32)
        else:
            f_lens = (1 + part.astype(np.int32)).astype(np.int32)
            f_offs = Features.lengths_to_offsets(f_lens)
            m = n + n_part
            q_keys = np.full(m, b"ID", dtype="|S7")
            q_keys[f_offs[part] + np.int32(1)] = b"partial"
            pool = np.concatenate((id_data, np.frombuffer(b"true", dtype=np.uint8)))
            src_offs = np.empty(n + 1, dtype=np.int32)
            src_offs[:n] = id_offs
            src_offs[n] = len(id_data)
            src_lens = np.empty(n + 1, dtype=np.int32)
            src_lens[:n] = id_lens
            src_lens[n] = 4
            src_idx = np.full(m, n, dtype=np.int32)
            src_idx[f_offs] = np.arange(n, dtype=np.int32)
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


class OrfFinder(Tool[Seqs, Orfs]):
    r"""Deterministic parallel 6-frame open reading frame scanner with circular replicon support.

    Scans all three reading frames on the forward strand, and, when `both_strands=True`, all three
    reading frames on the reverse-complement strand, using 64-entry `(4x4x4)` start/stop codon masks
    in $O(\sum_i L_i / P)$ parallel time across Rayon worker threads. When invoked with `circular=True`
    (or a per-contig boolean mask), circular bacterial chromosomes and plasmids are unwrapped across
    their origin breakpoint so wrap-around ORFs (`intervals.ends[i] > len(contig)`) are recovered
    exactly without double-counting.

    Attributes:
        min_length: Minimum ORF length in nucleotides (`>= 3`, inclusive of the terminal stop codon
            when complete). Defaults to `90`.
        genetic_code: [`GeneticCode`][baclib.seq.alphabet.GeneticCode] defining start and stop codons
            (defaults to `GeneticCode.BACTERIAL`, NCBI Table 11).
        alphabet: Nucleotide [`Alphabet`][baclib.seq.alphabet.Alphabet] (`Alphabet.DNA` or `Alphabet.RNA`).
            Defaults to `Alphabet.DNA`.
        require_start: If `True`, complete ORFs must begin at a valid start codon; if `False`, extracts
            all stop-to-stop open spans. Defaults to `True`.
        longest_per_stop: If `True`, emit only the longest upstream start codon per in-frame stop
            codon; if `False`, emit every nested internal start codon sharing the same stop.
            Defaults to `True`.
        include_partial: If `True`, allow 5'-partial and 3'-partial ORFs truncated at linear contig
            edges. Defaults to `True`.
        both_strands: If `True`, scan all 6 reading frames (forward and reverse-complement strands);
            if `False`, scan only the 3 forward frames. Defaults to `True`.
        alternative_starts: If `True`, recognize all NCBI start codons in `genetic_code.starts`
            (e.g., `CTG`/`ATT`/`ATC`/`ATA` in addition to `ATG`/`GTG`/`TTG` for Table 11); if `False`,
            restrict to `genetic_code.primary_starts` (`ATG`/`GTG`/`TTG`). Defaults to `False`.

    Examples:
        Extract complete ORFs across both strands of a bacterial sequence fragment:

        ```python
        from baclib.interval import Strand
        from baclib.seq.models import Seqs
        from baclib.seq.orf import OrfFinder

        # Forward ATG...TAA ORF (21 bp) followed by reverse-strand ATG...TGA ORF (21 bp)
        seq = b"ATGGCTGCTGCTGCTGCTTAA" + b"TCAGTAGTAGTAGTAGTACAT"
        finder = OrfFinder(min_length=21, include_partial=False)
        orfs = finder(Seqs.from_parts([b"c1"], [seq]))
        assert len(orfs) == 2
        assert set(int(s) for s in orfs.intervals.strands) == {int(Strand.FORWARD), int(Strand.REVERSE)}
        ```
    """

    min_length: int = 90
    genetic_code: GeneticCode = GeneticCode.BACTERIAL
    alphabet: Alphabet = Alphabet.DNA
    require_start: bool = True
    longest_per_stop: bool = True
    include_partial: bool = True
    both_strands: bool = True
    alternative_starts: bool = False

    def __post_init__(self) -> None:
        r"""Validate `min_length` and complement capability for `both_strands`.

        Raises:
            ValueError: If `min_length < 3` or if `both_strands=True` on a non-complementary alphabet.
        """
        if self.min_length < 3:
            raise ValueError(f"min_length must be >= 3 bp, got {self.min_length}.")
        if self.both_strands and not self.alphabet.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {self.alphabet}.")

    @staticmethod
    def _coerce_circular(circular: bool | Sequence[bool] | np.ndarray[Any, Any], n_seqs: int) -> Types.BoolArray | None:
        if isinstance(circular, (bool, np.bool_)):
            return np.ones(n_seqs, dtype=np.bool_) if bool(circular) else None
        arr = np.ascontiguousarray(circular, dtype=np.bool_).ravel()
        if len(arr) != n_seqs:
            raise ValueError(f"circular length ({len(arr)}) must match len(seqs) ({n_seqs}).")
        return arr if bool(np.any(arr)) else None

    def __call__(
        self,
        seqs: Seqs[Any],
        *,
        circular: bool | Sequence[bool] | np.ndarray[Any, Any] = False,
        prefix: bytes = b"orf",
    ) -> Orfs:
        r"""Scan `seqs` in parallel across up to 6 reading frames and return extracted `Orfs`.

        Runs in $O(\sum_i L_i / P)$ time across Rayon worker threads. For circular contigs
        (`circular=True` or `circular[i]=True`), ORFs that wrap across the sequence origin are
        emitted with `0 <= start < L < end` and contiguous unwrapped 5'$\to$3' bytes in `orfs.seqs`.

        Args:
            seqs: Input [`Seqs`][baclib.seq.models.Seqs] batch of nucleotide contigs or replicons.
            circular: Scalar boolean applying to all sequences, or a 1D boolean sequence of length
                `len(seqs)` flagging circular chromosomes/plasmids. Defaults to `False`.
            prefix: Byte prefix for generated ORF identifiers (`{prefix}_00001`, ...).
                Defaults to `b"orf"`.

        Returns:
            [`Orfs`][baclib.seq.orf.Orfs] batch bound to `self.genetic_code`.

        Raises:
            ValueError: If `circular` is a sequence whose length does not match `len(seqs)`.
        """
        circ_arr = self._coerce_circular(circular, len(seqs))
        if len(seqs) == 0:
            return Orfs.empty().with_genetic_code(self.genetic_code)
        start_mask, stop_mask = self.genetic_code.codon_masks_64(
            self.alphabet, primary_only=not self.alternative_starts
        )
        comp_lut = self.alphabet.complement_lut if self.alphabet.supports_canonical else Types.IDENT_U8
        starts, ends, strands, c_idx, part_5p, part_3p, cds_buf, cds_offs, cds_lens = NativeOrf.find_6frame(
            seqs,
            self.alphabet.kmer_lut,
            comp_lut,
            start_mask,
            stop_mask,
            self.min_length,
            self.require_start,
            self.longest_per_stop,
            self.include_partial,
            self.both_strands,
            circular=circ_arr,
        )
        n = len(starts)
        if n == 0:
            return Orfs.empty().with_genetic_code(self.genetic_code)
        ids = Native.format_prefixed_ids(prefix + b"_", n, pad_width=5, start=1)
        return Orfs(
            intervals=Intervals(starts, ends, strands),
            seqs=Seqs(ids=ids, seqs=cds_buf, offsets=cds_offs, lengths=cds_lens),
            contig_indices=c_idx,
            is_partial=part_5p | part_3p,
            partial_5p=part_5p,
            partial_3p=part_3p,
        ).with_genetic_code(self.genetic_code)


class Translator(Tool[Seqs | Orfs, Seqs]):
    r"""Streamable 1-to-1 nucleotide translation engine for `Seqs`, `Orfs`, and `Genes`.

    Composes cleanly via the `|` pipeline operator with [`OrfFinder`][baclib.seq.orf.OrfFinder] or
    [`GeneFinder`][baclib.seq.gene.GeneFinder] to translate predicted coding sequences directly into
    protein [`Seqs`][baclib.seq.models.Seqs] in parallel via Rust SIMD. When `genetic_code` is `None`,
    automatically respects each [`Orfs`][baclib.seq.orf.Orfs] or [`Genes`][baclib.seq.gene.Genes]
    batch's own genetic code (including mixed NCBI Table 11 / Table 4 metagenomic gene batches) and
    defaults to `GeneticCode.BACTERIAL` for plain `Seqs`.

    Attributes:
        genetic_code: Optional explicit [`GeneticCode`][baclib.seq.alphabet.GeneticCode] override.
            Defaults to `None` (preserves source batch's genetic code, or uses `GeneticCode.BACTERIAL`).
        to_stop: If `True`, stop translation before the first in-frame stop codon (`*`).
            Defaults to `True`.
        init_met: If `True` and `source` is an [`Orfs`][baclib.seq.orf.Orfs] or
            [`Genes`][baclib.seq.gene.Genes] batch, rewrite N-terminal residues of 5'-complete
            alternative start codons (`GTG`/`TTG`, etc.) to `M`. Defaults to `True`.

    Examples:
        Chain `OrfFinder` and `Translator` into a single reusable pipeline:

        ```python
        from baclib.seq.models import Seqs
        from baclib.seq.orf import OrfFinder, Translator

        pipe = OrfFinder(min_length=15, include_partial=False) | Translator()
        prots = pipe(Seqs.from_parts([b"c1"], [b"TTGGCTGAAGGCTAA"]))
        assert len(prots) == 1 and bytes(prots[0].seq) == b"MAEG"
        ```
    """

    genetic_code: GeneticCode | None = None
    to_stop: bool = True
    init_met: bool = True

    def __call__(self, source: Seqs[Any] | Orfs[Any], /) -> Seqs[Any]:
        r"""Translate `source` (`Seqs`, `Orfs`, or `Genes`) into 1-to-1 aligned protein `Seqs`.

        Args:
            source: Positional input [`Seqs`][baclib.seq.models.Seqs], [`Orfs`][baclib.seq.orf.Orfs],
                or [`Genes`][baclib.seq.gene.Genes] batch to translate.

        Returns:
            Translated amino-acid [`Seqs`][baclib.seq.models.Seqs] batch aligned 1-to-1 with `source`.
        """
        if isinstance(source, Orfs):
            return source.translate(code=self.genetic_code, to_stop=self.to_stop, init_met=self.init_met)
        eff_code = GeneticCode.BACTERIAL if self.genetic_code is None else self.genetic_code
        return source.translate(code=eff_code, to_stop=self.to_stop)
