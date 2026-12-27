r"""Genomic variant containers, prokaryotic [Phred](https://en.wikipedia.org/wiki/Phred_quality_score)-likelihood [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) variant calling, and haplotype-aware consequences.

This module pairs Structure-of-Arrays (SoA) genomic variant containers
([`Alleles`][baclib.seq.variants.Alleles], [`Variants`][baclib.seq.variants.Variants],
[`Consequences`][baclib.seq.variants.Consequences]) with two parallel
[Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
kernels:

- **Prokaryotic weighted CIGAR variant calling** ([`Variants.from_alignments`][baclib.seq.variants.Variants.from_alignments]):
  scans CIGAR alignment strings in parallel across [Rayon](https://github.com/rayon-rs/rayon)
  workers, reconciles overlapping paired-end mates sharing `pair_ids`, accumulates posterior
  alignment `weights` in double precision, applies parsimonious
  [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf)-style left-normalization to indels
  (Tan, Abecasis & Kang, 2015), computes Phred-scaled posterior variant quality under a per-base
  sequencing error likelihood (Li, 2011; [breseq](https://barricklab.org/breseq), Deatherage &
  Barrick, 2014) for clonal haploid (`mode="haploid"`, $f \in \{0, 1\}$) or continuous
  polymorphism (`mode="continuous"`, $f \in [0, 1]$) calling, and performs read/pair-backed
  micro-haplotype phasing (`phasing="micro"`).
- **Compound haplotype functional consequence calling** ([`Variants.csq`][baclib.seq.variants.Variants.csq]
  and [`Variants.mutated_proteins`][baclib.seq.variants.Variants.mutated_proteins]): implements
  [BCFtools](https://samtools.github.io/bcftools/) csq-style compound CDS splicing (Danecek &
  McCarthy, 2017). Evaluating co-occurring variants jointly on the same haplotype captures
  multi-SNP codon changes (including nonsense suppression) and compensatory +1/-1 indels in
  phase-variable bacterial loci that restore the downstream reading frame. The engine handles
  reverse-strand CDSs, circular replicon wrap-around across oriC, codon_start phase offsets, and
  configurable 3' stop-loss readthrough (`readthrough_bp`), trimming unchanged N-/C-terminal
  amino-acid runs via 16-byte word comparisons.

References:
    - Li, H. (2011). A statistical framework for SNP calling, mutation discovery, association
      mapping and population genetical parameter estimation from sequencing data. *Bioinformatics*,
      27(21), 2987-2993.
    - Deatherage, D. E., & Barrick, J. E. (2014). Identification of mutations in laboratory-evolved
      microbes from next-generation sequencing data using breseq. *Methods in Molecular Biology*,
      1151, 165-188.
    - Tan, A., Abecasis, G. R., & Kang, H. M. (2015). Unified representation of genetic variants.
      *Bioinformatics*, 31(13), 2202-2204.
    - Danecek, P., & McCarthy, S. A. (2017). BCFtools/csq: haplotype-aware variant consequences.
      *Bioinformatics*, 33(13), 2037-2039.

Examples:
    Evaluate compound haplotype-aware functional consequences and mutant proteins across a bacterial
    CDS harboring a synonymous SNP and a phased double-SNP missense codon:

    ```python
    from baclib.interval import Interval, Strand
    from baclib.seq.annotated import AnnotatedSeqs
    from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
    from baclib.seq.variants import ConsequenceKind, Variant, Variants

    # CDS: ATG GCT GAA TAA -> M A E *
    seqs = Seqs.from_parts([b"NC_000913.3"], [b"ATGGCTGAATAA"])
    feats = Features.from_list(
        [Feature(FeatureKey.CDS, Interval(0, 12, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"rpoB"}))]
    )
    ann = AnnotatedSeqs.from_parts(seqs, [feats], circular=False)

    # Phased haplotype 0: pos 5 T->A (GCT->GCA, synonymous A) + pos 6 G->C (GAA->CAA, E->Q missense)
    variants = Variants.from_list([
        Variant(0, 5, b"T", b"A", haplotype_id=0),
        Variant(0, 6, b"G", b"C", haplotype_id=0),
    ])
    csq, mut_prots = variants.mutated_proteins(ann)
    assert len(csq) == 1
    assert bool(csq.is_missense[0]) and not bool(csq.is_lof[0])
    assert int(csq.kinds[0]) & int(ConsequenceKind.MISSENSE)
    assert bytes(mut_prots[0].seq) == b"MAQ"
    ```
"""

from collections.abc import Sequence
from enum import IntFlag
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib._native.loader import Native
from baclib._native.variants import NativeVariants
from baclib.interval import Intervals, LocusBase
from baclib.pipeline import Pipeline
from baclib.seq.align.base import AlignedBase
from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.models import FeatureKey, Seq, Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import Reads
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class ConsequenceKind(IntFlag):
    r"""Bitmask of functional coding and non-coding variant consequences ([BCFtools](https://samtools.github.io/bcftools/) csq ontology).

    Multiple flags can be bitwise-ORed on a single compound haplotype consequence (for example,
    `FRAMESHIFT | STOP_GAINED` or `MISSENSE | STOP_LOST`). The composite flag `LOSS_OF_FUNCTION`
    equals `FRAMESHIFT | STOP_GAINED | START_LOST | FEATURE_ABLATION`.
    """

    SYNONYMOUS = 1 << 0
    MISSENSE = 1 << 1
    INFRAME_INS = 1 << 2
    INFRAME_DEL = 1 << 3
    FRAMESHIFT = 1 << 4
    STOP_GAINED = 1 << 5
    STOP_LOST = 1 << 6
    START_LOST = 1 << 7
    START_RETAINED = 1 << 8
    FEATURE_ABLATION = 1 << 9
    NON_CODING = 1 << 10
    INTERGENIC = 1 << 11

    LOSS_OF_FUNCTION = FRAMESHIFT | STOP_GAINED | START_LOST | FEATURE_ABLATION


# Variable-Length Byte-Span Container ----------------------------------------------------------------------------------
class Allele(View["Alleles"]):
    r"""Immutable zero-copy cursor over a single byte span in an [`Alleles`][baclib.seq.variants.Alleles] batch."""

    __slots__ = ()
    _batch: Alleles

    def __init__(self, values: Types.UInt8Array | bytes = b"") -> None:
        arr = Seq._coerce_u8(values)
        self._bind_batch(
            Alleles(
                values=arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(arr)], dtype=np.int32),
            ),
            0,
        )

    @property
    def values(self) -> Types.UInt8Array:
        r"""Zero-copy byte slice for this allele or residue span."""
        off = int(self._batch.offsets[self._index])
        return self._batch.values[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the length of this allele or residue span in bytes."""
        return int(self._batch.lengths[self._index])


class Alleles(RaggedBatch[Allele]):
    r"""Ragged Structure-of-Arrays (SoA) batch of variable-length allele or amino-acid byte spans.

    Packs reference alleles, alternate alleles, and trimmed wild-type/mutant amino-acid slices into
    a contiguous byte tape indexed by `offsets` and `lengths`, avoiding fixed-width padding
    overhead when long indels or protein truncations are mixed with 1-bp SNPs.

    Attributes:
        values: Flat contiguous buffer containing all concatenated ASCII allele bytes.
        offsets: 0-based start offsets into `values`.
        lengths: Byte lengths in `values` per record.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("values",)

    values: Types.UInt8Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @classmethod
    def from_parts(cls, parts: Sequence[bytes | Types.UInt8Array]) -> Self:
        r"""Pack a sequence of byte buffers or [NumPy](https://numpy.org/) arrays into a contiguous `Alleles` batch.

        Args:
            parts: Sequence of raw `bytes`, `bytearray`, `memoryview`, or byte NumPy arrays.

        Returns:
            Packed [`Alleles`][baclib.seq.variants.Alleles] batch (or `cls.empty()` if `parts` is empty).
        """
        n = len(parts)
        if n == 0:
            return cls.empty()
        raw_list = [
            bytes(p) if isinstance(p, (bytes, bytearray, memoryview)) else np.asarray(p, dtype=np.uint8).tobytes()
            for p in parts
        ]
        lens = np.fromiter((len(b) for b in raw_list), dtype=np.int32, count=n)
        offs = cls.lengths_to_offsets(lens)
        joined = b"".join(raw_list)
        vals = np.frombuffer(joined, dtype=np.uint8).copy() if joined else np.empty(0, dtype=np.uint8)
        return cls(values=vals, offsets=offs, lengths=lens)


# Functional Consequence Containers ------------------------------------------------------------------------------------
class Consequence(View["Consequences"]):
    r"""Immutable zero-copy cursor over a single consequence row in [`Consequences`][baclib.seq.variants.Consequences].

    Exposes parent `feature_index`, `haplotype_id`, [`ConsequenceKind`][baclib.seq.variants.ConsequenceKind]
    bitmask (`kind`), 0-based `aa_pos`, `wt_length_aa`, `mut_length_aa`, `retained_fraction`,
    trimmed `ref_aa`/`alt_aa` byte slices, and contributing `variant_indices`.
    """

    __slots__ = ()
    _batch: Consequences
    feature_index: Column[int] = Column("feature_indices", int)
    haplotype_id: Column[int] = Column("haplotype_ids", int)
    kind: Column[ConsequenceKind] = Column("kinds", lambda v: ConsequenceKind(int(v)))
    aa_pos: Column[int] = Column("aa_positions", int)
    wt_length_aa: Column[int] = Column("wt_lengths_aa", int)
    mut_length_aa: Column[int] = Column("mut_lengths_aa", int)
    retained_fraction: Column[float] = Column("retained_fractions", float)

    def __init__(
        self,
        feature_index: int,
        kind: ConsequenceKind | int,
        aa_pos: int = -1,
        ref_aa: Types.UInt8Array | bytes = b"",
        alt_aa: Types.UInt8Array | bytes = b"",
        wt_length_aa: int = 0,
        mut_length_aa: int = 0,
        retained_fraction: float = 1.0,
        variant_indices: Types.Int32Array | Sequence[int] = (),
        haplotype_id: int = -1,
    ) -> None:
        vi_arr = np.asarray(variant_indices, dtype=np.int32)
        self._bind_batch(
            Consequences(
                feature_indices=np.array([feature_index], dtype=np.int32),
                haplotype_ids=np.array([haplotype_id], dtype=np.int32),
                kinds=np.array([int(kind)], dtype=np.uint32),
                aa_positions=np.array([aa_pos], dtype=np.int32),
                wt_lengths_aa=np.array([wt_length_aa], dtype=np.int32),
                mut_lengths_aa=np.array([mut_length_aa], dtype=np.int32),
                retained_fractions=np.array([retained_fraction], dtype=np.float32),
                ref_aa=Allele(ref_aa).to_batch(),
                alt_aa=Allele(alt_aa).to_batch(),
                variant_indices=vi_arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(vi_arr)], dtype=np.int32),
            ),
            0,
        )

    @property
    def ref_aa(self) -> Types.UInt8Array:
        r"""Zero-copy wild-type amino-acid span altered by this consequence."""
        return self._batch.ref_aa[self._index].values

    @property
    def alt_aa(self) -> Types.UInt8Array:
        r"""Zero-copy mutant amino-acid span produced by this consequence."""
        return self._batch.alt_aa[self._index].values

    @property
    def variant_indices(self) -> Types.Int32Array:
        r"""Zero-copy indices into the source `Variants` batch contributing to this consequence."""
        off = int(self._batch.offsets[self._index])
        return self._batch.variant_indices[off : off + int(self._batch.lengths[self._index])]


class Consequences(RaggedBatch[Consequence]):
    r"""Ragged Structure-of-Arrays (SoA) batch of [BCFtools](https://samtools.github.io/bcftools/) csq-style functional variant consequences.

    Produced by [`Variants.csq`][baclib.seq.variants.Variants.csq] and
    [`Variants.mutated_proteins`][baclib.seq.variants.Variants.mutated_proteins]. Each record links a
    genomic feature (or -1 for intergenic variants) and optional haplotype to its
    [`ConsequenceKind`][baclib.seq.variants.ConsequenceKind] bitmask, trimmed amino-acid edit
    (`ref_aa` $\to$ `alt_aa` at 0-based `aa_positions`), wild-type vs. mutant protein lengths,
    fractional retained coding length, and the ragged slice of contributing source `variant_indices`.

    Attributes:
        feature_indices: 0-based indices into `annotated_seqs.features` (-1 if intergenic).
        haplotype_ids: Haplotype identifiers (-1 for unphased standalone consequences).
        kinds: [`ConsequenceKind`][baclib.seq.variants.ConsequenceKind] bitmasks.
        aa_positions: 0-based amino-acid start coordinates of the trimmed protein change (-1 for
            non-coding or intergenic records).
        wt_lengths_aa: Wild-type translated protein lengths in residues (excluding terminal *).
        mut_lengths_aa: Mutant translated protein lengths in residues (excluding terminal *).
        retained_fractions: Fraction of wild-type protein length retained in the mutant product
            (distinguishing distal C-terminal truncations from early loss-of-function).
        ref_aa: 1-to-1 [`Alleles`][baclib.seq.variants.Alleles] batch of trimmed wild-type amino-acid spans.
        alt_aa: 1-to-1 [`Alleles`][baclib.seq.variants.Alleles] batch of trimmed mutant amino-acid spans.
        variant_indices: Flat concatenated indices into the source
            [`Variants`][baclib.seq.variants.Variants] batch contributing to each consequence.
        offsets: Start offsets into `variant_indices` per consequence.
        lengths: Counts of contributing variants per consequence.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("variant_indices",)

    feature_indices: Types.Int32Array
    haplotype_ids: Types.Int32Array
    kinds: Types.UInt32Array
    aa_positions: Types.Int32Array
    wt_lengths_aa: Types.Int32Array
    mut_lengths_aa: Types.Int32Array
    retained_fractions: Types.Float32Array
    ref_aa: Alleles
    alt_aa: Alleles
    variant_indices: Types.Int32Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @property
    def is_lof(self) -> Types.BoolArray:
        r"""Boolean mask flagging predicted loss-of-function consequences (`FRAMESHIFT | STOP_GAINED | START_LOST | FEATURE_ABLATION`)."""
        return (self.kinds & np.uint32(int(ConsequenceKind.LOSS_OF_FUNCTION))) != np.uint32(0)

    @property
    def is_frameshift(self) -> Types.BoolArray:
        r"""Boolean mask flagging consequences containing at least one frameshift indel step."""
        return (self.kinds & np.uint32(int(ConsequenceKind.FRAMESHIFT))) != np.uint32(0)

    @property
    def is_missense(self) -> Types.BoolArray:
        r"""Boolean mask flagging amino-acid-altering in-frame missense consequences."""
        return (self.kinds & np.uint32(int(ConsequenceKind.MISSENSE))) != np.uint32(0)

    @property
    def is_synonymous(self) -> Types.BoolArray:
        r"""Boolean mask flagging silent synonymous coding consequences."""
        return (self.kinds & np.uint32(int(ConsequenceKind.SYNONYMOUS))) != np.uint32(0)


# Variant Containers ---------------------------------------------------------------------------------------------------
class Variant(View["Variants"]):
    r"""Immutable zero-copy cursor over a single SNP, MNV, or left-normalized indel in [`Variants`][baclib.seq.variants.Variants]."""

    __slots__ = ()
    _batch: Variants
    seq_index: Column[int] = Column("seq_indices", int)
    pos: Column[int] = Column("positions", int)
    ref_allele: Column[Allele] = Column("refs")
    alt_allele: Column[Allele] = Column("alts")
    qual: Column[float] = Column("qualities", float)
    frequency: Column[float] = Column("frequencies", float)
    depth: Column[int] = Column("depths", int)
    alt_depth: Column[int] = Column("alt_depths", int)
    haplotype_id: Column[int] = Column("haplotype_ids", int)

    def __init__(
        self,
        seq_index: int,
        pos: int,
        ref_allele: Types.UInt8Array | bytes | Allele,
        alt_allele: Types.UInt8Array | bytes | Allele,
        *,
        qual: float = 100.0,
        frequency: float = 1.0,
        depth: int = 1,
        alt_depth: int = 1,
        haplotype_id: int = -1,
    ) -> None:
        ref_b = (ref_allele if isinstance(ref_allele, Allele) else Allele(ref_allele)).to_batch()
        alt_b = (alt_allele if isinstance(alt_allele, Allele) else Allele(alt_allele)).to_batch()
        self._bind_row(
            seq_index=seq_index,
            pos=pos,
            refs=ref_b,
            alts=alt_b,
            qual=qual,
            frequency=frequency,
            depth=depth,
            alt_depth=alt_depth,
            haplotype_id=haplotype_id,
        )


class Variants(Batch[Variant], LocusBase):
    r"""Structure-of-Arrays (SoA) batch of genomic SNPs, MNVs, and left-normalized indels.

    Stores 0-based reference coordinates (`seq_indices`, `positions`), symmetrical variable-length
    [`Alleles`][baclib.seq.variants.Alleles] (`refs`, `alts`),
    [Phred](https://en.wikipedia.org/wiki/Phred_quality_score)-scaled call qualities, allele
    frequencies ($\mathrm{AF} = D_{\mathrm{alt}} / D$), total/alternate read depths, and optional
    integer `haplotype_ids` (-1 when unphased) for compound bacterial CDS consequence calling.

    Attributes:
        seq_indices: 0-based reference sequence indices into the target `Seqs` batch.
        positions: 0-based reference start positions of each variant allele.
        refs: 1-to-1 [`Alleles`][baclib.seq.variants.Alleles] batch of reference nucleotide alleles.
        alts: 1-to-1 [`Alleles`][baclib.seq.variants.Alleles] batch of alternate nucleotide alleles.
        qualities: Phred-scaled variant quality scores.
        frequencies: Observed alternate allele frequencies in [0, 1].
        depths: Total aligned coverage depth $D$ spanning each variant locus.
        alt_depths: Supporting alternate allele read/contig count $D_{\mathrm{alt}}$.
        haplotype_ids: Phasing group identifiers (-1 for unphased variants evaluated independently
            during [`csq`][baclib.seq.variants.Variants.csq]).

    Examples:
        Partition a mixed variant batch into SNPs vs. indels and compute the empirical Ti/Tv ratio:

        ```python
        import numpy as np
        from baclib.seq.variants import Variant, Variants

        vs = Variants.from_list([
            Variant(0, 10, b"A", b"G"),   # transition
            Variant(0, 20, b"C", b"T"),   # transition
            Variant(0, 30, b"A", b"C"),   # transversion
            Variant(0, 40, b"AT", b"A"),  # 1-bp deletion
        ])
        assert int(vs.is_snp.sum()) == 3 and int(vs.is_indel.sum()) == 1
        snps = vs[vs.is_snp]
        assert len(snps) == 3
        ```
    """

    type Mode = Literal["haploid", "continuous"]
    type Phasing = Literal["none", "micro", "alignment"]

    _input_index_fields: ClassVar[tuple[str, ...]] = ("seq_indices",)
    _seq_index_field: ClassVar[str | None] = "seq_indices"
    _score_field: ClassVar[str | None] = "qualities"

    seq_indices: Types.UInt32Array
    positions: Types.Int32Array
    refs: Alleles
    alts: Alleles
    qualities: Types.Float32Array
    frequencies: Types.Float32Array
    depths: Types.UInt32Array
    alt_depths: Types.UInt32Array
    haplotype_ids: Types.Int32Array

    _MODE_CODES: ClassVar[dict[str, int]] = {"haploid": 0, "continuous": 1}
    _PHASING_CODES: ClassVar[dict[str, int]] = {"none": 0, "micro": 1, "alignment": 2}

    @property
    def intervals(self) -> Intervals:
        r"""Synthesized unstranded 0-based reference [`Intervals`][baclib.interval.Intervals] spanning each reference allele."""
        return Intervals.unstranded(self.positions, self.positions + np.maximum(self.refs.lengths, 1))

    @property
    def is_snp(self) -> Types.BoolArray:
        r"""Boolean mask of single-nucleotide substitutions (`refs.lengths == 1 & alts.lengths == 1`)."""
        return (self.refs.lengths == 1) & (self.alts.lengths == 1)

    @property
    def is_indel(self) -> Types.BoolArray:
        r"""Boolean mask of insertion/deletion variants (`refs.lengths != alts.lengths`)."""
        return self.refs.lengths != self.alts.lengths

    @classmethod
    def from_alignments(
        cls,
        queries: Seqs[Any],
        targets: Seqs[Any],
        alignments: AlignedBase,
        *,
        pair_ids: Types.Int32Array | Sequence[int] | None = None,
        weights: Types.Float32Array | Types.Float64Array | Sequence[float] | None = None,
        alphabet: Alphabet = Alphabet.DNA,
        min_mapq: int = 0,
        min_baseq: int = 13,
        min_fident: float = 0.0,
        edge_trim: int = 0,
        default_qual: int = 30,
        mode: Mode = "haploid",
        prior: float = 1e-3,
        min_qual: float = 0.0,
        min_alt_count: float = 1.0,
        min_af: float = 0.0,
        phasing: Phasing = "micro",
        phase_window: int = 300,
        error_model: ErrorModel | Literal["auto"] | None = "auto",
    ) -> Self:
        r"""Call SNPs and [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf)-style left-normalized indels from [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) `alignments` with [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) likelihoods and phasing.

        Walks CIGAR operations in parallel across [Rayon](https://github.com/rayon-rs/rayon)
        workers, filters alignments by `min_mapq` and `min_fident`, trims `edge_trim` terminal
        query bases, reconciles overlapping paired-end mates sharing `pair_ids` (summing
        concordant Phred qualities up to Q = 93 and penalizing discordant overlaps to $|Q_1 - Q_2|$),
        left-normalizes indels (Tan, Abecasis & Kang, 2015), accumulates optional posterior
        `weights` in double precision, and scores Phred-scaled variant quality under a per-base
        sequencing error likelihood (Li, 2011; [breseq](https://barricklab.org/breseq), Deatherage
        & Barrick, 2014). Under `mode="haploid"`, compares $f = 1$ vs. $f = 0$ for clonal isolates;
        under `mode="continuous"`, maximizes the log-likelihood over $f \in [0, 1]$ for multi-copy
        plasmid heteroplasmy, experimental evolution, phase variation, and metagenomic mixtures.

        When `alignments` is a [`ReadMappings`][baclib.seq.align.mapper.ReadMappings] batch,
        `pair_ids`, `mapq`, and posterior `weights` are extracted automatically unless explicitly
        overridden. When posterior `weights` are supplied, base qualities are not double-penalized
        by `mapq == 0`.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] or quality-scored
                [`Reads`][baclib.seq.reads.models.Reads] batch.
            targets: Reference [`Seqs`][baclib.seq.models.Seqs] batch aligned against `queries`.
            alignments: [`AlignedBase`][baclib.seq.align.base.AlignedBase] batch
                (`PairwiseAlignments`, `ReadMappings`, or `HmmHits`) with populated `cigars`.
            pair_ids: Fragment identifiers (`len(pair_ids) == len(alignments)`) used to deduplicate
                overlapping paired-end mates and link paired variants during phasing (uses
                `alignments.pair_ids` when `None` and available).
            weights: Non-negative alignment observation weights (`len(weights) == len(alignments)`;
                uses `alignments.weights` when `None` and available).
            alphabet: Nucleotide [`Alphabet`][baclib.seq.alphabet.Alphabet] used for base
                validation and reverse-strand extraction.
            min_mapq: Minimum alignment `mapq` required to enter variant calling.
            min_baseq: Minimum numeric Phred base quality required when `queries` is `Reads`.
            min_fident: Minimum alignment fractional identity in [0.0, 1.0] required per alignment.
            edge_trim: Number of bases excluded from both 5' and 3' ends of each aligned query.
            default_qual: Default Phred quality assigned when `queries` lacks per-base Phred
                scores.
            mode: Prokaryotic calling regime (`"haploid"` for clonal $f \in \{0, 1\}$ or
                `"continuous"` for polymorphic $f \in [0, 1]$).
            prior: Prior polymorphism probability $\theta \in (0, 1)$ used to convert
                log-likelihood ratios into posterior Phred `qualities`.
            min_qual: Minimum Phred-scaled posterior variant quality required to emit a call.
            min_alt_count: Minimum weighted alternate-supporting observation count $W_{\mathrm{alt}}$
                required to emit a variant.
            min_af: Minimum weighted alternate allele frequency $\mathrm{AF} \in [0, 1]$ required
                to emit a variant.
            phasing: Haplotype assignment strategy: `"micro"` resolves read/pair-backed local
                micro-haplotypes within `phase_window` (leaving isolated singletons as -1 and
                splitting shared alleles across distinct `haplotype_id` values when co-occurring
                strains carry different combinations), `"alignment"` tags every template's calls
                with its originating alignment index (for contig-vs-reference alignments), and
                `"none"` emits unphased site-level calls (`haplotype_id = -1`).
            phase_window: Maximum base-pair gap between adjacent surviving alleles clustered into
                one local micro-haplotype window when `phasing="micro"`.
            error_model: Platform [`ErrorModel`][baclib.seq.reads.error.ErrorModel] modulating
                per-read substitution, indel, and homopolymer likelihoods (`"auto"` resolves each
                read's `ReadInfo.CHEMISTRY` automatically, falling back to neutral
                `ErrorModel.PHRED` on `UNKNOWN` or plain `Seqs`; `None` disables modulation).

        Returns:
            Extracted [`Variants`][baclib.seq.variants.Variants] batch sorted by target sequence and
            reference position (or `cls.empty()` if no alignments/CIGARs are present).

        Raises:
            ValueError: If reverse-strand alignments use a non-complementable alphabet, if `mode` or
                `phasing` is invalid, if scalar thresholds are out of range, or if `pair_ids` /
                `weights` have mismatched lengths or invalid values.
        """
        mode_code = cls._MODE_CODES.get(mode)
        if mode_code is None:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {tuple(cls._MODE_CODES)}.")
        phasing_code = cls._PHASING_CODES.get(phasing)
        if phasing_code is None:
            raise ValueError(f"Unsupported phasing {phasing!r}; expected one of {tuple(cls._PHASING_CODES)}.")
        prior_f = float(prior)
        if not (0.0 < prior_f < 1.0):
            raise ValueError(f"prior must be strictly between 0.0 and 1.0, got {prior_f}.")
        win_i = int(phase_window)
        if win_i < 1:
            raise ValueError(f"phase_window must be >= 1, got {win_i}.")
        min_ac = float(min_alt_count)
        if min_ac < 0.0 or not np.isfinite(min_ac):
            raise ValueError(f"min_alt_count must be finite and >= 0.0, got {min_ac}.")
        min_af_f = float(min_af)
        if not (0.0 <= min_af_f <= 1.0):
            raise ValueError(f"min_af must be in [0.0, 1.0], got {min_af_f}.")
        min_fid = float(min_fident)
        if not (0.0 <= min_fid <= 1.0):
            raise ValueError(f"min_fident must be in [0.0, 1.0], got {min_fid}.")
        min_q = float(min_qual)
        if min_q < 0.0 or not np.isfinite(min_q):
            raise ValueError(f"min_qual must be finite and >= 0.0, got {min_q}.")
        if error_model is not None and error_model != "auto" and not isinstance(error_model, ErrorModel):
            raise TypeError(f"error_model must be an ErrorModel, 'auto', or None, got {type(error_model).__name__}.")
        if isinstance(error_model, ErrorModel) and error_model.alphabet != alphabet:
            raise ValueError(
                f"error_model.alphabet ({error_model.alphabet}) must match variant-calling alphabet ({alphabet})."
            )

        n_aln = len(alignments)
        if len(targets) == 0 or n_aln == 0 or not alignments.has_cigars:
            return cls.empty()

        eff_pair_ids = getattr(alignments, "pair_ids", None) if pair_ids is None else pair_ids
        eff_mapq = getattr(alignments, "mapq", None)
        eff_weights = getattr(alignments, "weights", None) if weights is None else weights
        is_reads = isinstance(queries, Reads)
        quals = queries.quals if is_reads else None
        q_infos: Types.UInt32Array | None = None
        resolved_models: tuple[ErrorModel, ...] | None = None
        if isinstance(error_model, ErrorModel):
            resolved_models = (error_model,)
        elif error_model == "auto" and is_reads and len(alphabet) == len(Alphabet.DNA):
            q_infos = queries.infos
            resolved_models = ErrorModel._BY_CHEMISTRY
        return NativeVariants.variants_from_alignments(
            queries,
            quals,
            targets,
            alignments,
            eff_pair_ids,
            eff_mapq,
            eff_weights,
            alphabet,
            int(min_mapq),
            int(min_baseq),
            min_fid,
            int(edge_trim),
            int(default_qual),
            mode_code,
            prior_f,
            min_q,
            min_ac,
            min_af_f,
            phasing_code,
            win_i,
            cls,
            q_infos=q_infos,
            error_models=resolved_models,
        )

    def _eval_csq(
        self,
        annotated_seqs: AnnotatedSeqs,
        alphabet: Alphabet,
        code: GeneticCode,
        readthrough_bp: int,
        emit_proteins: bool,
    ) -> tuple[Consequences, tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array], Types.BytesArray]:
        if len(self) == 0:
            return Consequences.empty(), (Types.EMPTY_U8, Types.EMPTY_I32, Types.EMPTY_I32), Types.EMPTY_BYTES
        if not alphabet.supports_canonical:
            raise ValueError(f"Variants.csq requires a complement-capable nucleotide alphabet, got {alphabet}.")
        contigs, circ_u8, f_seq, f_keys, f_intervals, f_shifts, feat_ids = annotated_seqs.csq_tables(
            emit_prot_ids=emit_proteins
        )
        start_mask, _ = code.codon_masks_64(alphabet)
        csq_batch, prot_raw = NativeVariants.variants_csq(
            contigs,
            circ_u8,
            f_seq,
            f_keys,
            f_intervals,
            f_shifts,
            int(FeatureKey.CDS),
            self,
            alphabet,
            code,
            start_mask,
            readthrough_bp,
            emit_proteins,
            Consequences,
        )
        return csq_batch, prot_raw, feat_ids

    def csq(
        self,
        annotated_seqs: AnnotatedSeqs,
        *,
        alphabet: Alphabet = Alphabet.DNA,
        code: GeneticCode = GeneticCode.BACTERIAL,
        readthrough_bp: int = 300,
    ) -> Consequences:
        r"""Evaluate [BCFtools](https://samtools.github.io/bcftools/) csq-style haplotype-aware compound consequences across `annotated_seqs`.

        Overlaps `self` against all annotated features in `annotated_seqs` via interval sweep, groups
        co-phased variants sharing the same non-negative `haplotype_id` per CDS (evaluating unphased
        `haplotype_id < 0` variants individually), splices edits directly onto each oriented bacterial
        CDS (respecting circular replicon wrap-around and codon_start phase shifts), translates
        wild-type and mutant sequences via [Rust](https://www.rust-lang.org/)
        [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data), and emits trimmed
        amino-acid diffs and [`ConsequenceKind`][baclib.seq.variants.ConsequenceKind] bitmasks.

        Args:
            annotated_seqs: [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] pairing reference
                contigs/replicons with annotated `Features` (for example, parsed from
                [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) or
                [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md)).
            alphabet: Complement-capable nucleotide [`Alphabet`][baclib.seq.alphabet.Alphabet].
        error_model: Platform [`ErrorModel`][baclib.seq.reads.error.ErrorModel], `"auto"` (resolve
            per-read `ReadInfo.CHEMISTRY` across single or hybrid batches), or `None` (neutral Phred).
            code: [`GeneticCode`][baclib.seq.alphabet.GeneticCode]
                ([NCBI genetic code table](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/))
                used for bacterial CDS translation and start-codon recognition (`START_RETAINED`
                vs. `START_LOST`).
            readthrough_bp: Maximum downstream nucleotide extension scanned past a disrupted terminal
                stop codon (`STOP_LOST`) to find the next in-frame stop codon.

        Returns:
            [`Consequences`][baclib.seq.variants.Consequences] batch describing every coding,
            non-coding, and intergenic functional effect.

        Raises:
            ValueError: If `alphabet` does not support nucleotide complementation.

        Examples:
            Distinguish synonymous, missense, and premature stop-gained mutations on a bacterial CDS:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.seq.annotated import AnnotatedSeqs
            from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
            from baclib.seq.variants import ConsequenceKind, Variant, Variants

            # ATG CAG GCT TAA -> M Q A *
            seqs = Seqs.from_parts([b"c1"], [b"ATGCAGGCTTAA"])
            feats = Features.from_list(
                [Feature(FeatureKey.CDS, Interval(0, 12, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"gyrA"}))]
            )
            ann = AnnotatedSeqs.from_parts(seqs, [feats])
            vs = Variants.from_list([
                Variant(0, 3, b"C", b"T"),  # CAG (Q) -> TAG (*) STOP_GAINED
                Variant(0, 8, b"T", b"C"),  # GCT (A) -> GCC (A) SYNONYMOUS
            ])
            csq = vs.csq(ann)
            assert len(csq) == 2
            assert bool(csq.is_lof[0]) and int(csq.kinds[0]) == int(ConsequenceKind.STOP_GAINED)
            assert bool(csq.is_synonymous[1])
            ```
        """
        csq_batch, _, _ = self._eval_csq(annotated_seqs, alphabet, code, readthrough_bp, emit_proteins=False)
        return csq_batch

    def mutated_proteins(
        self,
        annotated_seqs: AnnotatedSeqs,
        *,
        alphabet: Alphabet = Alphabet.DNA,
        code: GeneticCode = GeneticCode.BACTERIAL,
        readthrough_bp: int = 300,
    ) -> tuple[Consequences, Seqs]:
        r"""Evaluate compound `Consequences` and materialize 1-to-1 translated mutant protein `Seqs`.

        Performs the same haplotype-aware CDS splicing as [`csq`][baclib.seq.variants.Variants.csq]
        while returning the full translated mutant amino-acid sequence for each consequence record
        (empty sequence for intergenic or non-coding rows). Protein IDs are resolved from feature
        qualifiers (protein_id, locus_tag, gene, ID) with a `b"#h"` + haplotype ID suffix appended
        whenever `haplotype_id >= 0`.

        Args:
            annotated_seqs: [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] carrying reference
                sequences and annotated CDS features.
            alphabet: Complement-capable nucleotide [`Alphabet`][baclib.seq.alphabet.Alphabet].
        error_model: Platform [`ErrorModel`][baclib.seq.reads.error.ErrorModel], `"auto"` (resolve
            per-read `ReadInfo.CHEMISTRY` across single or hybrid batches), or `None` (neutral Phred).
            code: [`GeneticCode`][baclib.seq.alphabet.GeneticCode] used for translation.
            readthrough_bp: Maximum downstream base pairs translated past a `STOP_LOST` codon.

        Returns:
            Two-tuple `(consequences, mutant_proteins)` pairing the
            [`Consequences`][baclib.seq.variants.Consequences] batch with 1-to-1 translated mutant
            protein [`Seqs`][baclib.seq.models.Seqs].

        Raises:
            ValueError: If `alphabet` does not support nucleotide complementation.
        """
        if len(self) == 0:
            return Consequences.empty(), Seqs.empty()
        csq_batch, (p_seqs, p_offs, p_lens), feat_ids = self._eval_csq(
            annotated_seqs, alphabet, code, readthrough_bp, emit_proteins=True
        )
        n_rec = len(csq_batch)
        if n_rec == 0:
            return csq_batch, Seqs.empty()

        f_idx = csq_batch.feature_indices
        in_bounds = (f_idx >= 0) & (f_idx < len(feat_ids))
        if np.all(in_bounds):
            base_ids = feat_ids[f_idx]
        elif not np.any(in_bounds):
            base_ids = np.full(n_rec, b"intergenic", dtype="|S10")
        else:
            w = max(feat_ids.dtype.itemsize if len(feat_ids) > 0 else 1, 10)
            base_ids = np.full(n_rec, b"intergenic", dtype=f"|S{w}")
            base_ids[in_bounds] = feat_ids[f_idx[in_bounds]]

        hap_ids = csq_batch.haplotype_ids
        if bool(np.all(hap_ids < 0)):
            return csq_batch, Seqs(ids=base_ids, seqs=p_seqs, offsets=p_offs, lengths=p_lens)

        ph_idx = np.flatnonzero(hap_ids >= 0)
        ph_haps = hap_ids[ph_idx]
        max_h = int(np.max(ph_haps))
        if max_h < 65536:
            suf = Native.format_prefixed_ids(b"#h", max_h + 1, pad_width=0, start=0)[ph_haps]
        else:
            u_haps, inv = np.unique(ph_haps, return_inverse=True)
            u_suf = np.strings.mod(np.asarray(b"#h%d"), u_haps)
            suf = u_suf[inv]
        ph_pref = base_ids[ph_idx]
        _, id_lens, _ = Native.arrow_unpack_fixed_bytes(ph_pref)
        wp, ws = ph_pref.dtype.itemsize, suf.dtype.itemsize
        mat = np.zeros((len(ph_idx), wp + ws), dtype=np.uint8)
        mat[:, :wp] = ph_pref.view(np.uint8).reshape(len(ph_idx), wp)
        mat[np.arange(len(ph_idx))[:, None], id_lens[:, None] + np.arange(ws)[None, :]] = suf.view(np.uint8).reshape(
            len(ph_idx), ws
        )
        ph_ids = mat.view(f"|S{wp + ws}").reshape(len(ph_idx))
        if len(ph_idx) == n_rec:
            out_ids = ph_ids
        else:
            out_ids = base_ids.astype(f"|S{max(base_ids.dtype.itemsize, wp + ws)}", copy=True)
            out_ids[ph_idx] = ph_ids
        return csq_batch, Seqs(ids=out_ids, seqs=p_seqs, offsets=p_offs, lengths=p_lens)

    def apply(
        self,
        targets: Seqs[Any],
        *,
        min_qual: float = 0.0,
        min_af: float = 0.0,
        haplotype_id: int | None = None,
        verify_ref: bool = True,
    ) -> Seqs[Any]:
        r"""Patch non-overlapping SNPs, MNVs, and indels from `self` onto `targets` in parallel in [Rust](https://www.rust-lang.org/).

        Filters candidate alleles by `min_qual`, `min_af`, and optional `haplotype_id`, verifies
        reference allele spans against `targets` when `verify_ref=True`, resolves competing or
        overlapping edits greedily by `(frequency, qual, alt_depth)` descending in $O(k \log k)$
        time per target, and splices the surviving edits into contiguous output `Seqs` preserving
        `targets.ids`. Returns a zero-copy `Seqs` view when no variants apply.

        Args:
            targets: Target nucleotide [`Seqs`][baclib.seq.models.Seqs] batch to patch.
            min_qual: Minimum [Phred](https://en.wikipedia.org/wiki/Phred_quality_score)-scaled
                variant quality required to apply a call.
            min_af: Minimum alternate allele frequency in [0, 1] required to apply a call.
            haplotype_id: Exact `haplotype_id` filter restricting edits to a single phased
                haplotype (`None` considers all variants).
            verify_ref: If `True`, verify that every surviving variant's `ref_allele` matches
                `targets[seq_index][pos : pos + len(ref_allele)]` case-insensitively and raise
                `ValueError` on mismatch.

        Returns:
            Patched [`Seqs`][baclib.seq.models.Seqs] batch aligned 1-to-1 with `targets`.

        Raises:
            ValueError: If `min_qual` or `min_af` is out of range, if a surviving variant falls
                outside its target sequence bounds, or if `verify_ref=True` detects a reference
                allele mismatch.
            IndexError: If any variant's `seq_index` is out of bounds for `targets`.

        Examples:
            Patch a SNP, a pure insertion, and a [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf)-anchored
            deletion onto a reference contig:

            ```python
            from baclib.seq.models import Seqs
            from baclib.seq.variants import Variant, Variants

            targets = Seqs.from_parts([b"KL1_wzy"], [b"ATGAAACCCGGGTTT"])
            vs = Variants.from_list([
                Variant(0, 3, b"A", b"G"),      # SNP at pos 3
                Variant(0, 6, b"", b"TT"),      # 2-bp pure insertion before pos 6
                Variant(0, 9, b"GGG", b"G"),    # 2-bp VCF-anchored deletion
            ])
            patched = vs.apply(targets)
            assert bytes(patched[0].seq) == b"ATGGAATTCCCGTTT"
            ```
        """
        min_q = float(min_qual)
        if min_q < 0.0 or not np.isfinite(min_q):
            raise ValueError(f"min_qual must be finite and >= 0.0, got {min_q}.")
        min_af_f = float(min_af)
        if not (0.0 <= min_af_f <= 1.0):
            raise ValueError(f"min_af must be in [0.0, 1.0], got {min_af_f}.")
        n_t = len(targets)
        if n_t == 0:
            return Seqs.empty()
        plain = Seqs(ids=targets.ids, seqs=targets.seqs, offsets=targets.offsets, lengths=targets.lengths)
        if len(self) == 0:
            return plain
        if int(self.seq_indices.max()) >= n_t:
            raise IndexError(f"Variants seq_indices out of bounds for targets batch of length {n_t}.")
        status, err_vi, out_seqs, out_offs, out_lens = NativeVariants.variants_apply(
            plain,
            self,
            min_qual=min_q,
            min_af=min_af_f,
            use_haplotype=haplotype_id is not None,
            haplotype_id=0 if haplotype_id is None else int(haplotype_id),
            verify_ref=bool(verify_ref),
        )
        if status == 1:
            raise ValueError(f"Variant {err_vi} interval is out of bounds for its target sequence.")
        if status == 2:
            raise ValueError(f"Variant {err_vi} reference allele does not match target sequence.")
        if status == 3:
            return plain
        return Seqs(ids=targets.ids, seqs=out_seqs, offsets=out_offs, lengths=out_lens)


# Iterative Read-Based Consensus Polisher Pipeline ---------------------------------------------------------------------
class Polisher(Pipeline[tuple[Seqs[Any], Seqs], Seqs]):
    r"""Iterative read-to-contig SNP and indel consensus polisher pipeline.

    Composes [`MapIndexer`][baclib.seq.align.mapper.MapIndexer],
    [`ReadMapper`][baclib.seq.align.mapper.ReadMapper],
    [`Variants.from_alignments`][baclib.seq.variants.Variants.from_alignments] (haploid
    [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) likelihood mode with paired-end
    overlap reconciliation and [Polypolish](https://github.com/rrwick/Polypolish)-style
    multi-mapper softmax weighting), and [`Variants.apply`][baclib.seq.variants.Variants.apply]
    across up to `rounds` polishing iterations, stopping early as soon as zero variants apply.

    Bind reads via `.bind_queries(reads)` to pipe after
    [`WalkSpeller`][baclib.seq.assembly.WalkSpeller]
    (`Assembler() | WalkSpeller() | Polisher().bind_queries(reads)`), or bind draft targets via
    `.bind_targets(contigs)` to pipe after [`ReadTrimmer`][baclib.seq.reads.qc.ReadTrimmer].

    Attributes:
        indexer: [`MapIndexer`][baclib.seq.align.mapper.MapIndexer] re-indexing target contigs at
            the start of each round.
        mapper: [`ReadMapper`][baclib.seq.align.mapper.ReadMapper] aligning reads to the current
            draft contigs (`aligner.emit_cigar` must be `True`).
        rounds: Maximum number of map, call, and patch iterations ($\ge 1$, early-stops on
            convergence).
        min_mapq: Minimum alignment `mapq` forwarded to `Variants.from_alignments` (0 allows
            weighted multi-mappers to polish repeated loci).
        min_baseq: Minimum numeric Phred base quality when `queries` is `Reads`.
        min_qual: Minimum Phred-scaled posterior variant quality required to patch a site.
        min_alt_count: Minimum weighted alternate observation count required to patch a site.
        min_af: Minimum weighted alternate allele frequency required to patch a site.
        deconvolve: If `True`, reweight multi-mapper alignments via length-normalized EM/VB
            deconvolution (`ReadMappings.deconvolve`) before calling variants on mixed-strain
            targets.
        alphabet: Complement-capable nucleotide [`Alphabet`][baclib.seq.alphabet.Alphabet].
        error_model: Platform [`ErrorModel`][baclib.seq.reads.error.ErrorModel], `"auto"` (resolve
            per-read `ReadInfo.CHEMISTRY` across single or hybrid batches), or `None` (neutral Phred).

    Examples:
        Polish a draft locus containing a point error and a 1-bp deletion back to the true sequence:

        ```python
        import numpy as np
        from baclib.seq.models import Seqs
        from baclib.seq.reads.models import Reads
        from baclib.seq.variants import Polisher

        rng = np.random.default_rng(12)
        truth = np.frombuffer(b"ACGT", dtype=np.uint8)[rng.integers(0, 4, size=240)].tobytes()
        alt_b = b"C" if truth[80:81] != b"C" else b"G"
        draft_seq = truth[:80] + alt_b + truth[81:150] + truth[151:]
        draft = Seqs.from_parts([b"KL1_draft"], [draft_seq])
        reads = Reads.from_parts([f"r{i}".encode() for i in range(6)], [truth] * 6)
        polished = Polisher(rounds=2)(reads, draft)
        assert bytes(polished[0].seq) == truth
        ```
    """

    streamable: ClassVar[bool] = False

    indexer: MapIndexer = MapIndexer()
    mapper: ReadMapper = ReadMapper()
    rounds: int = 1
    min_mapq: int = 0
    min_baseq: int = 13
    min_qual: float = 20.0
    min_alt_count: float = 2.0
    min_af: float = 0.5
    deconvolve: bool = False
    alphabet: Alphabet = Alphabet.DNA
    error_model: ErrorModel | Literal["auto"] | None = "auto"

    def __post_init__(self) -> None:
        if int(self.rounds) < 1:
            raise ValueError(f"Polisher rounds must be >= 1, got {self.rounds}.")
        if int(self.min_mapq) < 0:
            raise ValueError(f"Polisher min_mapq must be >= 0, got {self.min_mapq}.")
        if not (0 <= int(self.min_baseq) <= 93):
            raise ValueError(f"Polisher min_baseq must be in [0, 93], got {self.min_baseq}.")
        if float(self.min_qual) < 0.0 or not np.isfinite(float(self.min_qual)):
            raise ValueError(f"Polisher min_qual must be finite and >= 0.0, got {self.min_qual}.")
        if float(self.min_alt_count) < 0.0 or not np.isfinite(float(self.min_alt_count)):
            raise ValueError(f"Polisher min_alt_count must be finite and >= 0.0, got {self.min_alt_count}.")
        if not (0.0 <= float(self.min_af) <= 1.0):
            raise ValueError(f"Polisher min_af must be in [0.0, 1.0], got {self.min_af}.")
        if self.mapper.aligner is None or not self.mapper.aligner.emit_cigar:
            raise ValueError("Polisher requires mapper.aligner with emit_cigar=True.")
        if self.error_model is not None and self.error_model != "auto" and not isinstance(self.error_model, ErrorModel):
            raise TypeError(
                f"Polisher error_model must be an ErrorModel, 'auto', or None, got {type(self.error_model).__name__}."
            )
        super().__post_init__()

    def __call__(self, queries: Seqs[Any], targets: Seqs[Any]) -> Seqs[Any]:
        r"""Iteratively map `queries` onto `targets`, call haploid variants, and patch `targets`.

        Args:
            queries: Read [`Reads`][baclib.seq.reads.models.Reads] or [`Seqs`][baclib.seq.models.Seqs]
                batch providing polishing evidence.
            targets: Draft contig or locus [`Seqs`][baclib.seq.models.Seqs] batch to polish.

        Returns:
            Polished [`Seqs`][baclib.seq.models.Seqs] batch aligned 1-to-1 with `targets`.

        Raises:
            ValueError: If `self.alphabet` does not support reverse-strand alignments or if a
                called variant fails reference verification against `targets`.
        """
        if len(targets) == 0:
            return Seqs.empty()
        cur = Seqs(ids=targets.ids, seqs=targets.seqs, offsets=targets.offsets, lengths=targets.lengths)
        if len(queries) == 0:
            return cur
        for _ in range(int(self.rounds)):
            index = self.indexer(cur)
            mappings = self.mapper(queries, index)
            if len(mappings) == 0:
                break
            if self.deconvolve:
                mappings, _ = mappings.deconvolve(len(cur), target_lengths=cur.lengths)
            variants = Variants.from_alignments(
                queries,
                cur,
                mappings,
                alphabet=self.alphabet,
                min_mapq=int(self.min_mapq),
                min_baseq=int(self.min_baseq),
                mode="haploid",
                min_qual=float(self.min_qual),
                min_alt_count=float(self.min_alt_count),
                min_af=float(self.min_af),
                phasing="none",
                error_model=self.error_model,
            )
            if len(variants) == 0:
                break
            nxt = variants.apply(cur, verify_ref=True)
            if nxt == cur:
                break
            cur = nxt
        return cur
