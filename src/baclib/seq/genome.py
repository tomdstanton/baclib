r"""Bidirected gene synteny graphs and annotated genomic sequence containers.

Prokaryotic chromosomes and plasmids organize functionally coupled genes into dense,
strand-oriented operons, frequently featuring overlapping stop/start codons (such as the
canonical $-4\text{ bp}$ ATGA overlap), nested features, and circular replicons whose coding
sequences can span the linear coordinate origin 0/L. This module provides two complementary
Structure-of-Arrays (SoA) representations built on [`Graphs`][baclib.graph.models.Graphs] and
[`RaggedBatch`][baclib.struct.RaggedBatch]:

- [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] / [`AnnotatedSeq`][baclib.seq.genome.AnnotatedSeq]:
  Pairs nucleotide replicon [`Seqs`][baclib.seq.models.Seqs], per-record `circular` topology
  flags, and ragged [`Features`][baclib.seq.models.Features] annotations (CDS, rRNA, tRNA,
  regulatory boxes) loaded from [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) or
  [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) or built
  in memory. Supports origin-spanning circular interval extraction ($0 \le s < L < e$ wrapped
  modulo $L$) and multi-table genetic code translation honoring codon_start, transl_table, and
  pseudogene readthrough.
- [`Genomes`][baclib.seq.genome.Genomes] / [`Genome`][baclib.seq.genome.Genome]:
  Compiles annotated features into
  [Compressed Sparse Row (CSR)](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
  bidirected synteny graphs with 32-bit [`GeneNode`][baclib.seq.genome.GeneNode] vertices and
  64-bit [`GeneEdge`][baclib.seq.genome.GeneEdge] edges for operon walking, pangenome gene-order
  comparison, and graph neural network pipelines.

Mathematical Model:
    Within each contig, features sorted by `(start, -end)` are partitioned by an $O(N)$
    outer-envelope sweep into a sequential outer synteny chain plus contained host-child
    attachments. Between consecutive outer-envelope features $u = [s_u, e_u, \sigma_u)$ and
    $v = [s_v, e_v, \sigma_v)$ with strands $\sigma_u, \sigma_v \in \{+1, -1\}$:

    - **Intergenic gap**: $g_{uv} = s_v - e_u$ (negative when overlapping, clamped in magnitude
      to `GeneEdge.MAX_DISTANCE`).
    - **Reading-frame delta**: $\Delta f = g_{uv} \bmod 3 \in \{0, 1, 2\}$ for codirectional
      pairs (`GeneEdge.SRC_3P != GeneEdge.TGT_3P`), or `GeneEdge.OPPOSITE_FRAME_DELTA` for
      convergent/divergent pairs.
    - **Circular wrap-around**: On circular replicons of length $L$, the terminal outer
      feature connects across 0/L to the first feature with gap $g = (L - e_{\text{last}}) +
      s_{\text{first}}$.
    - **Quantized node length**: Encoded in 10 bits at 12 bp (4 aa) resolution:
      $\text{bin} = \min(\lfloor (\ell_{\text{bp}} + 6) / 12 \rfloor, 1023)$.

Examples:
    Compile a circular replicon with an origin-spanning CDS into `AnnotatedSeqs`, translate
    proteins, and inspect its circular synteny graph in `Genomes`:

    ```python
    from baclib.interval import Interval, Strand
    from baclib.seq.genome import AnnotatedSeqs
    from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs

    # 30 bp circular mini-replicon: dnaA at [3, 15, +], cirA spanning origin [21, 33, +]
    seq = b"AAA" + b"ATGGCTGCTTAA" + b"CCCCCC" + b"ATGTTTTAA"
    # Place cirA stop codon `TAA` at [0, 3) by rotating so [21, 33) wraps around length 30
    circ_dna = b"TAA" + b"ATGGCTGCTTAA" + b"CCCCCC" + b"ATGTTTTTT"
    feats = Features.from_list(
        [
            Feature(FeatureKey.CDS, Interval(3, 15, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"dnaA"})),
            Feature(FeatureKey.CDS, Interval(21, 33, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"cirA"})),
        ]
    )
    ann = AnnotatedSeqs.from_parts(Seqs.from_parts([b"NC_000913.3"], [circ_dna]), [feats], circular=True)
    prots = ann.translate()
    assert [bytes(prots[i].seq) for i in range(len(prots))] == [b"MAA", b"MFF"]

    genomes = ann.to_genomes()
    assert len(genomes) == 1
    assert genomes[0].is_circular is True
    assert genomes.sense_edges()[0].nnz == 2
    ```
"""

from collections.abc import Iterable, Sequence
from dataclasses import field
from enum import IntEnum
from typing import Any, ClassVar, Self

import numpy as np

from baclib._native.loader import Native
from baclib._native.seq import NativeSeq
from baclib.arrow import Arrow
from baclib.bitfield import BitField
from baclib.coloring import ColoredBase, ColorSets
from baclib.graph.models import Edge, Graph, Graphs, Node
from baclib.hashing import KeyedBase
from baclib.interval import Intervals, Strand
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seq, Seqs
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types


class IntergenicOrientation(IntEnum):
    r"""Relative transcriptional orientation between two positionally adjacent features in [`GeneEdge`][baclib.seq.genome.GeneEdge].

    Attributes:
        CODIRECTIONAL: Tandem same-strand transcription ($\to\to$ or $\leftarrow\leftarrow$,
            `GeneEdge.SRC_3P != GeneEdge.TGT_3P`).
        CONVERGENT: Tail-to-tail opposing transcription ($\to\leftarrow$, `GeneEdge.SRC_3P` and
            `GeneEdge.TGT_3P` both set).
        DIVERGENT: Head-to-head bidirectional promoter orientation ($\leftarrow\to$,
            `GeneEdge.SRC_3P` and `GeneEdge.TGT_3P` both clear).
    """

    CODIRECTIONAL = 0
    CONVERGENT = 1
    DIVERGENT = 2


class GeneEdge(Edge, total_bits=64):
    r"""64-bit bit-packed bidirected positional synteny edge stored in [`Genomes`][baclib.seq.genome.Genomes].

    Encodes transcriptional pole attachment (`SRC_3P`, `TGT_3P`), translational reading-frame
    offset (`FRAME_DELTA`), signed intergenic distance (`IS_OVERLAP`, `DISTANCE`), integer
    support `WEIGHT`, and assembly-bridged `IS_CROSS_CONTIG` status in the lower 32 bits,
    with endpoint vertex indices packed in the upper bits via [`Edge`][baclib.graph.models.Edge].

    Attributes:
        SRC_3P: 1-bit source pole flag (bit 1): 1 if the arc exits the source's $3'$ end, 0 if it
            exits the $5'$ end.
        TGT_3P: 1-bit target pole flag (bit 2): 1 if the arc enters the target's $3'$ end, 0 if
            it enters the $5'$ end.
        FRAME_DELTA: 2-bit phase offset (bits 3-4): `gap % 3` in 0, 1, 2 for codirectional pairs,
            or `OPPOSITE_FRAME_DELTA` for opposite-strand pairs.
        IS_OVERLAP: 1-bit overlap sign bit (bit 5): 1 when `gap < 0` (overlapping intervals).
        DISTANCE: 15-bit absolute intergenic distance $|g|$ in base pairs (bits 6-20, clamped to
            `MAX_DISTANCE`).
        WEIGHT: 10-bit integer edge weight (bits 21-30, clamped to `MAX_WEIGHT`).
        IS_CROSS_CONTIG: 1-bit flag (bit 31) set when the link bridges two contigs via
            [`Assemblies.to_genomes`][baclib.seq.assembly.Assemblies.to_genomes].
        MAX_DISTANCE: Maximum encodable absolute distance in base pairs.
        MAX_WEIGHT: Maximum encodable edge weight.
        OPPOSITE_FRAME_DELTA: Sentinel `FRAME_DELTA` value for opposite-strand edges.
    """

    __slots__ = ()
    SRC_3P = BitField(shift=1, width=1)
    TGT_3P = BitField(shift=2, width=1)
    FRAME_DELTA = BitField(shift=3, width=2)
    IS_OVERLAP = BitField(shift=5, width=1)
    DISTANCE = BitField(shift=6, width=15)
    WEIGHT = BitField(shift=21, width=10)
    IS_CROSS_CONTIG = BitField(shift=31, width=1)

    MAX_DISTANCE: ClassVar[int] = DISTANCE.max_val
    MAX_WEIGHT: ClassVar[int] = WEIGHT.max_val
    OPPOSITE_FRAME_DELTA: ClassVar[int] = 3
    _match_mask: ClassVar[int] = int(SRC_3P.mask | TGT_3P.mask)
    _bidir_mode: ClassVar[int] = 2

    def __new__(
        cls,
        source: int = 0,
        target: int | None = None,
        edge_type: int | None = None,
        *,
        orientation: IntergenicOrientation | int = IntergenicOrientation.CODIRECTIONAL,
        src_3p: bool | None = None,
        tgt_3p: bool | None = None,
        frame_delta: int | None = None,
        gap: int = 0,
        directed: bool = False,
        weight: int = 1,
        is_cross_contig: bool = False,
    ) -> Self:
        r"""Pack bidirected gene-synteny endpoints, pole orientation, and signed gap into a `GeneEdge`.

        Args:
            source: 0-based source vertex index, or a raw packed 64-bit word when `target`
                and `edge_type` are both `None`.
            target: 0-based target vertex index.
            edge_type: Pre-packed 32-bit lower edge payload overriding orientation, gap, and
                weight arguments.
            orientation: [`IntergenicOrientation`][baclib.seq.genome.IntergenicOrientation]
                used to derive `(src_3p, tgt_3p)` when both pole flags are `None`.
            src_3p: Explicit source pole flag (`True` for $3'$, `False` for $5'$).
            tgt_3p: Explicit target pole flag (`True` for $3'$, `False` for $5'$).
            frame_delta: Explicit 2-bit phase offset (`gap % 3` for codirectional or
                `OPPOSITE_FRAME_DELTA` for opposite-strand pairs when `None`).
            gap: Signed intergenic spacing in base pairs (negative denotes overlap).
            directed: Whether the edge is stored as directed.
            weight: Non-negative integer weight clamped to 0 through `MAX_WEIGHT`.
            is_cross_contig: Whether the edge bridges across assembly contigs.

        Returns:
            A 64-bit bit-packed [`GeneEdge`][baclib.seq.genome.GeneEdge] integer.

        Raises:
            ValueError: If `source` or `target` is negative.
        """
        if target is None and edge_type is None:
            return super().__new__(cls, int(source))
        src, tgt = int(source), (0 if target is None else int(target))
        if src < 0 or tgt < 0:
            raise ValueError(f"{cls.__name__} endpoints must be non-negative, got ({src}, {tgt}).")
        if edge_type is not None:
            payload = int(edge_type) & 0xFFFFFFFF
        else:
            gap_i = int(gap)
            if src_3p is None and tgt_3p is None:
                orient = IntergenicOrientation(int(orientation))
                s3, t3 = int(orient != IntergenicOrientation.DIVERGENT), int(orient == IntergenicOrientation.CONVERGENT)
            else:
                s3, t3 = int(True if src_3p is None else bool(src_3p)), int(False if tgt_3p is None else bool(tgt_3p))
            fd_def = gap_i % 3 if s3 != t3 else cls.OPPOSITE_FRAME_DELTA
            f_delta = fd_def if frame_delta is None else (int(frame_delta) & cls.FRAME_DELTA.max_val)
            payload = (
                cls.DIRECTED.pack(int(bool(directed)))
                | cls.SRC_3P.pack(s3)
                | cls.TGT_3P.pack(t3)
                | cls.FRAME_DELTA.pack(f_delta)
                | cls.IS_OVERLAP.pack(int(gap_i < 0))
                | cls.DISTANCE.pack(min(abs(gap_i), cls.MAX_DISTANCE))
                | cls.WEIGHT.pack(min(max(int(weight), 0), cls.MAX_WEIGHT))
                | cls.IS_CROSS_CONTIG.pack(int(bool(is_cross_contig)))
            )
        return super().__new__(cls, payload | cls.SOURCE.pack(src) | cls.TARGET.pack(tgt))

    @property
    def src_3p(self) -> bool:
        r"""Whether this arc attaches to the source feature's $3'$ end (`False` indicates $5'$)."""
        return bool(GeneEdge.SRC_3P.extract(self))

    @property
    def tgt_3p(self) -> bool:
        r"""Whether this arc attaches to the target feature's $3'$ end (`False` indicates $5'$)."""
        return bool(GeneEdge.TGT_3P.extract(self))

    @property
    def orientation(self) -> IntergenicOrientation:
        r"""Relative [`IntergenicOrientation`][baclib.seq.genome.IntergenicOrientation] derived from `(src_3p, tgt_3p)`."""
        s, t = int(self.src_3p), int(self.tgt_3p)
        return IntergenicOrientation((1 - (s ^ t)) * (2 - s))

    @property
    def is_cross_contig(self) -> bool:
        r"""Whether this synteny edge bridges across distinct assembly contigs."""
        return bool(GeneEdge.IS_CROSS_CONTIG.extract(self))

    @property
    def is_overlap(self) -> bool:
        r"""Whether the two linked feature intervals overlap (`gap < 0`)."""
        return bool(GeneEdge.IS_OVERLAP.extract(self))

    @property
    def gap(self) -> int:
        r"""Signed intergenic spacing in base pairs (negative for overlapping features)."""
        d = int(self.DISTANCE)
        return -d if self.is_overlap else d

    def __repr__(self) -> str:
        arrow = "->" if self.directed else "--"
        cross = ", cross_contig=True" if self.is_cross_contig else ""
        return (
            f"{self.__class__.__name__}({self.source}{arrow}{self.target}, orientation={self.orientation.name}, "
            f"gap={self.gap}, frame_delta={int(self.FRAME_DELTA)}, weight={self.weight}{cross})"
        )


class GeneNode(Node, total_bits=32):
    r"""32-bit bit-packed gene or feature vertex word stored in [`Genomes.node_types`][baclib.seq.genome.Genomes].

    Packs strand orientation, annotation quality flags (partial, frameshifted, split, pseudo),
    a 10-bit quantized length in 4 aa (12 bp) increments, and a 17-bit orthologous family/cluster
    `ID` into a single 32-bit word.

    Attributes:
        STRAND: 1-bit genomic strand flag (bit 0): 1 for forward (+), 0 for reverse (-).
        IS_PARTIAL: 1-bit truncated/partial CDS flag (bit 1).
        IS_FRAMESHIFTED: 1-bit frameshift or ribosomal-slippage flag (bit 2).
        IS_SPLIT: 1-bit contig-edge split-gene flag (bit 3).
        IS_PSEUDO: 1-bit pseudogene flag (bit 4).
        LENGTH: 10-bit quantized length bin (bits 5-14) in units of `LENGTH_STEP_AA` aa
            (`LENGTH_STEP_BP` bp), up to `MAX_LENGTH_BINS`.
        ID: 17-bit orthologous cluster or gene-family identifier (bits 15-31, up to `MAX_ID`).
        LENGTH_STEP_AA: Quantization bin width in amino acids.
        LENGTH_STEP_BP: Quantization bin width in base pairs.
        MAX_LENGTH_BINS: Maximum representable length bin.
        MAX_ID: Maximum representable gene/cluster ID.
    """

    __slots__ = ()
    STRAND = BitField(shift=0, width=1)
    IS_PARTIAL = BitField(shift=1, width=1)
    IS_FRAMESHIFTED = BitField(shift=2, width=1)
    IS_SPLIT = BitField(shift=3, width=1)
    IS_PSEUDO = BitField(shift=4, width=1)
    LENGTH = BitField(shift=5, width=10)
    ID = BitField(shift=15, width=17)

    LENGTH_STEP_AA: ClassVar[int] = 4
    LENGTH_STEP_BP: ClassVar[int] = 12
    MAX_LENGTH_BINS: ClassVar[int] = LENGTH.max_val
    MAX_ID: ClassVar[int] = ID.max_val

    def __new__(
        cls,
        val: int | None = None,
        *,
        id: int = 0,
        length_aa: int | None = None,
        length_bp: int | None = None,
        strand: Strand | int = Strand.FORWARD,
        is_partial: bool = False,
        is_frameshifted: bool = False,
        is_split: bool = False,
        is_pseudo: bool = False,
    ) -> Self:
        r"""Pack gene strand, quality flags, quantized length, and cluster ID into a `GeneNode`.

        Args:
            val: Raw packed 32-bit vertex word wrapped directly when all keyword arguments remain
                at their defaults.
            id: Non-negative orthologous cluster ID clamped to 0 through `MAX_ID`.
            length_aa: Protein length in amino acids (quantized in 4 aa bins; takes precedence
                over `length_bp`).
            length_bp: Nucleotide length in base pairs (quantized in 12 bp bins).
            strand: Genomic [`Strand`][baclib.interval.Strand] (non-negative for forward,
                negative for reverse).
            is_partial: Mark feature as truncated/partial.
            is_frameshifted: Mark feature as frameshifted or undergoing ribosomal slippage.
            is_split: Mark feature as split across contig boundaries.
            is_pseudo: Mark feature as a pseudogene.

        Returns:
            A 32-bit bit-packed [`GeneNode`][baclib.seq.genome.GeneNode] integer.
        """
        is_raw = id == 0 and length_aa is None and length_bp is None and strand == Strand.FORWARD
        if val is not None and is_raw and not (is_partial or is_frameshifted or is_split or is_pseudo):
            return super().__new__(cls, int(val) & 0xFFFFFFFF)
        step = cls.LENGTH_STEP_AA if length_aa is not None else cls.LENGTH_STEP_BP
        raw_l = length_aa if length_aa is not None else length_bp
        len_bins = 0 if raw_l is None else min(max((int(raw_l) + step // 2) // step, 0), cls.MAX_LENGTH_BINS)
        packed = (
            cls.STRAND.pack(0 if int(strand) < 0 else 1)
            | cls.IS_PARTIAL.pack(int(bool(is_partial)))
            | cls.IS_FRAMESHIFTED.pack(int(bool(is_frameshifted)))
            | cls.IS_SPLIT.pack(int(bool(is_split)))
            | cls.IS_PSEUDO.pack(int(bool(is_pseudo)))
            | cls.LENGTH.pack(len_bins)
            | cls.ID.pack(min(max(int(id), 0), cls.MAX_ID))
        )
        return super().__new__(cls, packed)

    @property
    def strand(self) -> Strand:
        r"""Genomic [`Strand`][baclib.interval.Strand] orientation (`Strand.FORWARD` or `Strand.REVERSE`)."""
        return Strand.FORWARD if GeneNode.STRAND.extract(self) != 0 else Strand.REVERSE

    @property
    def is_partial(self) -> bool:
        r"""Whether the feature is flagged as truncated or incomplete at a contig boundary."""
        return bool(GeneNode.IS_PARTIAL.extract(self))

    @property
    def is_frameshifted(self) -> bool:
        r"""Whether the feature carries a frameshift or ribosomal-slippage annotation."""
        return bool(GeneNode.IS_FRAMESHIFTED.extract(self))

    @property
    def is_split(self) -> bool:
        r"""Whether the feature is marked as split across assembly fragments."""
        return bool(GeneNode.IS_SPLIT.extract(self))

    @property
    def is_pseudo(self) -> bool:
        r"""Whether the feature is annotated as a pseudogene."""
        return bool(GeneNode.IS_PSEUDO.extract(self))

    @property
    def length_aa(self) -> int:
        r"""Quantized feature length in amino acids (`int(self.LENGTH) * LENGTH_STEP_AA`)."""
        return int(self.LENGTH) * self.LENGTH_STEP_AA

    def __repr__(self) -> str:
        s_ch = "+" if self.strand == Strand.FORWARD else "-"
        vals = (self.is_partial, self.is_frameshifted, self.is_split, self.is_pseudo)
        fl = "".join(f"|{k}" for k, v in zip(("partial", "fs", "split", "pseudo"), vals, strict=True) if v)
        return f"{self.__class__.__name__}(id={int(self.ID)}, len_aa={self.length_aa}, strand={s_ch}{fl})"


class Genome[B: Genomes = Any](Graph[B]):
    r"""Zero-copy [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) cursor view of one bidirected gene/feature synteny graph in [`Genomes`][baclib.seq.genome.Genomes].

    Attributes:
        name: ASCII genome or replicon identifier bytes.
        length_bp: Total sequence span of the genome record in base pairs.
        is_circular: Whether every replicon contig in this genome record is circular.
    """

    __slots__ = ()
    _batch: B
    _node_cls: ClassVar[type[Any]] = GeneNode
    _edge_cls: ClassVar[type[Edge]] = GeneEdge
    _type_mask: ClassVar[int] = int(GeneNode.ID.mask)
    name: Column[bytes] = Column("names", bytes)
    length_bp: Column[int] = Column("lengths_bp", int)
    is_circular: Column[bool] = Column("circular", bool)

    @property
    def contig_indices(self) -> Types.UInt32Array:
        r"""Zero-copy view of source contig indices for each vertex in this genome."""
        return self._node_slice(self._batch.contig_indices)

    @property
    def intervals(self) -> Intervals:
        r"""Zero-copy [`Intervals`][baclib.interval.Intervals] slice of feature coordinates in this genome."""
        return self._node_batch_slice(self._batch.intervals)

    @property
    def seqs(self) -> Seqs:
        r"""Zero-copy [`Seqs`][baclib.seq.models.Seqs] slice of extracted feature nucleotide sequences."""
        return self._node_batch_slice(self._batch.seqs)

    @property
    def features(self) -> Features:
        r"""Zero-copy [`Features`][baclib.seq.models.Features] slice of rich feature annotations."""
        return self._node_batch_slice(self._batch.features)

    @property
    def color_ids(self) -> Types.UInt32Array:
        r"""Zero-copy view of row indices into `Genomes.color_sets` ([`ColorSets`][baclib.coloring.ColorSets])."""
        return self._node_slice(self._batch.color_ids)


class Genomes[T: Genome = Genome](Graphs[T], ColoredBase, KeyedBase):
    r"""[CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) Structure-of-Arrays (SoA) batch of bidirected gene and feature synteny graphs.

    Represents one or more bacterial chromosomes, plasmids, or multi-contig draft genomes as
    bidirected positional CSR graphs where vertices are [`GeneNode`][baclib.seq.genome.GeneNode]
    words and edges are [`GeneEdge`][baclib.seq.genome.GeneEdge] intergenic arcs carrying
    orientation, signed gap, reading-frame delta, and cross-contig flags.

    Graph construction in [Rust](https://www.rust-lang.org/) runs in parallel per genome in
    $O(N \log N)$ time: features are stably ordered within each contig by `(start, -end)`,
    outer-envelope neighbors are chained sequentially while nested features attach to their
    enclosing host, circular replicons wrap across the replication origin 0/L, and
    assembly-projected batches bridge contig breaks via bounded
    [Dijkstra](https://en.wikipedia.org/wiki/Dijkstra%27s_algorithm) search.

    Attributes:
        contig_indices: 0-based source contig index per vertex.
        color_ids: Row index into `color_sets` per vertex.
        features: Node-aligned [`Features`][baclib.seq.models.Features] batch (or empty).
        intervals: Node-aligned [`Intervals`][baclib.interval.Intervals] coordinates (or empty).
        seqs: Node-aligned extracted coding/feature nucleotide [`Seqs`][baclib.seq.models.Seqs]
            (or empty).
        names: Per-genome identifiers (`len(names) == len(self)`).
        lengths_bp: Total genome lengths in base pairs.
        circular: Boolean mask indicating whether each genome consists solely of circular
            replicons.
        color_sets: Shared [`ColorSets`][baclib.coloring.ColorSets] table of unique sorted
            sample/genome color subsets.

    Examples:
        Construct a two-gene operon from raw features and inspect sense-strand synteny:

        ```python
        from baclib.interval import Interval, Strand
        from baclib.seq.genome import Genomes, IntergenicOrientation
        from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers

        feats = Features.from_list(
            [
                Feature(FeatureKey.CDS, Interval(100, 700, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"recA"})),
                Feature(FeatureKey.CDS, Interval(696, 1100, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"recX"})),
            ]
        )
        genomes = Genomes.from_features(feats, names=[b"K12_locus"], contig_lengths=[1500])
        sense = genomes.sense_edges()
        assert len(genomes) == 1
        assert sense.edge_gaps.tolist() == [-4]
        assert sense.edge_orientations.tolist() == [int(IntergenicOrientation.CODIRECTIONAL)]
        ```
    """

    _node_fields: ClassVar[tuple[str, ...]] = ("contig_indices", "color_ids", "intervals", "seqs", "features")
    _record_fields: ClassVar[tuple[str, ...]] = ("names", "lengths_bp", "circular")
    _key_field: ClassVar[str] = "names"
    _key_skip_empty: ClassVar[bool] = True
    _view_type: ClassVar[type[Any] | None] = Genome
    _type_mask: ClassVar[int] = int(GeneNode.ID.mask)

    contig_indices: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    color_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    features: Features = field(default_factory=Features.empty)
    intervals: Intervals = field(default_factory=Intervals.empty)
    seqs: Seqs = field(default_factory=Seqs.empty)
    names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    lengths_bp: Types.Int64Array = field(default_factory=lambda: Types.EMPTY_I64)
    circular: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    color_sets: ColorSets = field(default_factory=ColorSets.empty)

    def __post_init__(self) -> None:
        if (nv := len(self.node_types)) > 0:
            if len(self.contig_indices) == 0:
                object.__setattr__(self, "contig_indices", np.zeros(nv, dtype=np.uint32))
            if len(self.color_ids) == 0:
                object.__setattr__(self, "color_ids", np.zeros(nv, dtype=np.uint32))
            if len(self.intervals) == 0 and len(self.features) == nv:
                object.__setattr__(self, "intervals", self.features.intervals)
        for fname, child in (("intervals", self.intervals), ("seqs", self.seqs), ("features", self.features)):
            if len(child) != 0 and len(child) != nv:
                raise ValueError(f"Genomes.{fname} length ({len(child)}) must match node_types ({nv}) or be empty.")
        if (ng := max(len(self.node_offsets) - 1, 0)) > 0:
            for fname, dt in (("names", "|S1"), ("lengths_bp", np.int64), ("circular", np.bool_)):
                val = getattr(self, fname)
                if len(val) == 0:
                    object.__setattr__(self, fname, np.zeros(ng, dtype=dt))
                elif len(val) != ng:
                    raise ValueError(f"Genomes.{fname} length ({len(val)}) must match batch length ({ng}).")
        super().__post_init__()

    @property
    def active_intervals(self) -> Intervals:
        r"""Active [`Intervals`][baclib.interval.Intervals] slice aligned with nodes spanned by `node_offsets`."""
        return self._active_node_batch(self.intervals)

    @property
    def active_seqs(self) -> Seqs:
        r"""Active [`Seqs`][baclib.seq.models.Seqs] slice aligned with nodes spanned by `node_offsets`."""
        return self._active_node_batch(self.seqs)

    @property
    def active_features(self) -> Features:
        r"""Active [`Features`][baclib.seq.models.Features] slice aligned with nodes spanned by `node_offsets`."""
        return self._active_node_batch(self.features)

    def _infer_partial_5p(self, nt_seqs: Seqs, stop_mask_64: Types.UInt8Array) -> Types.BoolArray:
        is_part = GeneNode.IS_PARTIAL.extract_array(self.active_node_types) != np.uint32(0)
        if not bool(np.any(is_part)) or len(ivs := self.active_intervals) != len(nt_seqs):
            return is_part
        part_5p, p_idx = is_part.copy(), np.flatnonzero(is_part)
        lens, offs = nt_seqs.lengths[p_idx], nt_seqs.offsets[p_idx]
        has_stop = np.zeros(len(p_idx), dtype=np.bool_)
        if bool(np.any(full3 := (lens >= 3) & ((lens % 3) == 0))):
            f_pos = np.flatnonzero(full3)
            last_off, lut = offs[f_pos] + lens[f_pos] - 3, Alphabet.DNA.kmer_lut
            b0 = lut[nt_seqs.seqs[last_off]].astype(np.int32)
            b1 = lut[nt_seqs.seqs[last_off + 1]].astype(np.int32)
            b2 = lut[nt_seqs.seqs[last_off + 2]].astype(np.int32)
            if bool(np.any(ok3 := (b0 < 4) & (b1 < 4) & (b2 < 4))):
                has_stop[f_pos[ok3]] = stop_mask_64[(b0[ok3] << 4) | (b1[ok3] << 2) | b2[ok3]] != 0
        part_5p[p_idx[(~has_stop) & (ivs.strands[p_idx] >= 0) & (ivs.starts[p_idx] > 0)]] = False
        return part_5p

    def translate(self, code: GeneticCode | None = None, *, to_stop: bool = True, init_met: bool = True) -> Seqs:
        r"""Translate active node coding DNA [`Seqs`][baclib.seq.models.Seqs] into protein sequences.

        When `code` is `None`, inspects per-feature transl_table qualifiers on `active_features`
        (supporting [NCBI genetic code tables](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
        1, 4, and 11) and falls back to `GeneticCode.BACTERIAL` (table 11). When `init_met=True`,
        patches non-5'-partial bacterial alternative start codons (GTG, TTG, etc.) to initiator
        methionine (M).

        Args:
            code: Explicit [`GeneticCode`][baclib.seq.alphabet.GeneticCode] overriding any
                per-feature transl_table qualifiers (`None` auto-dispatches per feature).
            to_stop: If `True`, halt translation at the first in-frame stop codon.
            init_met: If `True`, translate complete 5' initiation codons as M following
                prokaryotic fMet initiation rules.

        Returns:
            A [`Seqs`][baclib.seq.models.Seqs] batch of translated amino-acid sequences aligned
            1-to-1 with `self.active_seqs`.

        Examples:
            Translate a bacterial CDS initiating with GTG into initiator M:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.seq.genome import Genomes
            from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs

            feats = Features.from_list(
                [Feature(FeatureKey.CDS, Interval(0, 12, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"dnaA"}))]
            )
            cds = Seqs.from_parts([b"dnaA"], [b"GTGGCTGCTTAA"])
            g = Genomes.from_features(feats, seqs=cds, contig_lengths=[12])
            prots = g.translate()
            assert bytes(prots[0].seq) == b"MAA"
            ```
        """
        if (m := len(nt_seqs := self.active_seqs)) == 0:
            return Seqs.empty()
        tbl_ids: Types.Int32Array | None = None
        if code is None and len(af := self.active_features) == m:
            tt_q = af._first_qualifier_indices((b"transl_table",))
            if bool(np.any(tt_q >= 0)):
                tbl_ids = np.full(m, 11, dtype=np.int32)
                tt_locs = np.flatnonzero(tt_q >= 0)
                parsed = AnnotatedSeqs._parse_uint_qualifiers(af.qualifiers, tt_q[tt_locs])
                ok = (parsed == 1) | (parsed == 4) | (parsed == 11)
                tbl_ids[tt_locs[ok]] = parsed[ok]
        uniq = np.unique(tbl_ids) if tbl_ids is not None else np.empty(0, dtype=np.int32)
        if len(uniq) <= 1:
            eff = GeneticCode.from_table(int(uniq[0])) if len(uniq) == 1 else (code or GeneticCode.BACTERIAL)
            prots = nt_seqs.translate(code=eff, to_stop=to_stop)
            return (
                eff.patch_initiator_met(nt_seqs, prots, self._infer_partial_5p(nt_seqs, eff.stop_mask_64))
                if init_met
                else prots
            )
        assert tbl_ids is not None
        parts: list[tuple[Types.Int32Array, Seqs]] = []
        for tbl in uniq:
            t_code, idx = GeneticCode.from_table(int(tbl)), np.flatnonzero(tbl_ids == tbl).astype(np.int32)
            sub_nt = nt_seqs[idx]
            sub_aa = sub_nt.translate(code=t_code, to_stop=to_stop)
            if init_met:
                sub_aa = t_code.patch_initiator_met(
                    sub_nt, sub_aa, self._infer_partial_5p(nt_seqs, t_code.stop_mask_64)[idx]
                )
            parts.append((idx, sub_aa))
        merged = Seqs.concat([p[1] for p in parts])[np.argsort(np.concatenate([p[0] for p in parts])).astype(np.int32)]
        return Seqs(ids=nt_seqs.ids, seqs=merged.seqs, offsets=merged.offsets, lengths=merged.lengths)

    @property
    def ids(self) -> Types.UInt32Array:
        r"""17-bit [`GeneNode.ID`][baclib.seq.genome.GeneNode] cluster identifiers across active nodes."""
        return GeneNode.ID.extract_array(self.active_node_types)

    @property
    def is_split(self) -> Types.BoolArray:
        r"""Boolean mask of active vertices carrying the `GeneNode.IS_SPLIT` flag."""
        return GeneNode.IS_SPLIT.extract_array(self.active_node_types).astype(np.bool_)

    @property
    def edge_orientations(self) -> Types.UInt8Array:
        r"""[`IntergenicOrientation`][baclib.seq.genome.IntergenicOrientation] codes across active [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) edges."""
        et = self.active_edge_types
        s, t = GeneEdge.SRC_3P.extract_array(et), GeneEdge.TGT_3P.extract_array(et)
        return ((np.uint32(1) - (s ^ t)) * (np.uint32(2) - s)).astype(np.uint8)

    @property
    def is_sense_edges(self) -> Types.BoolArray:
        r"""Boolean mask of active edges representing $5' \to 3'$ codirectional transcription (`GeneEdge.SRC_3P` set, `GeneEdge.TGT_3P` clear)."""
        et = self.active_edge_types
        return (GeneEdge.SRC_3P.extract_array(et) != np.uint32(0)) & (GeneEdge.TGT_3P.extract_array(et) == np.uint32(0))

    @property
    def is_cross_contig_edges(self) -> Types.BoolArray:
        r"""Boolean mask of active edges bridging across assembly contig links (`GeneEdge.IS_CROSS_CONTIG`)."""
        return GeneEdge.IS_CROSS_CONTIG.extract_array(self.active_edge_types) != np.uint32(0)

    @property
    def edge_frame_deltas(self) -> Types.UInt8Array:
        r"""[`GeneEdge.FRAME_DELTA`][baclib.seq.genome.GeneEdge] phase offsets (0, 1, 2, or 3 for opposite-strand)."""
        return GeneEdge.FRAME_DELTA.extract_array(self.active_edge_types).astype(np.uint8)

    @property
    def edge_gaps(self) -> Types.Int32Array:
        r"""Signed intergenic gaps in base pairs (negative for overlaps) across active edges."""
        et = self.active_edge_types
        dist = GeneEdge.DISTANCE.extract_array(et).astype(np.int32)
        return np.where(GeneEdge.IS_OVERLAP.extract_array(et) != np.uint32(0), -dist, dist)

    @classmethod
    def _coerce_id_array(cls, ids: Any, n_nodes: int, *, assign_singletons: bool = True) -> Types.UInt32Array:
        if (cluster_ids := getattr(ids, "cluster_ids", None)) is not None:
            c_arr = np.ascontiguousarray(cluster_ids, dtype=np.int64).ravel()
            if len(c_arr) != n_nodes:
                raise ValueError(f"Clusters length ({len(c_arr)}) must match total_nodes ({n_nodes}).")
            return NativeSeq.genomes_resolve_cluster_ids(c_arr, bool(assign_singletons))
        arr = np.ascontiguousarray(
            np.asarray(list(ids) if not isinstance(ids, np.ndarray) else ids, dtype=np.int64).ravel()
        )
        if len(arr) != n_nodes:
            raise ValueError(f"ids length ({len(arr)}) must match total_nodes ({n_nodes}).")
        return np.clip(arr, 0, GeneNode.MAX_ID).astype(np.uint32)

    @staticmethod
    def _norm_flag(flag: Sequence[bool] | np.ndarray[Any, Any] | None, n: int) -> Types.BoolArray:
        arr = np.zeros(n, dtype=np.bool_) if flag is None else np.ascontiguousarray(flag, dtype=np.bool_).ravel()
        if len(arr) != n:
            raise ValueError(f"Boolean flag array length ({len(arr)}) must match intervals ({n}).")
        return arr

    def _with_active_node_types(self, new_nt: Types.UInt32Array) -> Self:
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        e_s, e_e = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
        n_offs, ip = self.node_offsets - np.uint32(n_s), self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)
        tg, et = self.edge_targets[e_s:e_e] - np.uint32(n_s), self.edge_types[e_s:e_e]
        kept_g = np.arange(n_s, n_e, dtype=np.int64)
        return self._rebuild_subgraph(new_nt, n_offs, ip, tg, et, kept_g)

    def with_ids(self, ids: Iterable[int] | np.ndarray[Any, Any] | Any, *, assign_singletons: bool = True) -> Self:
        r"""Return a copy with 17-bit [`GeneNode.ID`][baclib.seq.genome.GeneNode] cluster labels populated on active vertices.

        Accepts either raw integer IDs (clamped to 0 through `GeneNode.MAX_ID`) or a
        [`Clusters`][baclib.math.clustering.Clusters] partition (detected via its `.cluster_ids`
        attribute), shifting non-negative cluster IDs by +1 so 0 stays reserved for unlabeled
        nodes and optionally assigning distinct sequential IDs to -1 singletons.

        Args:
            ids: Sequence/array of `total_nodes` integers or a
                [`Clusters`][baclib.math.clustering.Clusters] partition aligned with active nodes.
            assign_singletons: Used when `ids` is a `Clusters` object; if `True`, assign unique
                sequential IDs above `max(cluster_ids) + 1` to unassigned -1 nodes instead of
                leaving them at 0.

        Returns:
            A new [`Genomes`][baclib.seq.genome.Genomes] batch with updated `GeneNode.ID` bits.

        Raises:
            ValueError: If `len(ids)` does not equal `self.total_nodes`.

        Examples:
            Assign gene-family cluster IDs from a `Clusters` partition:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.math.clustering import Clusters
            from baclib.seq.genome import Genomes
            from baclib.seq.models import Feature, FeatureKey, Features

            feats = Features.from_list(
                [
                    Feature(FeatureKey.CDS, Interval(0, 120, Strand.FORWARD)),
                    Feature(FeatureKey.CDS, Interval(150, 300, Strand.FORWARD)),
                    Feature(FeatureKey.CDS, Interval(350, 500, Strand.FORWARD)),
                ]
            )
            g = Genomes.from_features(feats, contig_lengths=[600])
            labeled = g.with_ids(Clusters.from_labels([0, 0, -1]), assign_singletons=True)
            assert labeled.ids.tolist() == [1, 1, 2]
            ```
        """
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        id_arr = self._coerce_id_array(ids, n_e - n_s, assign_singletons=assign_singletons)
        if n_e <= n_s:
            return self
        new_nt = (self.node_types[n_s:n_e] & np.uint32(~GeneNode.ID.mask & 0xFFFFFFFF)) | GeneNode.ID.pack_array(id_arr)
        return self._with_active_node_types(new_nt)

    def with_split_nodes(self, nodes: Types.BoolArray | Sequence[bool] | Sequence[int] | np.ndarray[Any, Any]) -> Self:
        r"""Return a copy marking specified active vertices with `GeneNode.IS_SPLIT` set.

        Args:
            nodes: Boolean mask of length `self.total_nodes` or 0-based active vertex indices to
                flag as split.

        Returns:
            A new [`Genomes`][baclib.seq.genome.Genomes] batch with `IS_SPLIT` set on the
            selected vertices.

        Raises:
            ValueError: If a boolean mask's length differs from `self.total_nodes`.
            IndexError: If any integer vertex index is out of bounds for `self.total_nodes`.
        """
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        if (nv := n_e - n_s) <= 0:
            return self
        arr = np.asarray(nodes)
        new_nt = self.node_types[n_s:n_e].copy()
        if arr.dtype == np.bool_:
            new_nt[self._norm_flag(arr, nv)] |= np.uint32(GeneNode.IS_SPLIT.mask)
        else:
            idx = np.asarray(arr, dtype=np.int64).ravel()
            if len(idx) > 0:
                if int(np.min(idx)) < 0 or int(np.max(idx)) >= nv:
                    raise IndexError(f"Node index out of bounds for batch with total_nodes={nv}.")
                new_nt[idx] |= np.uint32(GeneNode.IS_SPLIT.mask)
        return self._with_active_node_types(new_nt)

    def sense_edges(self) -> Self:
        r"""Retain only $5' \to 3'$ codirectional transcriptional [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) arcs (`GeneEdge.SRC_3P` set, `GeneEdge.TGT_3P` clear).

        Useful for walking bacterial operons and co-transcribed gene clusters in strict
        transcriptional order across both forward-strand and reverse-strand contigs.

        Returns:
            A filtered [`Genomes`][baclib.seq.genome.Genomes] batch preserving all vertices
            and only sense-direction codirectional edges.
        """
        return self if (len(self) == 0 or self.total_nodes == 0) else self.filter_edges(self.is_sense_edges)

    def intra_contig_edges(self) -> Self:
        r"""Retain only intra-contig synteny [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) arcs (`GeneEdge.IS_CROSS_CONTIG` clear).

        Drops assembly-bridged cross-contig edges created by
        [`Assemblies.to_genomes`][baclib.seq.assembly.Assemblies.to_genomes] while keeping all
        intra-contig and circular wrap-around links.

        Returns:
            A filtered [`Genomes`][baclib.seq.genome.Genomes] batch without cross-contig arcs.
        """
        return self if (len(self) == 0 or self.total_nodes == 0) else self.filter_edges(~self.is_cross_contig_edges)

    @staticmethod
    def _rollup_record_metadata(
        n_asm: int,
        asm_c_offs: Types.UInt32Array,
        names: Sequence[bytes] | Types.BytesArray | None,
        lengths_bp: Sequence[int] | Types.Int64Array | None,
        record_circular: Sequence[bool] | Types.BoolArray | None,
        c_lens: Types.Int64Array | None,
        c_circ: Types.BoolArray | None,
    ) -> tuple[Types.BytesArray, Types.Int64Array, Types.BoolArray]:
        nc = int(asm_c_offs[-1]) if len(asm_c_offs) > 0 else 0
        s_a, e_a = asm_c_offs[:-1].astype(np.int64), asm_c_offs[1:].astype(np.int64)
        if names is None:
            out_names = np.zeros(n_asm, dtype="|S1")
        else:
            raw_n = (
                names
                if (isinstance(names, np.ndarray) and names.dtype.kind == "S")
                else np.array(list(names), dtype="S")
            )
            raw_n = raw_n.astype("|S1") if raw_n.dtype.itemsize == 0 else raw_n
            if len(raw_n) == n_asm:
                out_names = np.ascontiguousarray(raw_n)
            elif len(raw_n) == nc:
                out_names = np.zeros(n_asm, dtype=raw_n.dtype)
                if bool(np.any(has_c := (e_a > s_a) & (s_a < nc))):
                    out_names[has_c] = raw_n[s_a[has_c]]
            else:
                raise ValueError(f"names length ({len(raw_n)}) must match genomes ({n_asm}) or contigs ({nc}).")

        if lengths_bp is not None:
            out_lens = np.ascontiguousarray(lengths_bp, dtype=np.int64).ravel()
            if len(out_lens) != n_asm:
                raise ValueError(f"lengths_bp length ({len(out_lens)}) must match genomes ({n_asm}).")
        elif c_lens is not None and len(c_lens) > 0:
            csum = np.cumulative_sum(c_lens, dtype=np.int64, include_initial=True)
            out_lens = csum[np.minimum(e_a, len(c_lens))] - csum[np.minimum(s_a, len(c_lens))]
        else:
            out_lens = np.zeros(n_asm, dtype=np.int64)

        if record_circular is not None:
            out_circ = np.ascontiguousarray(record_circular, dtype=np.bool_).ravel()
            if len(out_circ) != n_asm:
                raise ValueError(f"record_circular length ({len(out_circ)}) must match genomes ({n_asm}).")
        elif c_circ is not None and len(c_circ) > 0:
            s_c, e_c = np.minimum(s_a, len(c_circ)), np.minimum(e_a, len(c_circ))
            csum_c = np.cumulative_sum(c_circ.astype(np.int64), dtype=np.int64, include_initial=True)
            out_circ = (e_c > s_c) & ((csum_c[e_c] - csum_c[s_c]) == (e_c - s_c))
        else:
            out_circ = np.zeros(n_asm, dtype=np.bool_)
        return out_names, out_lens, out_circ

    @classmethod
    def _build_projected_batch(
        cls,
        intervals: Intervals,
        contig_indices: Types.UInt32Array,
        asm_contig_offsets: Types.UInt32Array,
        *,
        features: Features | None = None,
        seqs: Seqs | None = None,
        names: Sequence[bytes] | Types.BytesArray | None = None,
        lengths_bp: Sequence[int] | Types.Int64Array | None = None,
        record_circular: Sequence[bool] | Types.BoolArray | None = None,
        ids: Any | None = None,
        color_ids: Types.UInt32Array | Sequence[int] | None = None,
        color_sets: ColorSets | None = None,
        is_partial: Any = None,
        is_frameshifted: Any = None,
        is_split: Any = None,
        is_pseudo: Any = None,
        **proj_kwargs: Any,
    ) -> Self:
        if (n_asm := max(len(asm_contig_offsets) - 1, 0)) == 0:
            return cls.empty()
        rec_meta = cls._rollup_record_metadata(
            n_asm,
            asm_contig_offsets,
            names,
            lengths_bp,
            record_circular,
            proj_kwargs.get("contig_lengths"),
            proj_kwargs.get("circular"),
        )
        eff_cs = ColorSets.empty() if color_sets is None else color_sets
        if (n := len(intervals)) == 0:
            e, no, (nm, lb, rc) = Types.EMPTY_U32, np.zeros(n_asm + 1, dtype=np.uint32), rec_meta
            return cls(
                e, no, Types.ZERO_INDPTR_U32.copy(), e, e, names=nm, lengths_bp=lb, circular=rc, color_sets=eff_cs
            )
        if len(contig_indices) != n:
            raise ValueError(f"contig_indices length ({len(contig_indices)}) must match intervals ({n}).")
        if seqs is not None and len(seqs) != 0 and len(seqs) != n:
            raise ValueError(f"seqs length ({len(seqs)}) must match intervals ({n}).")
        id_arr = np.zeros(n, dtype=np.uint32) if ids is None else cls._coerce_id_array(ids, n, assign_singletons=True)
        order, g_offs, nt, ip, tg, et = NativeSeq.genomes_build_projected(
            np.ascontiguousarray(intervals.starts, dtype=np.int64),
            np.ascontiguousarray(intervals.ends, dtype=np.int64),
            np.ascontiguousarray(intervals.strands, dtype=np.int8),
            id_arr,
            cls._norm_flag(is_partial, n),
            cls._norm_flag(is_frameshifted, n),
            cls._norm_flag(is_split, n),
            cls._norm_flag(is_pseudo, n),
            contig_indices,
            asm_contig_offsets,
            **proj_kwargs,
        )
        o_i32, has_o = order.astype(np.int32), len(order) > 0
        s_cidx = contig_indices[order] if has_o else Types.EMPTY_U32
        s_cids = np.zeros(len(order), dtype=np.uint32) if has_o else Types.EMPTY_U32
        if color_ids is not None:
            c_arr = np.ascontiguousarray(color_ids, dtype=np.uint32).ravel()
            if len(c_arr) != n:
                raise ValueError(f"color_ids length ({len(c_arr)}) must match intervals ({n}).")
            s_cids = c_arr[order] if has_o else Types.EMPTY_U32
        s_ivs = intervals[o_i32] if has_o else Intervals.empty()
        s_seqs = seqs[o_i32] if (seqs is not None and len(seqs) > 0 and has_o) else Seqs.empty()
        s_feats = features[o_i32] if (features is not None and len(features) > 0 and has_o) else Features.empty()
        return cls(nt, g_offs, ip, tg, et, s_cidx, s_cids, s_feats, s_ivs, s_seqs, *rec_meta, color_sets=eff_cs)

    @staticmethod
    def _resolve_offsets_to_contigs(
        n: int, c_idx_in: Any, c_offs_in: Any, g_offs_in: Any, c_lens_in: Any
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, int]:
        g_offs = (
            np.array([0, n], dtype=np.uint32)
            if g_offs_in is None
            else np.ascontiguousarray(g_offs_in, dtype=np.uint32).ravel()
        )
        if len(g_offs) < 2 or int(g_offs[0]) != 0 or int(g_offs[-1]) != n:
            raise ValueError(f"genome_offsets must start at 0 and end at {n}, got {g_offs}.")
        ng = len(g_offs) - 1
        c_offs = None if c_offs_in is None else np.ascontiguousarray(c_offs_in, dtype=np.int64).ravel()
        if c_idx_in is not None:
            c_idx = np.ascontiguousarray(c_idx_in, dtype=np.uint32).ravel()
            if len(c_idx) != n:
                raise ValueError(f"contig_indices length ({len(c_idx)}) must match intervals ({n}).")
            nc = len(c_lens_in) if c_lens_in is not None else (max(int(np.max(c_idx)) + 1, ng) if n > 0 else ng)
        else:
            c_offs = g_offs.astype(np.int64) if c_offs is None else c_offs
            if len(c_offs) < 2 or int(c_offs[0]) != 0 or int(c_offs[-1]) != n:
                raise ValueError(f"contig_offsets must start at 0 and end at {n}, got {c_offs}.")
            nc = len(c_offs) - 1
            c_idx = RaggedBatch.expand_offsets_u32(c_offs[:-1].astype(np.int32), np.diff(c_offs).astype(np.int32))
        if ng == 1:
            return c_idx, np.array([0, nc], dtype=np.uint32), nc
        if ng == nc and (c_offs is None or np.array_equal(c_offs, g_offs.astype(np.int64))):
            return c_idx, np.arange(nc + 1, dtype=np.uint32), nc
        if c_offs is not None:
            a_offs = np.searchsorted(c_offs, g_offs.astype(np.int64), side="left").astype(np.uint32)
            a_offs[-1] = np.uint32(nc)
            return c_idx, a_offs, nc
        a_offs = np.zeros(ng + 1, dtype=np.uint32)
        for g in range(ng):
            gs, ge = int(g_offs[g]), int(g_offs[g + 1])
            a_offs[g + 1] = max(a_offs[g], np.uint32(int(np.max(c_idx[gs:ge])) + 1)) if ge > gs else a_offs[g]
        a_offs[-1] = np.uint32(nc)
        return c_idx, a_offs, nc

    @classmethod
    def _from_linear_inputs(
        cls,
        intervals: Intervals,
        features: Features | None,
        *,
        contig_indices: Any = None,
        contig_offsets: Any = None,
        genome_offsets: Any = None,
        circular: Any = False,
        contig_lengths: Any = None,
        **kwargs: Any,
    ) -> Self:
        if (
            (n := len(intervals)) == 0
            and genome_offsets is None
            and contig_lengths is None
            and kwargs.get("names") is None
        ):
            return cls.empty()
        c_idx, asm_offs, nc = cls._resolve_offsets_to_contigs(
            n, contig_indices, contig_offsets, genome_offsets, contig_lengths
        )
        circ = (
            np.full(nc, bool(circular), dtype=np.bool_)
            if isinstance(circular, (bool, np.bool_))
            else np.ascontiguousarray(circular, dtype=np.bool_).ravel()
        )
        if len(circ) != nc:
            raise ValueError(f"circular length ({len(circ)}) must match number of contigs ({nc}).")
        c_lens = None if contig_lengths is None else np.ascontiguousarray(contig_lengths, dtype=np.int64).ravel()
        return cls._build_projected_batch(
            intervals, c_idx, asm_offs, features=features, contig_lengths=c_lens, circular=circ, **kwargs
        )

    @staticmethod
    def _is_pseudo_mask(features: Features) -> Types.BoolArray:
        n = len(features)
        s, e = features.active_bounds if n > 0 else (0, 0)
        if n == 0 or len(features.qualifiers) == 0 or s >= e:
            return np.zeros(n, dtype=np.bool_)
        q_keys = features.qualifiers.keys[s:e]
        hits = (q_keys == b"pseudo") | (q_keys == b"pseudogene")
        if not np.any(hits):
            return np.zeros(n, dtype=np.bool_)
        out = np.zeros(n, dtype=np.bool_)
        out[RaggedBatch.expand_offsets_u32(features.offsets, features.lengths)[hits]] = True
        return out

    @staticmethod
    def _is_truthy_qual(quals: Qualifiers, q_idx: Types.Int32Array) -> Types.BoolArray:
        m = len(q_idx)
        if m == 0:
            return Types.EMPTY_BOOL
        vals = quals.values
        if len(vals) == 0:
            return np.ones(m, dtype=np.bool_)
        offs, lens = quals.offsets[q_idx], quals.lengths[q_idx]
        truthy = np.ones(m, dtype=np.bool_)
        l1 = np.flatnonzero(lens == 1)
        if len(l1) > 0:
            truthy[l1] = vals[offs[l1]] != ord("0")
        l5 = np.flatnonzero(lens == 5)
        if len(l5) > 0:
            chars = vals[offs[l5][:, None] + np.arange(5, dtype=np.int32)] | np.uint8(0x20)
            truthy[l5] = ~np.all(chars == np.frombuffer(b"false", dtype=np.uint8), axis=1)
        return truthy

    @classmethod
    def _infer_feature_flags(
        cls, features: Features
    ) -> tuple[Types.BoolArray, Types.BoolArray, Types.BoolArray, Types.BoolArray]:
        n = len(features)
        z = np.zeros(n, dtype=np.bool_)
        part, fs, sp, ps = z.copy(), z.copy(), z, cls._is_pseudo_mask(features)
        s, e = features.active_bounds if n > 0 else (0, 0)
        if n == 0 or len(features.qualifiers) == 0 or s >= e:
            return part, fs, sp, ps
        quals, q_keys = features.qualifiers, features.qualifiers.keys[s:e]
        feat_idx = RaggedBatch.expand_offsets_u32(features.offsets, features.lengths)
        for q_m, dst in (
            (q_keys == b"partial", part),
            ((q_keys == b"ribosomal_slippage") | (q_keys == b"frameshift"), fs),
            (q_keys == b"split", sp),
        ):
            rel = np.flatnonzero(q_m).astype(np.int32)
            if len(rel) > 0:
                keep = cls._is_truthy_qual(quals, np.int32(s) + rel)
                dst[feat_idx[rel[keep]]] = True

        note_rel = np.flatnonzero((q_keys == b"note") | (q_keys == b"Note")).astype(np.int32)
        if len(note_rel) > 0:
            note_rel = note_rel[quals.lengths[np.int32(s) + note_rel] >= 10]
        if len(note_rel) > 0:
            n_q = np.int32(s) + note_rel
            n_lens = quals.lengths[n_q]
            n_offs = RaggedBatch.lengths_to_offsets(n_lens)
            tot = int(n_offs[-1] + n_lens[-1])
            note_buf = Native.ragged_gather(quals.values, quals.offsets, n_offs, n_lens, n_q, tot) | np.uint8(0x20)
            note_owner = RaggedBatch.expand_offsets_u32(n_offs, n_lens)
            same_note = note_owner[:-9] == note_owner[9:]
            wins = np.lib.stride_tricks.sliding_window_view(note_buf, 10)
            fs_hits = same_note & np.all(wins == np.frombuffer(b"frameshift", dtype=np.uint8), axis=1)
            if np.any(fs_hits):
                fs[feat_idx[note_rel[note_owner[:-9][fs_hits]]]] = True
            inc_hits = same_note & np.all(wins == np.frombuffer(b"incomplete", dtype=np.uint8), axis=1)
            if np.any(inc_hits):
                part[feat_idx[note_rel[note_owner[:-9][inc_hits]]]] = True
        return part, fs, sp, ps

    @classmethod
    def from_features(
        cls,
        features: Features,
        *,
        key: FeatureKey | int | None = FeatureKey.CDS,
        is_partial: Any = None,
        is_frameshifted: Any = None,
        is_split: Any = None,
        is_pseudo: Any = None,
        **kwargs: Any,
    ) -> Self:
        r"""Construct a [`Genomes`][baclib.seq.genome.Genomes] synteny batch directly from [`Features`][baclib.seq.models.Features].

        Filters features by `key` and infers missing `is_partial`, `is_frameshifted`, `is_split`,
        and `is_pseudo` vertex flags from standard [GenBank](https://www.ncbi.nlm.nih.gov/genbank/)
        and [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md)
        qualifiers (partial, ribosomal_slippage, frameshift, split, pseudo, pseudogene, and
        case-insensitive note/Note text containing frameshift or incomplete).

        Args:
            features: Source [`Features`][baclib.seq.models.Features] batch.
            key: [`FeatureKey`][baclib.seq.models.FeatureKey] filter (`None` retains all feature
                keys such as CDS, rRNA, tRNA, and regulatory motifs).
            is_partial: Per-feature partial flags overriding qualifier inference.
            is_frameshifted: Per-feature frameshift flags overriding inference.
            is_split: Per-feature split-gene flags overriding inference.
            is_pseudo: Per-feature pseudogene flags overriding inference.
            **kwargs: Additional linear-input options forwarded to the
                [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
                builder, including `contig_indices`, `contig_offsets`, `genome_offsets`,
                `circular`, `contig_lengths`, `seqs`, `names`, `lengths_bp`, `record_circular`,
                `ids`, and `expand_twins`.

        Returns:
            A CSR [`Genomes`][baclib.seq.genome.Genomes] batch with sorted node-aligned
            `features`, `intervals`, and packed [`GeneNode`][baclib.seq.genome.GeneNode] /
            [`GeneEdge`][baclib.seq.genome.GeneEdge] topology.

        Examples:
            Build a genome graph and verify automatic pseudogene flag inference from qualifiers:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.seq.genome import GeneNode, Genomes
            from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers

            feats = Features.from_list(
                [
                    Feature(FeatureKey.CDS, Interval(10, 310, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"wzy"})),
                    Feature(
                        FeatureKey.CDS,
                        Interval(350, 620, Strand.FORWARD),
                        Qualifiers.from_mapping({b"pseudo": b"true", b"note": b"frameshift"}),
                    ),
                ]
            )
            g = Genomes.from_features(feats, contig_lengths=[800])
            n1 = GeneNode(int(g.node_types[1]))
            assert n1.is_pseudo is True and n1.is_frameshifted is True
            ```
        """
        feats = features.filter_by_key(key) if key is not None else features
        if is_partial is None or is_frameshifted is None or is_split is None or is_pseudo is None:
            ip, ifs, isp, ips = cls._infer_feature_flags(feats)
            is_partial, is_frameshifted = (
                (ip if is_partial is None else is_partial),
                (ifs if is_frameshifted is None else is_frameshifted),
            )
            is_split, is_pseudo = (isp if is_split is None else is_split), (ips if is_pseudo is None else is_pseudo)
        return cls._from_linear_inputs(
            feats.intervals,
            feats,
            is_partial=is_partial,
            is_frameshifted=is_frameshifted,
            is_split=is_split,
            is_pseudo=is_pseudo,
            **kwargs,
        )


# Annotated Sequence Containers ----------------------------------------------------------------------------------------
class AnnotatedSeq(View["AnnotatedSeqs"]):
    r"""Zero-copy scalar cursor pairing one [`Seq`][baclib.seq.models.Seq], circularity flag, and [`Features`][baclib.seq.models.Features] slice in [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs].

    Attributes:
        seq: Nucleotide [`Seq`][baclib.seq.models.Seq] cursor for this replicon or contig.
        is_circular: Whether this sequence represents a closed circular replicon.
    """

    __slots__ = ()
    _batch: AnnotatedSeqs
    seq: Column[Seq] = Column("seqs")
    is_circular: Column[bool] = Column("circular", bool)

    def __init__(
        self, seq: Seq, features: Features | Sequence[Feature] | None = None, *, is_circular: bool = False
    ) -> None:
        feats = (
            Features.empty()
            if features is None
            else (features if isinstance(features, Features) else Features.from_list(features))
        )
        self._bind_batch(
            AnnotatedSeqs(
                seq.to_batch(),
                np.array([bool(is_circular)], dtype=np.bool_),
                feats,
                np.zeros(1, dtype=np.int32),
                np.array([len(feats)], dtype=np.int32),
            ),
            0,
        )

    @property
    def features(self) -> Features:
        r"""Zero-copy [`Features`][baclib.seq.models.Features] slice belonging to this annotated sequence."""
        off = int(self._batch.offsets[self._index])
        return self._batch.features[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the nucleotide sequence length of this record in base pairs."""
        return int(self._batch.seqs.lengths[self._index])


class AnnotatedSeqs(RaggedBatch[AnnotatedSeq]):
    r"""Ragged Structure-of-Arrays (SoA) batch pairing genomic [`Seqs`][baclib.seq.models.Seqs], circularity flags, and [`Features`][baclib.seq.models.Features].

    In-memory representation of annotated microbial replicons parsed from
    [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) or
    [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) files.
    Feature intervals $[s, e)$ on circular sequences (`circular[i] == True`) may span the linear
    coordinate origin with $0 \le s < L < e$; both
    [`translate`][baclib.seq.genome.AnnotatedSeqs.translate] and
    [`to_genomes`][baclib.seq.genome.AnnotatedSeqs.to_genomes] extract wrapped nucleotide slices
    modulo $L$ on either strand.

    Attributes:
        ID_QUALIFIER_PRIORITY: Qualifier key lookup order (locus_tag, gene, ID, protein_id) used
            to name extracted feature sequences in `to_genomes`.
        PROT_ID_PRIORITY: Qualifier key lookup order (protein_id, locus_tag, gene, ID) used to
            name translated proteins in `translate`.
        seqs: Underlying nucleotide [`Seqs`][baclib.seq.models.Seqs] batch of replicons/contigs.
        circular: Boolean mask marking circular replicons (`len(circular) == len(seqs)`).
        features: Flat [`Features`][baclib.seq.models.Features] batch concatenated across all
            records.
        offsets: Start offsets per sequence into `features`.
        lengths: Feature counts per sequence.

    Examples:
        Pair a circular plasmid with CDS annotations, translate it, and compile a synteny graph:

        ```python
        from baclib.interval import Interval, Strand
        from baclib.seq.genome import AnnotatedSeqs
        from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs

        seqs = Seqs.from_parts([b"pZ2491"], [b"ATGGCTGCTTTTTAA"])
        feats = Features.from_list(
            [Feature(FeatureKey.CDS, Interval(0, 15, Strand.FORWARD), Qualifiers.from_mapping({b"locus_tag": b"NMA0001"}))]
        )
        ann = AnnotatedSeqs.from_parts(seqs, [feats], circular=True)
        prots = ann.translate()
        assert prots.ids.tolist() == [b"NMA0001"]
        assert bytes(prots[0].seq) == b"MAAF"
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("features",)
    ID_QUALIFIER_PRIORITY: ClassVar[tuple[bytes, ...]] = (b"locus_tag", b"gene", b"ID", b"protein_id")
    PROT_ID_PRIORITY: ClassVar[tuple[bytes, ...]] = (b"protein_id", b"locus_tag", b"gene", b"ID")

    seqs: Seqs
    circular: Types.BoolArray
    features: Features
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @classmethod
    def _from_unpacked(cls, unpacked: tuple[Any, ...]) -> Self:
        r"""Construct an `AnnotatedSeqs` batch from a `NativeIO` 23-tuple unpacked annotation buffer."""
        _, n_seqs, max_id, seq_ids, seq_u8, seq_offs, seq_lens, circ, f_offs, f_lens, *_ = unpacked
        if n_seqs == 0:
            return cls.empty()
        seqs = Seqs(ids=seq_ids.view(f"|S{max_id}"), seqs=seq_u8, offsets=seq_offs, lengths=seq_lens)
        return cls(seqs=seqs, circular=circ, features=Features._from_unpacked(unpacked), offsets=f_offs, lengths=f_lens)

    @classmethod
    def from_parts(
        cls,
        seqs: Seqs,
        features_list: Sequence[Features] | None = None,
        *,
        circular: bool | Sequence[bool] | np.ndarray[Any, Any] = False,
    ) -> Self:
        r"""Assemble an [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch from nucleotide [`Seqs`][baclib.seq.models.Seqs] and per-record [`Features`][baclib.seq.models.Features].

        Args:
            seqs: Nucleotide replicon or contig sequences.
            features_list: Sequence of length `len(seqs)` giving one
                [`Features`][baclib.seq.models.Features] batch per record (`None` attaches zero
                features to every sequence).
            circular: Flag or per-record boolean sequence marking closed circular replicons.

        Returns:
            A contiguous [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch.

        Raises:
            ValueError: If `circular` or `features_list` has a length that does not match
                `len(seqs)`.
        """
        if (n := len(seqs)) == 0:
            return cls.empty()
        circ_arr = (
            np.full(n, bool(circular), dtype=np.bool_)
            if isinstance(circular, (bool, np.bool_))
            else np.ascontiguousarray(circular, dtype=np.bool_).ravel()
        )
        if len(circ_arr) != n:
            raise ValueError(f"circular length ({len(circ_arr)}) must match len(seqs) ({n}).")
        if features_list is None:
            z = np.zeros(n, dtype=np.int32)
            return cls(seqs, circ_arr, Features.empty(), z, z.copy())
        if len(features_list) != n:
            raise ValueError(f"features_list length ({len(features_list)}) must match len(seqs) ({n}).")
        lens = np.fromiter((len(f) for f in features_list), dtype=np.int32, count=n)
        return cls(seqs, circ_arr, Features.concat(features_list), cls.lengths_to_offsets(lens), lens)

    def _active_features(self) -> tuple[Features, Types.UInt32Array]:
        s, e = self.active_bounds
        if len(self) == 0 or s >= e:
            return Features.empty(), Types.EMPTY_U32
        feats = self.features if (s == 0 and e == len(self.features)) else self.features[s:e]
        return feats, self.segment_ids

    @classmethod
    def _codon_start_shifts(cls, feats: Features) -> Types.UInt8Array:
        shifts = np.zeros(len(feats), dtype=np.uint8)
        if len(feats) == 0:
            return shifts
        cs_q = feats._first_qualifier_indices((b"codon_start",))
        if len(cs_locs := np.flatnonzero(cs_q >= 0)) > 0:
            parsed = cls._parse_uint_qualifiers(feats.qualifiers, cs_q[cs_locs])
            if np.any(valid := (parsed == 2) | (parsed == 3)):
                shifts[cs_locs[valid]] = (parsed[valid] - np.int32(1)).astype(np.uint8)
        return shifts

    def _csq_tables(self, *, emit_prot_ids: bool = False) -> tuple[Any, ...]:
        circ_u8 = np.ascontiguousarray(self.circular, dtype=np.uint8)
        feats, rec_idx = self._active_features()
        if len(feats) == 0:
            return self.seqs, circ_u8, Types.EMPTY_I32, Types.EMPTY_U8, None, Types.EMPTY_U8, Types.EMPTY_BYTES
        pids = self._resolve_feature_ids(feats, rec_idx, self.PROT_ID_PRIORITY) if emit_prot_ids else Types.EMPTY_BYTES
        return (
            self.seqs,
            circ_u8,
            rec_idx.astype(np.int32),
            feats.keys,
            feats.intervals,
            self._codon_start_shifts(feats),
            pids,
        )

    def _select_features(
        self, key: FeatureKey | int | None, include_pseudo: bool
    ) -> tuple[Features, Types.UInt32Array, Types.BoolArray, Types.Int64Array]:
        n_recs = len(self)
        active_feats, rec_idx = self._active_features()
        if len(active_feats) == 0:
            return Features.empty(), Types.EMPTY_U32, Types.EMPTY_BOOL, np.zeros(n_recs + 1, dtype=np.int64)
        pseudo_all = Genomes._is_pseudo_mask(active_feats)
        mask = np.ones(len(active_feats), dtype=np.bool_)
        if key is not None:
            mask &= active_feats.keys == np.uint8(int(FeatureKey(int(key))))
        if not include_pseudo:
            mask &= ~pseudo_all
        if not np.all(mask):
            active_feats, rec_idx, pseudo_all = active_feats[mask], rec_idx[mask], pseudo_all[mask]
        c_offs = np.zeros(n_recs + 1, dtype=np.int64)
        np.cumsum(np.bincount(rec_idx, minlength=n_recs), out=c_offs[1:])
        return active_feats, rec_idx, pseudo_all, c_offs

    @staticmethod
    def _parse_uint_qualifiers(quals: Qualifiers, q_idx: Types.Int32Array) -> Types.Int32Array:
        r"""Vectorized ASCII non-negative integer parser over `quals` at `q_idx` (-1 when malformed)."""
        k = len(q_idx)
        if k == 0 or len(quals.values) == 0:
            return np.full(k, -1, dtype=np.int32)
        lens = quals.lengths[q_idx]
        max_l = min(max(int(np.max(lens)), 1), 8)
        mat = Native.arrow_pack_fixed_bytes(quals.offsets[q_idx], np.minimum(lens, max_l), quals.values, max_l)
        ws = (mat == 0) | (mat == 32) | (mat == 9) | (mat == 13) | (mat == 10)
        is_dig = (mat >= ord("0")) & (mat <= ord("9"))
        runs = np.sum(np.diff(is_dig.astype(np.int8), axis=1, prepend=0, append=0) != 0, axis=1)
        valid = (lens <= max_l) & np.all(is_dig | ws, axis=1) & (runs == 2)
        rem = np.cumsum(is_dig[:, ::-1], axis=1)[:, ::-1] - 1
        pow10 = np.power(10, np.maximum(rem, 0), dtype=np.int32)
        vals = np.sum(np.where(is_dig, (mat.astype(np.int32) - ord("0")) * pow10, 0), axis=1, dtype=np.int32)
        return np.where(valid, vals, np.int32(-1))

    def _resolve_feature_ids(
        self, feats: Features, rec_idx: Types.UInt32Array, priority: tuple[bytes, ...]
    ) -> Types.BytesArray:
        if (m := len(feats)) == 0:
            return Types.EMPTY_BYTES
        chosen_q = feats._first_qualifier_indices(priority)
        has_q = chosen_q >= 0
        quals = feats.qualifiers
        if np.all(has_q):
            return Arrow.pack_bytes(quals.offsets[chosen_q], quals.lengths[chosen_q], quals.values)
        miss = np.flatnonzero(~has_q)
        n_miss = len(miss)
        suf = Native.format_prefixed_ids(b"_", m, pad_width=4, start=1)[miss]
        if len(self.seqs.ids) > 0:
            pref = self.seqs.ids[rec_idx[miss]]
            empty_p = pref == b""
            if np.any(empty_p):
                pref = pref.astype(f"|S{max(pref.dtype.itemsize, 3)}", copy=True)
                pref[empty_p] = b"seq"
        else:
            pref = np.full(n_miss, b"seq", dtype="|S3")
        _, p_lens, _ = Native.arrow_unpack_fixed_bytes(pref)
        wp, ws = pref.dtype.itemsize, suf.dtype.itemsize
        out_mat = np.zeros((n_miss, wp + ws), dtype=np.uint8)
        out_mat[:, :wp] = pref.view(np.uint8).reshape(n_miss, wp)
        rows = np.arange(n_miss)[:, None]
        cols = p_lens[:, None] + np.arange(ws)[None, :]
        out_mat[rows, cols] = suf.view(np.uint8).reshape(n_miss, ws)
        fb = out_mat.view(f"|S{wp + ws}").reshape(n_miss)
        if not np.any(has_q):
            return fb
        found = Arrow.pack_bytes(quals.offsets[chosen_q[has_q]], quals.lengths[chosen_q[has_q]], quals.values)
        out = np.empty(m, dtype=f"|S{max(found.dtype.itemsize, fb.dtype.itemsize)}")
        out[has_q], out[~has_q] = found, fb
        return out

    @staticmethod
    def _translate_readthrough_seqs(nt_seqs: Seqs, code: GeneticCode) -> Seqs:
        full_aa = nt_seqs.translate(code=code, to_stop=False)
        if len(full_aa) == 0 or len(full_aa.seqs) == 0:
            return full_aa
        stop_b = np.uint8(GeneticCode.STOP_BYTE)
        buf, offs, lens = full_aa.seqs.copy(), full_aa.offsets, full_aa.lengths
        non_empty = lens > 0
        last_pos = offs[non_empty] + lens[non_empty] - 1
        term_stops = last_pos[buf[last_pos] == stop_b]
        buf[buf == stop_b] = np.uint8(ord("X"))
        if len(term_stops) == 0:
            return Seqs(ids=full_aa.ids, seqs=buf, offsets=offs, lengths=lens)
        keep = np.ones(len(buf), dtype=np.bool_)
        keep[term_stops] = False
        new_buf, new_offs, new_lens = Native.ragged_compress(buf, offs, lens, keep, compact_mask=False)
        return Seqs(ids=full_aa.ids, seqs=new_buf, offsets=new_offs, lengths=new_lens)

    def translate(
        self,
        *,
        include_pseudo: bool = True,
        conceptual_pseudo: bool = True,
        code: GeneticCode | None = None,
    ) -> Seqs:
        r"""Extract or translate CDS protein sequences across all annotated records.

        Follows [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) /
        [INSDC](https://www.insdc.org/) semantics in priority order:

        1. If a CDS carries a /translation qualifier, emits that amino-acid sequence verbatim.
        2. Otherwise extracts the CDS DNA interval (wrapping modulo $L$ for origin-spanning
           circular coordinates and applying /codon_start phase shifts 2 or 3) and translates it
           using `code` or the per-feature /transl_table qualifier
           ([NCBI genetic code tables](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
           1, 4, or default 11).
        3. Pseudogenes and frameshifted CDSs lacking /translation undergo readthrough translation
           (internal stop codons mapped to X, terminal stop stripped) when
           `conceptual_pseudo=True`, or emit zero-length placeholders when `False`.

        Args:
            include_pseudo: Whether to include CDS features flagged as pseudogenes.
            conceptual_pseudo: If `True`, conceptually translate pseudogenes lacking a
                /translation qualifier with internal stops masked as X; if `False`, emit empty
                sequences for those records.
            code: Explicit [`GeneticCode`][baclib.seq.alphabet.GeneticCode] overriding
                per-feature /transl_table qualifiers (`None` dispatches per feature with
                bacterial table 11 default).

        Returns:
            A [`Seqs`][baclib.seq.models.Seqs] batch of protein sequences named via
            `PROT_ID_PRIORITY` (falling back to sequence ID plus a 4-digit index when qualifiers
            are absent).

        Examples:
            Honor codon_start 2 phase shift when translating an incomplete CDS:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.seq.genome import AnnotatedSeqs
            from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs

            seqs = Seqs.from_parts([b"ctg1"], [b"CATGGCTGCTTAA"])
            feats = Features.from_list(
                [
                    Feature(
                        FeatureKey.CDS,
                        Interval(0, 13, Strand.FORWARD),
                        Qualifiers.from_mapping({b"protein_id": b"WP_0001", b"codon_start": b"2"}),
                    )
                ]
            )
            prots = AnnotatedSeqs.from_parts(seqs, [feats]).translate()
            assert prots.ids.tolist() == [b"WP_0001"]
            assert bytes(prots[0].seq) == b"MAA"
            ```
        """
        feats, rec_idx, pseudo_mask, _ = self._select_features(FeatureKey.CDS, include_pseudo)
        if (m := len(feats)) == 0:
            return Seqs.empty()
        ids = self._resolve_feature_ids(feats, rec_idx, self.PROT_ID_PRIORITY)
        _, fs_mask, _, _ = Genomes._infer_feature_flags(feats)
        quals = feats.qualifiers
        tr_q = feats._first_qualifier_indices((b"translation",))
        has_tr = tr_q >= 0
        fb_mask = ~has_tr & (~pseudo_mask | bool(conceptual_pseudo))

        blocks: list[tuple[Types.Int32Array, Seqs]] = []
        if np.any(has_tr):
            tr_f = np.flatnonzero(has_tr).astype(np.int32)
            q_sel = tr_q[tr_f]
            tr_lens = quals.lengths[q_sel].astype(np.int32, copy=False)
            tr_offs = RaggedBatch.lengths_to_offsets(tr_lens)
            tr_tot = int(tr_offs[-1] + tr_lens[-1]) if len(tr_lens) > 0 else 0
            tr_buf = Native.ragged_gather(quals.values, quals.offsets, tr_offs, tr_lens, q_sel, tr_tot)
            blocks.append((tr_f, Seqs(ids=ids[tr_f], seqs=tr_buf, offsets=tr_offs, lengths=tr_lens)))

        if np.any(~has_tr & ~fb_mask):
            emp_f = np.flatnonzero(~has_tr & ~fb_mask).astype(np.int32)
            z = np.zeros(len(emp_f), dtype=np.int32)
            blocks.append((emp_f, Seqs(ids=ids[emp_f], seqs=Types.EMPTY_U8, offsets=z, lengths=z)))

        if np.any(fb_mask):
            fb_arr = np.flatnonzero(fb_mask).astype(np.int32)
            ivs = feats.intervals
            starts_fb, ends_fb, strands_fb = ivs.starts[fb_arr].copy(), ivs.ends[fb_arr].copy(), ivs.strands[fb_arr]
            shifts_fb = self._codon_start_shifts(feats)[fb_arr]
            sh_locs = np.flatnonzero(shifts_fb > 0)
            if len(sh_locs) > 0:
                sh = shifts_fb[sh_locs].astype(np.int32)
                rev = strands_fb[sh_locs] < 0
                ends_fb[sh_locs] = np.where(
                    rev, np.maximum(starts_fb[sh_locs], ends_fb[sh_locs] - sh), ends_fb[sh_locs]
                )
                starts_fb[sh_locs] = np.where(
                    rev, starts_fb[sh_locs], np.minimum(ends_fb[sh_locs], starts_fb[sh_locs] + sh)
                )

            rec_fb = rec_idx[fb_arr].astype(np.int32)
            nt_seqs = self.seqs.extract(
                rec_fb, starts_fb, ends_fb, strands_fb, new_ids=ids[fb_arr], alphabet=Alphabet.DNA
            )
            rep_mask = pseudo_mask[fb_arr] | fs_mask[fb_arr]

            if code is not None:
                tbl_ids = np.full(len(fb_arr), code.table_id, dtype=np.int32)
            else:
                tbl_ids = np.full(len(fb_arr), 11, dtype=np.int32)
                tt_q = feats._first_qualifier_indices((b"transl_table",))[fb_arr]
                tt_locs = np.flatnonzero(tt_q >= 0)
                if len(tt_locs) > 0:
                    parsed_tt = self._parse_uint_qualifiers(quals, tt_q[tt_locs])
                    ok_tt = (parsed_tt == 1) | (parsed_tt == 4) | (parsed_tt == 11)
                    tbl_ids[tt_locs[ok_tt]] = parsed_tt[ok_tt]

            for tbl in np.unique(tbl_ids):
                t_code = code if code is not None else GeneticCode.from_table(int(tbl))
                t_mask = tbl_ids == tbl
                if len(rep_idx := np.flatnonzero(t_mask & rep_mask).astype(np.int32)) > 0:
                    blocks.append((fb_arr[rep_idx], self._translate_readthrough_seqs(nt_seqs[rep_idx], t_code)))
                if len(clean_idx := np.flatnonzero(t_mask & ~rep_mask).astype(np.int32)) > 0:
                    blocks.append((fb_arr[clean_idx], nt_seqs[clean_idx].translate(code=t_code, to_stop=True)))

        if len(blocks) == 1 and len(blocks[0][0]) == m and np.array_equal(blocks[0][0], np.arange(m, dtype=np.int32)):
            b_seq = blocks[0][1]
            return Seqs(ids=ids, seqs=b_seq.seqs, offsets=b_seq.offsets, lengths=b_seq.lengths)
        order = np.concatenate([b[0] for b in blocks])
        merged = Seqs.concat([b[1] for b in blocks])[np.argsort(order).astype(np.int32)]
        return Seqs(ids=ids, seqs=merged.seqs, offsets=merged.offsets, lengths=merged.lengths)

    def _extract_feature_seqs(self, feats: Features, rec_idx: Types.UInt32Array) -> Seqs | None:
        if len(feats) == 0 or len(self.seqs.seqs) == 0:
            return None
        ivs = feats.intervals
        ids = self._resolve_feature_ids(feats, rec_idx, self.ID_QUALIFIER_PRIORITY)
        return self.seqs.extract(rec_idx.astype(np.int32), ivs.starts, ivs.ends, ivs.strands, new_ids=ids)

    def to_genomes(
        self,
        *,
        key: FeatureKey | int | None = FeatureKey.CDS,
        include_pseudo: bool = True,
        per_record: bool = True,
        ids: Any | None = None,
        genome_offsets: Sequence[int] | np.ndarray[Any, Any] | None = None,
        expand_twins: bool = True,
    ) -> Genomes:
        r"""Compile annotated replicons into a [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) [`Genomes`][baclib.seq.genome.Genomes] synteny graph batch.

        Selects features matching `key`, extracts strand-corrected (and circularly wrapped)
        nucleotide sequences named via `ID_QUALIFIER_PRIORITY`, infers partial/frameshift/
        split/pseudo flags from qualifiers, and builds bidirected intra-contig and circular
        origin-wrap synteny edges.

        Args:
            key: [`FeatureKey`][baclib.seq.models.FeatureKey] filter (`None` retains all feature
                types such as rRNA, tRNA, and CDS together).
            include_pseudo: Whether to include features annotated as pseudogenes.
            per_record: If `True` (and `genome_offsets` is `None`), create one
                [`Genome`][baclib.seq.genome.Genome] graph per sequence record; if `False`,
                combine all records as contigs of a single multi-contig genome.
            ids: Integer sequence or [`Clusters`][baclib.math.clustering.Clusters] populating
                [`GeneNode.ID`][baclib.seq.genome.GeneNode] cluster labels.
            genome_offsets: Explicit feature offsets partitioning records into custom multi-contig
                genomes.
            expand_twins: If `True`, store symmetric reverse-complement twin synteny arcs.

        Returns:
            A CSR [`Genomes`][baclib.seq.genome.Genomes] batch carrying node-aligned `features`,
            `intervals`, `seqs`, and circular/linear synteny edges.

        Examples:
            Extract both CDS and tRNA features from a linear contig into one `Genome`:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.seq.genome import AnnotatedSeqs
            from baclib.seq.models import Feature, FeatureKey, Features, Seqs

            seqs = Seqs.from_parts([b"ctg1"], [b"A" * 200])
            feats = Features.from_list(
                [
                    Feature(FeatureKey.CDS, Interval(10, 100, Strand.FORWARD)),
                    Feature(FeatureKey.TRNA, Interval(115, 190, Strand.FORWARD)),
                ]
            )
            g = AnnotatedSeqs.from_parts(seqs, [feats]).to_genomes(key=None)
            assert g[0].num_nodes == 2
            assert g.sense_edges().edge_gaps.tolist() == [15]
            ```
        """
        if len(self) == 0:
            return Genomes.empty()
        feats, rec_idx, _, c_offs = self._select_features(key, include_pseudo)
        total_v = len(feats)
        g_offs = (
            np.ascontiguousarray(genome_offsets, dtype=np.uint32).ravel()
            if genome_offsets is not None
            else (c_offs.astype(np.uint32) if per_record else np.array([0, total_v], dtype=np.uint32))
        )
        if total_v == 0:
            return Genomes._from_linear_inputs(
                Intervals.empty(),
                None,
                names=self.seqs.ids,
                contig_offsets=c_offs,
                genome_offsets=g_offs,
                circular=self.circular,
                contig_lengths=self.seqs.lengths,
                expand_twins=expand_twins,
            )
        return Genomes.from_features(
            feats,
            key=None,
            seqs=self._extract_feature_seqs(feats, rec_idx),
            names=self.seqs.ids,
            ids=ids,
            contig_indices=rec_idx if (genome_offsets is None and not per_record) else None,
            contig_offsets=c_offs,
            genome_offsets=g_offs,
            circular=self.circular,
            contig_lengths=self.seqs.lengths,
            expand_twins=expand_twins,
        )
