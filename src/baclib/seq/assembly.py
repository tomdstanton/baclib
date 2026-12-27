r"""Bidirected compacted assembly graphs, scaffold paths, and contig-to-genome projection.

Compacted [de Bruijn](https://en.wikipedia.org/wiki/De_Bruijn_graph) and string graphs represent
assembled microbial chromosomes and plasmids as oriented contig (or unitig) sequences linked by
exact or gapped terminal overlaps, matching [GFA](https://gfa-spec.github.io/GFA-spec/) v1/v2
assembly outputs. In baclib, [`Assemblies`][baclib.seq.assembly.Assemblies] stores one or more
assembly graphs in a single zero-copy
[Compressed Sparse Row (CSR)](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
Structure-of-Arrays (SoA) batch: 32-bit bit-packed [`ContigNode`][baclib.seq.assembly.ContigNode]
vertices, 64-bit bit-packed [`ContigEdge`][baclib.seq.assembly.ContigEdge] bidirected links,
aligned [`Cigars`][baclib.seq.align.cigar.Cigars] overlap operations, oriented
[`Walks`][baclib.graph.walks.Walks] scaffold walks, and optional deduplicated
[`ColorSets`][baclib.coloring.ColorSets] for colored pangenome assembly graphs.

Mathematical Model:
    An assembly graph $G = (V, E)$ associates each contig vertex $v \in V$ of length $\ell_v$
    with two oriented poles $(v, +)$ and $(v, -)$. A bidirected overlap link
    $(u, s_u) \xrightarrow{c} (v, s_v)$ with orientation flags $s_u, s_v \in \{0, 1\}$ and
    [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) string $c$ induces
    a canonical reverse-complement twin $(v, 1 - s_v) \xrightarrow{\bar{c}} (u, 1 - s_u)$
    (expanded automatically when `expand_twins=True`). Self-loops with matching pole orientation
    ($u = v$ and $s_u = s_v$) encode closed circular replicons (`ContigNode.IS_CYCLE`).

    Over sorted contig lengths $\ell_{(1)} \ge \dots \ge \ell_{(n)}$ with total span
    $L = \sum_{i=1}^n \ell_i$, standard contiguity metrics computed from `contig_lengths`
    include $N_{50} = \ell_{(m)}$ and $L_{50} = m$ at the smallest prefix with
    $\sum_{i=1}^m \ell_{(i)} \ge L / 2$, and the area under the Nx curve
    $\text{auN} = \sum_{i=1}^n \ell_i^2 / L$. Per-contig nucleotide composition (`gc_contents`)
    and replication-associated GC skew $(G - C) / (G + C)$ support replicon QC and ori/ter
    architecture analysis.

References:
    - Li, H. (2016). Minimap and miniasm: fast mapping and de novo assembly for noisy long
      sequences. *Bioinformatics*, 32(14), 2103-2110.
    - Li, H. (2020). auN: a new metric to measure assembly contiguity. *lh3's blog*.
    - Holley, G., & Melsted, P. (2020). Bifrost: highly parallel construction and indexing of
      colored and compacted de Bruijn graphs. *Genome Biology*, 21, 249.
    - Lobry, J. R. (1996). Asymmetric substitution patterns in the two DNA strands of bacteria.
      *Molecular Biology and Evolution*, 13(5), 660-665.

Examples:
    Build a two-contig assembly graph with an overlap link, compute auN, and check GC content:

    ```python
    import numpy as np

    from baclib.seq.align.cigar import Cigars
    from baclib.seq.assembly import Assemblies
    from baclib.seq.models import Seqs

    contigs = Seqs.from_parts(
        [b"ctg_chr1", b"ctg_chr2"],
        [b"ATGGCTAGC" * 30, b"CCGGTTAAG" * 10],
    )
    asm = Assemblies.from_parts(
        contigs,
        depths=np.array([42.0, 40.0], dtype=np.float32),
        sources=np.array([0], dtype=np.int32),
        targets=np.array([1], dtype=np.int32),
        cigars=Cigars.from_exact_matches(np.array([25], dtype=np.int32)),
    )
    lens = asm.contig_lengths.astype(np.float64)
    aun = float(np.sum(lens**2) / np.sum(lens))
    assert len(asm) == 1
    assert asm[0].num_nodes == 2
    assert asm[0].nnz == 2
    assert aun > 200.0
    assert np.all((asm.gc_contents > 0.4) & (asm.gc_contents < 0.7))
    ```
"""

from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar, Literal, Self, cast

import numpy as np

from baclib._native.assembly import NativeAssembly
from baclib._native.loader import Native
from baclib.bitfield import BitField
from baclib.coloring import ColoredBase, ColorSets
from baclib.graph.models import Edge, Graph, Graphs, Node
from baclib.graph.walks import EulerianWalker, GraphWalker, NonBranchingWalker, PostmanWalker, SafeWalker, Walks
from baclib.hashing import KeyedBase
from baclib.interval import LocusBase
from baclib.math.clustering import Clusters
from baclib.pipeline import Pipeline, Tool
from baclib.seq.align.cigar import Cigars
from baclib.seq.alphabet import Alphabet
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.genome import Genomes
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder, SeederBase, SyncmerSeeder
from baclib.seq.models import FeatureKey, Features, Seqs
from baclib.seq.orf import Orfs
from baclib.seq.reads.models import ReadInfo, Reads
from baclib.struct import Column, RaggedBatch
from baclib.types import Types


class ContigNode(Node, total_bits=32):
    r"""32-bit bit-packed contig vertex word stored in [`Assemblies.node_types`][baclib.seq.assembly.Assemblies].

    Packs rounded integer read coverage together with single-bit assembly topology flags
    computed from bidirected pole in/out degrees.

    Attributes:
        COVERAGE: 20-bit unsigned integer read depth (bits 0-19, clamped to `COVERAGE.max_val`).
        IS_TIP: 1-bit dead-end tip flag (bit 20), set when exactly one pole has zero degree
            on a non-circular contig.
        IS_BRANCH: 1-bit repeat/branch flag (bit 21), set when any oriented pole has in- or
            out-degree greater than 1.
        IS_CYCLE: 1-bit circular replicon flag (bit 22), set when the contig carries a
            same-orientation self-loop.
        IS_PLACEHOLDER: 1-bit unsequenced gap/placeholder flag (bit 23), set when a contig
            has declared length $> 0$ but zero stored sequence bytes.
    """

    __slots__ = ()
    COVERAGE = BitField(shift=0, width=20)
    IS_TIP = BitField(shift=20, width=1)
    IS_BRANCH = BitField(shift=21, width=1)
    IS_CYCLE = BitField(shift=22, width=1)
    IS_PLACEHOLDER = BitField(shift=23, width=1)

    def __new__(
        cls,
        coverage: int | None = None,
        *,
        is_tip: bool = False,
        is_branch: bool = False,
        is_cycle: bool = False,
        is_placeholder: bool = False,
    ) -> Self:
        r"""Pack contig coverage and topology flags (or wrap a raw 32-bit word) into a `ContigNode`.

        Args:
            coverage: Rounded integer coverage depth (clamped to `COVERAGE.max_val`), or a
                raw packed 32-bit word when greater than `COVERAGE.max_val` and all flags are
                `False` (`None` sets coverage to 1).
            is_tip: Mark contig as a dead-end tip.
            is_branch: Mark contig as a branching repeat vertex.
            is_cycle: Mark contig as a circular replicon.
            is_placeholder: Mark contig as an unsequenced placeholder.

        Returns:
            A 32-bit bit-packed [`ContigNode`][baclib.seq.assembly.ContigNode] integer.
        """
        if (
            coverage is not None
            and not (is_tip or is_branch or is_cycle or is_placeholder)
            and int(coverage) > cls.COVERAGE.max_val
        ):
            return super().__new__(cls, int(coverage) & 0xFFFFFFFF)
        cov = min(max(1 if coverage is None else int(coverage), 0), cls.COVERAGE.max_val)
        word = (
            cls.COVERAGE.encode(cov)
            | cls.IS_TIP.encode(int(bool(is_tip)))
            | cls.IS_BRANCH.encode(int(bool(is_branch)))
            | cls.IS_CYCLE.encode(int(bool(is_cycle)))
            | cls.IS_PLACEHOLDER.encode(int(bool(is_placeholder)))
        )
        return super().__new__(cls, word)

    @property
    def is_branch(self) -> bool:
        r"""Whether any oriented pole of this contig has in- or out-degree greater than 1."""
        return bool(ContigNode.IS_BRANCH.extract(self))


class ContigEdge(Edge, total_bits=64):
    r"""64-bit bit-packed bidirected contig link stored in [`Assemblies`][baclib.seq.assembly.Assemblies].

    Encodes source and target strand orientations (+/- in [GFA](https://gfa-spec.github.io/GFA-spec/)
    L records) alongside a 29-bit edge weight in the lower 32-bit payload, with endpoint indices
    in the upper bits inherited from [`Edge`][baclib.graph.models.Edge].

    Attributes:
        SRC_REV: 1-bit source orientation flag (bit 1): 0 for forward (+), 1 for reverse
            complement (-).
        TGT_REV: 1-bit target orientation flag (bit 2): 0 for forward (+), 1 for reverse
            complement (-).
        WEIGHT: 29-bit positive integer link weight or read-pair support (bits 3-31).
    """

    __slots__ = ()
    SRC_REV = BitField(shift=1, width=1)
    TGT_REV = BitField(shift=2, width=1)
    WEIGHT = BitField(shift=3, width=29)
    _match_mask: ClassVar[int] = int(SRC_REV.mask | TGT_REV.mask)
    _bidir_mode: ClassVar[int] = 1

    def __new__(
        cls,
        source: int = 0,
        target: int | None = None,
        edge_type: int | None = None,
        *,
        directed: bool = True,
        src_rev: bool = False,
        tgt_rev: bool = False,
        weight: int = 1,
    ) -> Self:
        r"""Pack bidirected contig endpoints, orientations, and weight (or wrap a raw 64-bit word).

        Args:
            source: 0-based source contig index, or a raw packed 64-bit edge word when
                `target` and `edge_type` are both `None`.
            target: 0-based target contig index.
            edge_type: Pre-packed 32-bit lower edge payload overriding orientation and weight
                flags.
            directed: Whether the link is marked directed.
            src_rev: Whether the source contig is traversed in reverse-complement orientation.
            tgt_rev: Whether the target contig is traversed in reverse-complement orientation.
            weight: Positive integer link weight clamped to 1 through `WEIGHT.max_val`.

        Returns:
            A 64-bit bit-packed [`ContigEdge`][baclib.seq.assembly.ContigEdge] integer.

        Raises:
            ValueError: If `source` or `target` is negative.
        """
        if target is None and edge_type is None:
            return super().__new__(cls, int(source))
        src, tgt = int(source), (0 if target is None else int(target))
        if src < 0 or tgt < 0:
            raise ValueError(f"{cls.__name__} endpoints must be non-negative, got ({src}, {tgt}).")
        if edge_type is not None:
            payload = int(edge_type) & cls._type_mask
        else:
            w = min(max(int(weight), 1), cls.WEIGHT.max_val)
            payload = (
                cls.DIRECTED.encode(int(bool(directed)))
                | cls.SRC_REV.encode(int(bool(src_rev)))
                | cls.TGT_REV.encode(int(bool(tgt_rev)))
                | cls.WEIGHT.encode(w)
            )
        return super().__new__(cls, payload | cls.SOURCE.pack(src) | cls.TARGET.pack(tgt))

    @property
    def src_rev(self) -> bool:
        r"""Whether the source contig is traversed in reverse-complement (-) orientation."""
        return bool(ContigEdge.SRC_REV.extract(self))

    @property
    def tgt_rev(self) -> bool:
        r"""Whether the target contig is traversed in reverse-complement (-) orientation."""
        return bool(ContigEdge.TGT_REV.extract(self))


class Assembly(Graph["Assemblies"]):
    r"""Zero-copy [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) cursor view of one compacted contig assembly graph in [`Assemblies`][baclib.seq.assembly.Assemblies].

    Exposes per-contig sequences, lengths, [k-mer](https://en.wikipedia.org/wiki/K-mer) counts,
    read depths, color IDs, overlap [`Cigars`][baclib.seq.align.cigar.Cigars], and scaffold
    [`Walks`][baclib.graph.walks.Walks] for a single graph record alongside inherited
    [`Graph`][baclib.graph.models.Graph] CSR accessors.
    """

    __slots__ = ()
    _batch: Assemblies
    _node_cls: ClassVar[type[Any]] = ContigNode
    _edge_cls: ClassVar[type[Edge]] = ContigEdge
    name: Column[bytes] = Column("names", bytes)

    def _node_slice(self, arr: Any) -> Any:
        n_s, n_e = self._node_span()
        return arr[n_s:n_e]

    @property
    def contigs(self) -> Seqs[Any]:
        r"""Zero-copy [`Seqs`][baclib.seq.models.Seqs] slice of contig sequences belonging to this assembly."""
        return self._node_slice(self._batch.contigs)

    @property
    def contig_lengths(self) -> Types.Int32Array:
        r"""Zero-copy view of contig lengths in base pairs (including placeholders)."""
        return self._node_slice(self._batch.contig_lengths)

    @property
    def kmer_counts(self) -> Types.UInt32Array:
        r"""Zero-copy view of per-contig total [k-mer](https://en.wikipedia.org/wiki/K-mer) observation counts (KC:i tag in [GFA](https://gfa-spec.github.io/GFA-spec/))."""
        return self._node_slice(self._batch.kmer_counts)

    @property
    def depths(self) -> Types.Float32Array:
        r"""Zero-copy view of per-contig mean read coverage depths (dp:f tag in [GFA](https://gfa-spec.github.io/GFA-spec/))."""
        return self._node_slice(self._batch.depths)

    @property
    def color_ids(self) -> Types.UInt32Array:
        r"""Zero-copy view of row indices into `Assemblies.color_sets` ([`ColorSets`][baclib.coloring.ColorSets])."""
        return self._node_slice(self._batch.color_ids)

    @property
    def edge_cigars(self) -> Cigars:
        r"""Zero-copy [`Cigars`][baclib.seq.align.cigar.Cigars] slice of overlap [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) operations for this assembly's edges."""
        n_s, n_e = self._node_span()
        b = self._batch
        return b.edge_cigars[int(b.edge_indptr[n_s]) : int(b.edge_indptr[n_e])]

    @property
    def paths(self) -> Walks:
        r"""Zero-copy [`Walks`][baclib.graph.walks.Walks] slice of scaffold paths and walks for this assembly."""
        b = self._batch
        return b.paths[int(b.path_offsets[self._index]) : int(b.path_offsets[self._index + 1])]


class Assemblies(Graphs[Assembly], ColoredBase, KeyedBase):
    r"""[CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) Structure-of-Arrays (SoA) batch of compacted bidirected contig assembly graphs.

    Stores one or more microbial assembly graphs (or colored compacted
    [de Bruijn](https://en.wikipedia.org/wiki/De_Bruijn_graph) pangenome graphs) in flat
    contiguous [NumPy](https://numpy.org/) buffers inherited from [`Graphs`][baclib.graph.models.Graphs],
    aligned with contig nucleotide sequences, coverage depths,
    [GFA](https://gfa-spec.github.io/GFA-spec/) overlap
    [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) strings, scaffold
    paths, optional per-assembly `names` (supporting $O(1)$ [`KeyedBase`][baclib.hashing.KeyedBase]
    lookup), and optional deduplicated color sets.

    Contig topology flags (`COVERAGE`, `IS_TIP`, `IS_BRANCH`, `IS_CYCLE`, `IS_PLACEHOLDER`)
    are bit-packed into `node_types` via [`ContigNode`][baclib.seq.assembly.ContigNode], while
    oriented overlap links (`SRC_REV`, `TGT_REV`, `WEIGHT`) are packed into `edge_types` via
    [`ContigEdge`][baclib.seq.assembly.ContigEdge]. Calling
    [`to_genomes`][baclib.seq.assembly.Assemblies.to_genomes] projects annotated features or ORFs
    across contig overlap links into a positional [`Genomes`][baclib.seq.genome.Genomes] synteny
    graph.

    Attributes:
        contigs: Flat [`Seqs`][baclib.seq.models.Seqs] batch of contig/unitig nucleotide
            sequences aligned 1-to-1 with `node_types`.
        contig_lengths: Contig lengths in base pairs (may exceed `contigs.lengths` for
            unsequenced GFA * placeholders).
        kmer_counts: Per-contig [k-mer](https://en.wikipedia.org/wiki/K-mer) observation counts
            (GFA KC:i tag).
        depths: Per-contig mean sequencing depths (GFA dp:f tag).
        color_ids: Row index into `color_sets` per contig.
        edge_cigars: Flat [`Cigars`][baclib.seq.align.cigar.Cigars] batch aligned 1-to-1 with
            `edge_targets` storing per-link overlap CIGAR strings.
        paths: Flat [`Walks`][baclib.graph.walks.Walks] batch of oriented GFA P paths and W
            haplotype walks across all assemblies.
        path_offsets: CSR pointer array of length `len(self) + 1` partitioning `paths` across
            individual assemblies.
        names: Optional per-assembly byte identifiers (`len(names) == len(self)`), indexed by
            [`KeyedBase`][baclib.hashing.KeyedBase] when non-empty.
        color_sets: Shared [`ColorSets`][baclib.coloring.ColorSets] table of unique sorted
            unitig sample/genome color subsets.

    Examples:
        Wrap a circular plasmid sequence and inspect its topology and GC fraction:

        ```python
        from baclib.seq.assembly import Assemblies
        from baclib.seq.models import Seqs

        plasmid = Seqs.from_parts([b"pK12_1"], [b"ATG" + b"GCTAGC" * 20 + b"TAA"])
        asm = Assemblies.from_seqs(plasmid, circular=True)
        assert len(asm) == 1
        assert asm.is_circular_nodes.tolist() == [True]
        assert asm.contig_lengths.tolist() == [126]
        assert 0.60 < float(asm.gc_contents[0]) < 0.70
        ```
    """

    _node_fields: ClassVar[tuple[str, ...]] = ("contigs", "contig_lengths", "kmer_counts", "depths", "color_ids")
    _edge_fields: ClassVar[tuple[str, ...]] = ("edge_cigars",)
    _aux_indptr_fields: ClassVar[tuple[tuple[str, str], ...]] = (("path_offsets", "paths"),)
    _record_fields: ClassVar[tuple[str, ...]] = ("names",)
    _shared_fields: ClassVar[tuple[str, ...]] = ("color_sets",)
    _key_field: ClassVar[str] = "names"
    _key_skip_empty: ClassVar[bool] = True
    _DEFAULT_WALKER: ClassVar[GraphWalker] = SafeWalker()
    _view_type: ClassVar[type[Any] | None] = Assembly

    contigs: Seqs[Any] = field(default_factory=Seqs.empty)
    contig_lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    kmer_counts: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    depths: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    color_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    edge_cigars: Cigars = field(default_factory=Cigars.empty)
    paths: Walks = field(default_factory=Walks.empty)
    path_offsets: Types.UInt32Array = field(default_factory=lambda: Types.ZERO_INDPTR_U32.copy())
    names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    color_sets: ColorSets = field(default_factory=ColorSets.empty)

    def __post_init__(self) -> None:
        nv, ne, ng = len(self.node_types), len(self.edge_targets), max(len(self.node_offsets) - 1, 0)
        if nv > 0:
            if len(self.contigs) == 0:
                ids = Native.format_prefixed_ids(b"", nv, pad_width=0, start=1)
                z = np.zeros(nv, dtype=np.int32)
                object.__setattr__(self, "contigs", Seqs(ids, Types.EMPTY_U8, z, z.copy()))
            if len(self.contig_lengths) == 0:
                object.__setattr__(self, "contig_lengths", self.contigs.lengths.copy())
            if len(self.kmer_counts) == 0:
                object.__setattr__(self, "kmer_counts", np.zeros(nv, dtype=np.uint32))
            if len(self.depths) == 0:
                object.__setattr__(self, "depths", np.ones(nv, dtype=np.float32))
            if len(self.color_ids) == 0:
                object.__setattr__(self, "color_ids", np.zeros(nv, dtype=np.uint32))
        if ne > 0 and len(self.edge_cigars) == 0:
            object.__setattr__(self, "edge_cigars", Cigars.from_exact_matches(np.full(ne, -1, dtype=np.int32)))
        if len(self.path_offsets) != ng + 1:
            object.__setattr__(self, "path_offsets", np.zeros(ng + 1, dtype=np.uint32))
        if ng > 0:
            for fname in self._record_fields:
                val = getattr(self, fname)
                if len(val) == 0:
                    object.__setattr__(self, fname, self._zero_field_array(type(self), fname, ng))
                elif len(val) != ng:
                    raise ValueError(f"{type(self).__name__}.{fname} length ({len(val)}) must match len(self) ({ng}).")
        super().__post_init__()

    @property
    def active_contigs(self) -> Seqs[Any]:
        r"""Active [`Seqs`][baclib.seq.models.Seqs] slice restricted to nodes spanned by `node_offsets`."""
        if len(self.node_offsets) <= 1:
            return Seqs.empty()
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        return self.contigs if (n_s == 0 and n_e == len(self.contigs)) else self.contigs[n_s:n_e]

    @property
    def gc_contents(self) -> Types.Float32Array:
        r"""Per-contig fractional G + C content across active contigs."""
        return self.active_contigs.gc_contents()

    @property
    def is_circular_nodes(self) -> Types.BoolArray:
        r"""Boolean mask indicating which active contig vertices carry a circular self-loop (`ContigNode.IS_CYCLE`)."""
        return ContigNode.IS_CYCLE.extract_array(self.active_node_types) != np.uint32(0)

    @staticmethod
    def _coerce_names(
        names: bytes | str | Sequence[bytes | str] | Types.BytesArray | None, n_g: int
    ) -> Types.BytesArray:
        if n_g == 0:
            return Types.EMPTY_BYTES
        if names is None:
            return np.zeros(n_g, dtype="|S1")
        if isinstance(names, (bytes, np.bytes_)):
            raw = [bytes(names)]
        elif isinstance(names, str):
            raw = [names.encode("utf-8")]
        elif isinstance(names, np.ndarray) and names.dtype.kind == "S":
            arr = np.ascontiguousarray(names).ravel()
            if len(arr) != n_g:
                raise ValueError(f"names length ({len(arr)}) must match number of assemblies ({n_g}).")
            return arr.astype("|S1") if arr.dtype.itemsize == 0 else arr
        else:
            raw = [x.encode("utf-8") if isinstance(x, str) else bytes(x) for x in names]
        if len(raw) != n_g:
            raise ValueError(f"names length ({len(raw)}) must match number of assemblies ({n_g}).")
        arr = np.array(raw, dtype="S")
        return arr.astype("|S1") if arr.dtype.itemsize == 0 else arr

    def _refresh_node_types(
        self,
        nt: Types.UInt32Array,
        ip: Types.UInt32Array,
        tg: Types.UInt32Array,
        et: Types.UInt32Array,
        kept_global: Types.Int64Array,
    ) -> Types.UInt32Array:
        del nt
        n_v = len(kept_global)
        if n_v == 0:
            return Types.EMPTY_U32
        seq_lens = self.contigs.lengths[kept_global] if len(self.contigs) > 0 else np.zeros(n_v, dtype=np.int32)
        return self._encode_node_types(
            n_v, ip, tg, et, self.depths[kept_global], seq_lens, self.contig_lengths[kept_global]
        )

    @staticmethod
    def _encode_node_types(
        n_v: int,
        ip: Types.UInt32Array,
        tg: Types.UInt32Array,
        et: Types.UInt32Array,
        depths: Types.Float32Array,
        seq_lengths: Types.Int32Array,
        ctg_lengths: Types.Int32Array,
    ) -> Types.UInt32Array:
        if n_v == 0:
            return Types.EMPTY_U32
        cov = np.clip(np.rint(depths), 0.0, float(ContigNode.COVERAGE.max_val)).astype(np.uint32)
        is_ph = ((seq_lengths == 0) & (ctg_lengths > 0)).astype(np.uint32)
        out_deg = np.zeros(2 * n_v, dtype=np.uint32)
        in_deg = np.zeros(2 * n_v, dtype=np.uint32)
        is_cyc = np.zeros(n_v, dtype=np.uint32)
        if len(tg) > 0:
            srcs = np.repeat(np.arange(n_v, dtype=np.uint32), np.diff(ip).astype(np.intp))
            sr = ContigEdge.SRC_REV.extract_array(et)
            tr = ContigEdge.TGT_REV.extract_array(et)
            np.add.at(out_deg, 2 * srcs + sr, 1)
            np.add.at(in_deg, 2 * tg + tr, 1)
            self_loops = (srcs == tg) & (sr == tr)
            if np.any(self_loops):
                is_cyc[srcs[self_loops]] = 1
        d_f_out, d_r_out = out_deg[0::2], out_deg[1::2]
        d_f_in, d_r_in = in_deg[0::2], in_deg[1::2]
        deg_3p = (d_f_out + d_r_in) > 0
        deg_5p = (d_f_in + d_r_out) > 0
        is_tip = ((deg_3p ^ deg_5p) & (is_cyc == 0)).astype(np.uint32)
        is_br = ((d_f_out > 1) | (d_f_in > 1) | (d_r_out > 1) | (d_r_in > 1)).astype(np.uint32)
        return (
            ContigNode.COVERAGE.pack_array(cov)
            | ContigNode.IS_TIP.pack_array(is_tip)
            | ContigNode.IS_BRANCH.pack_array(is_br)
            | ContigNode.IS_CYCLE.pack_array(is_cyc)
            | ContigNode.IS_PLACEHOLDER.pack_array(is_ph)
        )

    @classmethod
    def from_parts(
        cls,
        contigs: Seqs[Any],
        *,
        contig_lengths: Types.Int32Array | None = None,
        kmer_counts: Types.UInt32Array | None = None,
        depths: Types.Float32Array | None = None,
        sources: Types.Int32Array | None = None,
        targets: Types.Int32Array | None = None,
        src_revs: Types.UInt8Array | None = None,
        tgt_revs: Types.UInt8Array | None = None,
        weights: Types.UInt32Array | None = None,
        cigars: Cigars | None = None,
        paths: Walks | None = None,
        color_ids: Types.UInt32Array | None = None,
        color_sets: ColorSets | None = None,
        node_offsets: Types.UInt32Array | Sequence[int] | None = None,
        names: bytes | str | Sequence[bytes | str] | Types.BytesArray | None = None,
        expand_twins: bool = True,
    ) -> Self:
        r"""Assemble a [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) [`Assemblies`][baclib.seq.assembly.Assemblies] batch from contigs and bidirected COO overlap links.

        Expands reverse-complement twin edges $(v, 1 - s_v) \to (u, 1 - s_u)$ (with reversed
        indel-swapped [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)
        strings) when `expand_twins=True`, stably sorts and deduplicates
        `(source, target, src_rev, tgt_rev)` tuples in $O(|V| + |E| \log |E|)$ time, and derives
        [`ContigNode`][baclib.seq.assembly.ContigNode] tip, branch, cycle, and placeholder
        bitflags from the resulting pole degrees.

        Args:
            contigs: Contig or unitig nucleotide [`Seqs`][baclib.seq.models.Seqs] batch.
            contig_lengths: Declared contig lengths in base pairs (uses `contigs.lengths` when
                `None`). Values larger than zero-length sequences mark placeholder nodes
                (`ContigNode.IS_PLACEHOLDER`).
            kmer_counts: Per-contig [k-mer](https://en.wikipedia.org/wiki/K-mer) observation
                counts (filled with zeros when `None`).
            depths: Per-contig mean read coverage depths (filled with 1.0 when `None`).
            sources: 0-based source contig indices for COO links.
            targets: 0-based target contig indices for COO links.
            src_revs: Source orientation bits (0 forward +, 1 reverse -; all forward when `None`).
            tgt_revs: Target orientation bits (0 forward +, 1 reverse -; all forward when `None`).
            weights: Positive integer link weights clamped to 1 through
                `ContigEdge.WEIGHT.max_val` (filled with 1 when `None`).
            cigars: [`Cigars`][baclib.seq.align.cigar.Cigars] overlap batch aligned with
                `sources`/`targets` (uses unknown-overlap sentinel -1 when `None`).
            paths: [`Walks`][baclib.graph.walks.Walks] scaffold paths partitioned across assemblies
                in `node_offsets` via `paths.graph_indices`.
            color_ids: Per-contig color-set row indices (filled with zeros when `None`).
            color_sets: Shared [`ColorSets`][baclib.coloring.ColorSets] table of unique sorted
                sample/genome color subsets.
            node_offsets: Monotonic offsets partitioning `contigs` across multiple assemblies
                (single assembly spanning 0 to `len(contigs)` when `None`).
            names: Optional per-assembly byte or string identifier(s) matching the number of
                assemblies in `node_offsets`.
            expand_twins: If `True`, synthesize reverse-complement twin arcs for every
                non-self-inverting link so bidirected traversal works in both directions.

        Returns:
            A compacted, deduplicated [`Assemblies`][baclib.seq.assembly.Assemblies] batch.

        Raises:
            ValueError: If only one of `sources`/`targets` is provided, if COO link arrays
                (`targets`, `src_revs`, `tgt_revs`, `weights`, `cigars`) have mismatched lengths,
                or if `names` length disagrees with the assembly count.
            IndexError: If any `sources`, `targets`, or `paths.graph_indices` entry is out of bounds.

        Examples:
            Build a 3-contig branching assembly graph and verify the branch vertex flag:

            ```python
            import numpy as np

            from baclib.seq.assembly import Assemblies, ContigNode
            from baclib.seq.models import Seqs

            ctgs = Seqs.from_parts([b"u0", b"u1", b"u2"], [b"A" * 100, b"C" * 100, b"G" * 100])
            asm = Assemblies.from_parts(
                ctgs,
                sources=np.array([0, 0], dtype=np.int32),
                targets=np.array([1, 2], dtype=np.int32),
            )
            assert ContigNode(int(asm.node_types[0])).is_branch is True
            assert asm[0].nnz == 4
            ```
        """
        if (sources is None) != (targets is None):
            raise ValueError("sources and targets must both be provided or both be None.")
        n_v = len(contigs)
        eff_paths = Walks.empty() if paths is None else paths
        cs = ColorSets.empty() if color_sets is None else color_sets
        eff_no = (
            np.array([0, n_v], dtype=np.uint32)
            if node_offsets is None
            else np.ascontiguousarray(node_offsets, dtype=np.uint32).ravel()
        )
        n_g = max(len(eff_no) - 1, 0)
        if n_g == 0 or len(eff_paths) == 0:
            p_offs = np.zeros(n_g + 1, dtype=np.uint32)
        elif n_g == 1:
            p_offs = np.array([0, len(eff_paths)], dtype=np.uint32)
        else:
            g_idx = eff_paths.graph_indices
            if int(np.max(g_idx)) >= n_g:
                raise IndexError(f"paths.graph_indices out of bounds for {n_g} assemblies.")
            if len(g_idx) > 1 and not bool(np.all(g_idx[:-1] <= g_idx[1:])):
                eff_paths = eff_paths[np.argsort(g_idx, kind="stable").astype(np.int32)]
                g_idx = eff_paths.graph_indices
            p_offs = np.cumulative_sum(np.bincount(g_idx, minlength=n_g), dtype=np.uint32, include_initial=True)
        eff_names = cls._coerce_names(names, n_g if n_g > 0 else 1)

        u_i64 = Types.EMPTY_I64 if sources is None else np.ascontiguousarray(sources, dtype=np.int64).ravel()
        v_i64 = Types.EMPTY_I64 if targets is None else np.ascontiguousarray(targets, dtype=np.int64).ravel()
        m = len(u_i64)
        sr_in = None if src_revs is None else np.ascontiguousarray(src_revs, dtype=np.uint8).ravel()
        tr_in = None if tgt_revs is None else np.ascontiguousarray(tgt_revs, dtype=np.uint8).ravel()
        w_in = None if weights is None else np.ascontiguousarray(weights, dtype=np.uint32).ravel()
        for label, col in (
            ("targets", v_i64),
            ("src_revs", sr_in),
            ("tgt_revs", tr_in),
            ("weights", w_in),
            ("cigars", cigars),
        ):
            if col is not None and len(col) != m:
                raise ValueError(f"{label} length ({len(col)}) must match sources length ({m}).")
        if m > 0:
            for label, idx_arr in (("sources", u_i64), ("targets", v_i64)):
                if int(np.min(idx_arr)) < 0 or int(np.max(idx_arr)) >= n_v:
                    raise IndexError(f"{label} indices out of bounds for {n_v} contigs.")

        if n_v == 0:
            e = Types.EMPTY_U32
            return cls(
                node_types=e,
                node_offsets=eff_no if n_g > 0 else np.zeros(2, dtype=np.uint32),
                edge_indptr=Types.ZERO_INDPTR_U32.copy(),
                edge_targets=e,
                edge_types=e,
                paths=eff_paths,
                path_offsets=p_offs if n_g > 0 else np.zeros(2, dtype=np.uint32),
                names=eff_names,
                color_sets=cs,
            )

        ctg_lens = (
            contigs.lengths.copy()
            if contig_lengths is None
            else np.maximum(np.ascontiguousarray(contig_lengths, dtype=np.int32).ravel(), contigs.lengths)
        )
        kc = (
            np.zeros(n_v, dtype=np.uint32)
            if kmer_counts is None
            else np.ascontiguousarray(kmer_counts, dtype=np.uint32)
        )
        dp = np.ones(n_v, dtype=np.float32) if depths is None else np.ascontiguousarray(depths, dtype=np.float32)
        cids = np.zeros(n_v, dtype=np.uint32) if color_ids is None else np.ascontiguousarray(color_ids, dtype=np.uint32)

        if m == 0:
            ip = np.zeros(n_v + 1, dtype=np.uint32)
            tg = Types.EMPTY_U32
            et = Types.EMPTY_U32
            out_cig = Cigars.empty()
        else:
            u_a = u_i64.astype(np.uint32)
            v_a = v_i64.astype(np.uint32)
            sr_a = np.zeros(m, dtype=np.uint8) if sr_in is None else sr_in
            tr_a = np.zeros(m, dtype=np.uint8) if tr_in is None else tr_in
            w_a = np.ones(m, dtype=np.uint32) if w_in is None else np.maximum(w_in, 1)
            in_cig = Cigars.from_exact_matches(np.full(m, -1, dtype=np.int32)) if cigars is None else cigars
            if expand_twins and np.any(ns := ~((u_a == v_a) & (sr_a != tr_a))):
                u_orig = u_a
                u_a, v_a = np.concatenate((u_orig, v_a[ns])), np.concatenate((v_a, u_orig[ns]))
                sr_a, tr_a = np.concatenate((sr_a, 1 - tr_a[ns])), np.concatenate((tr_a, 1 - sr_a[ns]))
                w_a, in_cig = (
                    np.concatenate((w_a, w_a[ns])),
                    Cigars.concat([in_cig, in_cig[ns].reverse(swap_indels=True)]),
                )
            keys = (
                (u_a.astype(np.uint64) << np.uint64(34))
                | (v_a.astype(np.uint64) << np.uint64(2))
                | ((sr_a.astype(np.uint64) & np.uint64(1)) << np.uint64(1))
                | (tr_a.astype(np.uint64) & np.uint64(1))
            )
            order = np.argsort(keys, kind="stable")
            s_keys = keys[order]
            first = np.ones(len(s_keys), dtype=np.bool_)
            first[1:] = s_keys[1:] != s_keys[:-1]
            kept = order[first]
            ku, tg, ksr, ktr = u_a[kept], v_a[kept], sr_a[kept], tr_a[kept]
            kw = np.minimum(w_a[kept], np.uint32(ContigEdge.WEIGHT.max_val))
            ip = np.cumulative_sum(np.bincount(ku, minlength=n_v), dtype=np.uint32, include_initial=True)
            et = (
                np.uint32(ContigEdge.DIRECTED.encode(1))
                | (ksr.astype(np.uint32) << np.uint32(ContigEdge.SRC_REV.shift))
                | (ktr.astype(np.uint32) << np.uint32(ContigEdge.TGT_REV.shift))
                | (kw << np.uint32(ContigEdge.WEIGHT.shift))
            )
            out_cig = in_cig[kept]

        nt = cls._encode_node_types(n_v, ip, tg, et, dp, contigs.lengths, ctg_lens)
        return cls(
            node_types=nt,
            node_offsets=eff_no,
            edge_indptr=ip,
            edge_targets=tg,
            edge_types=et,
            contigs=contigs,
            contig_lengths=ctg_lens,
            kmer_counts=kc,
            depths=dp,
            color_ids=cids,
            edge_cigars=out_cig,
            paths=eff_paths,
            path_offsets=p_offs,
            names=eff_names,
            color_sets=cs,
        )

    @classmethod
    def from_seqs(
        cls,
        contigs: Seqs[Any],
        *,
        circular: bool | Sequence[bool] | np.ndarray[Any, Any] = False,
        depths: Types.Float32Array | Sequence[float] | None = None,
        per_record: bool = False,
        names: bytes | str | Sequence[bytes | str] | Types.BytesArray | None = None,
        expand_twins: bool = True,
    ) -> Self:
        r"""Wrap unlinked linear or circular [`Seqs`][baclib.seq.models.Seqs] into an [`Assemblies`][baclib.seq.assembly.Assemblies] batch.

        Circular contigs receive a zero-overlap (0M) same-orientation self-loop so both
        `is_circular_nodes` and downstream [`to_genomes`][baclib.seq.assembly.Assemblies.to_genomes]
        origin-wrap projection recognize closed replicons (chromosomes or plasmids).

        Args:
            contigs: Input contig nucleotide sequences.
            circular: Flag or per-contig boolean sequence flagging closed circular replicons.
            depths: Per-contig sequencing coverage depths.
            per_record: If `True`, place each sequence in its own single-contig
                [`Assembly`][baclib.seq.assembly.Assembly] record; if `False`, group all
                sequences into a single multi-contig assembly.
            names: Optional per-assembly identifier(s); defaults to `contigs.ids` when
                `per_record=True` and `names is None`.
            expand_twins: If `True`, include both forward (+ to +) and reverse (- to -)
                self-loop arcs for circular contigs.

        Returns:
            An [`Assemblies`][baclib.seq.assembly.Assemblies] batch wrapping `contigs`.

        Raises:
            ValueError: If `circular` is a sequence whose length does not match `len(contigs)`.

        Examples:
            Wrap a circular chromosome and a linear contig into one assembly:

            ```python
            from baclib.seq.assembly import Assemblies
            from baclib.seq.models import Seqs

            seqs = Seqs.from_parts([b"chr", b"ctg1"], [b"ACGT" * 50, b"TGCA" * 20])
            asm = Assemblies.from_seqs(seqs, circular=[True, False])
            assert len(asm) == 1
            assert asm.is_circular_nodes.tolist() == [True, False]
            ```
        """
        n = len(contigs)
        if n == 0:
            return cls.empty()
        plain = Seqs(ids=contigs.ids, seqs=contigs.seqs, offsets=contigs.offsets, lengths=contigs.lengths)
        if isinstance(circular, (bool, np.bool_)):
            circ_arr = np.full(n, bool(circular), dtype=np.bool_)
        else:
            circ_arr = np.ascontiguousarray(circular, dtype=np.bool_).ravel()
            if len(circ_arr) != n:
                raise ValueError(f"circular length ({len(circ_arr)}) must match len(contigs) ({n}).")

        circ_idx = np.flatnonzero(circ_arr).astype(np.int32)
        cigs = Cigars.from_exact_matches(np.zeros(len(circ_idx), dtype=np.int32)) if len(circ_idx) > 0 else None
        dp = None if depths is None else np.ascontiguousarray(depths, dtype=np.float32).ravel()
        no = np.arange(n + 1, dtype=np.uint32) if per_record else np.array([0, n], dtype=np.uint32)
        eff_names = plain.ids if (per_record and names is None) else names
        return cls.from_parts(
            plain,
            depths=dp,
            sources=circ_idx if len(circ_idx) > 0 else None,
            targets=circ_idx if len(circ_idx) > 0 else None,
            cigars=cigs,
            node_offsets=no,
            names=eff_names,
            expand_twins=expand_twins,
        )

    @classmethod
    def from_annotated(
        cls,
        annotated: AnnotatedSeqs,
        *,
        per_record: bool = False,
        names: bytes | str | Sequence[bytes | str] | Types.BytesArray | None = None,
        expand_twins: bool = True,
    ) -> Self:
        r"""Construct an [`Assemblies`][baclib.seq.assembly.Assemblies] batch from [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs].

        Preserves each record's `circular` replicon topology by forwarding `annotated.seqs`
        and `annotated.circular` to [`from_seqs`][baclib.seq.assembly.Assemblies.from_seqs].

        Args:
            annotated: Annotated sequence batch (for example, parsed from
                [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) or
                [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md)).
            per_record: If `True`, create one assembly graph per record; otherwise combine all
                records as contigs of a single assembly.
            names: Optional per-assembly identifier(s); defaults to `annotated.seqs.ids` when
                `per_record=True` and `names is None`.
            expand_twins: If `True`, emit both forward and reverse circular self-loop twins.

        Returns:
            An [`Assemblies`][baclib.seq.assembly.Assemblies] batch mirroring the replicon
            sequences and circularity flags of `annotated`.
        """
        if len(annotated) == 0:
            return cls.empty()
        return cls.from_seqs(
            annotated.seqs,
            circular=annotated.circular,
            per_record=per_record,
            names=names,
            expand_twins=expand_twins,
        )

    def subgraphs(
        self,
        subsets: Sequence[Graphs.IntSeq] | Clusters | None = None,
        *,
        names: bytes | str | Sequence[bytes | str] | Types.BytesArray | None = None,
        remove_self_loops: bool = False,
        min_edge_weight: int = 1,
    ) -> Self:
        r"""Partition or project `self` into a multi-record [`Assemblies`][baclib.seq.assembly.Assemblies] batch of vertex-induced subgraphs.

        Inherits [`Graphs.subgraphs`][baclib.graph.models.Graphs.subgraphs] (defaulting
        `subsets=None` to all weakly connected components), refreshes [`ContigNode`][baclib.seq.assembly.ContigNode]
        topology flags on every extracted subgraph, preserves subclass per-record metadata, and
        optionally assigns new assembly `names`.

        Args:
            subsets: Optional [`Clusters`][baclib.math.clustering.Clusters] partition or sequence
                of active contig index sequences (`None` splits by connected components).
            names: Optional replacement assembly identifier(s) for the extracted subgraphs.
            remove_self_loops: When `True`, exclude circular self-loop links.
            min_edge_weight: Minimum unpacked link weight required to retain an edge.

        Returns:
            New batch of type `type(self)` with one assembly record per requested subset.
        """
        out = super().subgraphs(subsets, remove_self_loops=remove_self_loops, min_edge_weight=min_edge_weight)
        return out if names is None else out.replace(names=self._coerce_names(names, len(out)))

    def _modal_overlap(self) -> int:
        if len(self) == 0 or len(self.edge_cigars) == 0:
            return 0
        e0 = int(self.edge_indptr[int(self.node_offsets[0])])
        e1 = int(self.edge_indptr[int(self.node_offsets[-1])])
        if e1 <= e0:
            return 0
        t_lens = self.edge_cigars[e0:e1].target_lengths
        pos = t_lens[t_lens > 0]
        return int(np.median(pos)) if len(pos) > 0 else 0

    def resolve_walks(self, walker: GraphWalker, *, node_cover: bool = True) -> Walks:
        r"""Run `walker` over `self`, optionally adapting covering walkers to unitig node-covering mode.

        Args:
            walker: Concrete [`GraphWalker`][baclib.graph.walks.GraphWalker] engine selecting walks.
            node_cover: When `True`, adapt `SafeWalker`, `EulerianWalker`, and `PostmanWalker` to
                unitig node-covering mode with overlap-derived weights and `break_cost`.

        Returns:
            Resolved [`Walks`][baclib.graph.walks.Walks] batch across `self`.
        """
        if isinstance(walker, PostmanWalker):
            eff_cover: GraphWalker.Cover = "nodes" if node_cover else walker.cover
            ov = self._modal_overlap()
            eff_bc = ov if walker.break_cost is None else int(walker.break_cost)
            eff_w = PostmanWalker(
                cover=eff_cover,
                break_cost=eff_bc,
                max_hops=walker.max_hops,
                use_weights=walker.use_weights,
                deduplicate_twins=walker.deduplicate_twins,
            )
            if eff_cover == "nodes":
                n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
                nw = np.maximum(self.contig_lengths[n_s:n_e].astype(np.int64) - ov, 0)
                return eff_w(self, node_weights=nw)
            return eff_w(self)
        if isinstance(walker, SafeWalker):
            eff_cover = "nodes" if node_cover else walker.cover
            return SafeWalker(
                cover=eff_cover,
                close_tips=walker.close_tips,
                deduplicate_twins=walker.deduplicate_twins,
            )(self)
        if isinstance(walker, EulerianWalker):
            eff_cover = "nodes" if node_cover else walker.cover
            return EulerianWalker(cover=eff_cover, deduplicate_twins=walker.deduplicate_twins)(self)
        return walker(self)

    def with_walks(self, walker: GraphWalker | None = None, *, node_cover: bool = True) -> Self:
        r"""Populate `paths` and `path_offsets` on a copy of `self` using a [`GraphWalker`][baclib.graph.walks.GraphWalker].

        Args:
            walker: Concrete graph walker engine (defaults to [`SafeWalker`][baclib.graph.walks.SafeWalker]
                when `None`).
            node_cover: When `True`, adapt `SafeWalker`, `EulerianWalker`, and `PostmanWalker`
                to unitig node-covering mode matching [`WalkSpeller`][baclib.seq.assembly.WalkSpeller].

        Returns:
            New batch of type `type(self)` with resolved per-assembly `paths` and `path_offsets`.
        """
        n_g = len(self)
        if n_g == 0 or self.total_nodes == 0:
            return self.replace(paths=Walks.empty(), path_offsets=np.zeros(n_g + 1, dtype=np.uint32))
        walks = self.resolve_walks(self._DEFAULT_WALKER if walker is None else walker, node_cover=node_cover)
        if len(walks) == 0:
            return self.replace(paths=Walks.empty(), path_offsets=np.zeros(n_g + 1, dtype=np.uint32))
        g_idx = walks.graph_indices
        if len(g_idx) > 1 and not bool(np.all(g_idx[:-1] <= g_idx[1:])):
            walks = walks[np.argsort(g_idx, kind="stable").astype(np.int32)]
            g_idx = walks.graph_indices
        p_offs = np.cumulative_sum(np.bincount(g_idx, minlength=n_g), dtype=np.uint32, include_initial=True)
        return self.replace(paths=walks, path_offsets=p_offs)

    def to_genomes(
        self,
        features: LocusBase | AnnotatedSeqs,
        contig_indices: Sequence[int] | np.ndarray[Any, Any] | None = None,
        *,
        key: FeatureKey | int | None = None,
        include_pseudo: bool = True,
        ids: Any | None = None,
        is_partial: Sequence[bool] | np.ndarray[Any, Any] | None = None,
        is_frameshifted: Sequence[bool] | np.ndarray[Any, Any] | None = None,
        is_split: Sequence[bool] | np.ndarray[Any, Any] | None = None,
        is_pseudo: Sequence[bool] | np.ndarray[Any, Any] | None = None,
        max_bridge_bp: int = 10_000,
        max_bridge_hops: int = 8,
        max_cross_gap: int | None = None,
        expand_twins: bool = True,
    ) -> Genomes:
        r"""Project this compacted assembly graph onto a positional [`Genomes`][baclib.seq.genome.Genomes] synteny graph.

        Maps annotated features, predicted [`Orfs`][baclib.seq.orf.Orfs], or
        [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] onto contig coordinates and bridges
        contig boundaries along bidirected overlap links using bounded
        [Dijkstra](https://en.wikipedia.org/wiki/Dijkstra%27s_algorithm) search
        (`max_bridge_bp`, `max_bridge_hops`) in [Rust](https://www.rust-lang.org/). For a direct
        link between contig $A$ (trailing margin $m_A$ after its terminal feature) and contig $B$
        (leading margin $m_B$ before its initial feature) with
        [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) overlap length
        $\text{ov}$, the synthesized cross-contig [`GeneEdge`][baclib.seq.genome.GeneEdge] records
        the physical gap $g = m_A + m_B - \text{ov}$, recovering operons and overlapping CDS pairs
        split across draft assembly breakpoints.

        Args:
            features: Feature annotations ([`Features`][baclib.seq.models.Features]), predicted
                ORFs ([`Orfs`][baclib.seq.orf.Orfs]), or
                [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] to project onto this assembly's
                contigs.
            contig_indices: 0-based contig index per feature (required when projecting raw
                `Features` onto a multi-contig batch; inferred automatically from `Orfs`,
                `AnnotatedSeqs`, or single-contig batches).
            key: [`FeatureKey`][baclib.seq.models.FeatureKey] filter (for example,
                `FeatureKey.CDS`) applied before projection.
            include_pseudo: Whether to retain features flagged as pseudogenes.
            ids: Integer sequence or [`Clusters`][baclib.math.clustering.Clusters] assigning
                [`GeneNode.ID`][baclib.seq.genome.GeneNode] cluster labels.
            is_partial: Per-feature partial-gene flags (inferred from `Orfs` or qualifiers when
                `None`).
            is_frameshifted: Per-feature frameshift flags (inferred from qualifiers when `None`).
            is_split: Per-feature split-gene flags (inferred from qualifiers when `None`).
            is_pseudo: Per-feature pseudogene flags (inferred from qualifiers when `None`).
            max_bridge_bp: Maximum cumulative sequence length in base pairs traversed across
                unannotated intermediate bridging contigs.
            max_bridge_hops: Maximum number of contig-link hops explored when bridging across
                unannotated contigs.
            max_cross_gap: Upper bound in base pairs on synthesized cross-contig intergenic gaps
                (`None` permits any bridged gap within `max_bridge_bp`).
            expand_twins: If `True`, store symmetric reverse-complement twin synteny arcs.

        Returns:
            A [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
            [`Genomes`][baclib.seq.genome.Genomes] batch containing intra-contig and
            assembly-bridged cross-contig feature synteny graphs.

        Raises:
            ValueError: If `contig_indices` is omitted for multi-contig raw `Features` or its
                length mismatches `len(features)`.
            IndexError: If any contig index is out of bounds for `self.total_nodes`.

        Examples:
            Project a two-gene operon split across a 25M contig overlap into `Genomes`:

            ```python
            import numpy as np

            from baclib.interval import Interval, Strand
            from baclib.seq.align.cigar import Cigars
            from baclib.seq.assembly import Assemblies
            from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs

            ctgs = Seqs.from_parts([b"c0", b"c1"], [b"A" * 200, b"G" * 200])
            asm = Assemblies.from_parts(
                ctgs,
                sources=np.array([0], dtype=np.int32),
                targets=np.array([1], dtype=np.int32),
                cigars=Cigars.from_exact_matches(np.array([25], dtype=np.int32)),
            )
            feats = Features.from_list(
                [
                    Feature(FeatureKey.CDS, Interval(20, 180, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"dnaA"})),
                    Feature(FeatureKey.CDS, Interval(15, 175, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"dnaN"})),
                ]
            )
            sense = asm.to_genomes(feats, [0, 1]).sense_edges()
            assert sense.edge_gaps.tolist() == [10]
            assert sense.is_cross_contig_edges.tolist() == [True]
            ```
        """
        if len(self) == 0:
            return Genomes.empty()
        s0, s1 = int(self.node_offsets[0]), int(self.node_offsets[-1])
        n_contigs = s1 - s0
        asm_c_offs = self.node_offsets - np.uint32(s0)

        raw_seqs: Seqs | None = None
        raw_feats: Features | None = None
        if isinstance(features, AnnotatedSeqs):
            raw_feats, ann_cidx, _, _ = features.select_features(key, include_pseudo)
            key = None
            raw_ivs = raw_feats.intervals
            raw_seqs = features.extract_feature_seqs(raw_feats, ann_cidx)
            eff_cidx = (
                ann_cidx if contig_indices is None else np.ascontiguousarray(contig_indices, dtype=np.uint32).ravel()
            )
            eff_part: Sequence[bool] | np.ndarray[Any, Any] | None = is_partial
        else:
            raw_ivs = features.intervals
            if isinstance(features, Orfs):
                raw_seqs = features.seqs if len(features.seqs) > 0 else None
                eff_part = features.is_partial if is_partial is None else is_partial
            else:
                if isinstance(features, Features):
                    raw_feats = features
                eff_part = is_partial
            auto_cidx = features.locus_seq_indices
            if contig_indices is not None:
                cidx_i64 = np.asarray(contig_indices, dtype=np.int64).ravel()
                if len(cidx_i64) > 0 and (int(cidx_i64.min()) < 0 or int(cidx_i64.max()) >= n_contigs):
                    raise IndexError(f"contig_indices out of bounds for {n_contigs} contigs.")
                eff_cidx = np.ascontiguousarray(cidx_i64, dtype=np.uint32)
            elif auto_cidx is not None:
                eff_cidx = auto_cidx
            elif n_contigs == 1:
                eff_cidx = np.zeros(len(raw_ivs), dtype=np.uint32)
            else:
                raise ValueError(
                    f"contig_indices is required when projecting {type(features).__name__} onto a multi-contig Assemblies batch."
                )

        if len(eff_cidx) != len(raw_ivs):
            raise ValueError(f"contig_indices length ({len(eff_cidx)}) must match features length ({len(raw_ivs)}).")

        if raw_feats is not None and (key is not None or not include_pseudo):
            pseudo_all = Genomes.is_pseudo_mask(raw_feats)
            mask = np.ones(len(raw_feats), dtype=np.bool_)
            if key is not None:
                mask &= raw_feats.keys == np.uint8(int(FeatureKey(int(key))))
            if not include_pseudo:
                mask &= ~pseudo_all
            if not np.all(mask):
                raw_feats = raw_feats[mask]
                raw_ivs = raw_feats.intervals
                if raw_seqs is not None:
                    raw_seqs = raw_seqs[mask]
                eff_cidx = eff_cidx[mask]
                if eff_part is not None:
                    eff_part = np.ascontiguousarray(eff_part, dtype=np.bool_).ravel()[mask]
                if is_frameshifted is not None:
                    is_frameshifted = np.ascontiguousarray(is_frameshifted, dtype=np.bool_).ravel()[mask]
                if is_split is not None:
                    is_split = np.ascontiguousarray(is_split, dtype=np.bool_).ravel()[mask]
                if is_pseudo is not None:
                    is_pseudo = np.ascontiguousarray(is_pseudo, dtype=np.bool_).ravel()[mask]

        if len(raw_ivs) > 0 and (int(np.min(eff_cidx)) < 0 or int(np.max(eff_cidx)) >= n_contigs):
            raise IndexError(f"contig_indices out of bounds for Assemblies batch with {n_contigs} total contigs.")

        if raw_feats is not None:
            inf_part, inf_fs, inf_sp, inf_ps = Genomes.infer_feature_flags(raw_feats)
            use_part = inf_part if eff_part is None else eff_part
            use_fs = inf_fs if is_frameshifted is None else is_frameshifted
            use_sp = inf_sp if is_split is None else is_split
            use_ps = inf_ps if is_pseudo is None else is_pseudo
        else:
            use_part = eff_part
            use_fs = is_frameshifted
            use_sp = is_split
            use_ps = is_pseudo

        e0, e1 = int(self.edge_indptr[s0]), int(self.edge_indptr[s1])
        c_ip = self.edge_indptr[s0 : s1 + 1] - np.uint32(e0)
        c_tg = self.edge_targets[e0:e1] - np.uint32(s0)
        c_et = self.edge_types[e0:e1]
        c_ov = self.edge_cigars[e0:e1].query_lengths if e1 > e0 else np.empty(0, dtype=np.int32)
        c_lens = self.contig_lengths[s0:s1].astype(np.int64)
        circ = self.is_circular_nodes
        n_asm = len(self)
        ctg_ids = self.contigs.ids[s0:s1] if len(self.contigs) >= s1 else Types.EMPTY_BYTES
        fallback = np.zeros(n_asm, dtype=ctg_ids.dtype if len(ctg_ids) > 0 else "|S1")
        if len(ctg_ids) > 0:
            s_a, e_a = asm_c_offs[:-1].astype(np.int64), asm_c_offs[1:].astype(np.int64)
            has_c = (e_a > s_a) & (s_a < len(ctg_ids))
            fallback[has_c] = ctg_ids[s_a[has_c]]
        if len(self.names) == n_asm and bool(np.any(non_empty := self.names != b"")):
            w = max(self.names.dtype.itemsize, fallback.dtype.itemsize, 1)
            asm_names = np.where(non_empty, self.names.astype(f"|S{w}"), fallback.astype(f"|S{w}"))
        else:
            asm_names = fallback
        feat_cids = self.color_ids[s0:s1][eff_cidx] if (self.is_colored and len(eff_cidx) > 0) else None
        feat_cs = self.color_sets if self.is_colored else None

        return Genomes.build_projected_batch(
            raw_ivs,
            eff_cidx,
            asm_c_offs,
            features=raw_feats,
            seqs=raw_seqs,
            names=asm_names,
            ids=ids,
            color_ids=feat_cids,
            color_sets=feat_cs,
            contig_lengths=c_lens,
            circular=circ,
            c_edge_indptr=c_ip,
            c_edge_targets=c_tg,
            c_edge_types=c_et,
            c_edge_overlaps=c_ov,
            is_partial=use_part,
            is_frameshifted=use_fs,
            is_split=use_sp,
            is_pseudo=use_ps,
            max_bridge_bp=max_bridge_bp,
            max_bridge_hops=max_bridge_hops,
            max_cross_gap=max_cross_gap,
            expand_twins=expand_twins,
        )

    @staticmethod
    def _expand_csr_spans(
        indptr: Types.UInt32Array, indices: Types.Int32Array
    ) -> tuple[Types.Int32Array, Types.Int32Array, int]:
        sel_lens = (indptr[indices + 1] - indptr[indices]).astype(np.int32)
        new_offs = RaggedBatch.lengths_to_offsets(sel_lens)
        tot = int(new_offs[-1] + sel_lens[-1])
        flat_idx = Native.ragged_expand_indices(indptr[:-1].astype(np.int32), new_offs, sel_lens, indices, tot)
        return flat_idx, sel_lens, tot

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        n_g = len(self)
        if n_g == 0:
            return self._empty_preserving_shared()
        if isinstance(item, slice) and item.step in (None, 1):
            g_s, g_e, _ = item.indices(n_g)
            if g_s >= g_e:
                return self._empty_preserving_shared()
            if g_s == 0 and g_e == n_g:
                return self
            n_s, n_e = int(self.node_offsets[g_s]), int(self.node_offsets[g_e])
            e_s, e_e = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
            p_s, p_e = int(self.path_offsets[g_s]), int(self.path_offsets[g_e])
            rec_kw: dict[str, Any] = {f: getattr(self, f)[g_s:g_e] for f in self._record_fields}
            rec_kw.update(
                {
                    f: (ch.empty() if len(ch := getattr(self, f)) == 0 else ch[g_s:g_e])
                    for f in self._record_nested_fields
                }
            )
            return type(self)(
                node_types=self.node_types[n_s:n_e],
                node_offsets=self.node_offsets[g_s : g_e + 1] - np.uint32(n_s),
                edge_indptr=self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s),
                edge_targets=self.edge_targets[e_s:e_e] - np.uint32(n_s),
                edge_types=self.edge_types[e_s:e_e],
                contigs=self.contigs[n_s:n_e] if n_e > n_s else Seqs.empty(),
                contig_lengths=self.contig_lengths[n_s:n_e],
                kmer_counts=self.kmer_counts[n_s:n_e],
                depths=self.depths[n_s:n_e],
                color_ids=self.color_ids[n_s:n_e],
                edge_cigars=self.edge_cigars[e_s:e_e] if e_e > e_s else Cigars.empty(),
                paths=self.paths[p_s:p_e] if p_e > p_s else Walks.empty(),
                path_offsets=self.path_offsets[g_s : g_e + 1] - np.uint32(p_s),
                color_sets=self.color_sets,
                **rec_kw,
            )

        indices = self._normalize_indices(item)
        if len(indices) == 0:
            return self._empty_preserving_shared()

        nt, no, ip, tg, et = self._concat_soa_base([self._slice_span(int(i), int(i) + 1) for i in indices])
        n_idx, _, tot_n = self._expand_csr_spans(self.node_offsets, indices)
        e_idx, _, tot_e = self._expand_csr_spans(self.edge_indptr[self.node_offsets], indices)
        p_idx, sel_p_lens, tot_p = self._expand_csr_spans(self.path_offsets, indices)
        p_cnts = np.cumulative_sum(sel_p_lens, dtype=np.uint32, include_initial=True)

        rec_kw = {f: getattr(self, f)[indices] for f in self._record_fields}
        rec_kw.update(
            {f: (ch.empty() if len(ch := getattr(self, f)) == 0 else ch[indices]) for f in self._record_nested_fields}
        )
        return type(self)(
            node_types=nt,
            node_offsets=no,
            edge_indptr=ip,
            edge_targets=tg,
            edge_types=et,
            contigs=self.contigs[n_idx] if tot_n > 0 else Seqs.empty(),
            contig_lengths=self.contig_lengths[n_idx],
            kmer_counts=self.kmer_counts[n_idx],
            depths=self.depths[n_idx],
            color_ids=self.color_ids[n_idx],
            edge_cigars=self.edge_cigars[e_idx] if tot_e > 0 else Cigars.empty(),
            paths=self.paths[p_idx] if tot_p > 0 else Walks.empty(),
            path_offsets=p_cnts,
            color_sets=self.color_sets,
            **rec_kw,
        )


# Compacted de Bruijn Graph Builder & Walk-to-Sequence Speller ---------------------------------------------------------
class Assembler(Tool[Seqs[Any], Assemblies]):
    r"""Compacted (and optionally colored) bidirected [de Bruijn graph](https://en.wikipedia.org/wiki/De_Bruijn_graph) builder.

    Extracts 2-bit DNA [k-mers](https://en.wikipedia.org/wiki/K-mer) ($1 \le k \le 128$,
    packed into 64-, 128-, or 256-bit words in [Rust](https://www.rust-lang.org/)) from
    [`Seqs`][baclib.seq.models.Seqs] or [`Reads`][baclib.seq.reads.models.Reads], filters low-quality
    bases (`min_base_qual`) and rare $k$-mer errors (`min_count`), compacts maximal 1-to-1
    non-branching chains (splitting at color-set boundaries when colored), optionally clips short
    low-coverage dead-end error tips (`max_tip_len`) and low-depth unitigs (`min_depth`) with
    post-pruning re-compaction, and returns a [GFA](https://gfa-spec.github.io/GFA-spec/)-ready
    [`Assemblies`][baclib.seq.assembly.Assemblies] batch linked by exact $(k - 1)$-bp overlaps.

    Pipe into [`WalkSpeller`][baclib.seq.assembly.WalkSpeller] via `|` to spell unitigs,
    safe omnitigs, zero-repeat eulertigs, or minimum-character matchtigs as
    [`Seqs`][baclib.seq.models.Seqs].

    Attributes:
        k: $k$-mer length in 1 to 128 (must be odd when `canonical=True` to avoid palindromic
            single-$k$-mer self-loops).
        min_count: Minimum $k$-mer multiplicity retained as solid (1 for lossless reference
            graphs; use at least 2 for raw sequencing reads).
        min_base_qual: Minimum [Phred quality score](https://en.wikipedia.org/wiki/Phred_quality_score)
            (0 to 93) when input is `Reads`; bases below this threshold break the rolling $k$-mer
            window.
        max_tip_len: Maximum dead-end tip length in base pairs eligible for sibling-aware clipping
            and re-compaction (0 disables tip clipping; typical read-assembly value is $2k$).
        max_bubble_len: Maximum arm length in base pairs eligible for minor-depth 2-path bubble
            popping (0 disables bubble popping; never collapses differently colored alleles).
        min_depth: Minimum mean unitig $k$-mer coverage depth retained before re-compaction
            (0.0 disables depth pruning).
        canonical: If `True`, merge reverse-complement $k$-mers into a bidirected DNA graph; if
            `False`, build a stranded directed de Bruijn graph (permitting even `k`).
        color_by: Coloring strategy populating `Assemblies.color_sets`: `"none"` for uncolored
            assembly, `"record"` for one color per input sequence named by `seqs.ids`, or `"run"`
            for one color per `Reads` run via `ReadInfo.RUN_ID`.

    Examples:
        Build a colored pangenome de Bruijn graph across two diverging KL1/KL2 alleles:

        ```python
        from baclib.seq.assembly import Assembler
        from baclib.seq.models import Seqs

        flank_l = b"ATGCCGTTAGCAATGCTTACCGAT"
        flank_r = b"GCTACGTAGTCGAATGTCGTAGCA"
        alleles = Seqs.from_parts(
            [b"KL1", b"KL2"],
            [flank_l + b"CCGATAGTCAGTCATCGATG" + flank_r, flank_l + b"TTGCACGTAGGCTAGCTTCA" + flank_r],
        )
        asm = Assembler(k=15, color_by="record")(alleles)
        assert asm.is_colored and asm.color_names.tolist() == [b"KL1", b"KL2"]
        assert asm.total_nodes == 4
        ```
    """

    type ColorBy = Literal["none", "record", "run"]
    _COLOR_BY_MODES: ClassVar[frozenset[str]] = frozenset({"none", "record", "run"})
    streamable: ClassVar[bool] = False

    k: int = 31
    min_count: int = 1
    min_base_qual: int = 0
    max_tip_len: int = 0
    max_bubble_len: int = 0
    min_depth: float = 0.0
    canonical: bool = True
    color_by: Assembler.ColorBy = "none"

    @classmethod
    def _validate_common(
        cls,
        owner: str,
        min_count: int,
        min_base_qual: int,
        max_tip_len: int,
        max_bubble_len: int,
        min_depth: float,
        color_by: str,
    ) -> None:
        if int(min_count) < 1:
            raise ValueError(f"{owner} min_count must be >= 1, got {min_count}.")
        if not (0 <= int(min_base_qual) <= 93):
            raise ValueError(f"{owner} min_base_qual must be in [0, 93], got {min_base_qual}.")
        if int(max_tip_len) < 0:
            raise ValueError(f"{owner} max_tip_len must be >= 0, got {max_tip_len}.")
        if int(max_bubble_len) < 0:
            raise ValueError(f"{owner} max_bubble_len must be >= 0, got {max_bubble_len}.")
        if float(min_depth) < 0.0:
            raise ValueError(f"{owner} min_depth must be >= 0.0, got {min_depth}.")
        if color_by not in cls._COLOR_BY_MODES:
            raise ValueError(
                f"Unsupported {owner} color_by={color_by!r}; expected one of {sorted(cls._COLOR_BY_MODES)}."
            )

    def __post_init__(self) -> None:
        if not (1 <= int(self.k) <= 128):
            raise ValueError(f"Assembler k must be in [1, 128], got {self.k}.")
        if self.canonical and (int(self.k) % 2 == 0):
            raise ValueError(
                f"Assembler requires odd k when canonical=True to prevent palindromic single-kmer self-loops, got {self.k}."
            )
        self._validate_common(
            "Assembler",
            self.min_count,
            self.min_base_qual,
            self.max_tip_len,
            self.max_bubble_len,
            self.min_depth,
            self.color_by,
        )
        super().__post_init__()

    @staticmethod
    def _prepare_colors(
        seqs: Seqs[Any],
        color_by: Assembler.ColorBy,
        colors: Types.Int32Array | Sequence[int] | None,
        color_names: Types.BytesArray | Sequence[bytes | str] | None,
        *,
        owner_name: str,
    ) -> tuple[Types.Int32Array | None, Types.BytesArray, int]:
        n_seqs = len(seqs)
        seq_colors: Types.Int32Array | None = None
        eff_names: Sequence[bytes | str] | Types.BytesArray | None = color_names
        num_colors = 0
        if colors is not None:
            sc = np.ascontiguousarray(colors, dtype=np.int32).ravel()
            if len(sc) != n_seqs:
                raise ValueError(f"colors length ({len(sc)}) must match len(seqs) ({n_seqs}).")
            if len(sc) > 0 and int(sc.min()) < 0:
                raise ValueError("colors must contain non-negative integer color IDs.")
            seq_colors, num_colors = sc, (int(sc.max()) + 1 if len(sc) > 0 else 0)
        elif color_by == "record":
            seq_colors, num_colors = np.arange(n_seqs, dtype=np.int32), n_seqs
            if eff_names is None:
                eff_names = seqs.ids
        elif color_by == "run":
            if not isinstance(seqs, Reads):
                raise TypeError(f"{owner_name}(color_by='run') requires a Reads input batch.")
            seq_colors = ReadInfo.RUN_ID.extract_array(seqs.infos).astype(np.int32)
            num_colors = max(len(seqs.run_names), int(seq_colors.max()) + 1 if len(seq_colors) > 0 else 0)
            if eff_names is None and len(seqs.run_names) > 0:
                eff_names = seqs.run_names
        names_arr, num_colors = ColorSets.coerce_names(eff_names, num_colors)
        return seq_colors, names_arr, num_colors

    @staticmethod
    def _build_result_assemblies(
        res: tuple[Any, ...],
        *,
        has_colors: bool,
        num_colors: int,
        names_arr: Types.BytesArray,
    ) -> Assemblies:
        n_u, u_seqs, u_offs, u_lens, kc, dp, cids, srcs, tgts, srs, trs, link_ovs, cs_cols, cs_offs, cs_lens = res
        if n_u == 0:
            return Assemblies.empty()
        ids = Native.format_prefixed_ids(b"u", n_u, pad_width=0, start=0)
        contigs = Seqs(ids=ids, seqs=u_seqs, offsets=u_offs, lengths=u_lens)
        cigs = Cigars.from_exact_matches(link_ovs) if len(srcs) > 0 else None
        color_sets = (
            ColorSets(
                colors=cs_cols,
                offsets=cs_offs,
                lengths=cs_lens,
                meta=np.array([num_colors], dtype=np.int32),
                names=names_arr,
            )
            if has_colors and len(cs_offs) > 0
            else ColorSets.empty()
        )
        return Assemblies.from_parts(
            contigs,
            kmer_counts=kc,
            depths=dp,
            sources=srcs if len(srcs) > 0 else None,
            targets=tgts if len(tgts) > 0 else None,
            src_revs=srs if len(srs) > 0 else None,
            tgt_revs=trs if len(trs) > 0 else None,
            cigars=cigs,
            color_ids=cids if has_colors else None,
            color_sets=color_sets,
            expand_twins=False,
        )

    def __call__(
        self,
        seqs: Seqs[Any],
        /,
        *,
        colors: Types.Int32Array | Sequence[int] | None = None,
        color_names: Types.BytesArray | Sequence[bytes | str] | None = None,
    ) -> Assemblies:
        r"""Construct a compacted [de Bruijn](https://en.wikipedia.org/wiki/De_Bruijn_graph) [`Assemblies`][baclib.seq.assembly.Assemblies] graph from `seqs` or `Reads`.

        Args:
            seqs: Input nucleotide [`Seqs`][baclib.seq.models.Seqs] or
                [`Reads`][baclib.seq.reads.models.Reads] batch.
            colors: Per-sequence 0-based integer color IDs of length `len(seqs)`, overriding
                `self.color_by` when supplied.
            color_names: Color labels matching the number of colors.

        Returns:
            A compacted [`Assemblies`][baclib.seq.assembly.Assemblies] graph containing unitig
            sequences, [k-mer](https://en.wikipedia.org/wiki/K-mer) counts, coverage depths,
            exact $(k - 1)$-bp overlap links, and optional deduplicated
            [`ColorSets`][baclib.coloring.ColorSets].

        Raises:
            TypeError: If `color_by="run"` is used on a non-`Reads` input batch.
            ValueError: If `colors` length differs from `len(seqs)` or contains negative IDs.
        """
        if len(seqs) == 0:
            return Assemblies.empty()
        quals = seqs.quals if (isinstance(seqs, Reads) and int(self.min_base_qual) > 0) else None
        seq_colors, names_arr, num_colors = self._prepare_colors(
            seqs, self.color_by, colors, color_names, owner_name="Assembler"
        )
        res = NativeAssembly.assemble_cdbg(
            seqs,
            comp_lut=Alphabet.DNA.complement_lut,
            k=int(self.k),
            min_count=int(self.min_count),
            min_base_qual=int(self.min_base_qual),
            canonical=bool(self.canonical),
            max_tip_len=int(self.max_tip_len),
            max_bubble_len=int(self.max_bubble_len),
            min_depth=float(self.min_depth),
            quals=quals,
            seq_colors=seq_colors,
            num_colors=num_colors,
        )
        return self._build_result_assemblies(
            res,
            has_colors=seq_colors is not None,
            num_colors=num_colors,
            names_arr=names_arr,
        )


class SeederAssembler(Pipeline[Seqs[Any], Assemblies]):
    r"""Homopolymer-compressed seed-space [de Bruijn graph](https://en.wikipedia.org/wiki/De_Bruijn_graph) (mDBG) long-read assembler.

    Compresses consecutive identical DNA bases (homopolymer compression, HPC) on the fly when
    `homopolymer_compress=True`, extracts ordered [`SyncmerSeeder`][baclib.seq.kmers.seeds.SyncmerSeeder]
    or [`MinimizerSeeder`][baclib.seq.kmers.seeds.MinimizerSeeder] seed chains in
    [Rust](https://www.rust-lang.org/), builds and compacts an order-$k$ seed-tuple bidirected
    de Bruijn graph with optional [`ColorSets`][baclib.coloring.ColorSets] coloring, projects
    per-HPC-base run-length consensus across all supporting reads and link overlaps via
    Union-Find so every bidirected link carries an exact uncompressed base-pair overlap
    [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations), and applies
    optional dead-end tip clipping (`max_tip_len`) and depth pruning (`min_depth`).

    Pipes seamlessly into [`WalkSpeller`][baclib.seq.assembly.WalkSpeller] and
    [`Polisher`][baclib.seq.variants.Polisher] for PacBio HiFi and Q20+ ONT R10.4 microbial
    chromosome and plasmid assembly.

    Attributes:
        k: Seed-tuple order $k$ in 2 to 64 (must be odd when `canonical=True`).
        seeder: DNA [`SyncmerSeeder`][baclib.seq.kmers.seeds.SyncmerSeeder] or
            [`MinimizerSeeder`][baclib.seq.kmers.seeds.MinimizerSeeder] generating ordered seeds.
        homopolymer_compress: When `True`, collapse homopolymer runs prior to seeding and
            restore consensus base-space run lengths across all supporting reads.
        min_count: Minimum seed-tuple observation count retained as solid.
        min_base_qual: Minimum [Phred quality score](https://en.wikipedia.org/wiki/Phred_quality_score)
            (0 to 93) on `Reads`; when `homopolymer_compress=True`, a run is retained if its
            maximum base quality meets `min_base_qual`.
        max_tip_len: Maximum uncompressed dead-end tip length in base pairs eligible for
            sibling-aware clipping and re-compaction (0 disables tip clipping).
        max_bubble_len: Maximum uncompressed arm length in base pairs eligible for minor-depth
            2-path bubble popping (0 disables bubble popping; never collapses differently colored
            alleles).
        min_depth: Minimum mean unitig tuple coverage depth retained before re-compaction.
        canonical: If `True`, merge reverse-complement tuples into a bidirected DNA graph.
        color_by: Coloring strategy populating `Assemblies.color_sets` (`"none"`, `"record"`, or
            `"run"`).

    References:
        - Ekim, B., Berger, B., & Chikhi, R. (2021). Minimizer-space de Bruijn graphs:
          whole-genome assembly of long reads in minutes on a personal computer. *Cell Systems*,
          12(10), 958-968.
        - Benoit, G., et al. (2024). Genome-scale metagenome assembly of long reads with
          metaMDBG. *Nature Biotechnology*, 42, 1378-1383.
    """

    streamable: ClassVar[bool] = False

    k: int = 7
    seeder: SeederBase = field(
        default_factory=lambda: SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=15, s=5, canonical=True)
    )
    homopolymer_compress: bool = True
    min_count: int = 2
    min_base_qual: int = 0
    max_tip_len: int = 0
    max_bubble_len: int = 0
    min_depth: float = 0.0
    canonical: bool = True
    color_by: Assembler.ColorBy = "none"

    def __post_init__(self) -> None:
        if not (2 <= int(self.k) <= 64):
            raise ValueError(f"SeederAssembler k must be in [2, 64], got {self.k}.")
        if self.canonical and (int(self.k) % 2 == 0):
            raise ValueError(
                f"SeederAssembler requires odd k when canonical=True to prevent palindromic seed-tuple self-loops, got {self.k}."
            )
        if not isinstance(self.seeder, (SyncmerSeeder, MinimizerSeeder)):
            raise TypeError(
                f"SeederAssembler seeder must be SyncmerSeeder or MinimizerSeeder, got {type(self.seeder).__name__}."
            )
        if self.seeder.alphabet != Alphabet.DNA:
            raise ValueError(f"SeederAssembler requires Alphabet.DNA seeder, got {self.seeder.alphabet!r}.")
        if self.canonical and (int(self.seeder.k) % 2 == 0):
            raise ValueError(
                f"SeederAssembler requires odd seeder.k when canonical=True to prevent palindromic seeds, got {self.seeder.k}."
            )
        if self.seeder.is_canonical != bool(self.canonical):
            object.__setattr__(self, "seeder", self.seeder.replace(canonical=bool(self.canonical)))
        Assembler._validate_common(
            "SeederAssembler",
            self.min_count,
            self.min_base_qual,
            self.max_tip_len,
            self.max_bubble_len,
            self.min_depth,
            self.color_by,
        )
        super().__post_init__()

    def __call__(
        self,
        seqs: Seqs[Any],
        /,
        *,
        colors: Types.Int32Array | Sequence[int] | None = None,
        color_names: Types.BytesArray | Sequence[bytes | str] | None = None,
    ) -> Assemblies:
        r"""Assemble long reads or sequences into a compacted [`Assemblies`][baclib.seq.assembly.Assemblies] graph in seed space.

        Args:
            seqs: Input DNA [`Seqs`][baclib.seq.models.Seqs] or [`Reads`][baclib.seq.reads.models.Reads] batch.
            colors: Optional per-sequence 0-based integer color IDs overriding `self.color_by`.
            color_names: Optional color labels matching the number of colors.

        Returns:
            Compacted [`Assemblies`][baclib.seq.assembly.Assemblies] graph with consensus
            base-space unitigs, exact overlap [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)
            links, tuple depths, and optional [`ColorSets`][baclib.coloring.ColorSets].

        Raises:
            TypeError: If `color_by="run"` is used on a non-`Reads` input batch.
            ValueError: If `colors` length differs from `len(seqs)` or contains negative IDs.

        Examples:
            Assemble long reads from a synthetic 3 kb DNA locus:

            ```python
            from baclib.seq.assembly import SeederAssembler, WalkSpeller
            from baclib.seq.models import Seqs

            ref = Seqs.random(n_seqs=1, length=3000, rng=7)
            reads = Seqs.concat([ref, ref.reverse_complement(), ref])
            tigs = (SeederAssembler(k=5, min_count=2) | WalkSpeller())(reads)
            assert len(tigs) == 1 and len(tigs[0].seq) > 2900
            ```
        """
        if len(seqs) == 0:
            return Assemblies.empty()
        quals = seqs.quals if (isinstance(seqs, Reads) and int(self.min_base_qual) > 0) else None
        seq_colors, names_arr, num_colors = Assembler._prepare_colors(
            seqs, self.color_by, colors, color_names, owner_name="SeederAssembler"
        )
        hk, seq_hasher = self.seeder.resolve_hasher(canonical=bool(self.canonical))
        is_sync = isinstance(self.seeder, SyncmerSeeder)
        seed_param = int(self.seeder.s) if is_sync else int(cast(MinimizerSeeder, self.seeder).w)
        res = NativeAssembly.assemble_mdbg(
            seqs,
            alphabet=self.seeder.alphabet,
            seq_hasher=seq_hasher,
            hasher_kind=hk,
            seeder_kind=1 if is_sync else 0,
            k=int(self.k),
            seed_k=int(self.seeder.k),
            seed_param=seed_param,
            homopolymer_compress=bool(self.homopolymer_compress),
            min_count=int(self.min_count),
            min_base_qual=int(self.min_base_qual),
            canonical=bool(self.canonical),
            max_tip_len=int(self.max_tip_len),
            max_bubble_len=int(self.max_bubble_len),
            min_depth=float(self.min_depth),
            quals=quals,
            seq_colors=seq_colors,
            num_colors=num_colors,
        )
        return Assembler._build_result_assemblies(
            res,
            has_colors=seq_colors is not None,
            num_colors=num_colors,
            names_arr=names_arr,
        )


class WalkSpeller(Pipeline[Assemblies, Seqs]):
    r"""Walk-resolution and sequence-spelling pipeline turning assembly graphs into contig sequences.

    Runs a configured [`GraphWalker`][baclib.graph.walks.GraphWalker] over an
    [`Assemblies`][baclib.seq.assembly.Assemblies] graph and stitches the oriented unitig walks
    into spelled [`Seqs`][baclib.seq.models.Seqs] in [Rust](https://www.rust-lang.org/), trimming
    link [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) overlaps
    between consecutive steps (plus the wrap-around closure overlap on circular walks so closed
    plasmids have no duplicated terminal seam):

    - `NonBranchingWalker`: unitigs.
    - `SafeWalker`: omnitigs (maximal safe contigs without false repeat chimeras).
    - `EulerianWalker`: eulertigs (minimum plain-text SPSS via
      [Eulerian paths](https://en.wikipedia.org/wiki/Eulerian_path) without repeated
      [k-mers](https://en.wikipedia.org/wiki/K-mer)).
    - `PostmanWalker`: matchtigs (minimum-character SPSS bridging short repeats via the
      [Chinese postman problem](https://en.wikipedia.org/wiki/Chinese_postman_problem)).

    Pipes after [`Assembler`][baclib.seq.assembly.Assembler] via `|` and into downstream sequence
    tools (`Assembler(k=31) | WalkSpeller(walker=SafeWalker()) | OrfFinder()`).

    Attributes:
        walker: Concrete [`GraphWalker`][baclib.graph.walks.GraphWalker] engine selecting walks.
        node_cover: When `True`, adapt [`SafeWalker`][baclib.graph.walks.SafeWalker],
            [`EulerianWalker`][baclib.graph.walks.EulerianWalker], and
            [`PostmanWalker`][baclib.graph.walks.PostmanWalker] to unitig node-covering mode
            (`cover="nodes"`) with overlap-derived `break_cost` equal to $k - 1$ (when
            `PostmanWalker.break_cost` is `None`) and node weights
            `max(contig_lengths - overlap, 0)`.

    Examples:
        Build and spell matchtigs from overlapping sequences in one `|` pipeline:

        ```python
        from baclib.graph.walks import PostmanWalker
        from baclib.seq.assembly import Assembler, WalkSpeller
        from baclib.seq.models import Seqs

        repeat = b"ACGTCGATGCT"
        loci = Seqs.from_parts(
            [b"s1", b"s2"],
            [b"GCTAGTCAGTC" + repeat + b"TGCATGCCATG", b"CATGGATCCTA" + repeat + b"CGATTCGAGAC"],
        )
        tigs = (Assembler(k=11) | WalkSpeller(walker=PostmanWalker()))(loci)
        assert len(tigs) == 2
        ```
    """

    streamable: ClassVar[bool] = True

    walker: GraphWalker = field(default_factory=NonBranchingWalker)
    node_cover: bool = True

    def __call__(self, assemblies: Assemblies, /) -> Seqs[Any]:
        r"""Walk `assemblies` using `self.walker` and spell every walk into nucleotide `Seqs`.

        Args:
            assemblies: Input [`Assemblies`][baclib.seq.assembly.Assemblies] graph batch (from
                [`Assembler`][baclib.seq.assembly.Assembler] or [`GfaReader`][baclib.io.gfa.GfaReader]).

        Returns:
            Spelled [`Seqs`][baclib.seq.models.Seqs] batch containing one sequence per walk
            (with wrap-around overlaps trimmed on circular walks).
        """
        if len(assemblies) == 0 or assemblies.total_nodes == 0:
            return Seqs.empty()
        walks = assemblies.resolve_walks(self.walker, node_cover=self.node_cover)
        if len(walks) == 0:
            return Seqs.empty()
        seqs_u8, offs, lens = NativeAssembly.spell_walks(assemblies, walks, Alphabet.DNA.complement_lut)
        return Seqs(ids=walks.ids, seqs=seqs_u8, offsets=offs, lengths=lens)
