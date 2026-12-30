"""[PRODORIC](https://www.prodoric.de/) REST API client, DNA TFBS motif parsers, and CSR regulon models.

Queries the public PRODORIC REST API for prokaryotic transcription factor binding site (TFBS)
[position weight matrices](https://en.wikipedia.org/wiki/Position_weight_matrix) (PWMs) and
transcriptional regulatory networks (PRODONET).

- Binding matrices normalize into `Alphabet.DNA` [`Motifs`][baclib.seq.motifs.Motifs] batches
  in A, C, G, T column order with additive pseudocount smoothing.
- Regulatory networks pack into CSR-backed [`Regulons`][baclib.client.prodoric.Regulons]
  graphs with 32-bit [`RegulonNode`][baclib.client.prodoric.RegulonNode] vertices and 64-bit
  [`RegulonEdge`][baclib.client.prodoric.RegulonEdge] interaction edges carrying
  [`RegulationMode`][baclib.client.prodoric.RegulationMode] sign flags.

No API key is required.

Examples:
    Parse PRODORIC matrix catalogs and CSR regulatory networks offline:

    ```python
    import numpy as np
    from baclib.client.prodoric import ProdoricCatalog, RegulationMode, Regulons

    catalog = ProdoricCatalog.from_raw_dicts(
        [{"accession": "MX000001", "name": "Fur", "regulator": "Fur", "taxid": 511145}]
    )
    assert len(catalog.filter_regulators(np.array([b"fur"], dtype="S"))) == 1

    regulons = Regulons.from_raw_dicts(
        [
            (
                b"MX000001",
                {
                    "nodes": [
                        {"id": "b0683", "gene_name": "fur", "role": "tf", "matrix_id": "MX000001"},
                        {"id": "b2155", "gene_name": "cirA"},
                    ],
                    "edges": [{"from": "b0683", "to": "b2155", "mode": "-"}],
                },
            )
        ]
    )
    assert len(regulons) == 1
    assert regulons[b"MX000001"].gene_names[0] == b"fur"
    assert RegulationMode.from_token("-") == RegulationMode.REPRESSION
    ```

    Fetch live transcription factor binding motifs and regulon graphs from PRODORIC:

    <!-- live-network -->
    ```python
    import numpy as np
    from baclib.client.prodoric import ProdoricClient

    with ProdoricClient() as client:
        catalog = client.fetch_catalog()
        fur_motifs = client.fetch_regulator_motifs(np.array([b"Fur"], dtype="S"), catalog=catalog)
        assert len(fur_motifs) >= 1
    ```
"""

import urllib.parse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import field
from enum import IntEnum
from typing import Any, ClassVar, Self

import numpy as np

from baclib.arrow import Arrow
from baclib.bitfield import BitField
from baclib.client.base import Client
from baclib.graph.models import Edge, Graph, Graphs, Node
from baclib.hashing import BytesIndex, KeyedBase
from baclib.seq.alphabet import Alphabet
from baclib.seq.motifs import Motifs
from baclib.struct import Batch, Column, View
from baclib.types import Types


class RegulationMode(IntEnum):
    """2-bit transcriptional regulation sign mode encoded in [`RegulonEdge`][baclib.client.prodoric.RegulonEdge]."""

    UNKNOWN = 0
    ACTIVATION = 1
    REPRESSION = 2
    DUAL = 3

    @classmethod
    def from_token(cls, raw: bytes | str | int | None) -> RegulationMode:
        """Normalize a [PRODORIC](https://www.prodoric.de/) interaction token into `RegulationMode`.

        Args:
            raw: Interaction sign or keyword (`"+"`, `"-"`, `"+-"`, `"activator"`, `"repressor"`,
                `"dual"`), integer code (0 to 3), existing `RegulationMode`, or `None`.

        Returns:
            Matching [`RegulationMode`][baclib.client.prodoric.RegulationMode], or
            `RegulationMode.UNKNOWN` for unrecognized values.
        """
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, int) and not isinstance(raw, bool):
            return cls(raw) if 0 <= raw <= 3 else cls.UNKNOWN
        if raw is None:
            return cls.UNKNOWN
        tok = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)).strip().lower()
        match tok:
            case "+" | "activator" | "activation" | "pos" | "positive":
                return cls.ACTIVATION
            case "-" | "repressor" | "repression" | "neg" | "negative":
                return cls.REPRESSION
            case "+-" | "-+" | "+/-" | "-/+" | "dual" | "both":
                return cls.DUAL
            case _:
                return cls.UNKNOWN


class ProdoricEntry(View["ProdoricCatalog"]):
    """Row view for a matrix record in [`ProdoricCatalog`][baclib.client.prodoric.ProdoricCatalog].

    Attributes:
        accession: Canonical [PRODORIC](https://www.prodoric.de/) matrix accession (for example
            MX000001).
        name: Matrix name or title.
        regulator: Associated transcription factor symbol (for example Fur).
        strain_name: Source bacterial strain or organism name.
        taxid: NCBI Taxonomy numeric identifier (0 if unannotated).
    """

    __slots__ = ()
    _batch: ProdoricCatalog

    accession = Column("accessions", bytes)
    name = Column("names", bytes)
    regulator = Column("regulators", bytes)
    strain_name = Column("strain_names", bytes)
    taxid = Column("taxids", int)

    def __init__(
        self,
        accession: bytes,
        name: bytes = b"",
        regulator: bytes = b"",
        strain_name: bytes = b"",
        taxid: int = 0,
    ) -> None:
        self._bind_row(
            accessions=bytes(accession),
            names=bytes(name),
            regulators=bytes(regulator),
            strain_names=bytes(strain_name),
            taxids=int(taxid),
        )


class ProdoricCatalog(Batch[ProdoricEntry], KeyedBase):
    """Columnar batch of [PRODORIC](https://www.prodoric.de/) binding-matrix catalog entries.

    Attributes:
        accessions: PRODORIC matrix accessions.
        names: Matrix titles.
        regulators: Transcription factor symbols.
        strain_names: Source strain names.
        taxids: NCBI Taxonomy IDs.
    """

    _key_field: ClassVar[str] = "accessions"
    accessions: Types.BytesArray
    names: Types.BytesArray
    regulators: Types.BytesArray
    strain_names: Types.BytesArray
    taxids: Types.Int32Array

    @staticmethod
    def _ascii_lower_bytes(arr: Types.BytesArray) -> Types.BytesArray:
        """Trim and ASCII-lowercase a 1D fixed-width `BytesArray` via Rust unpack/pack."""
        if len(arr) == 0:
            return Types.EMPTY_BYTES
        offs, lens, data = Arrow.unpack_fixed_bytes(arr, strip=True)
        lowered = data + np.where((data >= 65) & (data <= 90), np.uint8(32), np.uint8(0))
        return Arrow.pack_bytes(offs, lens, lowered)

    @classmethod
    def from_raw_dicts(cls, items: Iterable[Mapping[str, Any]]) -> Self:
        """Pack [PRODORIC](https://www.prodoric.de/) matrix catalog JSON objects into `ProdoricCatalog`.

        Skips mappings lacking any matrix accession field.

        Args:
            items: JSON mappings returned by the PRODORIC matrix catalog endpoint.

        Returns:
            [`ProdoricCatalog`][baclib.client.prodoric.ProdoricCatalog] batch.
        """
        acc_list: list[bytes] = []
        name_list: list[bytes] = []
        reg_list: list[bytes] = []
        strain_list: list[bytes] = []
        tax_list: list[int] = []

        for raw in items:
            if not isinstance(raw, Mapping):
                continue
            raw_acc = raw.get("accession") or raw.get("matrix_id") or raw.get("mx") or raw.get("id")
            if not (acc_b := Client.clean_bytes(raw_acc)):
                continue

            name_b = Client.clean_bytes(raw.get("name") or raw.get("title"))

            has_reg_key = any(k in raw for k in ("regulator", "regulator_name", "tf", "factor", "protein"))
            reg_raw = (
                raw.get("regulator")
                or raw.get("regulator_name")
                or raw.get("tf")
                or raw.get("factor")
                or raw.get("protein")
            )
            if isinstance(reg_raw, Mapping):
                reg_b = Client.clean_bytes(reg_raw.get("name") or reg_raw.get("symbol") or reg_raw.get("label"))
            elif has_reg_key:
                reg_b = Client.clean_bytes(reg_raw)
            else:
                reg_b = name_b

            org_val = raw.get("organism")
            if isinstance(org_val, Mapping):
                strain_b = Client.clean_bytes(
                    raw.get("strain_name") or raw.get("strain") or org_val.get("strain") or org_val.get("name")
                )
                tax_raw = (
                    raw.get("taxid")
                    or raw.get("ncbi_taxid")
                    or org_val.get("taxid")
                    or org_val.get("ncbi_taxid")
                    or org_val.get("ncbi")
                )
            else:
                strain_b = Client.clean_bytes(raw.get("strain_name") or raw.get("strain") or org_val)
                tax_raw = raw.get("taxid") or raw.get("ncbi_taxid") or raw.get("taxon_id")

            tax_id = max(0, Client.clean_int(tax_raw, 0))

            acc_list.append(acc_b)
            name_list.append(name_b)
            reg_list.append(reg_b)
            strain_list.append(strain_b)
            tax_list.append(tax_id)

        if not acc_list:
            return cls.empty()
        return cls(
            accessions=np.array(acc_list, dtype="S"),
            names=np.array(name_list, dtype="S"),
            regulators=np.array(reg_list, dtype="S"),
            strain_names=np.array(strain_list, dtype="S"),
            taxids=np.array(tax_list, dtype=np.int32),
        )

    def filter_regulators(self, regulators: Types.BytesArray) -> Self:
        """Return entries whose regulator matches any symbol in `regulators` case-insensitively.

        Normalizes both `self.regulators` and `regulators` to trimmed lowercase fixed-width byte
        arrays via [`Arrow.unpack_fixed_bytes`][baclib.arrow.Arrow.unpack_fixed_bytes] and probes
        membership in Rust via [`BytesIndex`][baclib.hashing.BytesIndex].

        Args:
            regulators: 1D `BytesArray` of transcription factor symbols (for example
                `np.array([b"Fur", b"Zur"], dtype="S")`).

        Returns:
            Filtered [`ProdoricCatalog`][baclib.client.prodoric.ProdoricCatalog] preserving
            catalog row order.

        Raises:
            TypeError: If `regulators` is not a 1D `BytesArray`.
            ValueError: If `regulators` contains empty or whitespace-only tokens.
        """
        clean_regs = Client.require_bytes_array(regulators, label="PRODORIC regulator")
        if len(self) == 0 or len(clean_regs) == 0:
            return self.empty()
        cat_lower = self._ascii_lower_bytes(self.regulators)
        req_lower = self._ascii_lower_bytes(clean_regs)
        keep = BytesIndex.build(req_lower).lookup_batch(cat_lower) >= 0
        return self.filter(keep)


class RegulonNode(Node, total_bits=32):
    """32-bit bit-packed regulatory network vertex (`IS_REGULATOR` + 31-bit `GENE_ID`).

    Attributes:
        IS_REGULATOR: 1-bit flag at bit 0 indicating a transcriptional regulator (1) or target
            gene (0).
        GENE_ID: 31-bit unsigned integer gene identifier stored in bits 1 to 31.
    """

    __slots__ = ()
    IS_REGULATOR = BitField(shift=0, width=1)
    GENE_ID = BitField(shift=1, width=31)

    def __new__(
        cls,
        val: int | np.integer[Any] | None = None,
        *,
        gene_id: int | None = None,
        is_regulator: bool | None = None,
        raw: bool = False,
    ) -> Self:
        """Create a 32-bit bit-packed `RegulonNode` from a raw word or explicit fields.

        Args:
            val: Pre-packed 32-bit word (when `raw=True` or when `gene_id` and `is_regulator`
                are both `None`), or fallback gene ID.
            gene_id: Explicit 31-bit unsigned gene identifier.
            is_regulator: Flag marking transcription factor or sigma vertices.
            raw: If `True` and `val` is provided, interpret `val` directly as a packed word.

        Returns:
            Immutable [`RegulonNode`][baclib.client.prodoric.RegulonNode] word.
        """
        if raw and val is not None:
            return super().__new__(cls, int(val) & 0xFFFFFFFF)
        if val is not None and gene_id is None and is_regulator is None:
            return super().__new__(cls, int(val) & 0xFFFFFFFF)
        eff_gene_id = int(gene_id) if gene_id is not None else int(val or 0)
        eff_reg = bool(is_regulator) if is_regulator is not None else False
        return super().__new__(cls, cls.pack(gene_id=eff_gene_id, is_regulator=eff_reg))

    @classmethod
    def pack(
        cls,
        gene_id: int = 0,
        is_regulator: bool | int = False,
        **_kwargs: int,
    ) -> int:
        """Pack `gene_id` and `is_regulator` into a 32-bit unsigned integer word.

        Args:
            gene_id: 31-bit unsigned gene identifier.
            is_regulator: Boolean or integer flag set on bit 0.
            **_kwargs: Unused keyword arguments accepted for `BitPacked` compatibility.

        Returns:
            Packed 32-bit unsigned integer encoding the node bitfields.
        """
        return cls.IS_REGULATOR.pack(int(bool(is_regulator))) | cls.GENE_ID.pack(int(gene_id))


class RegulonEdge(Edge, total_bits=64):
    """64-bit bit-packed regulatory interaction edge (`DIRECTED`, `MODE`, `WEIGHT`, `SOURCE`, `TARGET`).

    Extends [`Edge`][baclib.graph.models.Edge] with a 2-bit transcriptional
    [`RegulationMode`][baclib.client.prodoric.RegulationMode] (`MODE`) and a 29-bit interaction
    weight (`WEIGHT`).

    Attributes:
        MODE: 2-bit [`RegulationMode`][baclib.client.prodoric.RegulationMode] field at bits 1 to 2.
        WEIGHT: 29-bit clamped interaction weight field at bits 3 to 31.
    """

    __slots__ = ()
    MODE = BitField(shift=1, width=2)
    WEIGHT = BitField(shift=3, width=29)
    _match_mask: ClassVar[int] = int(MODE.mask)

    def __new__(
        cls,
        source: int = 0,
        target: int | None = None,
        edge_type: int | None = None,
        *,
        mode: RegulationMode | int = RegulationMode.UNKNOWN,
        directed: bool = True,
        weight: int = 1,
    ) -> Self:
        """Create a 64-bit bit-packed `RegulonEdge` from a raw word or `(source, target)` endpoints.

        Args:
            source: Pre-packed 64-bit word (when `target` and `edge_type` are `None`), or
                non-negative local source vertex index.
            target: Non-negative local target vertex index.
            edge_type: Pre-packed lower 32-bit edge payload overriding `mode`, `directed`, and
                `weight`.
            mode: Transcriptional [`RegulationMode`][baclib.client.prodoric.RegulationMode] sign.
            directed: Whether the regulatory interaction is directed.
            weight: Non-negative interaction weight clamped to 0 through `WEIGHT.max_val`.

        Returns:
            Immutable [`RegulonEdge`][baclib.client.prodoric.RegulonEdge] word.

        Raises:
            ValueError: If `source` or `target` is negative.
        """
        if target is None and edge_type is None:
            return super().__new__(cls, int(source))
        src = int(source)
        tgt = 0 if target is None else int(target)
        if src < 0 or tgt < 0:
            raise ValueError(f"{cls.__name__} endpoints must be non-negative, got ({src}, {tgt}).")
        if edge_type is not None:
            payload = int(edge_type) & 0xFFFFFFFF
        else:
            w_clamped = min(max(int(weight), 0), cls.WEIGHT.max_val)
            payload = (
                cls.DIRECTED.pack(int(bool(directed)))
                | cls.MODE.pack(int(RegulationMode(int(mode))))
                | cls.WEIGHT.pack(w_clamped)
            )
        return super().__new__(cls, payload | cls.SOURCE.pack(src) | cls.TARGET.pack(tgt))

    @classmethod
    def pack(
        cls,
        source: int = 0,
        target: int = 0,
        mode: RegulationMode | int = RegulationMode.UNKNOWN,
        directed: bool | int = True,
        weight: int = 1,
        **_kwargs: int,
    ) -> int:
        """Pack regulatory edge attributes and `(source, target)` endpoints into a 64-bit integer.

        Args:
            source: Local source vertex index.
            target: Local target vertex index.
            mode: Transcriptional [`RegulationMode`][baclib.client.prodoric.RegulationMode] code.
            directed: Boolean or integer directedness flag.
            weight: Non-negative interaction weight clamped to `WEIGHT.max_val`.
            **_kwargs: Unused keyword arguments accepted for `BitPacked` compatibility.

        Returns:
            Packed 64-bit unsigned integer encoding the edge payload and endpoints.
        """
        w_clamped = min(max(int(weight), 0), cls.WEIGHT.max_val)
        return (
            cls.DIRECTED.pack(int(bool(directed)))
            | cls.MODE.pack(int(RegulationMode(int(mode))))
            | cls.WEIGHT.pack(w_clamped)
            | cls.SOURCE.pack(int(source))
            | cls.TARGET.pack(int(target))
        )

    @property
    def mode(self) -> RegulationMode:
        """Transcriptional [`RegulationMode`][baclib.client.prodoric.RegulationMode] encoded on this edge."""
        return RegulationMode(RegulonEdge.MODE.extract(int(self)))


class Regulon(Graph["Regulons"]):
    """CSR-backed view of a regulatory network in [`Regulons`][baclib.client.prodoric.Regulons].

    Attributes:
        network_id: Identifier for this regulatory network (for example MX000001).
    """

    __slots__ = ()
    _batch: Regulons
    _node_cls: ClassVar[type[Any]] = RegulonNode
    _edge_cls: ClassVar[type[Edge]] = RegulonEdge
    _type_mask: ClassVar[int] = int(RegulonNode.GENE_ID.mask)

    network_id = Column("network_ids", bytes)

    def __init__(
        self,
        nodes: Sequence[RegulonNode | int] = (),
        edges: Sequence[RegulonEdge | int] = (),
        *,
        network_id: bytes = b"",
        locus_tags: Sequence[bytes] | Types.BytesArray = (),
        gene_names: Sequence[bytes] | Types.BytesArray = (),
        matrix_ids: Sequence[bytes] | Types.BytesArray = (),
    ) -> None:
        node_types, edge_indptr, edge_targets, edge_types = self._pack_nodes_and_edges(nodes, edges)
        n_v = len(node_types)
        lt_arr = Regulons._normalize_node_bytes(locus_tags, n_v, "locus_tags")
        gn_arr = Regulons._normalize_node_bytes(gene_names, n_v, "gene_names")
        mx_arr = Regulons._normalize_node_bytes(matrix_ids, n_v, "matrix_ids")
        nid = bytes(network_id)
        nid_arr = np.array([nid], dtype=f"|S{max(len(nid), 1)}")
        no = np.array([0, n_v], dtype=np.uint32)
        self._bind_batch(
            Regulons(
                node_types=node_types,
                node_offsets=no,
                edge_indptr=edge_indptr,
                edge_targets=edge_targets,
                edge_types=edge_types,
                network_ids=nid_arr,
                locus_tags=lt_arr,
                gene_names=gn_arr,
                matrix_ids=mx_arr,
            ),
            0,
        )

    @property
    def locus_tags(self) -> Types.BytesArray:
        """Per-node locus tags (for example b0683)."""
        n_s, n_e = self._node_span()
        return self._batch.locus_tags[n_s:n_e]

    @property
    def gene_names(self) -> Types.BytesArray:
        """Per-node gene symbols (for example Fur or iucA)."""
        n_s, n_e = self._node_span()
        return self._batch.gene_names[n_s:n_e]

    @property
    def matrix_ids(self) -> Types.BytesArray:
        """Per-node [PRODORIC](https://www.prodoric.de/) matrix IDs (for example MX000001)."""
        n_s, n_e = self._node_span()
        return self._batch.matrix_ids[n_s:n_e]


class Regulons(Graphs[Regulon], KeyedBase):
    """CSR-backed batch container for [`Regulon`][baclib.client.prodoric.Regulon] networks.

    Extends [`Graphs`][baclib.graph.models.Graphs] with per-network identifiers keyed via
    [`KeyedBase`][baclib.hashing.KeyedBase] and node-aligned locus tag, gene symbol, and
    [PRODORIC](https://www.prodoric.de/) matrix ID arrays.

    Attributes:
        REGULATOR_ROLES: Lowercase node role tokens recognized as transcriptional regulators when
            parsing PRODONET network JSON payloads.
        network_ids: Per-network identifiers.
        locus_tags: Per-node locus tags.
        gene_names: Per-node gene symbols.
        matrix_ids: Per-node PRODORIC matrix IDs.
    """

    REGULATOR_ROLES: ClassVar[frozenset[str]] = frozenset(
        {"tf", "regulator", "sigma", "transcription_factor", "activator", "repressor"}
    )

    _key_field: ClassVar[str] = "network_ids"
    _type_mask: ClassVar[int] = int(RegulonNode.GENE_ID.mask)
    _node_fields: ClassVar[tuple[str, ...]] = ("locus_tags", "gene_names", "matrix_ids")
    _record_fields: ClassVar[tuple[str, ...]] = ("network_ids",)

    network_ids: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    locus_tags: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    gene_names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    matrix_ids: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)

    def __post_init__(self) -> None:
        n_graphs = max(0, len(self.node_offsets) - 1)
        n_nodes = len(self.node_types)
        if len(self.network_ids) == 0 and n_graphs > 0:
            object.__setattr__(self, "network_ids", np.zeros(n_graphs, dtype="S1"))
        if len(self.locus_tags) == 0 and n_nodes > 0:
            object.__setattr__(self, "locus_tags", np.zeros(n_nodes, dtype="S1"))
        if len(self.gene_names) == 0 and n_nodes > 0:
            object.__setattr__(self, "gene_names", np.zeros(n_nodes, dtype="S1"))
        if len(self.matrix_ids) == 0 and n_nodes > 0:
            object.__setattr__(self, "matrix_ids", np.zeros(n_nodes, dtype="S1"))
        super().__post_init__()

    @staticmethod
    def _normalize_node_bytes(
        vals: Sequence[bytes] | Types.BytesArray,
        n_nodes: int,
        label: str,
    ) -> Types.BytesArray:
        if isinstance(vals, np.ndarray) and vals.dtype.kind in ("S", "a"):
            if len(vals) == 0 and n_nodes > 0:
                return np.zeros(n_nodes, dtype="S1")
            if len(vals) != n_nodes:
                raise ValueError(f"{label} length ({len(vals)}) must match node count ({n_nodes}).")
            return np.ascontiguousarray(vals) if vals.dtype.itemsize > 0 else np.zeros(n_nodes, dtype="S1")
        seq = [bytes(v) for v in vals]
        if not seq:
            return np.zeros(n_nodes, dtype="S1")
        if len(seq) != n_nodes:
            raise ValueError(f"{label} length ({len(seq)}) must match node count ({n_nodes}).")
        max_len = max((len(x) for x in seq), default=1)
        return np.array(seq, dtype=f"|S{max(max_len, 1)}")

    @classmethod
    def from_raw_dicts(cls, items: Iterable[tuple[bytes, Mapping[str, Any]]]) -> Self:
        """Parse `(network_id, payload)` [PRODORIC](https://www.prodoric.de/) PRODONET JSON payloads into flat CSR `Regulons`.

        Accumulates all network nodes, global COO edge indices, and per-node metadata in a single
        pass before converting the full batch into block-diagonal CSR arrays.

        Args:
            items: Iterable of `(network_id_bytes, json_mapping)` tuples.

        Returns:
            CSR-backed [`Regulons`][baclib.client.prodoric.Regulons] batch.
        """
        all_node_types: list[int] = []
        node_offsets: list[int] = [0]
        all_edge_src: list[int] = []
        all_edge_dst: list[int] = []
        all_edge_types: list[int] = []
        all_network_ids: list[bytes] = []
        all_locus_tags: list[bytes] = []
        all_gene_names: list[bytes] = []
        all_matrix_ids: list[bytes] = []

        max_gid = RegulonNode.GENE_ID.max_val
        max_weight = RegulonEdge.WEIGHT.max_val

        for network_id, data in items:
            if not isinstance(data, Mapping):
                continue
            nid_bytes = bytes(network_id).strip()
            raw_nodes = data.get("nodes") or ()
            raw_edges = data.get("edges") or data.get("interactions") or data.get("links") or ()

            base_v = len(all_node_types)
            node_map: dict[Any, int] = {}
            local_v = 0

            for idx, n in enumerate(raw_nodes):
                if not isinstance(n, Mapping):
                    continue
                raw_key = n.get("id", idx)
                v_idx = local_v
                local_v += 1
                node_map[raw_key] = v_idx
                node_map[str(raw_key)] = v_idx

                lt_raw = n.get("locus_tag") or n.get("orf") or n.get("locus")
                if lt_raw is None and isinstance(raw_key, str) and not raw_key.isdigit():
                    lt_raw = raw_key
                lt_b = Client.clean_bytes(lt_raw)
                if lt_b:
                    node_map.setdefault(lt_b.decode("utf-8", errors="ignore"), v_idx)

                gn_b = Client.clean_bytes(n.get("gene_name") or n.get("gene") or n.get("name") or n.get("label"))

                mx_raw = n.get("matrix_id") or n.get("mx") or n.get("matrix")
                if isinstance(mx_raw, Sequence) and not isinstance(mx_raw, (str, bytes)):
                    mx_b = b";".join(b_tok for item in mx_raw if (b_tok := Client.clean_bytes(item)))
                else:
                    mx_b = Client.clean_bytes(mx_raw)

                role_tok = str(n.get("type") or n.get("group") or n.get("role") or "").strip().lower()
                is_reg = bool(n.get("is_regulator")) or bool(mx_b) or (role_tok in cls.REGULATOR_ROLES)

                gid_raw = n.get("gene_id")
                if isinstance(gid_raw, int) and not isinstance(gid_raw, bool) and gid_raw >= 0:
                    gid = gid_raw & max_gid
                elif isinstance(raw_key, int) and not isinstance(raw_key, bool) and raw_key >= 0:
                    gid = raw_key & max_gid
                elif str(raw_key).isdigit():
                    gid = int(str(raw_key)) & max_gid
                else:
                    gid = v_idx & max_gid

                all_node_types.append(RegulonNode.pack(gene_id=gid, is_regulator=is_reg))
                all_locus_tags.append(lt_b)
                all_gene_names.append(gn_b)
                all_matrix_ids.append(mx_b)

            for e in raw_edges:
                if not isinstance(e, Mapping):
                    continue
                u_key = e.get("from") if "from" in e else e.get("source")
                v_key = e.get("to") if "to" in e else e.get("target")
                u_idx = node_map.get(u_key, node_map.get(str(u_key), -1))
                v_idx = node_map.get(v_key, node_map.get(str(v_key), -1))
                if u_idx < 0 or v_idx < 0:
                    continue
                mode_raw = e.get("mode") if "mode" in e else (e.get("type") or e.get("effect") or e.get("regulation"))
                mode = RegulationMode.from_token(mode_raw)
                weight = min(max(1, Client.clean_int(e.get("weight", 1), 1)), max_weight)
                directed = bool(e.get("directed", True))
                payload = (
                    RegulonEdge.DIRECTED.pack(int(directed))
                    | RegulonEdge.MODE.pack(int(mode))
                    | RegulonEdge.WEIGHT.pack(weight)
                )
                all_edge_src.append(base_v + u_idx)
                all_edge_dst.append(base_v + v_idx)
                all_edge_types.append(payload)

            all_network_ids.append(nid_bytes)
            node_offsets.append(len(all_node_types))

        if not all_network_ids:
            return cls.empty()

        total_nodes = len(all_node_types)
        node_types_arr = np.array(all_node_types, dtype=np.uint32) if total_nodes > 0 else Types.EMPTY_U32
        node_offsets_arr = np.array(node_offsets, dtype=np.uint32)
        if total_nodes == 0:
            edge_indptr = Types.ZERO_INDPTR_U32
            edge_targets = Types.EMPTY_U32
            edge_types = Types.EMPTY_U32
        elif not all_edge_src:
            edge_indptr = np.zeros(total_nodes + 1, dtype=np.uint32)
            edge_targets = Types.EMPTY_U32
            edge_types = Types.EMPTY_U32
        else:
            edge_indptr, edge_targets, edge_types = cls._coo_to_csr(
                total_nodes,
                np.array(all_edge_src, dtype=np.uint32),
                np.array(all_edge_dst, dtype=np.uint32),
                np.array(all_edge_types, dtype=np.uint32),
                expand_undirected=True,
            )

        return cls(
            node_types=node_types_arr,
            node_offsets=node_offsets_arr,
            edge_indptr=edge_indptr,
            edge_targets=edge_targets,
            edge_types=edge_types,
            network_ids=np.array(all_network_ids, dtype="S"),
            locus_tags=np.array(all_locus_tags, dtype="S") if total_nodes > 0 else Types.EMPTY_BYTES,
            gene_names=np.array(all_gene_names, dtype="S") if total_nodes > 0 else Types.EMPTY_BYTES,
            matrix_ids=np.array(all_matrix_ids, dtype="S") if total_nodes > 0 else Types.EMPTY_BYTES,
        )


class ProdoricClient(Client):
    """HTTP client for the public [PRODORIC](https://www.prodoric.de/) REST API.

    Retrieves transcription factor [position weight matrices](https://en.wikipedia.org/wiki/Position_weight_matrix)
    (PWMs) and PRODONET regulatory networks.

    Attributes:
        DEFAULT_BASE_URL: Default PRODORIC REST API root URL.

    Examples:
        <!-- live-network -->
        ```python
        import numpy as np
        from baclib.client.prodoric import ProdoricClient

        with ProdoricClient() as client:
            motifs = client.fetch_motifs(np.array([b"MX000001"], dtype="S"))
            assert len(motifs) == 1
        ```
    """

    DEFAULT_BASE_URL: ClassVar[str] = "https://www.prodoric.de/api"
    DEFAULT_USER_AGENT: ClassVar[str] = "baclib-prodoric-client/0.1"
    DEFAULT_POLITE_DELAY: ClassVar[float] = 0.34
    DEFAULT_HEADERS: ClassVar[dict[str, str]] = {"Accept": "application/json"}

    def __init__(self, *, base_url: str | None = None, **kwargs: Any) -> None:
        super().__init__(base_url=base_url, **kwargs)

    def fetch_catalog(self) -> ProdoricCatalog:
        """Fetch the full [PRODORIC](https://www.prodoric.de/) binding-matrix catalog into `ProdoricCatalog`.

        Queries the matrix catalog endpoint with a fallback to the list endpoint on HTTP 404.

        Returns:
            [`ProdoricCatalog`][baclib.client.prodoric.ProdoricCatalog] batch (empty if the
            endpoint returns no matrix records).
        """
        payload = self.get_json("matrix", allow_404=True)
        if payload is None:
            payload = self.get_json("matrix/list", allow_404=True)
        if isinstance(payload, list):
            return ProdoricCatalog.from_raw_dicts(payload)
        if isinstance(payload, Mapping):
            items = (
                payload.get("matrices") or payload.get("data") or payload.get("results") or payload.get("items") or ()
            )
            if isinstance(items, Iterable) and not isinstance(items, (str, bytes)):
                return ProdoricCatalog.from_raw_dicts(items)
        return ProdoricCatalog.empty()

    @classmethod
    def _extract_acgt_counts(cls, data: Mapping[str, Any]) -> Types.Float64Array[int, int]:
        """Extract an L x 4 matrix in A, C, G, T (`Alphabet.DNA`) column order."""
        raw_mat: Any = (
            data.get("pwm")
            if data.get("pwm") is not None
            else (data.get("pfm") if data.get("pfm") is not None else data.get("positions"))
        )
        if raw_mat is None:
            raw_mat = data.get("matrix")
        if raw_mat is None and any(k in data for k in ("A", "C", "G", "T", "a", "c", "g", "t")):
            raw_mat = data

        if isinstance(raw_mat, Mapping):
            lower_map = {str(k).strip().upper(): v for k, v in raw_mat.items()}
            if "U" in lower_map and "T" not in lower_map:
                lower_map["T"] = lower_map["U"]
            lengths = [len(lower_map[b]) for b in ("A", "C", "G", "T") if b in lower_map and lower_map[b] is not None]
            if not lengths or max(lengths) == 0:
                raise ValueError("PRODORIC motif dictionary contains no non-empty A/C/G/T columns.")
            length = max(lengths)
            cols: list[Types.Float64Array] = []
            for base in ("A", "C", "G", "T"):
                col_vals = lower_map.get(base)
                if col_vals is None:
                    cols.append(np.zeros(length, dtype=np.float64))
                else:
                    arr = np.asarray(col_vals, dtype=np.float64).ravel()
                    if len(arr) != length:
                        raise ValueError(f"Inconsistent column length for base {base}: {len(arr)} != {length}.")
                    cols.append(arr)
            return np.column_stack(cols)

        if isinstance(raw_mat, Sequence) and not isinstance(raw_mat, (str, bytes)) and len(raw_mat) > 0:
            first = raw_mat[0]
            if isinstance(first, Mapping):
                rows_list: list[list[float]] = []
                for row in raw_mat:
                    rmap = {str(k).strip().upper(): v for k, v in row.items()}
                    t_val = rmap.get("T", rmap.get("U", 0.0))
                    rows_list.append(
                        [
                            float(rmap.get("A", 0.0)),
                            float(rmap.get("C", 0.0)),
                            float(rmap.get("G", 0.0)),
                            float(t_val),
                        ]
                    )
                return np.asarray(rows_list, dtype=np.float64)
            arr2d = np.asarray(raw_mat, dtype=np.float64)
            if arr2d.ndim == 2:
                if arr2d.shape[1] == 4:
                    return np.ascontiguousarray(arr2d)
                if arr2d.shape[0] == 4:
                    return np.ascontiguousarray(arr2d.T)

        raise ValueError("Unable to parse PRODORIC PWM counts from JSON dictionary.")

    @classmethod
    def _parse_motif_dicts(
        cls,
        items: Sequence[Mapping[str, Any]],
        *,
        pseudocount: float = 0.01,
        background: Types.Float32Array | None = None,
    ) -> Motifs:
        """Convert [PRODORIC](https://www.prodoric.de/) PWM JSON payloads into DNA `Motifs`."""
        if not items:
            return Motifs.empty(alphabet=Alphabet.DNA)
        pc = max(float(pseudocount), 0.0)
        ids: list[bytes] = []
        probs_list: list[Types.Float32Array] = []
        for data in items:
            counts = cls._extract_acgt_counts(data)
            shifted = np.maximum(counts, 0.0) + pc
            row_sums = np.sum(shifted, axis=1, keepdims=True)
            probs = np.where(row_sums > 0.0, shifted / np.maximum(row_sums, 1e-12), 0.25).astype(np.float32)
            raw_id = data.get("accession") or data.get("matrix_id") or data.get("id") or data.get("name") or b"motif"
            ids.append(Client.clean_bytes(raw_id) or b"motif")
            probs_list.append(probs)
        return Motifs.from_probs(ids, probs_list, alphabet=Alphabet.DNA, background=background)

    def fetch_motifs(
        self,
        entries: ProdoricCatalog | Types.BytesArray,
        *,
        pseudocount: float = 0.01,
        background: Types.Float32Array | None = None,
    ) -> Motifs:
        """Concurrently fetch [PRODORIC](https://www.prodoric.de/) TFBS matrices into a DNA `Motifs` batch.

        Args:
            entries: Pre-fetched [`ProdoricCatalog`][baclib.client.prodoric.ProdoricCatalog] or 1D
                `BytesArray` of canonical PRODORIC accessions (for example `b"MX000001"`).
            pseudocount: Non-negative additive pseudocount applied before row normalization.
            background: Length-4 nucleotide background frequency vector.

        Returns:
            DNA [`Motifs`][baclib.seq.motifs.Motifs] batch aligned 1-to-1 with `entries`.

        Raises:
            TypeError: If `entries` is neither `ProdoricCatalog` nor a 1D `BytesArray`.
            ValueError: If `entries` contains empty tokens or a matrix payload is malformed.
            KeyError: If any requested matrix accession is not found.
        """
        raw_accs = entries.accessions if isinstance(entries, ProdoricCatalog) else entries
        uniq, inv = self.unique_bytes(raw_accs, label="PRODORIC matrix")
        if len(uniq) == 0:
            return Motifs.empty(alphabet=Alphabet.DNA)
        acc_strs = [bytes(tok).decode("utf-8", errors="ignore") for tok in uniq]

        async def _fetch_one(acc_s: str) -> dict[str, Any] | None:
            data = await self.aget_json(f"matrix/{urllib.parse.quote(acc_s)}", allow_404=True)
            if not isinstance(data, Mapping):
                return None
            payload = dict(data)
            if not Client.clean_bytes(payload.get("accession")):
                payload["accession"] = acc_s
            return payload

        payloads: list[dict[str, Any] | None] = self.map_concurrent(_fetch_one, acc_strs)
        missing = [acc_s for acc_s, p in zip(acc_strs, payloads, strict=True) if p is None]
        if missing:
            raise KeyError(f"PRODORIC matrix not found: {', '.join(missing)}")
        motifs = self._parse_motif_dicts(
            [p for p in payloads if p is not None],
            pseudocount=pseudocount,
            background=background,
        )
        return self.scatter_keyed(motifs, uniq, inv, label="PRODORIC matrix")

    def fetch_regulator_motifs(
        self,
        regulators: Types.BytesArray,
        *,
        catalog: ProdoricCatalog | None = None,
        pseudocount: float = 0.01,
        background: Types.Float32Array | None = None,
    ) -> Motifs:
        """Filter the [PRODORIC](https://www.prodoric.de/) catalog by regulator symbols and fetch DNA `Motifs`.

        Args:
            regulators: 1D `BytesArray` of case-insensitive transcription factor symbols (for
                example `np.array([b"Fur", b"Zur"], dtype="S")`).
            catalog: Pre-fetched [`ProdoricCatalog`][baclib.client.prodoric.ProdoricCatalog]
                reused to avoid an extra catalog network call.
            pseudocount: Non-negative additive pseudocount applied during probability
                normalization.
            background: Length-4 nucleotide background distribution.

        Returns:
            DNA [`Motifs`][baclib.seq.motifs.Motifs] batch.

        Raises:
            TypeError: If `regulators` is not a 1D `BytesArray`.
            ValueError: If `regulators` contains empty tokens.
            KeyError: If any requested regulator or linked matrix is missing.
        """
        uniq_regs, _ = self.unique_bytes(regulators, label="PRODORIC regulator")
        if len(uniq_regs) == 0:
            return Motifs.empty(alphabet=Alphabet.DNA)
        cat = self.fetch_catalog() if catalog is None else catalog
        cat_lower = ProdoricCatalog._ascii_lower_bytes(cat.regulators)
        req_lower = ProdoricCatalog._ascii_lower_bytes(uniq_regs)
        pos = BytesIndex.build(cat_lower).lookup_batch(req_lower)
        if bool(np.any(pos < 0)):
            bad = bytes(uniq_regs[int(np.flatnonzero(pos < 0)[0])])
            raise KeyError(f"PRODORIC regulator {bad!r} not found.")
        matched = cat.filter_regulators(uniq_regs)
        return self.fetch_motifs(matched.accessions, pseudocount=pseudocount, background=background)

    def fetch_regulons(self, entries: ProdoricCatalog | Types.BytesArray) -> Regulons:
        """Concurrently fetch [PRODORIC](https://www.prodoric.de/) PRODONET regulatory networks into `Regulons`.

        Args:
            entries: Pre-fetched [`ProdoricCatalog`][baclib.client.prodoric.ProdoricCatalog] or 1D
                `BytesArray` of canonical PRODORIC network/matrix identifiers (for example
                `b"MX000001"`).

        Returns:
            CSR-backed [`Regulons`][baclib.client.prodoric.Regulons] batch aligned 1-to-1 with
            `entries`.

        Raises:
            TypeError: If `entries` is neither `ProdoricCatalog` nor a 1D `BytesArray`.
            ValueError: If `entries` contains empty tokens.
            KeyError: If any requested regulon ID is missing.

        Examples:
            <!-- live-network -->
            ```python
            import numpy as np
            from baclib.client.prodoric import ProdoricClient

            with ProdoricClient() as client:
                regs = client.fetch_regulons(np.array([b"MX000001"], dtype="S"))
                assert len(regs) == 1
            ```
        """
        raw_ids = entries.accessions if isinstance(entries, ProdoricCatalog) else entries
        uniq, inv = self.unique_bytes(raw_ids, label="PRODORIC regulon")
        if len(uniq) == 0:
            return Regulons.empty()
        id_pairs = [(bytes(tok), bytes(tok).decode("utf-8", errors="ignore")) for tok in uniq]

        async def _fetch_one(pair: tuple[bytes, str]) -> Mapping[str, Any] | None:
            data = await self.aget_json(f"prodonet/{urllib.parse.quote(pair[1])}", allow_404=True)
            return data if isinstance(data, Mapping) else None

        payloads: list[Mapping[str, Any] | None] = self.map_concurrent(_fetch_one, id_pairs)
        missing = [cid for (_, cid), p in zip(id_pairs, payloads, strict=True) if p is None]
        if missing:
            raise KeyError(f"PRODORIC regulon not found: {', '.join(missing)}")
        valid_pairs = [(tok_b, p) for (tok_b, _), p in zip(id_pairs, payloads, strict=True) if p is not None]
        regs = Regulons.from_raw_dicts(valid_pairs)
        return self.scatter_keyed(regs, uniq, inv, label="PRODORIC regulon")
