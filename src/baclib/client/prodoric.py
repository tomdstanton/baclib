r"""Binary-first PRODORIC REST API client, DNA TFBS motif parsers, and CSR regulon models.

Queries the public PRODORIC REST API (`https://www.prodoric.de/api`) for prokaryotic
transcription factor binding site (TFBS) position frequency/weight matrices (`/matrix`,
`/matrix/{MX######}`) and transcriptional regulatory networks (`/prodonet/{id}`).

- Binding matrices normalize into `Alphabet.DNA` [`Motifs`][baclib.seq.motifs.Motifs] batches
  ordered in `[A, C, G, T]` column order with Laplace pseudocount smoothing $\alpha \ge 0$.
- Regulatory networks pack into CSR-backed [`Regulons`][baclib.client.prodoric.Regulons]
  graphs with 32-bit [`RegulonNode`][baclib.client.prodoric.RegulonNode] vertices and 64-bit
  [`RegulonEdge`][baclib.client.prodoric.RegulonEdge] interaction edges carrying
  [`RegulationMode`][baclib.client.prodoric.RegulationMode] sign flags.

No API key is required. Default rate pacing uses `polite_delay=0.34` s and `max_concurrency=5`.

Examples:
    Parse PRODORIC matrix catalogs, DNA motifs, and CSR regulatory networks offline:

    ```python
    from baclib.client.prodoric import ProdoricCatalog, ProdoricClient, RegulationMode

    catalog = ProdoricCatalog.from_raw_dicts(
        [{"accession": "MX000001", "name": "Fur", "regulator": "Fur", "taxid": 511145}]
    )
    assert len(catalog.filter_regulator(b"fur")) == 1

    motifs = ProdoricClient.parse_motif_dicts(
        {"accession": "MX000001", "pwm": {"A": [10, 0], "C": [0, 10], "G": [0, 0], "T": [0, 0]}}
    )
    assert len(motifs) == 1
    assert motifs.ids[0] == b"MX000001"

    regulons = ProdoricClient.parse_regulon_dicts(
        (
            "MX000001",
            {
                "nodes": [
                    {"id": "b0683", "gene_name": "fur", "role": "tf", "matrix_id": "MX000001"},
                    {"id": "b2155", "gene_name": "cirA"},
                ],
                "edges": [{"from": "b0683", "to": "b2155", "mode": "-"}],
            },
        )
    )
    assert len(regulons) == 1
    assert regulons[0].gene_names[0] == b"fur"
    assert RegulationMode.from_token("-") == RegulationMode.REPRESSION
    ```

    Fetch live transcription factor binding motifs and regulon graphs from PRODORIC:

    <!-- live-network -->
    ```python
    from baclib.client.prodoric import ProdoricClient

    with ProdoricClient() as client:
        catalog = client.fetch_catalog()
        fur_motifs = client.fetch_regulator_motifs(b"Fur", catalog=catalog)
        assert len(fur_motifs) >= 1
    ```
"""

import urllib.parse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import field
from enum import IntEnum
from typing import Any, ClassVar, Self, cast

import numpy as np

from baclib._native.loader import Native
from baclib.bitfield import BitField
from baclib.client.base import Client
from baclib.graph.models import Edge, Graph, Graphs, Node
from baclib.hashing import KeyedBase
from baclib.seq.alphabet import Alphabet
from baclib.seq.motifs import Motifs
from baclib.struct import Batch, Column, View
from baclib.types import Types


class RegulationMode(IntEnum):
    """Transcriptional regulation sign mode encoded in [`RegulonEdge`][baclib.client.prodoric.RegulonEdge].

    2-bit enum distinguishing unknown (`0`), activation (`1`), repression (`2`), and dual (`3`)
    regulatory interactions.
    """

    UNKNOWN = 0
    ACTIVATION = 1
    REPRESSION = 2
    DUAL = 3

    @classmethod
    def from_token(cls, raw: bytes | str | int | None) -> RegulationMode:
        """Normalize a PRODORIC interaction token into a `RegulationMode` member.

        Args:
            raw: Interaction sign or keyword (`"+"`, `"-"`, `"+-"`, `"activator"`, `"repressor"`,
                `"dual"`), integer code `0..3`, existing `RegulationMode`, or `None`.

        Returns:
            Corresponding [`RegulationMode`][baclib.client.prodoric.RegulationMode], defaulting
            to `RegulationMode.UNKNOWN` for unrecognized values.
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
    """Zero-copy scalar cursor for a matrix record in [`ProdoricCatalog`][baclib.client.prodoric.ProdoricCatalog].

    Attributes:
        accession: Normalized PRODORIC matrix accession bytes (e.g. `b"MX000001"`).
        name: Matrix name or title bytes.
        regulator: Associated transcription factor symbol bytes (e.g. `b"Fur"`).
        strain_name: Source bacterial strain or organism name bytes.
        taxid: NCBI Taxonomy numeric identifier (`0` if unannotated).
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
    """Contiguous Structure-of-Arrays (SoA) batch of PRODORIC binding-matrix catalog entries.

    Attributes:
        accessions: 1D fixed-width byte array of `MX######` matrix accessions.
        names: 1D fixed-width byte array of matrix titles.
        regulators: 1D fixed-width byte array of transcription factor symbols.
        strain_names: 1D fixed-width byte array of source strain names.
        taxids: 1D `int32` array of NCBI Taxonomy IDs.
    """

    _key_field: ClassVar[str] = "accessions"
    accessions: Types.BytesArray
    names: Types.BytesArray
    regulators: Types.BytesArray
    strain_names: Types.BytesArray
    taxids: Types.Int32Array

    @staticmethod
    def _normalize_accession_bytes(val: Any) -> bytes:
        if val is None or isinstance(val, bool):
            return b""
        s = (val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else str(val)).strip()
        if not s:
            return b""
        if s.isdigit():
            return f"MX{int(s):06d}".encode("ascii")
        return s.encode("utf-8")

    @classmethod
    def from_raw_dicts(cls, items: Iterable[Mapping[str, Any]]) -> Self:
        """Pack PRODORIC matrix catalog JSON objects into a `ProdoricCatalog` SoA batch.

        Zero-pads purely numeric accession IDs to `MX######` format and skips mappings lacking
        any matrix accession field.

        Args:
            items: Iterable of JSON mappings from `/api/matrix` or `/api/matrix/list`.

        Returns:
            Contiguous [`ProdoricCatalog`][baclib.client.prodoric.ProdoricCatalog] batch.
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
            if not (acc_b := cls._normalize_accession_bytes(raw_acc)):
                continue

            name_b = Client._clean_bytes(raw.get("name") or raw.get("title"))

            has_reg_key = any(k in raw for k in ("regulator", "regulator_name", "tf", "factor", "protein"))
            reg_raw = (
                raw.get("regulator")
                or raw.get("regulator_name")
                or raw.get("tf")
                or raw.get("factor")
                or raw.get("protein")
            )
            if isinstance(reg_raw, Mapping):
                reg_b = Client._clean_bytes(reg_raw.get("name") or reg_raw.get("symbol") or reg_raw.get("label"))
            elif has_reg_key:
                reg_b = Client._clean_bytes(reg_raw)
            else:
                reg_b = name_b

            org_val = raw.get("organism")
            if isinstance(org_val, Mapping):
                strain_b = Client._clean_bytes(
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
                strain_b = Client._clean_bytes(raw.get("strain_name") or raw.get("strain") or org_val)
                tax_raw = raw.get("taxid") or raw.get("ncbi_taxid") or raw.get("taxon_id")

            tax_str = str(tax_raw or "").strip()
            tax_id = int(tax_str) if tax_str.isdigit() else 0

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

    def filter_regulator(self, regulator: bytes | str) -> Self:
        """Return a filtered `ProdoricCatalog` whose regulator matches `regulator` case-insensitively.

        Args:
            regulator: Transcription factor symbol as UTF-8 bytes or string (e.g. `b"Fur"`,
                `b"Zur"`, `"LexA"`).

        Returns:
            Zero-copy sliced [`ProdoricCatalog`][baclib.client.prodoric.ProdoricCatalog]
            containing only matching entries.
        """
        if len(self) == 0:
            return self
        target = (regulator.encode("utf-8") if isinstance(regulator, str) else bytes(regulator)).strip().lower()
        m = len(target)
        if m == 0 or int(self.regulators.dtype.itemsize) < m:
            return self.empty()
        offs, lens, data = Native.arrow_unpack_fixed_bytes(self.regulators, strip=True)
        cand = np.flatnonzero(lens == m)
        if len(cand) == 0:
            return self.empty()
        sub = data[offs[cand, None] + np.arange(m, dtype=np.int32)[None, :]]
        sub_low = np.where((sub >= 65) & (sub <= 90), sub + np.uint8(32), sub)
        hits = cand[np.all(sub_low == np.frombuffer(target, dtype=np.uint8), axis=1)]
        return self._get_slice(hits)


class RegulonNode(Node, total_bits=32):
    """32-bit bit-packed regulatory network vertex (`IS_REGULATOR` + 31-bit `GENE_ID`).

    Attributes:
        IS_REGULATOR: 1-bit flag at bit 0 indicating whether the vertex is a transcriptional
            regulator (`1`) or target gene (`0`).
        GENE_ID: 31-bit unsigned integer gene identifier stored in bits `1..31`.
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
            val: Pre-packed 32-bit unsigned integer word (when `raw=True` or when both
                `gene_id` and `is_regulator` are omitted), or fallback gene ID integer.
            gene_id: Explicit 31-bit unsigned gene identifier.
            is_regulator: Explicit boolean flagging transcription factor / sigma vertices.
            raw: If `True` and `val` is provided, interpret `val` directly as a packed word.

        Returns:
            Immutable [`RegulonNode`][baclib.client.prodoric.RegulonNode] scalar integer.
        """
        if raw and val is not None:
            return super().__new__(cls, int(val) & cls._type_mask)
        if val is not None and gene_id is None and is_regulator is None:
            return super().__new__(cls, int(val) & cls._type_mask)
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
    [`RegulationMode`][baclib.client.prodoric.RegulationMode] (`MODE`) and a 29-bit
    interaction weight (`WEIGHT`).

    Attributes:
        MODE: 2-bit [`RegulationMode`][baclib.client.prodoric.RegulationMode] field at bits `1..2`.
        WEIGHT: 29-bit clamped interaction weight field at bits `3..31`.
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
            edge_type: Optional pre-packed lower 32-bit edge payload overriding `mode`,
                `directed`, and `weight`.
            mode: Transcriptional [`RegulationMode`][baclib.client.prodoric.RegulationMode] sign.
            directed: Whether the regulatory interaction is directed.
            weight: Non-negative interaction weight (clamped to `[0, WEIGHT.max_val]`).

        Returns:
            Immutable [`RegulonEdge`][baclib.client.prodoric.RegulonEdge] scalar integer.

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
            payload = int(edge_type) & cls._type_mask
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
    """Zero-copy CSR-backed cursor view of a regulatory network in [`Regulons`][baclib.client.prodoric.Regulons].

    Attributes:
        network_id: Identifier bytes for this regulatory network (e.g. `b"MX000001"`).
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
        """Zero-copy 1D `bytes` slice of per-node locus tags (e.g. `b"b0683"`)."""
        n_s, n_e = self._node_span()
        return self._batch.locus_tags[n_s:n_e]

    @property
    def gene_names(self) -> Types.BytesArray:
        """Zero-copy 1D `bytes` slice of per-node gene symbols (e.g. `b"Fur"`, `b"iucA"`)."""
        n_s, n_e = self._node_span()
        return self._batch.gene_names[n_s:n_e]

    @property
    def matrix_ids(self) -> Types.BytesArray:
        """Zero-copy 1D `bytes` slice of per-node PRODORIC matrix IDs (e.g. `b"MX000001"`)."""
        n_s, n_e = self._node_span()
        return self._batch.matrix_ids[n_s:n_e]


class Regulons(Graphs[Regulon]):
    """CSR-native Structure-of-Arrays (SoA) batch container for [`Regulon`][baclib.client.prodoric.Regulon] networks.

    Extends [`Graphs`][baclib.graph.models.Graphs] with per-network identifiers and
    node-aligned locus tag, gene symbol, and PRODORIC matrix ID byte arrays.

    Attributes:
        network_ids: 1D fixed-width byte array of per-network identifiers `(N_graphs,)`.
        locus_tags: 1D fixed-width byte array of per-node locus tags `(N_nodes,)`.
        gene_names: 1D fixed-width byte array of per-node gene symbols `(N_nodes,)`.
        matrix_ids: 1D fixed-width byte array of per-node PRODORIC matrix IDs `(N_nodes,)`.
    """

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


class ProdoricClient(Client):
    """Binary-first client for the public PRODORIC REST API (`matrix` PWMs and `prodonet` regulons).

    Attributes:
        DEFAULT_BASE_URL: Default PRODORIC REST API root URL (`https://www.prodoric.de/api`).
        REGULATOR_ROLES: Lowercase node role tokens recognized as transcriptional regulators
            when parsing `prodonet` network JSON payloads.

    Examples:
        <!-- live-network -->
        ```python
        from baclib.client.prodoric import ProdoricClient

        with ProdoricClient() as client:
            motifs = client.fetch_motifs(["MX000001"])
            assert len(motifs) == 1
        ```
    """

    DEFAULT_BASE_URL: ClassVar[str] = "https://www.prodoric.de/api"
    REGULATOR_ROLES: ClassVar[frozenset[str]] = frozenset(
        {"tf", "regulator", "sigma", "transcription_factor", "activator", "repressor"}
    )

    def __init__(
        self,
        *,
        base_url: str | bytes = DEFAULT_BASE_URL,
        timeout: float = 30.0,
        max_concurrency: int = 5,
        polite_delay: float = 0.34,
        recorder: Any | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            base_url=base_url,
            user_agent="baclib-prodoric-client/0.1",
            timeout=timeout,
            max_concurrency=max_concurrency,
            polite_delay=polite_delay,
            recorder=recorder,
            headers={"Accept": "application/json"},
            **kwargs,
        )

    @classmethod
    def _format_matrix_accession(cls, accession: bytes | str) -> str:
        clean = cls._to_str(accession).strip()
        if not clean:
            raise ValueError("PRODORIC matrix accession must not be empty.")
        if clean.isdigit():
            return f"MX{int(clean):06d}"
        if clean.upper().startswith("MX") and clean[2:].isdigit():
            return f"MX{clean[2:]}"
        raise ValueError(f"Invalid PRODORIC matrix accession: {accession!r}")

    def fetch_catalog(self) -> ProdoricCatalog:
        """Fetch the full PRODORIC binding-matrix catalog into a `ProdoricCatalog` batch.

        Queries `/api/matrix` with a fallback to `/api/matrix/list` on HTTP 404.

        Returns:
            Contiguous [`ProdoricCatalog`][baclib.client.prodoric.ProdoricCatalog] batch (empty
            if the endpoint returns no matrix records).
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
        """Extract an `(L, 4)` `float64` matrix in strict `[A, C, G, T]` (`Alphabet.DNA`) column order."""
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
    def parse_motif_dicts(
        cls,
        items: Mapping[str, Any] | Iterable[Mapping[str, Any]],
        *,
        pseudocount: float = 0.01,
        background: Types.Float32Array | None = None,
    ) -> Motifs:
        r"""Convert one or more PRODORIC matrix JSON payloads into a DNA `Motifs` batch.

        Extracts `(L, 4)` base counts in `[A, C, G, T]` order (accepting `U` as `T`), clamps
        negative entries to zero, adds pseudocount $\alpha = \max(\text{pseudocount}, 0)$, and
        row-normalizes to position probabilities:

        $$p_{ib} = \frac{\max(c_{ib}, 0) + \alpha}{\sum_{b' \in \{A, C, G, T\}} (\max(c_{ib'}, 0) + \alpha)}$$

        Args:
            items: Single PRODORIC matrix JSON mapping or iterable of matrix mappings.
            pseudocount: Non-negative additive pseudocount $\alpha$ applied before normalization
                (defaults to `0.01`).
            background: Optional length-4 `float32` nucleotide background distribution forwarded
                to [`Motifs.from_probs`][baclib.seq.motifs.Motifs.from_probs].

        Returns:
            DNA [`Motifs`][baclib.seq.motifs.Motifs] batch ready for log-odds motif scanning.

        Raises:
            ValueError: If a payload lacks valid 4-base A/C/G/T count columns or has
                inconsistent column lengths.
        """
        raw_items: Sequence[Mapping[str, Any]] = (
            (cast(Mapping[str, Any], items),) if isinstance(items, Mapping) else list(items)
        )
        if not raw_items:
            return Motifs.empty(alphabet=Alphabet.DNA)
        pc = max(float(pseudocount), 0.0)
        ids: list[bytes] = []
        probs_list: list[Types.Float32Array] = []
        for data in raw_items:
            counts = cls._extract_acgt_counts(data)
            shifted = np.maximum(counts, 0.0) + pc
            row_sums = np.sum(shifted, axis=1, keepdims=True)
            probs = np.where(row_sums > 0.0, shifted / np.maximum(row_sums, 1e-12), 0.25).astype(np.float32)
            raw_id = data.get("accession") or data.get("matrix_id") or data.get("id") or data.get("name") or "motif"
            ids.append(ProdoricCatalog._normalize_accession_bytes(raw_id) or b"motif")
            probs_list.append(probs)
        return Motifs.from_probs(ids, probs_list, alphabet=Alphabet.DNA, background=background)

    def fetch_motifs(
        self,
        accessions: Client.IdInput | Types.BytesArray,
        *,
        allow_missing: bool = False,
        pseudocount: float = 0.01,
        background: Types.Float32Array | None = None,
    ) -> Motifs:
        """Concurrently fetch PRODORIC TFBS matrices and pack them into a DNA `Motifs` batch.

        Args:
            accessions: Single PRODORIC accession (`"MX000001"` or numeric `"1"`), sequence of
                accessions, or 1D `BytesArray`.
            allow_missing: If `False` (default), raise `KeyError` when any accession returns
                HTTP 404 or a non-mapping payload; if `True`, silently skip missing accessions.
            pseudocount: Non-negative additive pseudocount applied before row normalization.
            background: Optional length-4 `float32` background frequency vector.

        Returns:
            DNA [`Motifs`][baclib.seq.motifs.Motifs] batch.

        Raises:
            ValueError: If any accession fails format validation while `allow_missing=False`.
            KeyError: If any accession is missing while `allow_missing=False`.
        """
        acc_list: list[str] = []
        for raw_tok in self._normalize_tokens(accessions):
            try:
                acc_list.append(self._format_matrix_accession(raw_tok))
            except ValueError:
                if not allow_missing:
                    raise
        acc_list = list(dict.fromkeys(acc_list))
        if not acc_list:
            return Motifs.empty(alphabet=Alphabet.DNA)

        def _fetch_one(acc_str: str) -> dict[str, Any] | None:
            data = self.get_json(f"matrix/{acc_str}", allow_404=True)
            if not isinstance(data, Mapping):
                return None
            payload = dict(data)
            payload.setdefault("accession", acc_str)
            return payload

        fetched = self.map_concurrent(_fetch_one, acc_list)
        missing = [acc for acc, p in zip(acc_list, fetched, strict=True) if p is None]
        self._check_missing(missing, label="PRODORIC matrix", allow_missing=allow_missing)
        valid = [p for p in fetched if p is not None]
        if not valid:
            return Motifs.empty(alphabet=Alphabet.DNA)
        return self.parse_motif_dicts(valid, pseudocount=pseudocount, background=background)

    def fetch_regulator_motifs(
        self,
        regulators: Client.IdInput | Types.BytesArray,
        *,
        catalog: ProdoricCatalog | None = None,
        allow_missing: bool = False,
        pseudocount: float = 0.01,
        background: Types.Float32Array | None = None,
    ) -> Motifs:
        """Filter the PRODORIC catalog by one or more regulator symbols and fetch DNA `Motifs`.

        Args:
            regulators: Single case-insensitive transcription factor symbol (e.g. `b"Fur"`,
                `b"IdeR"`), sequence of symbols, or 1D `BytesArray`.
            catalog: Optional pre-fetched [`ProdoricCatalog`][baclib.client.prodoric.ProdoricCatalog]
                reused to avoid an extra `/matrix` network call.
            allow_missing: If `False` (default), raise `KeyError` when any requested regulator
                has no catalog match or any linked matrix is missing; if `True`, skip missing.
            pseudocount: Non-negative additive pseudocount applied during probability
                normalization.
            background: Optional length-4 `float32` nucleotide background distribution.

        Returns:
            DNA [`Motifs`][baclib.seq.motifs.Motifs] batch.

        Raises:
            KeyError: If any regulator or linked matrix is missing while `allow_missing=False`.
        """
        if not (reg_list := self._normalize_tokens(regulators)):
            return Motifs.empty(alphabet=Alphabet.DNA)
        cat = self.fetch_catalog() if catalog is None else catalog
        accs: list[bytes] = []
        missing_regs: list[str] = []
        for reg in reg_list:
            matched = cat.filter_regulator(reg)
            if len(matched) == 0:
                missing_regs.append(reg)
            else:
                accs.extend(matched.accessions.tolist())
        self._check_missing(missing_regs, label="PRODORIC regulator", allow_missing=allow_missing)
        if not accs:
            return Motifs.empty(alphabet=Alphabet.DNA)
        return self.fetch_motifs(accs, allow_missing=allow_missing, pseudocount=pseudocount, background=background)

    @classmethod
    def parse_regulon_dicts(
        cls,
        items: tuple[bytes | str, Mapping[str, Any]] | Iterable[tuple[bytes | str, Mapping[str, Any]]],
    ) -> Regulons:
        """Parse one or more `(network_id, payload)` `prodonet` JSON payloads into CSR `Regulons`.

        Maps node IDs and locus tags to local vertex indices, infers regulator flags from node
        roles and attached matrix IDs, encodes interaction signs via
        [`RegulationMode.from_token`][baclib.client.prodoric.RegulationMode.from_token], and
        packs each graph into CSR arrays.

        Args:
            items: Single `(network_id, json_mapping)` tuple or iterable of such tuples.

        Returns:
            Concatenated CSR [`Regulons`][baclib.client.prodoric.Regulons] batch.
        """
        raw_pairs: Sequence[tuple[bytes | str, Mapping[str, Any]]] = (
            (items,)
            if (
                isinstance(items, tuple)
                and len(items) == 2
                and isinstance(items[0], (bytes, str))
                and isinstance(items[1], Mapping)
            )
            else list(items)
        )
        if not raw_pairs:
            return Regulons.empty()

        batches: list[Regulons] = []
        for network_id, data in raw_pairs:
            nid_bytes = cls._to_bytes(network_id).strip()
            raw_nodes = data.get("nodes") or ()
            raw_edges = data.get("edges") or data.get("interactions") or data.get("links") or ()

            node_map: dict[Any, int] = {}
            nodes_packed: list[RegulonNode] = []
            locus_tags: list[bytes] = []
            gene_names: list[bytes] = []
            matrix_ids: list[bytes] = []

            for idx, n in enumerate(raw_nodes):
                if not isinstance(n, Mapping):
                    continue
                raw_key = n.get("id", idx)
                v_idx = len(nodes_packed)
                node_map[raw_key] = v_idx
                node_map[str(raw_key)] = v_idx

                lt_raw = n.get("locus_tag") or n.get("orf") or n.get("locus")
                if lt_raw is None and isinstance(raw_key, str) and not raw_key.isdigit():
                    lt_raw = raw_key
                lt_b = cls._clean_bytes(lt_raw)
                if lt_b:
                    node_map.setdefault(lt_b.decode("utf-8", errors="ignore"), v_idx)

                gn_b = cls._clean_bytes(n.get("gene_name") or n.get("gene") or n.get("name") or n.get("label"))

                mx_raw = n.get("matrix_id") or n.get("mx") or n.get("matrix")
                if isinstance(mx_raw, Sequence) and not isinstance(mx_raw, (str, bytes)):
                    mx_b = b";".join(
                        b_tok for item in mx_raw if (b_tok := ProdoricCatalog._normalize_accession_bytes(item))
                    )
                else:
                    mx_b = ProdoricCatalog._normalize_accession_bytes(mx_raw)

                role_tok = str(n.get("type") or n.get("group") or n.get("role") or "").strip().lower()
                is_reg = bool(n.get("is_regulator")) or bool(mx_b) or (role_tok in cls.REGULATOR_ROLES)

                gid_raw = n.get("gene_id")
                max_gid = RegulonNode.GENE_ID.max_val
                if isinstance(gid_raw, int) and not isinstance(gid_raw, bool) and gid_raw >= 0:
                    gid = gid_raw & max_gid
                elif isinstance(raw_key, int) and not isinstance(raw_key, bool) and raw_key >= 0:
                    gid = raw_key & max_gid
                elif str(raw_key).isdigit():
                    gid = int(str(raw_key)) & max_gid
                else:
                    gid = v_idx & max_gid

                nodes_packed.append(RegulonNode(gene_id=gid, is_regulator=is_reg))
                locus_tags.append(lt_b)
                gene_names.append(gn_b)
                matrix_ids.append(mx_b)

            edges_packed: list[RegulonEdge] = []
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
                w_raw = e.get("weight", 1)
                try:
                    weight = max(1, int(w_raw))
                except ValueError, TypeError:
                    weight = 1
                directed = bool(e.get("directed", True))
                edges_packed.append(RegulonEdge(u_idx, v_idx, mode=mode, directed=directed, weight=weight))

            node_types, edge_indptr, edge_targets, edge_types = Regulon._pack_nodes_and_edges(
                nodes_packed, edges_packed
            )
            n_v = len(node_types)
            nid_arr = np.array([nid_bytes], dtype=f"|S{max(len(nid_bytes), 1)}")
            batches.append(
                Regulons(
                    node_types=node_types,
                    node_offsets=np.array([0, n_v], dtype=np.uint32),
                    edge_indptr=edge_indptr,
                    edge_targets=edge_targets,
                    edge_types=edge_types,
                    network_ids=nid_arr,
                    locus_tags=Regulons._normalize_node_bytes(locus_tags, n_v, "locus_tags"),
                    gene_names=Regulons._normalize_node_bytes(gene_names, n_v, "gene_names"),
                    matrix_ids=Regulons._normalize_node_bytes(matrix_ids, n_v, "matrix_ids"),
                )
            )
        return batches[0] if len(batches) == 1 else Regulons.concat(batches)

    def fetch_regulons(
        self,
        network_ids: Client.IdInput | Types.BytesArray,
        *,
        allow_missing: bool = False,
    ) -> Regulons:
        """Concurrently fetch one or more PRODORIC `prodonet` regulatory networks into `Regulons`.

        Args:
            network_ids: Single network/matrix identifier (numeric IDs are zero-padded to
                `MX######`), sequence of identifiers, or 1D `BytesArray`.
            allow_missing: If `False` (default), raise `KeyError` when any `/prodonet/{id}`
                returns HTTP 404 or a non-mapping payload; if `True`, silently skip missing IDs.

        Returns:
            CSR-backed [`Regulons`][baclib.client.prodoric.Regulons] batch.

        Raises:
            KeyError: If any regulon ID is missing while `allow_missing=False`.

        Examples:
            <!-- live-network -->
            ```python
            from baclib.client.prodoric import ProdoricClient

            with ProdoricClient() as client:
                regs = client.fetch_regulons(["MX000001"])
                assert len(regs) == 1
            ```
        """
        id_list = list(
            dict.fromkeys(f"MX{int(cid):06d}" if cid.isdigit() else cid for cid in self._normalize_tokens(network_ids))
        )
        if not id_list:
            return Regulons.empty()

        def _fetch_one(clean_id: str) -> tuple[str, Mapping[str, Any] | None]:
            data = self.get_json(f"prodonet/{urllib.parse.quote(clean_id)}", allow_404=True)
            return clean_id, (data if isinstance(data, Mapping) else None)

        fetched = self.map_concurrent(_fetch_one, id_list)
        missing = [cid for cid, data in fetched if data is None]
        self._check_missing(missing, label="PRODORIC regulon", allow_missing=allow_missing)
        valid = [(cid, data) for cid, data in fetched if data is not None]
        return self.parse_regulon_dicts(valid) if valid else Regulons.empty()
