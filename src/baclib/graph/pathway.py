"""Biosynthetic and metabolic pathway graphs (`MetaboliteNode`, `ReactionEdge`, `ReactionCatalog`, `Pathway`, `Pathways`)."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, ClassVar, Self

import numpy as np

from baclib.arrow import Arrow
from baclib.bitfield import BitField
from baclib.graph.models import Edge, Graph, Graphs, Node
from baclib.hashing import BytesIndex
from baclib.native.graph import NativeGraph
from baclib.struct import Column, Struct
from baclib.types import Types


class MetaboliteKind(IntEnum):
    r"""Biochemical entity class of a [`MetaboliteNode`][baclib.graph.pathway.MetaboliteNode]."""

    SMALL_MOLECULE = 0
    GLYCAN = 1
    MACROMOLECULE = 2
    VIRTUAL = 3


class MetaboliteRole(IntEnum):
    r"""Pathway topological role of a [`MetaboliteNode`][baclib.graph.pathway.MetaboliteNode]."""

    INTERMEDIATE = 0
    PRECURSOR = 1
    PRODUCT = 2
    DONOR = 3
    CARRIER = 4
    COFACTOR = 5


class MetaboliteNode(Node, total_bits=32):
    r"""32-bit bit-packed biochemical entity vertex in a [`Pathway`][baclib.graph.pathway.Pathway] graph."""

    __slots__ = ()
    KIND = BitField(shift=0, width=2)
    ROLE = BitField(shift=2, width=3)
    IS_BRANCH_POINT = BitField(shift=5, width=1)
    MOL_ID = BitField(shift=7, width=20)

    MAX_MOL_ID: ClassVar[int] = MOL_ID.max_val
    SPECIES_MASK: ClassVar[int] = int(KIND.mask | MOL_ID.mask)

    def __new__(
        cls,
        val: int | np.integer[Any] | None = None,
        *,
        mol_id: int | None = None,
        kind: MetaboliteKind | int | None = None,
        role: MetaboliteRole | int | None = None,
        is_branch_point: bool | None = None,
    ) -> Self:
        if val is not None and mol_id is None and kind is None and role is None and is_branch_point is None:
            return super().__new__(cls, int(val) & cls._type_mask)
        eff_mol = int(mol_id) if mol_id is not None else (int(val) if val is not None else 0)
        eff_kind = MetaboliteKind.SMALL_MOLECULE if kind is None else kind
        eff_role = MetaboliteRole.INTERMEDIATE if role is None else role
        eff_bp = False if is_branch_point is None else is_branch_point
        return super().__new__(cls, cls.pack(mol_id=eff_mol, kind=eff_kind, role=eff_role, is_branch_point=eff_bp))

    @classmethod
    def pack(
        cls,
        mol_id: int = 0,
        kind: MetaboliteKind | int = MetaboliteKind.SMALL_MOLECULE,
        role: MetaboliteRole | int = MetaboliteRole.INTERMEDIATE,
        is_branch_point: bool | int = False,
        **_kwargs: int,
    ) -> int:
        r"""Pack metabolite node attributes into a 32-bit unsigned integer."""
        mid = int(mol_id)
        if not (0 <= mid <= cls.MAX_MOL_ID):
            raise ValueError(f"mol_id must be in [0, {cls.MAX_MOL_ID}], got {mol_id}")
        return (
            cls.KIND.pack(int(kind))
            | cls.ROLE.pack(int(role))
            | cls.IS_BRANCH_POINT.pack(int(bool(is_branch_point)))
            | cls.MOL_ID.pack(mid)
        )


class TransitionRole(IntEnum):
    r"""Reactant-pair transition class of a [`ReactionEdge`][baclib.graph.pathway.ReactionEdge]."""

    MAIN = 0
    DONOR = 1
    COFACTOR = 2
    BRANCH = 3


class ReactionEdge(Edge, total_bits=64):
    r"""64-bit bit-packed enzymatic transition edge (`(source, target)` + 32-bit reaction payload)."""

    __slots__ = ()
    TRANSITION_ROLE = BitField(shift=1, width=2)
    STOICHIOMETRY = BitField(shift=3, width=3)
    CATALYST_ROLE = BitField(shift=6, width=5)
    IS_SPONTANEOUS = BitField(shift=11, width=1)
    REACTION_ID = BitField(shift=12, width=16)
    WEIGHT = BitField(shift=28, width=4)

    MAX_REACTION_ID: ClassVar[int] = REACTION_ID.max_val
    MAX_WEIGHT: ClassVar[int] = WEIGHT.max_val

    def __new__(
        cls,
        source: int | np.integer[Any] = 0,
        target: int | None = None,
        edge_type: int | None = None,
        *,
        reaction_id: int = 0,
        transition_role: TransitionRole | int = TransitionRole.MAIN,
        stoichiometry: int = 1,
        catalyst_role: int = 0,
        is_spontaneous: bool = False,
        directed: bool = True,
        weight: int = 1,
    ) -> Self:
        if target is None and edge_type is None:
            return super().__new__(cls, int(source))
        src, tgt = int(source), (0 if target is None else int(target))
        payload = (
            (int(edge_type) & cls._type_mask)
            if edge_type is not None
            else cls.pack(
                reaction_id=reaction_id,
                transition_role=transition_role,
                stoichiometry=stoichiometry,
                catalyst_role=catalyst_role,
                is_spontaneous=is_spontaneous,
                directed=directed,
                weight=weight,
            )
        )
        return super().__new__(cls, src, tgt, payload)

    @classmethod
    def pack(
        cls,
        reaction_id: int = 0,
        transition_role: TransitionRole | int = TransitionRole.MAIN,
        stoichiometry: int = 1,
        catalyst_role: int = 0,
        is_spontaneous: bool | int = False,
        directed: bool | int = True,
        weight: int = 1,
        **_kwargs: int,
    ) -> int:
        r"""Pack 32-bit reaction edge attribute payload (`edge_type`, excluding `SOURCE`/`TARGET`)."""
        rid = int(reaction_id)
        if not (0 <= rid <= cls.MAX_REACTION_ID):
            raise ValueError(f"reaction_id must be in [0, {cls.MAX_REACTION_ID}], got {reaction_id}")
        clamped_stoich = min(max(int(stoichiometry), 0), cls.STOICHIOMETRY.max_val)
        clamped_cat = min(max(int(catalyst_role), 0), cls.CATALYST_ROLE.max_val)
        clamped_weight = min(max(int(weight), 0), cls.MAX_WEIGHT)
        return (
            cls.DIRECTED.pack(int(bool(directed)))
            | cls.TRANSITION_ROLE.pack(int(transition_role))
            | cls.STOICHIOMETRY.pack(clamped_stoich)
            | cls.CATALYST_ROLE.pack(clamped_cat)
            | cls.IS_SPONTANEOUS.pack(int(bool(is_spontaneous)))
            | cls.REACTION_ID.pack(rid)
            | cls.WEIGHT.pack(clamped_weight)
        )


# Disjunctive Normal Form (DNF) Reaction & Catalyst Catalog ------------------------------------------------------------
@dataclass(slots=True, frozen=True)
class ReactionCatalog(Struct):
    r"""CSR-packed Disjunctive Normal Form (DNF: OR of AND-subunit complexes) reaction and catalyst table."""

    reaction_codes: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    catalyst_codes: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    reaction_complex_indptr: Types.UInt32Array = field(default_factory=lambda: Types.ZERO_INDPTR_U32)
    complex_subunit_indptr: Types.UInt32Array = field(default_factory=lambda: Types.ZERO_INDPTR_U32)
    subunit_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    _catalyst_index: BytesIndex | None = field(default=None, init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        rc = np.ascontiguousarray(self.reaction_codes)
        cc = np.ascontiguousarray(self.catalyst_codes)
        rci = (
            np.ascontiguousarray(self.reaction_complex_indptr, dtype=np.uint32)
            if len(self.reaction_complex_indptr) == len(rc) + 1
            else np.zeros(len(rc) + 1, dtype=np.uint32)
        )
        csi = (
            np.ascontiguousarray(self.complex_subunit_indptr, dtype=np.uint32)
            if len(self.complex_subunit_indptr) > 0
            else Types.ZERO_INDPTR_U32
        )
        sub = np.ascontiguousarray(self.subunit_ids, dtype=np.uint32)
        for name, arr in (
            ("reaction_codes", rc),
            ("catalyst_codes", cc),
            ("reaction_complex_indptr", rci),
            ("complex_subunit_indptr", csi),
            ("subunit_ids", sub),
        ):
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)

    def __len__(self) -> int:
        return len(self.reaction_codes)

    @classmethod
    def empty(cls) -> Self:
        return cls()

    def _to_arrow_columns(self, prefix: str = "") -> dict[str, Any]:
        return {
            f"{prefix}reaction_codes": self.reaction_codes,
            f"{prefix}catalyst_codes": self.catalyst_codes,
            f"{prefix}reaction_complex_indptr": self.reaction_complex_indptr,
            f"{prefix}complex_subunit_indptr": self.complex_subunit_indptr,
            f"{prefix}subunit_ids": self.subunit_ids,
        }

    @classmethod
    def _from_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> Self:
        rc_k = f"{prefix}reaction_codes"
        cc_k = f"{prefix}catalyst_codes"
        rci_k = f"{prefix}reaction_complex_indptr"
        csi_k = f"{prefix}complex_subunit_indptr"
        sub_k = f"{prefix}subunit_ids"
        return cls(
            reaction_codes=Arrow.coerce_column(cols[rc_k], np.dtype("S")) if rc_k in cols else Types.EMPTY_BYTES,
            catalyst_codes=Arrow.coerce_column(cols[cc_k], np.dtype("S")) if cc_k in cols else Types.EMPTY_BYTES,
            reaction_complex_indptr=(
                Arrow.coerce_column(cols[rci_k], np.dtype(np.uint32)) if rci_k in cols else Types.ZERO_INDPTR_U32
            ),
            complex_subunit_indptr=(
                Arrow.coerce_column(cols[csi_k], np.dtype(np.uint32)) if csi_k in cols else Types.ZERO_INDPTR_U32
            ),
            subunit_ids=Arrow.coerce_column(cols[sub_k], np.dtype(np.uint32)) if sub_k in cols else Types.EMPTY_U32,
        )

    @classmethod
    def from_dnf(
        cls,
        reaction_codes: Sequence[bytes] | Types.BytesArray = (),
        catalyst_codes: Sequence[bytes] | Types.BytesArray = (),
        reaction_complexes: Sequence[Sequence[Sequence[int | bytes]]] | None = None,
    ) -> Self:
        r"""Compile `reaction_codes` and nested DNF `reaction_complexes[rxn_i] = [[sub1, sub2], [alt_sub3]]` into CSR."""
        rxn_arr = (
            np.array([bytes(r) for r in reaction_codes], dtype="S") if len(reaction_codes) > 0 else Types.EMPTY_BYTES
        )
        n_rxn = len(rxn_arr)
        cat_list: list[bytes] = [bytes(c) for c in catalyst_codes]
        cat_map: dict[bytes, int] = {c: i for i, c in enumerate(cat_list)}

        if reaction_complexes is None or n_rxn == 0:
            cat_arr = np.array(cat_list, dtype="S") if cat_list else Types.EMPTY_BYTES
            return cls(
                reaction_codes=rxn_arr,
                catalyst_codes=cat_arr,
                reaction_complex_indptr=np.zeros(n_rxn + 1, dtype=np.uint32),
                complex_subunit_indptr=Types.ZERO_INDPTR_U32,
                subunit_ids=Types.EMPTY_U32,
            )

        rxn_c_indptr = np.zeros(n_rxn + 1, dtype=np.uint32)
        c_sub_counts: list[int] = [0]
        sub_ids: list[int] = []
        for r_idx in range(n_rxn):
            or_list = reaction_complexes[r_idx] if r_idx < len(reaction_complexes) else ()
            valid_complexes = 0
            for and_group in or_list:
                resolved_subs: list[int] = []
                for item in and_group:
                    if isinstance(item, (bytes, np.bytes_)):
                        if not (b_tok := bytes(item).strip()):
                            continue
                        if (c_id := cat_map.get(b_tok, -1)) < 0:
                            c_id = len(cat_list)
                            cat_map[b_tok] = c_id
                            cat_list.append(b_tok)
                        resolved_subs.append(c_id)
                    else:
                        resolved_subs.append(int(item))
                if resolved_subs:
                    sub_ids.extend(resolved_subs)
                    c_sub_counts.append(len(sub_ids))
                    valid_complexes += 1
            rxn_c_indptr[r_idx + 1] = rxn_c_indptr[r_idx] + np.uint32(valid_complexes)

        cat_arr = np.array(cat_list, dtype="S") if cat_list else Types.EMPTY_BYTES
        return cls(
            reaction_codes=rxn_arr,
            catalyst_codes=cat_arr,
            reaction_complex_indptr=rxn_c_indptr,
            complex_subunit_indptr=np.array(c_sub_counts, dtype=np.uint32),
            subunit_ids=np.array(sub_ids, dtype=np.uint32),
        )

    @classmethod
    def merge(cls, catalogs: Sequence[ReactionCatalog]) -> tuple[ReactionCatalog, list[Types.UInt32Array]]:
        r"""Deduplicate `catalyst_codes`, `reaction_codes`, and DNF complexes across `catalogs`, returning `(merged, rxn_remaps)`."""
        cat_key_to_idx: dict[bytes, int] = {}
        merged_cats: list[bytes] = []
        rxn_key_to_idx: dict[tuple[bytes, tuple[tuple[int, ...], ...]], int] = {}
        merged_rxns: list[bytes] = []
        rxn_c_counts: list[int] = [0]
        c_sub_counts: list[int] = [0]
        merged_sub_ids: list[int] = []
        rxn_remaps: list[Types.UInt32Array] = []

        for cat in catalogs:
            n_c = len(cat.catalyst_codes)
            cat_remap = np.arange(n_c, dtype=np.uint32)
            for i in range(n_c):
                ck = bytes(cat.catalyst_codes[i])
                if (existing_ci := cat_key_to_idx.get(ck)) is not None:
                    cat_remap[i] = np.uint32(existing_ci)
                else:
                    new_ci = len(merged_cats)
                    cat_key_to_idx[ck] = new_ci
                    merged_cats.append(ck)
                    cat_remap[i] = np.uint32(new_ci)

            n_r = len(cat.reaction_codes)
            rxn_remap = np.arange(n_r, dtype=np.uint32)
            for r in range(n_r):
                rk = bytes(cat.reaction_codes[r])
                c_s, c_e = int(cat.reaction_complex_indptr[r]), int(cat.reaction_complex_indptr[r + 1])
                clauses = tuple(
                    tuple(
                        int(cat_remap[u]) if (u := int(cat.subunit_ids[s])) < len(cat_remap) else u
                        for s in range(int(cat.complex_subunit_indptr[c]), int(cat.complex_subunit_indptr[c + 1]))
                    )
                    for c in range(c_s, c_e)
                    if int(cat.complex_subunit_indptr[c + 1]) > int(cat.complex_subunit_indptr[c])
                )
                dedup_key = (rk, clauses)
                if rk and (existing_ri := rxn_key_to_idx.get(dedup_key)) is not None:
                    rxn_remap[r] = np.uint32(existing_ri)
                else:
                    new_ri = len(merged_rxns)
                    if rk:
                        rxn_key_to_idx[dedup_key] = new_ri
                    merged_rxns.append(rk)
                    rxn_remap[r] = np.uint32(new_ri)
                    for cl in clauses:
                        merged_sub_ids.extend(cl)
                        c_sub_counts.append(len(merged_sub_ids))
                    rxn_c_counts.append(rxn_c_counts[-1] + len(clauses))
            rxn_remaps.append(rxn_remap)

        merged = cls(
            reaction_codes=np.array(merged_rxns, dtype="S") if merged_rxns else Types.EMPTY_BYTES,
            catalyst_codes=np.array(merged_cats, dtype="S") if merged_cats else Types.EMPTY_BYTES,
            reaction_complex_indptr=np.array(rxn_c_counts, dtype=np.uint32),
            complex_subunit_indptr=np.array(c_sub_counts, dtype=np.uint32),
            subunit_ids=np.array(merged_sub_ids, dtype=np.uint32),
        )
        return merged, rxn_remaps

    def catalyst_index(self) -> BytesIndex:
        if (cached := self._catalyst_index) is None:
            cached = BytesIndex.build(self.catalyst_codes, strip_whitespace=True, skip_empty=True)
            object.__setattr__(self, "_catalyst_index", cached)
        return cached

    @staticmethod
    def _mark_present(index_fn: Any, keys: Iterable[bytes | int], mask: Types.BoolArray) -> None:
        m_len = len(mask)
        if m_len == 0:
            return
        if isinstance(keys, np.ndarray):
            if keys.dtype.kind in ("S", "a"):
                pos = index_fn().lookup_batch(keys)
                mask[pos[(pos >= 0) & (pos < m_len)]] = True
            elif len(keys) > 0:
                idx = np.asarray(keys, dtype=np.int64).ravel()
                mask[idx[(idx >= 0) & (idx < m_len)]] = True
            return
        items = list(keys)
        if not items:
            return
        b_keys = [bytes(x) for x in items if isinstance(x, (bytes, np.bytes_))]
        i_keys = [int(x) for x in items if not isinstance(x, (bytes, np.bytes_))]
        if b_keys:
            pos = index_fn().lookup_batch(b_keys)
            mask[pos[(pos >= 0) & (pos < m_len)]] = True
        if i_keys:
            idx = np.asarray(i_keys, dtype=np.int64)
            mask[idx[(idx >= 0) & (idx < m_len)]] = True

    def evaluate(self, catalysts: Iterable[bytes | int] = ()) -> Types.BoolArray:
        r"""Evaluate the DNF enzyme complex CSR and return a `(len(reaction_codes),)` boolean array of catalyzed reactions."""
        if (n_rxns := len(self.reaction_codes)) == 0:
            return Types.EMPTY_BOOL
        cat_mask = np.zeros(n_cats := len(self.catalyst_codes), dtype=np.bool_)
        if n_cats > 0:
            self._mark_present(self.catalyst_index, catalysts, cat_mask)
        return NativeGraph.dnf_evaluate(
            n_rxns, self.reaction_complex_indptr, self.complex_subunit_indptr, self.subunit_ids, cat_mask
        )

    @staticmethod
    def _split_top(s: bytes, seps: tuple[int, ...], *, skip_plus_adj: bool = False) -> list[bytes]:
        parts: list[bytes] = []
        depth = start = 0
        for k, b_ch in enumerate(s):
            if b_ch == 40:
                depth += 1
            elif b_ch == 41:
                depth = max(0, depth - 1)
            elif depth == 0 and b_ch in seps:
                prev_s, next_s = s[start:k].strip(), s[k + 1 :].lstrip()
                if skip_plus_adj and (prev_s.endswith(b"+") or next_s.startswith(b"+")):
                    continue
                if prev_s:
                    parts.append(prev_s)
                start = k + 1
        if tail := s[start:].strip():
            parts.append(tail)
        return parts

    @classmethod
    def _eval_dnf(cls, sub: bytes) -> list[list[bytes]]:
        s = sub.strip()
        while s.startswith(b"(") and s.endswith(b")"):
            depth = 0
            if any((depth := depth + int(c == 40) - int(c == 41)) == 0 for c in s[:-1]):
                break
            s = s[1:-1].strip()
        if not s:
            return []
        if len(or_parts := cls._split_top(s, (9, 10, 13, 32, 44), skip_plus_adj=True)) > 1:
            return [c for p in or_parts for c in cls._eval_dnf(p)]
        if len(and_parts := cls._split_top(s, (43,))) > 1:
            acc: list[list[bytes]] = [[]]
            for p in and_parts:
                if sub_d := cls._eval_dnf(p):
                    acc = [ex + br for ex in acc for br in sub_d]
            return [c for c in acc if c]
        head, sep, tail = s.strip().partition(b":")
        tok = tail.strip() if sep else head
        return [[tok]] if tok else []

    @classmethod
    def parse_dnf_bytes(cls, expr: bytes) -> list[list[bytes]]:
        r"""Parse a boolean complex definition (`+` = AND subunits, `,`/space = OR isoenzymes, `-` = optional) into DNF."""
        raw = expr.strip()
        if not raw or raw == b"None":
            return []
        cleaned = bytearray()
        n, i = len(raw), 0
        while i < n:
            if raw[i] == 45:
                i += 1
                if i < n and raw[i] == 40:
                    depth, i = 1, i + 1
                    while i < n and depth > 0:
                        depth += int(raw[i] == 40) - int(raw[i] == 41)
                        i += 1
                else:
                    while i < n and raw[i] not in (9, 10, 13, 32, 40, 41, 43, 44):
                        i += 1
                continue
            cleaned.append(raw[i])
            i += 1
        if not (buf := bytes(cleaned).strip()):
            return []
        return [list(k) for k in dict.fromkeys(tuple(c) for c in cls._eval_dnf(buf) if c)]


# Pathway Graph View & SoA Batch ---------------------------------------------------------------------------------------
class Pathway(Graph["Pathways"]):
    r"""Zero-copy scalar cursor view of a synthetic or metabolic pathway in [`Pathways`][baclib.graph.pathway.Pathways]."""

    __slots__ = ()
    _batch: Pathways
    _node_cls: ClassVar[type[Any]] = MetaboliteNode
    _edge_cls: ClassVar[type[Edge]] = ReactionEdge
    _type_mask: ClassVar[int] = int(MetaboliteNode.SPECIES_MASK)

    code: Column[bytes] = Column("codes", bytes)
    name: Column[bytes] = Column("names", bytes)

    def __init__(
        self,
        nodes: Sequence[MetaboliteNode | int] = (),
        edges: Sequence[ReactionEdge | int] = (),
        *,
        code: bytes = b"",
        name: bytes = b"",
        coords_2d: Types.Float32Array[int, int] | None = None,
        compound_codes: Sequence[bytes] | Types.BytesArray = (),
        reactions: ReactionCatalog | None = None,
    ) -> None:
        node_types, edge_indptr, edge_targets, edge_types = self._pack_nodes_and_edges(nodes, edges)
        n_v = len(node_types)
        if coords_2d is None:
            c2d = np.zeros((n_v, 2), dtype=np.float32)
        else:
            c2d = np.ascontiguousarray(coords_2d, dtype=np.float32)
            if c2d.shape != (n_v, 2):
                raise ValueError(f"coords_2d must have shape ({n_v}, 2), got {c2d.shape}")

        rxn_cat = ReactionCatalog.empty() if reactions is None else reactions
        cd, nm = bytes(code), bytes(name)
        if isinstance(compound_codes, np.ndarray) and compound_codes.dtype.kind in ("S", "a"):
            cpd_arr = np.ascontiguousarray(compound_codes) if len(compound_codes) > 0 else Types.EMPTY_BYTES
        elif len(compound_codes) > 0:
            cpd_arr = np.array([bytes(c) for c in compound_codes], dtype="S")
        else:
            cpd_arr = Types.EMPTY_BYTES
        c_arr = np.array([cd], dtype=f"|S{max(len(cd), 1)}")
        n_arr = np.array([nm], dtype=f"|S{max(len(nm), 1)}")
        no = np.array([0, n_v], dtype=np.uint32)
        self._bind_batch(
            Pathways(node_types, no, edge_indptr, edge_targets, edge_types, c2d, c_arr, n_arr, cpd_arr, rxn_cat), 0
        )

    @property
    def coords_2d(self) -> Types.Float32Array[int, int]:
        return self._node_slice(self._batch.coords_2d)

    @property
    def compound_codes(self) -> Types.BytesArray:
        return self._batch.compound_codes

    @property
    def reactions(self) -> ReactionCatalog:
        return self._batch.reactions


@dataclass(slots=True, frozen=True)
class Pathways(Graphs[Pathway]):
    r"""CSR-native Structure-of-Arrays (SoA) batch container for [`Pathway`][baclib.graph.pathway.Pathway] graphs."""

    UBIQUITOUS_COFACTORS: ClassVar[frozenset[bytes]] = frozenset(
        (
            b"C00001",
            b"C00002",
            b"C00003",
            b"C00004",
            b"C00005",
            b"C00006",
            b"C00007",
            b"C00008",
            b"C00009",
            b"C00010",
            b"C00011",
            b"C00013",
            b"C00014",
            b"C00015",
            b"C00020",
            b"C00035",
            b"C00044",
            b"C00080",
            b"C00105",
            b"C00112",
            b"C00144",
        )
    )

    _type_mask: ClassVar[int] = int(MetaboliteNode.SPECIES_MASK)
    _node_fields: ClassVar[tuple[str, ...]] = ("coords_2d",)
    _record_fields: ClassVar[tuple[str, ...]] = ("codes", "names")
    _shared_fields: ClassVar[tuple[str, ...]] = ("compound_codes", "reactions")
    _empty_field_shapes: ClassVar[dict[str, tuple[int, ...]]] = {"coords_2d": (0, 2)}

    coords_2d: Types.Float32Array[int, int] = field(default_factory=lambda: Types.EMPTY_COORDS_2D)
    codes: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    compound_codes: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    reactions: ReactionCatalog = field(default_factory=ReactionCatalog.empty)
    _compound_index: BytesIndex | None = field(default=None, init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        n_graphs = max(0, len(self.node_offsets) - 1)
        n_nodes = len(self.node_types)
        if len(self.coords_2d) == 0 and n_nodes > 0:
            object.__setattr__(self, "coords_2d", np.zeros((n_nodes, 2), dtype=np.float32))
        if len(self.codes) == 0 and n_graphs > 0:
            object.__setattr__(self, "codes", np.zeros(n_graphs, dtype="S1"))
        if len(self.names) == 0 and n_graphs > 0:
            object.__setattr__(self, "names", np.zeros(n_graphs, dtype="S1"))
        self._freeze_arrays()

    def compound_index(self) -> BytesIndex:
        if (cached := self._compound_index) is None:
            cached = BytesIndex.build(self.compound_codes, strip_whitespace=True, skip_empty=True)
            object.__setattr__(self, "_compound_index", cached)
        return cached

    def resolve_compound(self, key: bytes | int | np.integer[Any], default: int = -1) -> int:
        if isinstance(key, (int, np.integer)):
            return idx if 0 <= (idx := int(key)) < len(self.compound_codes) else default
        return pos if (pos := self.compound_index().get(bytes(key))) >= 0 else default

    @classmethod
    def concat(cls, batches: Iterable[Self], *, _copy_single: bool = False) -> Self:
        r"""Concatenate `Pathways` batches, deduplicating `compound_codes` and `reactions` and remapping IDs."""
        all_b = list(batches)
        if not (non_empty := [b for b in all_b if len(b) > 0]):
            return all_b[0]._empty_preserving_shared() if all_b else cls.empty()
        if len(non_empty) == 1 and not _copy_single:
            return non_empty[0]

        b0 = non_empty[0]
        if all(b.compound_codes is b0.compound_codes and b.reactions is b0.reactions for b in non_empty):
            return super().concat(non_empty, _copy_single=_copy_single)

        cpd_parts = [b.compound_codes for b in non_empty if len(b.compound_codes) > 0]
        if cpd_parts:
            all_cpds = np.concatenate(cpd_parts)
            uniq, first_pos, inv = np.unique(all_cpds, return_index=True, return_inverse=True)
            order = np.argsort(first_pos)
            dedup_cpds = uniq[order]
            rank_of_uniq = np.empty(len(order), dtype=np.uint32)
            rank_of_uniq[order] = np.arange(len(order), dtype=np.uint32)
            all_remap = rank_of_uniq[inv.ravel()]
            split_offs = np.cumsum([len(b.compound_codes) for b in non_empty[:-1]])
            mol_remaps = [np.ascontiguousarray(rm, dtype=np.uint32) for rm in np.split(all_remap, split_offs)]
        else:
            dedup_cpds = Types.EMPTY_BYTES
            mol_remaps = [Types.EMPTY_U32 for _ in non_empty]

        dedup_reactions, rxn_remaps = ReactionCatalog.merge([b.reactions for b in non_empty])

        nt, no, ip, tg, _ = cls._concat_soa_base(non_empty)
        remapped_nt_parts: list[Types.UInt32Array] = []
        remapped_et_parts: list[Types.UInt32Array] = []
        c2d_parts: list[Types.Float32Array[int, int]] = []
        for idx, b in enumerate(non_empty):
            n_s, n_e = int(b.node_offsets[0]), int(b.node_offsets[-1])
            e_s, e_e = int(b.edge_indptr[n_s]), int(b.edge_indptr[n_e])
            if n_e > n_s:
                remapped_nt_parts.append(NativeGraph.pathways_remap_mols(b.node_types[n_s:n_e], mol_remaps[idx]))
                c2d_parts.append(b.coords_2d[n_s:n_e])
            if e_e > e_s:
                remapped_et_parts.append(NativeGraph.pathways_remap_rxns(b.edge_types[e_s:e_e], rxn_remaps[idx]))

        nt_out = np.concatenate(remapped_nt_parts) if remapped_nt_parts else nt
        et_out = np.concatenate(remapped_et_parts) if remapped_et_parts else Types.EMPTY_U32
        c2d_out = np.concatenate(c2d_parts) if c2d_parts else Types.EMPTY_COORDS_2D
        codes_out = np.concatenate([b.codes for b in non_empty])
        names_out = np.concatenate([b.names for b in non_empty])
        return cls(nt_out, no, ip, tg, et_out, c2d_out, codes_out, names_out, dedup_cpds, dedup_reactions)

    @staticmethod
    def _build_role_bitmask(active_roles: Iterable[int] | None) -> np.uint32:
        if active_roles is None:
            return np.uint32(0)
        m = 0
        for r in active_roles:
            if 0 < (ri := int(r)) < 32:
                m |= 1 << ri
        return np.uint32(m)

    def evaluate_catalysts(self, catalysts: Iterable[bytes | int] = ()) -> Types.BoolArray:
        return self.reactions.evaluate(catalysts)

    def completeness(
        self,
        catalysts: Iterable[bytes | int] = (),
        *,
        active_roles: Iterable[int] | None = None,
        main_only: bool = True,
    ) -> Types.Float32Array:
        if len(self) == 0:
            return Types.EMPTY_F32
        act, rm = self.evaluate_catalysts(catalysts), self._build_role_bitmask(active_roles)
        return NativeGraph.pathways_completeness(
            self.node_offsets, self.edge_indptr, self.edge_types, act, int(rm), bool(main_only)
        )

    def scope(
        self,
        seed_molecules: Iterable[bytes | int] | None = None,
        *,
        catalysts: Iterable[bytes | int] | None = None,
        active_roles: Iterable[int] | None = None,
        ignore_cofactors: bool = True,
    ) -> Types.BoolArray:
        r"""Run AND-coupled multi-substrate scope expansion and return the `(total_nodes,)` boolean reachability mask."""
        n_total = self.total_nodes
        if n_total == 0:
            return Types.EMPTY_BOOL

        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        nt_slice = self.node_types[n_s:n_e]
        m_ids = MetaboliteNode.MOL_ID.extract_array(nt_slice)
        m_roles = MetaboliteNode.ROLE.extract_array(nt_slice)

        if seed_molecules is None:
            init_reach = (m_roles == int(MetaboliteRole.PRECURSOR)) | (m_roles == int(MetaboliteRole.COFACTOR))
            has_incoming = np.zeros(n_total, dtype=np.bool_)
            e_s0, e_e0 = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
            if e_e0 > e_s0:
                deg = np.diff(self.edge_indptr[n_s : n_e + 1]).astype(np.intp)
                src_u = np.repeat(np.arange(n_total, dtype=np.int64), deg)
                tgt_v = self.edge_targets[e_s0:e_e0].astype(np.int64) - n_s
                valid_e = (tgt_v >= 0) & (tgt_v < n_total) & (tgt_v != src_u)
                if ignore_cofactors:
                    t_roles = ReactionEdge.TRANSITION_ROLE.extract_array(self.edge_types[e_s0:e_e0])
                    valid_e &= t_roles != np.uint32(TransitionRole.COFACTOR)
                has_incoming[tgt_v[valid_e]] = True
            init_reach |= ~has_incoming
        else:
            seed_mol_mask = np.zeros(max(1, len(self.compound_codes), int(m_ids.max()) + 1), dtype=np.bool_)
            ReactionCatalog._mark_present(self.compound_index, seed_molecules, seed_mol_mask)
            init_reach = seed_mol_mask[m_ids]
            if ignore_cofactors:
                init_reach |= m_roles == int(MetaboliteRole.COFACTOR)

        enforce_cat = catalysts is not None or active_roles is not None
        active_rxns = (
            self.evaluate_catalysts(catalysts or ()) if enforce_cat else np.ones(len(self.reactions), dtype=np.bool_)
        )
        e_s, e_e = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
        no_loc, ip_loc = self.node_offsets - np.uint32(n_s), self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)
        tg_loc, et_loc = self.edge_targets[e_s:e_e] - np.uint32(n_s), self.edge_types[e_s:e_e]
        rm = self._build_role_bitmask(active_roles)
        return NativeGraph.pathways_scope(
            no_loc, ip_loc, tg_loc, et_loc, init_reach, active_rxns, enforce_cat, int(rm), bool(ignore_cofactors)
        )
