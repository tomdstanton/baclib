r"""[BIGSdb](https://bigsdb.readthedocs.io/) REST API client ([PubMLST](https://pubmlst.org/) and [Institut Pasteur](https://bigsdb.pasteur.fr/)) and typing models.

Queries BIGSdb sequence-definition (seqdef) and isolate databases, including PubMLST and
Institut Pasteur instances, for database catalogs
([`BigsdbDatabases`][baclib.client.bigsdb.BigsdbDatabases]), MLST/cgMLST/rMLST typing schemes
([`BigsdbSchemes`][baclib.client.bigsdb.BigsdbSchemes]), locus definitions
([`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci]), streaming and batched allele
[FASTA](https://en.wikipedia.org/wiki/FASTA_format) files ([`Seqs`][baclib.seq.models.Seqs]),
2D allelic profile matrices ([`SchemeProfiles`][baclib.client.bigsdb.SchemeProfiles]), isolate
provenance and genome contigs ([`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates]), and
server-side sequence or profile typing ([`AlleleHits`][baclib.client.bigsdb.AlleleHits]).

No API key is required for public BIGSdb REST endpoints.

Examples:
    Parse a BIGSdb allelic profile TSV and sequence-query hit payload offline:

    ```python
    from baclib.client.bigsdb import AlleleHits, SchemeProfiles

    tsv = b"ST\tadk\tfumC\tgyrB\tclonal_complex\n1\t10\t11\t4\tST10 Cplx\n"
    profiles = SchemeProfiles.from_tsv_bytes(tsv)
    assert len(profiles) == 1
    assert profiles[b"1"].profile_id == b"1"
    assert list(profiles.loci) == [b"adk", b"fumC", b"gyrB"]
    assert profiles[0].field_values[0] == b"ST10 Cplx"

    hits = AlleleHits.from_query_payload(
        {
            "exact_matches": {
                "adk": [{"allele_id": "10", "start": 1, "end": 536, "orientation": "forward", "contig": "c1"}]
            }
        }
    )
    assert len(hits) == 1
    assert hits[0].locus == b"adk"
    assert hits[0].allele_id == b"10"
    assert (hits[0].interval.start, hits[0].interval.end) == (0, 536)
    ```

    Query PubMLST typing schemes and loci over the network:

    <!-- live-network -->
    ```python
    from baclib.client.bigsdb import BIGSdbClient

    with BIGSdbClient.pubmlst() as client:
        schemes = client.list_schemes(b"pubmlst_rmlst_seqdef")
        loci = client.list_loci(b"pubmlst_rmlst_seqdef", scheme_id=1, page_size=10)
        assert len(schemes) >= 1
        assert len(loci) >= 1
    ```
"""

import urllib.parse
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, ClassVar, Self

import numpy as np

from baclib.client.base import Client
from baclib.hashing import BytesIndex, KeyedBase
from baclib.interval import Interval, Intervals, LocusBase, Strand
from baclib.io.fasta import FastaReader, FastaWriter
from baclib.io.tabular import TabularReader
from baclib.seq.models import Seqs
from baclib.struct import Batch, Column, View
from baclib.types import Types


class BigsdbDatabase(View["BigsdbDatabases"]):
    """Row view for a [BIGSdb](https://bigsdb.readthedocs.io/) database in [`BigsdbDatabases`][baclib.client.bigsdb.BigsdbDatabases].

    Attributes:
        name: BIGSdb database configuration slug (for example pubmlst_rmlst_seqdef).
        description: Human-readable database description.
        db_type: Inferred or explicit database role (seqdef, isolates, or `b""`).
        href: Canonical REST URI for the database resource.
    """

    __slots__ = ()
    _batch: BigsdbDatabases

    name = Column("names", bytes)
    description = Column("descriptions", bytes)
    db_type = Column("db_types", bytes)
    href = Column("hrefs", bytes)

    def __init__(self, name: bytes, description: bytes = b"", db_type: bytes = b"", href: bytes = b"") -> None:
        self._bind_row(names=bytes(name), descriptions=bytes(description), db_types=bytes(db_type), hrefs=bytes(href))


class BigsdbDatabases(Batch[BigsdbDatabase], KeyedBase):
    """Columnar batch of [BIGSdb](https://bigsdb.readthedocs.io/) database configurations.

    Attributes:
        names: Database configuration slugs.
        descriptions: Human-readable database descriptions.
        db_types: Database roles (seqdef or isolates).
        hrefs: REST endpoint URIs.
    """

    _key_field: ClassVar[str] = "names"
    names: Types.BytesArray
    descriptions: Types.BytesArray
    db_types: Types.BytesArray
    hrefs: Types.BytesArray

    @staticmethod
    def _trailing_uri_token(uri: Any) -> str:
        if not uri or isinstance(uri, bool):
            return ""
        s = (uri.decode("utf-8", errors="ignore") if isinstance(uri, bytes) else str(uri)).strip().rstrip("/")
        return urllib.parse.unquote(s.rsplit("/", 1)[-1]) if s else ""

    @staticmethod
    def _extract_payload_items(payload: Any, list_key: str) -> Iterable[Any]:
        if isinstance(payload, list):
            return payload
        if isinstance(payload, Mapping):
            return sub if isinstance(sub := payload.get(list_key), list) else (payload,)
        return ()

    @classmethod
    def _infer_db_type(cls, item: Mapping[str, Any], name_b: bytes, desc_b: bytes) -> bytes:
        if explicit := Client.clean_bytes(item.get("db_type") or item.get("type")):
            return explicit
        low_name, low_desc = name_b.lower(), desc_b.lower()
        if low_name.endswith(b"_seqdef") or b"seqdef" in low_name or b"sequence definition" in low_desc:
            return b"seqdef"
        if low_name.endswith(b"_isolates") or b"isolate" in low_name or b"isolate" in low_desc:
            return b"isolates"
        return b""

    @classmethod
    def from_raw_dicts(cls, items: Iterable[Mapping[str, Any]]) -> Self:
        """Pack flat or resource-grouped [BIGSdb](https://bigsdb.readthedocs.io/) database JSON mappings.

        Flattens nested `"databases"` lists returned by organism-grouped endpoints and infers
        `db_types` (seqdef or isolates) when omitted by the server.

        Args:
            items: JSON mappings representing resource groups or database entries.

        Returns:
            [`BigsdbDatabases`][baclib.client.bigsdb.BigsdbDatabases] batch.
        """
        name_list: list[bytes] = []
        desc_list: list[bytes] = []
        type_list: list[bytes] = []
        href_list: list[bytes] = []

        flat_entries: list[Mapping[str, Any]] = []
        for entry in items:
            if not isinstance(entry, Mapping):
                continue
            if isinstance(sub_dbs := entry.get("databases"), list):
                flat_entries.extend(d for d in sub_dbs if isinstance(d, Mapping))
            else:
                flat_entries.append(entry)

        for db_obj in flat_entries:
            href_b = Client.clean_bytes(db_obj.get("href") or db_obj.get("database"))
            if not (
                name_b := Client.clean_bytes(db_obj.get("name")) or cls._trailing_uri_token(href_b).encode("utf-8")
            ):
                continue
            desc_b = Client.clean_bytes(db_obj.get("description"))
            name_list.append(name_b)
            desc_list.append(desc_b)
            type_list.append(cls._infer_db_type(db_obj, name_b, desc_b))
            href_list.append(href_b)

        if not name_list:
            return cls.empty()
        return cls(
            np.array(name_list, dtype="S"),
            np.array(desc_list, dtype="S"),
            np.array(type_list, dtype="S"),
            np.array(href_list, dtype="S"),
        )


class BigsdbScheme(View["BigsdbSchemes"]):
    """Row view for a typing scheme in [`BigsdbSchemes`][baclib.client.bigsdb.BigsdbSchemes].

    Attributes:
        scheme_id: Non-negative [BIGSdb](https://bigsdb.readthedocs.io/) scheme identifier.
        description: Scheme title (for example MLST, rMLST, or cgMLST).
        locus_count: Number of loci belonging to the scheme.
        profile_count: Number of curated allelic profiles (STs) in the scheme.
        has_primary_key: Whether the scheme defines a primary key field such as ST.
    """

    __slots__ = ()
    _batch: BigsdbSchemes

    scheme_id = Column("scheme_ids", int)
    description = Column("descriptions", bytes)
    locus_count = Column("locus_counts", int)
    profile_count = Column("profile_counts", int)
    has_primary_key = Column("has_primary_key", bool)

    def __init__(
        self,
        scheme_id: int,
        description: bytes = b"",
        locus_count: int = 0,
        profile_count: int = 0,
        has_primary_key: bool = False,
    ) -> None:
        self._bind_row(
            scheme_ids=int(scheme_id),
            descriptions=bytes(description),
            locus_counts=int(locus_count),
            profile_counts=int(profile_count),
            has_primary_key=bool(has_primary_key),
        )


class BigsdbSchemes(Batch[BigsdbScheme]):
    """Columnar batch of [BIGSdb](https://bigsdb.readthedocs.io/) sequence-typing schemes.

    Attributes:
        scheme_ids: Numeric scheme identifiers.
        descriptions: Scheme descriptions.
        locus_counts: Number of loci per scheme.
        profile_counts: Number of defined profiles per scheme.
        has_primary_key: Flags indicating schemes with a primary key.
    """

    scheme_ids: Types.Int32Array
    descriptions: Types.BytesArray
    locus_counts: Types.Int32Array
    profile_counts: Types.Int32Array
    has_primary_key: Types.BoolArray

    @classmethod
    def from_raw_dicts(cls, items: Iterable[Mapping[str, Any]]) -> Self:
        """Pack [BIGSdb](https://bigsdb.readthedocs.io/) scheme JSON mappings into `BigsdbSchemes`.

        Args:
            items: JSON mappings returned by a BIGSdb schemes endpoint.

        Returns:
            [`BigsdbSchemes`][baclib.client.bigsdb.BigsdbSchemes] batch.
        """
        sid_list: list[int] = []
        desc_list: list[bytes] = []
        lcnt_list: list[int] = []
        pcnt_list: list[int] = []
        pk_list: list[bool] = []

        for item in items:
            if not isinstance(item, Mapping):
                continue
            sid = Client.clean_int(item.get("id") if item.get("id") is not None else item.get("scheme_id"), -1)
            if (
                sid < 0
                and (tail := BigsdbDatabases._trailing_uri_token(item.get("scheme") or item.get("href"))).isdigit()
            ):
                sid = int(tail)
            if sid < 0:
                continue

            desc_b = Client.clean_bytes(item.get("description") or item.get("name"))
            if (lc_raw := item.get("locus_count")) is not None:
                lcnt = max(0, Client.clean_int(lc_raw, 0))
            else:
                lcnt = len(loci_val) if isinstance(loci_val := item.get("loci"), list) else 0

            pc_raw = (
                item.get("profile_count")
                if item.get("profile_count") is not None
                else (item.get("records") if item.get("records") is not None else item.get("profiles_count"))
            )
            has_pk = bool(
                item.get("has_primary_key")
                or item.get("primary_key")
                or item.get("profiles_csv")
                or item.get("profiles")
            )
            sid_list.append(sid)
            desc_list.append(desc_b)
            lcnt_list.append(lcnt)
            pcnt_list.append(max(0, Client.clean_int(pc_raw, 0)))
            pk_list.append(has_pk)

        if not sid_list:
            return cls.empty()
        return cls(
            scheme_ids=np.array(sid_list, dtype=np.int32),
            descriptions=np.array(desc_list, dtype="S"),
            locus_counts=np.array(lcnt_list, dtype=np.int32),
            profile_counts=np.array(pcnt_list, dtype=np.int32),
            has_primary_key=np.array(pk_list, dtype=np.bool_),
        )


class BigsdbLocus(View["BigsdbLoci"]):
    """Row view for a locus definition in [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci].

    Attributes:
        id: Locus name (for example adk or BACT000001).
        data_type: Sequence alphabet label (DNA or peptide).
        allele_count: Number of defined alleles for this locus (0 if summary-only).
        length: Expected allele length in residues or base pairs (0 if variable or unreported).
        length_varies: Whether allele lengths vary across sequences at this locus.
    """

    __slots__ = ()
    _batch: BigsdbLoci

    id = Column("ids", bytes)
    data_type = Column("data_types", bytes)
    allele_count = Column("allele_counts", int)
    length = Column("lengths", int)
    length_varies = Column("length_varies", bool)

    def __init__(
        self, id: bytes, data_type: bytes = b"DNA", allele_count: int = 0, length: int = 0, length_varies: bool = False
    ) -> None:
        self._bind_row(
            ids=bytes(id),
            data_types=bytes(data_type),
            allele_counts=int(allele_count),
            lengths=int(length),
            length_varies=bool(length_varies),
        )


class BigsdbLoci(Batch[BigsdbLocus], KeyedBase):
    """Columnar batch of [BIGSdb](https://bigsdb.readthedocs.io/) locus metadata records.

    Attributes:
        ids: Locus identifiers.
        data_types: Sequence types (DNA or peptide).
        allele_counts: Allele counts per locus.
        lengths: Expected sequence lengths.
        length_varies: Flags indicating variable-length loci.
    """

    ids: Types.BytesArray
    data_types: Types.BytesArray
    allele_counts: Types.Int32Array
    lengths: Types.Int32Array
    length_varies: Types.BoolArray

    @classmethod
    def from_raw_items(cls, items: Iterable[Any]) -> Self:
        """Pack [BIGSdb](https://bigsdb.readthedocs.io/) locus mappings or URI strings into `BigsdbLoci`.

        Args:
            items: Locus JSON mappings or trailing-token locus URI strings.

        Returns:
            [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci] batch.
        """
        rows: list[tuple[bytes, bytes, int, int, bool]] = []
        for item in items:
            if isinstance(item, (str, bytes)):
                if tok := BigsdbDatabases._trailing_uri_token(item):
                    rows.append((tok.encode("utf-8"), b"DNA", 0, 0, False))
                continue
            if not isinstance(item, Mapping):
                continue
            loc_id = Client.clean_bytes(item.get("id") or item.get("name")) or (
                BigsdbDatabases._trailing_uri_token(item.get("locus") or item.get("href")).encode("utf-8")
            )
            if not loc_id:
                continue
            ac_raw = (
                item.get("allele_count")
                if item.get("allele_count") is not None
                else (item.get("alleles_count") if item.get("alleles_count") is not None else item.get("records"))
            )
            rows.append(
                (
                    loc_id,
                    Client.clean_bytes(item.get("data_type")) or b"DNA",
                    max(0, Client.clean_int(ac_raw, 0)),
                    max(0, Client.clean_int(item.get("length"), 0)),
                    bool(item.get("length_varies")),
                )
            )
        if not rows:
            return cls.empty()
        return cls(
            np.array([r[0] for r in rows], dtype="S"),
            np.array([r[1] for r in rows], dtype="S"),
            np.array([r[2] for r in rows], dtype=np.int32),
            np.array([r[3] for r in rows], dtype=np.int32),
            np.array([r[4] for r in rows], dtype=np.bool_),
        )


class SchemeProfile(View["SchemeProfiles"]):
    """Row view for a single allelic profile in [`SchemeProfiles`][baclib.client.bigsdb.SchemeProfiles].

    Attributes:
        profile_id: Primary profile identifier (for example sequence type 131).
    """

    __slots__ = ()
    _batch: SchemeProfiles

    profile_id = Column("profile_ids", bytes)

    def __init__(
        self,
        profile_id: bytes,
        alleles: Sequence[bytes] | Types.BytesArray = (),
        field_values: Sequence[bytes] | Types.BytesArray = (),
        *,
        loci: Sequence[bytes] | Types.BytesArray = (),
        field_keys: Sequence[bytes] | Types.BytesArray = (),
    ) -> None:
        al_1d = SchemeProfiles._to_1d_bytes_array(alleles)
        fv_1d = SchemeProfiles._to_1d_bytes_array(field_values)
        lc_1d = (
            SchemeProfiles._to_1d_bytes_array(loci)
            if len(loci) > 0
            else SchemeProfiles._to_1d_bytes_array([f"locus_{i}".encode("ascii") for i in range(len(al_1d))])
        )
        fk_1d = (
            SchemeProfiles._to_1d_bytes_array(field_keys)
            if len(field_keys) > 0
            else SchemeProfiles._to_1d_bytes_array([f"field_{i}".encode("ascii") for i in range(len(fv_1d))])
        )
        pid = bytes(profile_id)
        self._bind_batch(
            SchemeProfiles(
                np.array([pid], dtype=f"|S{max(len(pid), 1)}"),
                al_1d.reshape(1, len(al_1d)),
                fv_1d.reshape(1, len(fv_1d)),
                lc_1d,
                fk_1d,
            ),
            0,
        )

    @property
    def alleles(self) -> Types.BytesArray:
        """Allele designations aligned with `self.loci`."""
        return self._batch.alleles[self._index]

    @property
    def field_values(self) -> Types.BytesArray:
        """Scheme metadata values aligned with `self.field_keys`."""
        return self._batch.field_values[self._index]

    @property
    def loci(self) -> Types.BytesArray:
        """Shared scheme locus names."""
        return self._batch.loci

    @property
    def field_keys(self) -> Types.BytesArray:
        """Shared scheme metadata field names."""
        return self._batch.field_keys


class SchemeProfiles(Batch[SchemeProfile], KeyedBase):
    """Columnar allelic profile matrix keyed by `profile_ids` with shared `loci` and `field_keys` headers.

    Stores N sequence types across L typing loci and F associated scheme metadata fields
    (such as clonal complex or lineage).

    Attributes:
        KNOWN_SCHEME_FIELDS: Lowercase header names classified as scheme metadata fields rather
            than loci when `loci` is not passed explicitly to
            [`from_tsv_bytes`][baclib.client.bigsdb.SchemeProfiles.from_tsv_bytes].
        profile_ids: Profile primary keys of length N.
        alleles: 2D N x L matrix of allele designations aligned to `loci`.
        field_values: 2D N x F matrix of scheme metadata values aligned to `field_keys`.
        loci: Shared locus names of length L.
        field_keys: Shared metadata column names of length F.
    """

    _key_field: ClassVar[str] = "profile_ids"
    _key_skip_empty: ClassVar[bool] = True
    _shared_fields: ClassVar[tuple[str, ...]] = ("loci", "field_keys")
    KNOWN_SCHEME_FIELDS: ClassVar[frozenset[bytes]] = frozenset(
        b"clonal_complex cc lineage sublineage clonal_group cg complex species clade mlst_clade group ebg serogroup serovar comments".split()
    )
    _KNOWN_FIELDS_ARRAY: ClassVar[Types.BytesArray] = Types.locked(np.array(sorted(KNOWN_SCHEME_FIELDS), dtype="S"))

    profile_ids: Types.BytesArray
    alleles: Types.BytesArray[int, int]
    field_values: Types.BytesArray[int, int]
    loci: Types.BytesArray
    field_keys: Types.BytesArray

    def __post_init__(self) -> None:
        for fname in ("profile_ids", "alleles", "field_values", "loci", "field_keys"):
            arr = getattr(self, fname)
            if arr.dtype.kind == "S" and arr.dtype.itemsize == 0:
                object.__setattr__(self, fname, arr.astype("|S1"))
        n, n_loci, n_fields = len(self.profile_ids), len(self.loci), len(self.field_keys)
        if self.alleles.shape != (n, n_loci):
            raise ValueError(f"alleles shape {self.alleles.shape} must match (N={n}, L={n_loci}).")
        if self.field_values.shape != (n, n_fields):
            raise ValueError(f"field_values shape {self.field_values.shape} must match (N={n}, F={n_fields}).")

    @staticmethod
    def _to_1d_bytes_array(vals: Sequence[bytes | str] | Types.BytesArray) -> Types.BytesArray:
        if isinstance(vals, np.ndarray) and vals.dtype.kind in ("S", "a"):
            return np.ascontiguousarray(vals.ravel()) if vals.dtype.itemsize > 0 else vals.ravel().astype("|S1")
        b_list = [v.encode("utf-8") if isinstance(v, str) else bytes(v) for v in vals]
        if not b_list:
            return Types.EMPTY_BYTES
        return np.array(b_list, dtype=f"|S{max(max(len(x) for x in b_list), 1)}")

    @classmethod
    def from_tsv_bytes(
        cls,
        raw: bytes,
        *,
        loci: Types.BytesArray | BigsdbLoci | None = None,
    ) -> Self:
        """Parse a [BIGSdb](https://bigsdb.readthedocs.io/) tab-delimited profile table in Rust into `SchemeProfiles`.

        Uses [`TabularReader.parse_grid`][baclib.io.tabular.TabularReader.parse_grid] to parse
        column 0 into `profile_ids` and the remaining matrix into a 2D `BytesArray`, then
        partitions headers into `loci` versus `field_keys` vectorially via `BytesIndex`.

        Args:
            raw: Raw tab-delimited profile table bytes (`#` comment lines and blank lines are
                ignored).
            loci: Optional [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci] batch or 1D
                `BytesArray` of explicit locus names used to separate allele columns from scheme
                metadata columns.

        Returns:
            [`SchemeProfiles`][baclib.client.bigsdb.SchemeProfiles] batch.

        Raises:
            TypeError: If `loci` is provided and is neither `BigsdbLoci` nor a 1D `BytesArray`.
            ValueError: If `loci` contains empty or whitespace-only entries.
        """
        loci_arr_in: Types.BytesArray | None = None
        if loci is not None:
            raw_loci = loci.ids if isinstance(loci, BigsdbLoci) else loci
            loci_arr_in = Client.require_bytes_array(raw_loci, label="BIGSdb locus")

        if not raw:
            if loci_arr_in is None:
                return cls.empty()
            return cls(
                Types.EMPTY_BYTES,
                np.empty((0, len(loci_arr_in)), dtype="|S1"),
                np.empty((0, 0), dtype="|S1"),
                loci_arr_in,
                Types.EMPTY_BYTES,
            )

        headers, row_ids, grid = TabularReader.parse_grid(
            raw,
            sep=b"\t",
            comment_prefix=b"#",
            has_header=True,
            has_row_ids=True,
            as_float=False,
        )
        n_rows = len(row_ids)
        if len(headers) == 0:
            if n_rows == 0:
                return cls.empty()
            return cls(
                profile_ids=row_ids,
                alleles=np.empty((n_rows, 0), dtype="|S1"),
                field_values=np.empty((n_rows, 0), dtype="|S1"),
                loci=Types.EMPTY_BYTES,
                field_keys=Types.EMPTY_BYTES,
            )

        non_empty_hdr = headers != b""
        if loci_arr_in is not None:
            loc_idx = BytesIndex.build(loci_arr_in, skip_empty=True)
            locus_mask = non_empty_hdr & (loc_idx.lookup_batch(headers) >= 0)
        else:
            n_h, w_h = len(headers), int(headers.dtype.itemsize)
            h_u8 = np.ascontiguousarray(headers).view(np.uint8).reshape(n_h, w_h)
            is_upper = (h_u8 >= 65) & (h_u8 <= 90)
            low_headers = (
                np.ascontiguousarray(np.where(is_upper, h_u8 | np.uint8(32), h_u8)).view(f"|S{w_h}").reshape(n_h)
            )
            known_idx = BytesIndex.build(cls._KNOWN_FIELDS_ARRAY)
            locus_mask = non_empty_hdr & (known_idx.lookup_batch(low_headers) < 0)

        field_mask = non_empty_hdr & ~locus_mask
        loci_out = headers[locus_mask] if bool(np.any(locus_mask)) else Types.EMPTY_BYTES
        fields_out = headers[field_mask] if bool(np.any(field_mask)) else Types.EMPTY_BYTES
        alleles_out = (
            np.ascontiguousarray(grid[:, locus_mask]) if len(loci_out) > 0 else np.empty((n_rows, 0), dtype="|S1")
        )
        fvals_out = (
            np.ascontiguousarray(grid[:, field_mask]) if len(fields_out) > 0 else np.empty((n_rows, 0), dtype="|S1")
        )
        return cls(
            profile_ids=row_ids,
            alleles=alleles_out,
            field_values=fvals_out,
            loci=loci_out,
            field_keys=fields_out,
        )


class BigsdbIsolate(View["BigsdbIsolates"]):
    """Row view for an isolate record in [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates].

    Attributes:
        isolate_id: Non-negative [BIGSdb](https://bigsdb.readthedocs.io/) isolate identifier.
        name: Isolate or strain designation.
        provenance_code: Region, continent, or provenance code.
        country: Country label reported in isolate provenance.
        year: Collection year (0 if unrecorded).
        contig_count: Number of contigs in the isolate's sequence bin.
        total_length: Total assembly length in base pairs (0 if absent).
    """

    __slots__ = ()
    _batch: BigsdbIsolates

    isolate_id = Column("isolate_ids", int)
    name = Column("names", bytes)
    provenance_code = Column("provenance_codes", bytes)
    country = Column("countries", bytes)
    year = Column("years", int)
    contig_count = Column("contig_counts", int)
    total_length = Column("total_lengths", int)

    def __init__(
        self,
        isolate_id: int,
        name: bytes = b"",
        provenance_code: bytes = b"",
        country: bytes = b"",
        year: int = 0,
        contig_count: int = 0,
        total_length: int = 0,
    ) -> None:
        self._bind_row(
            isolate_ids=int(isolate_id),
            names=bytes(name),
            provenance_codes=bytes(provenance_code),
            countries=bytes(country),
            years=int(year),
            contig_counts=int(contig_count),
            total_lengths=int(total_length),
        )


class BigsdbIsolates(Batch[BigsdbIsolate]):
    """Columnar batch of [BIGSdb](https://bigsdb.readthedocs.io/) isolate provenance and assembly stats.

    Attributes:
        isolate_ids: BIGSdb isolate identifiers.
        names: Isolate names.
        provenance_codes: Geographic or provenance codes.
        countries: Country labels.
        years: Sampling years.
        contig_counts: Assembled contig counts.
        total_lengths: Total assembly lengths in base pairs.
    """

    isolate_ids: Types.Int32Array
    names: Types.BytesArray
    provenance_codes: Types.BytesArray
    countries: Types.BytesArray
    years: Types.Int32Array
    contig_counts: Types.Int32Array
    total_lengths: Types.Int64Array

    @classmethod
    def from_raw_items(cls, items: Iterable[Any]) -> Self:
        """Pack [BIGSdb](https://bigsdb.readthedocs.io/) isolate dictionaries or URI strings into `BigsdbIsolates`.

        Args:
            items: Isolate JSON objects or trailing-ID isolate URI strings.

        Returns:
            [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates] batch.
        """
        rows: list[tuple[int, bytes, bytes, bytes, int, int, int]] = []
        for item in items:
            if isinstance(item, (str, bytes)):
                if (tok := BigsdbDatabases._trailing_uri_token(item)).isdigit():
                    rows.append((int(tok), b"", b"", b"", 0, 0, 0))
                continue
            if not isinstance(item, Mapping):
                continue
            prov = p_sub if isinstance(p_sub := item.get("provenance"), Mapping) else item
            raw_id = (
                prov.get("id")
                if prov.get("id") is not None
                else (item.get("id") if item.get("id") is not None else item.get("isolate_id"))
            )
            iso_id = Client.clean_int(raw_id, -1)
            if (
                iso_id < 0
                and (tok := BigsdbDatabases._trailing_uri_token(item.get("isolate") or item.get("href"))).isdigit()
            ):
                iso_id = int(tok)
            if iso_id < 0:
                continue
            sbin = sb_sub if isinstance(sb_sub := item.get("sequence_bin"), Mapping) else {}
            ccnt_raw = sbin.get("contigs") if sbin.get("contigs") is not None else sbin.get("contig_count")
            if ccnt_raw is None:
                ccnt_raw = item.get("contig_count") if item.get("contig_count") is not None else item.get("contigs")
            tlen_raw = (
                sbin.get("total_length")
                if sbin.get("total_length") is not None
                else (sbin.get("length") or item.get("total_length"))
            )
            nm = Client.clean_bytes(prov.get("isolate") or prov.get("strain") or prov.get("name") or item.get("name"))
            pc = Client.clean_bytes(
                prov.get("provenance_code")
                or prov.get("region")
                or prov.get("continent")
                or item.get("provenance_code")
            )
            ct = Client.clean_bytes(prov.get("country") or item.get("country"))
            yr = max(0, Client.clean_int(prov.get("year") or item.get("year"), 0))
            rows.append(
                (
                    iso_id,
                    nm,
                    pc,
                    ct,
                    yr,
                    max(0, Client.clean_int(ccnt_raw, 0)),
                    max(0, Client.clean_int(tlen_raw, 0)),
                )
            )
        if not rows:
            return cls.empty()
        return cls(
            np.array([r[0] for r in rows], dtype=np.int32),
            np.array([r[1] for r in rows], dtype="S"),
            np.array([r[2] for r in rows], dtype="S"),
            np.array([r[3] for r in rows], dtype="S"),
            np.array([r[4] for r in rows], dtype=np.int32),
            np.array([r[5] for r in rows], dtype=np.int32),
            np.array([r[6] for r in rows], dtype=np.int64),
        )


class AlleleHit(View["AlleleHits"]):
    """Row view for an allele match in [`AlleleHits`][baclib.client.bigsdb.AlleleHits].

    Attributes:
        locus: Matched locus identifier.
        allele_id: Matched allele designation (for example 10).
        identity: Percent sequence identity reported by [BIGSdb](https://bigsdb.readthedocs.io/) (100.0 for exact matches).
        alignment_length: Aligned length in base pairs or residues.
        contig: Query contig identifier where the match occurred.
    """

    __slots__ = ()
    _batch: AlleleHits

    locus = Column("loci", bytes)
    allele_id = Column("allele_ids", bytes)
    identity = Column("identities", float)
    alignment_length = Column("alignment_lengths", int)
    contig = Column("contigs", bytes)

    def __init__(
        self,
        locus: bytes,
        allele_id: bytes,
        identity: float = 100.0,
        alignment_length: int = 0,
        contig: bytes = b"",
        interval: Interval | None = None,
    ) -> None:
        iv_batch = (
            Intervals.from_row(starts=interval.start, ends=interval.end, strands=int(interval.strand))
            if interval is not None
            else Intervals.from_row(starts=0, ends=max(0, int(alignment_length)), strands=int(Strand.UNSTRANDED))
        )
        self._bind_row(
            loci=bytes(locus),
            allele_ids=bytes(allele_id),
            identities=float(identity),
            alignment_lengths=int(alignment_length),
            contigs=bytes(contig),
            intervals=iv_batch,
        )

    @property
    def interval(self) -> Interval:
        """0-based half-open [`Interval`][baclib.interval.Interval] view on the query contig."""
        return self._batch.intervals[self._index]


class AlleleHits(Batch[AlleleHit], LocusBase):
    """Columnar batch of [BIGSdb](https://bigsdb.readthedocs.io/) allele sequence-match calls.

    Attributes:
        loci: Matched locus names.
        allele_ids: Called allele designations.
        identities: Percent sequence identities.
        alignment_lengths: Aligned lengths in base pairs or residues.
        contigs: Query contig names.
        intervals: 0-based half-open [`Intervals`][baclib.interval.Intervals] on the query sequence.
    """

    _score_field: ClassVar[str | None] = "identities"
    loci: Types.BytesArray
    allele_ids: Types.BytesArray
    identities: Types.Float32Array
    alignment_lengths: Types.Int32Array
    contigs: Types.BytesArray
    intervals: Intervals

    @classmethod
    def _parse_single_hit(
        cls, hit: Any, *, default_locus: bytes, default_identity: float
    ) -> tuple[bytes, bytes, float, int, bytes, int, int, Strand] | None:
        if isinstance(hit, (str, bytes, int)) and not isinstance(hit, bool):
            aid = Client.clean_bytes(hit)
            return (
                (default_locus, aid, float(default_identity), 0, b"", 0, 0, Strand.UNSTRANDED)
                if (aid and default_locus)
                else None
            )
        if not isinstance(hit, Mapping):
            return None

        loc_b = Client.clean_bytes(hit.get("locus")) or default_locus
        aid_b = Client.clean_bytes(hit.get("allele_id") if hit.get("allele_id") is not None else hit.get("allele"))
        if not loc_b or not aid_b:
            return None

        ident = Client.clean_float(hit.get("identity"), float(default_identity))

        aln_raw = (
            hit.get("alignment")
            if hit.get("alignment") is not None
            else (hit.get("alignment_length") if hit.get("alignment_length") is not None else hit.get("length"))
        )
        aln_len = max(0, Client.clean_int(aln_raw, 0))
        contig_b = Client.clean_bytes(hit.get("contig"))
        strand = Strand.parse(hit.get("orientation") or hit.get("strand"))

        raw_s = hit.get("start") if hit.get("start") is not None else hit.get("query_start")
        raw_e = hit.get("end") if hit.get("end") is not None else hit.get("query_end")
        if raw_s is not None and raw_e is not None:
            s_i, e_i = Client.clean_int(raw_s, 0), Client.clean_int(raw_e, 0)
            if s_i > e_i and strand is Strand.UNSTRANDED:
                strand = Strand.REVERSE
            lo, hi = min(s_i, e_i), max(s_i, e_i)
            iv_start = lo - 1 if lo >= 1 else max(0, lo)
            iv_end = max(iv_start, hi)
            if aln_len == 0:
                aln_len = iv_end - iv_start
        else:
            iv_start, iv_end = 0, aln_len
        return loc_b, aid_b, ident, aln_len, contig_b, iv_start, iv_end, strand

    @classmethod
    def from_query_payload(cls, payload: Any, *, default_locus: bytes = b"") -> Self:
        """Parse [BIGSdb](https://bigsdb.readthedocs.io/) `exact_matches`, `best_match`, and `partial_matches` JSON into `AlleleHits`.

        Deduplicates calls by `(locus, allele_id, start, end)` and converts 1-based inclusive
        BIGSdb query coordinates into 0-based half-open [`Intervals`][baclib.interval.Intervals].

        Args:
            payload: Parsed JSON dictionary returned by a BIGSdb sequence query endpoint.
            default_locus: Fallback locus name used for single-locus query responses that omit a
                per-hit `"locus"` field.

        Returns:
            [`AlleleHits`][baclib.client.bigsdb.AlleleHits] batch.
        """
        if not isinstance(payload, Mapping):
            return cls.empty()

        parsed_rows: list[tuple[bytes, bytes, float, int, bytes, int, int, Strand]] = []
        seen: set[tuple[bytes, bytes, int, int]] = set()

        def _collect(hit_obj: Any, loc_b: bytes, def_id: float) -> None:
            if (row := cls._parse_single_hit(hit_obj, default_locus=loc_b, default_identity=def_id)) is not None:
                if (key := (row[0], row[1], row[5], row[6])) not in seen:
                    seen.add(key)
                    parsed_rows.append(row)

        for sec_val, def_ident in (
            (payload.get("exact_matches"), 100.0),
            (payload.get("best_match"), 0.0),
            (payload.get("partial_matches"), 0.0),
        ):
            if isinstance(sec_val, Mapping) and ("allele_id" not in sec_val and "allele" not in sec_val):
                for loc_k, matches in sec_val.items():
                    lb = Client.clean_bytes(loc_k) or default_locus
                    for m in matches if isinstance(matches, list) else (matches,):
                        _collect(m, lb, def_ident)
            elif isinstance(sec_val, list):
                for m in sec_val:
                    _collect(m, default_locus, def_ident)
            elif sec_val is not None:
                _collect(sec_val, default_locus, def_ident)

        if not parsed_rows:
            return cls.empty()
        return cls(
            np.array([r[0] for r in parsed_rows], dtype="S"),
            np.array([r[1] for r in parsed_rows], dtype="S"),
            np.array([r[2] for r in parsed_rows], dtype=np.float32),
            np.array([r[3] for r in parsed_rows], dtype=np.int32),
            np.array([r[4] for r in parsed_rows], dtype="S"),
            Intervals(
                np.array([r[5] for r in parsed_rows], dtype=np.int32),
                np.array([r[6] for r in parsed_rows], dtype=np.int32),
                np.array([int(r[7]) for r in parsed_rows], dtype=np.int8),
            ),
        )


class BIGSdbClient(Client):
    """REST client for [BIGSdb](https://bigsdb.readthedocs.io/) sequence-definition and isolate databases.

    Supports [PubMLST](https://pubmlst.org/) ([`pubmlst`][baclib.client.bigsdb.BIGSdbClient.pubmlst])
    and [Institut Pasteur](https://bigsdb.pasteur.fr/)
    ([`pasteur`][baclib.client.bigsdb.BIGSdbClient.pasteur]) instances as well as custom
    self-hosted BIGSdb servers.

    Attributes:
        PUBMLST_URL: Default PubMLST REST API root URL.
        PASTEUR_URL: Default Institut Pasteur BIGSdb REST API root URL.
        DEFAULT_BASE_URL: Default base URL (aliases `PUBMLST_URL`).

    Examples:
        Construct instance-targeted clients offline or query live endpoints:

        ```python
        from baclib.client.bigsdb import BIGSdbClient

        with BIGSdbClient.pasteur() as client:
            assert client.base_url == BIGSdbClient.PASTEUR_URL
        ```

        <!-- live-network -->
        ```python
        from baclib.client.bigsdb import BIGSdbClient

        with BIGSdbClient.pubmlst() as client:
            dbs = client.list_databases()
            assert len(dbs) >= 1
        ```
    """

    PUBMLST_URL: ClassVar[str] = "https://rest.pubmlst.org"
    PASTEUR_URL: ClassVar[str] = "https://bigsdb.pasteur.fr/api"
    DEFAULT_BASE_URL: ClassVar[str] = PUBMLST_URL
    DEFAULT_USER_AGENT: ClassVar[str] = "baclib-bigsdb-client/0.1"
    DEFAULT_MAX_CONCURRENCY: ClassVar[int] = 4
    DEFAULT_POLITE_DELAY: ClassVar[float] = 0.34
    DEFAULT_HEADERS: ClassVar[dict[str, str]] = {"Accept": "application/json"}

    def __init__(self, *, base_url: str | None = None, **kwargs: Any) -> None:
        super().__init__(base_url=base_url, **kwargs)

    @classmethod
    def pubmlst(cls, **kwargs: Any) -> Self:
        """Construct a `BIGSdbClient` targeting [PubMLST](https://pubmlst.org/).

        Args:
            **kwargs: Client options forwarded to `BIGSdbClient.__init__`.

        Returns:
            Configured [`BIGSdbClient`][baclib.client.bigsdb.BIGSdbClient] for PubMLST.
        """
        return cls(base_url=cls.PUBMLST_URL, **kwargs)

    @classmethod
    def pasteur(cls, **kwargs: Any) -> Self:
        """Construct a `BIGSdbClient` targeting [Institut Pasteur](https://bigsdb.pasteur.fr/).

        Args:
            **kwargs: Client options forwarded to `BIGSdbClient.__init__`.

        Returns:
            Configured [`BIGSdbClient`][baclib.client.bigsdb.BIGSdbClient] for Institut Pasteur.
        """
        return cls(base_url=cls.PASTEUR_URL, **kwargs)

    @staticmethod
    def _quote_bytes(token: bytes, label: str) -> str:
        if not isinstance(token, (bytes, bytearray, np.bytes_)):
            raise TypeError(f"BIGSdb {label} must be bytes, got {type(token).__name__}.")
        if not (clean := bytes(token).strip()):
            raise ValueError(f"BIGSdb {label} must not be empty.")
        return urllib.parse.quote_from_bytes(clean, safe=b"")

    @staticmethod
    def _paging_params(
        *,
        page: int | None = None,
        page_size: int | None = None,
        return_all: bool = False,
    ) -> dict[str, str] | None:
        p: dict[str, str] = {}
        if page is not None:
            p["page"] = str(int(page))
        if page_size is not None:
            p["page_size"] = str(int(page_size))
        if return_all:
            p["return_all"] = "1"
        return p or None

    @staticmethod
    def _prefix_ids(ids: Types.BytesArray, prefix: bytes) -> Types.BytesArray:
        """Prepend `prefix` to every fixed-width byte identifier in `ids` vectorially."""
        n = len(ids)
        if n == 0 or not prefix:
            return ids
        w = int(ids.dtype.itemsize)
        p_len = len(prefix)
        out = np.zeros((n, p_len + w), dtype=np.uint8)
        out[:, :p_len] = np.frombuffer(prefix, dtype=np.uint8)
        if w > 0:
            out[:, p_len:] = np.ascontiguousarray(ids).view(np.uint8).reshape(n, w)
        return out.view(f"|S{p_len + w}").reshape(n)

    def _stream_fasta(
        self, endpoint: str, *, params: dict[str, str] | None = None, truncate_id: bool = True, uppercase: bool = True
    ) -> FastaReader:
        stream = self.stream_reader("GET", endpoint, params=params, headers={"Accept": "text/plain"}, decompress=True)
        try:
            return FastaReader(stream, truncate_id=truncate_id, uppercase=uppercase)
        except BaseException:
            stream.close()
            raise

    # Databases & Schemes ----------------------------------------------------------------------------------------------
    def list_databases(self) -> BigsdbDatabases:
        """List all [BIGSdb](https://bigsdb.readthedocs.io/) databases hosted on this server.

        Returns:
            [`BigsdbDatabases`][baclib.client.bigsdb.BigsdbDatabases] batch.
        """
        return BigsdbDatabases.from_raw_dicts(BigsdbDatabases._extract_payload_items(self.get_json("db"), "databases"))

    def list_schemes(self, database: bytes, *, with_pk: bool = False) -> BigsdbSchemes:
        """List typing schemes defined in a [BIGSdb](https://bigsdb.readthedocs.io/) database.

        Args:
            database: BIGSdb database slug (`bytes`).
            with_pk: If `True`, request only schemes that define a primary key (`with_pk=1`).

        Returns:
            [`BigsdbSchemes`][baclib.client.bigsdb.BigsdbSchemes] batch.
        """
        db_q = self._quote_bytes(database, "database")
        params = {"with_pk": "1"} if with_pk else None
        payload = self.get_json(f"db/{db_q}/schemes", params=params)
        return BigsdbSchemes.from_raw_dicts(BigsdbDatabases._extract_payload_items(payload, "schemes"))

    def list_loci(
        self,
        database: bytes,
        *,
        scheme_id: int | None = None,
        page: int | None = None,
        page_size: int | None = None,
        return_all: bool = False,
    ) -> BigsdbLoci:
        """List loci defined in a [BIGSdb](https://bigsdb.readthedocs.io/) database, optionally restricted to `scheme_id`.

        Args:
            database: BIGSdb database slug (`bytes`).
            scheme_id: Scheme ID restricting results to a single scheme.
            page: 1-based page number.
            page_size: Number of records per page.
            return_all: If `True`, pass `return_all=1` to bypass server-side pagination.

        Returns:
            [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci] batch.
        """
        db_q = self._quote_bytes(database, "database")
        params = self._paging_params(page=page, page_size=page_size, return_all=return_all)
        endpoint = f"db/{db_q}/schemes/{int(scheme_id)}/loci" if scheme_id is not None else f"db/{db_q}/loci"
        payload = self.get_json(endpoint, params=params)
        return BigsdbLoci.from_raw_items(BigsdbDatabases._extract_payload_items(payload, "loci"))

    def fetch_loci(self, database: bytes, loci: BigsdbLoci | Types.BytesArray) -> BigsdbLoci:
        """Concurrently fetch detailed [BIGSdb](https://bigsdb.readthedocs.io/) locus metadata aligned 1-to-1 with `loci`.

        Args:
            database: BIGSdb seqdef database slug (`bytes`).
            loci: [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci] batch or 1D `BytesArray` of
                locus names.

        Returns:
            [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci] batch aligned 1-to-1 with `loci`.

        Raises:
            TypeError: If `database` is not `bytes` or `loci` is not `BigsdbLoci` / `BytesArray`.
            KeyError: If any requested locus is not found.
        """
        db_q = self._quote_bytes(database, "database")
        raw_loci = loci.ids if isinstance(loci, BigsdbLoci) else loci
        uniq, inv = self.unique_bytes(raw_loci, label="BIGSdb locus")
        if len(uniq) == 0:
            return BigsdbLoci.empty()

        async def _fetch_one(loc_b: bytes) -> Mapping[str, Any]:
            loc_q = urllib.parse.quote_from_bytes(loc_b, safe=b"")
            data = await self.aget_json(f"db/{db_q}/loci/{loc_q}", allow_404=True)
            if not isinstance(data, Mapping):
                raise KeyError(f"BIGSdb locus {loc_b!r} not found")
            return data

        payloads = self.map_concurrent(_fetch_one, [bytes(x) for x in uniq])
        batch = BigsdbLoci.from_raw_items(payloads)
        return self.scatter_keyed(batch, uniq, inv, label="BIGSdb locus")

    # Allele FASTA & Profile Matrices ----------------------------------------------------------------------------------
    def stream_locus_alleles(
        self, database: bytes, locus: bytes, *, truncate_id: bool = True, uppercase: bool = True
    ) -> FastaReader:
        """Open a streaming [`FastaReader`][baclib.io.fasta.FastaReader] over a [BIGSdb](https://bigsdb.readthedocs.io/) locus's [FASTA](https://en.wikipedia.org/wiki/FASTA_format) alleles.

        Args:
            database: BIGSdb seqdef database slug (`bytes`).
            locus: Target locus name (`bytes`).
            truncate_id: If `True`, keep only the first whitespace-delimited FASTA header token.
            uppercase: If `True`, normalize bases or residues to ASCII uppercase.

        Returns:
            Context-managed [`FastaReader`][baclib.io.fasta.FastaReader] streaming allele
            sequences directly from the HTTP socket.
        """
        ep = f"db/{self._quote_bytes(database, 'database')}/loci/{self._quote_bytes(locus, 'locus')}/alleles_fasta"
        return self._stream_fasta(ep, truncate_id=truncate_id, uppercase=uppercase)

    def fetch_locus_alleles(
        self,
        database: bytes,
        loci: BigsdbLoci | Types.BytesArray,
        *,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        """Download [BIGSdb](https://bigsdb.readthedocs.io/) allele [FASTA](https://en.wikipedia.org/wiki/FASTA_format) sequences for one or more loci.

        Args:
            database: BIGSdb seqdef database slug (`bytes`).
            loci: [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci] batch or 1D `BytesArray` of
                locus names (for example `b"BACT000001"` or `b"adk"`).
            truncate_id: If `True`, truncate FASTA IDs at the first whitespace character.
            uppercase: If `True`, uppercase sequence bytes.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch of allele sequences.

        Raises:
            KeyError: If any requested locus returns no FASTA payload.
        """
        db_q = self._quote_bytes(database, "database")
        raw_loci = loci.ids if isinstance(loci, BigsdbLoci) else loci
        uniq, _ = self.unique_bytes(raw_loci, label="BIGSdb locus")
        if len(uniq) == 0:
            return Seqs.empty()
        hdrs = {"Accept": "text/plain"}

        async def _fetch_one(loc_b: bytes) -> bytes:
            loc_q = urllib.parse.quote_from_bytes(loc_b, safe=b"")
            raw = await self.aget_bytes(
                f"db/{db_q}/loci/{loc_q}/alleles_fasta", headers=hdrs, allow_404=True, decompress=True
            )
            if not raw.strip():
                raise KeyError(f"BIGSdb locus alleles {loc_b!r} not found")
            return raw

        chunks = self.map_concurrent(_fetch_one, [bytes(x) for x in uniq])
        return FastaReader.parse_bytes(b"\n".join(chunks), truncate_id=truncate_id, uppercase=uppercase)

    def fetch_scheme_profiles(
        self,
        database: bytes,
        scheme_id: int,
        *,
        loci: BigsdbLoci | Types.BytesArray | None = None,
    ) -> SchemeProfiles:
        """Download allelic profiles for a [BIGSdb](https://bigsdb.readthedocs.io/) scheme into `SchemeProfiles`.

        Args:
            database: BIGSdb seqdef database slug (`bytes`).
            scheme_id: Scheme identifier.
            loci: Optional [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci] batch or 1D
                `BytesArray` of explicit locus names used to distinguish allele columns from
                scheme metadata columns.

        Returns:
            [`SchemeProfiles`][baclib.client.bigsdb.SchemeProfiles] batch.
        """
        db_q = self._quote_bytes(database, "database")
        loci_checked: Types.BytesArray | None = None
        if loci is not None:
            loci_checked = self.require_bytes_array(
                loci.ids if isinstance(loci, BigsdbLoci) else loci, label="BIGSdb locus"
            )
        raw = self.get_bytes(
            f"db/{db_q}/schemes/{int(scheme_id)}/profiles_csv",
            headers={"Accept": "text/plain"},
            allow_404=True,
            decompress=True,
        )
        return SchemeProfiles.from_tsv_bytes(raw, loci=loci_checked)

    # Isolates & Contig Assemblies -------------------------------------------------------------------------------------
    def list_isolates(
        self,
        database: bytes,
        *,
        page: int | None = None,
        page_size: int | None = None,
        return_all: bool = False,
    ) -> BigsdbIsolates:
        """List isolate records in a [BIGSdb](https://bigsdb.readthedocs.io/) isolate database.

        Args:
            database: BIGSdb isolates database slug (`bytes`).
            page: 1-based page number.
            page_size: Number of isolates per page.
            return_all: If `True`, pass `return_all=1` to request all isolates in one response.

        Returns:
            [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates] batch.
        """
        db_q = self._quote_bytes(database, "database")
        params = self._paging_params(page=page, page_size=page_size, return_all=return_all)
        payload = self.get_json(f"db/{db_q}/isolates", params=params)
        return BigsdbIsolates.from_raw_items(BigsdbDatabases._extract_payload_items(payload, "isolates"))

    def search_isolates(
        self,
        database: bytes,
        query: Mapping[str, Any],
        *,
        page: int | None = None,
        page_size: int | None = None,
        return_all: bool = False,
    ) -> BigsdbIsolates:
        """Search isolates in a [BIGSdb](https://bigsdb.readthedocs.io/) isolate database.

        Args:
            database: BIGSdb isolates database slug (`bytes`).
            query: BIGSdb JSON search body mapping (for example `{"filters": [...]}`).
            page: 1-based page number.
            page_size: Number of isolates per page.
            return_all: If `True`, pass `return_all=1`.

        Returns:
            [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates] batch.
        """
        db_q = self._quote_bytes(database, "database")
        params = self._paging_params(page=page, page_size=page_size, return_all=return_all)
        res = self.post_json(f"db/{db_q}/isolates/search", params=params, json=dict(query))
        return BigsdbIsolates.from_raw_items(BigsdbDatabases._extract_payload_items(res, "isolates"))

    def fetch_isolates(self, database: bytes, isolates: BigsdbIsolates | Types.Int32Array) -> BigsdbIsolates:
        """Concurrently fetch provenance and assembly statistics aligned 1-to-1 with `isolates`.

        Args:
            database: BIGSdb isolates database slug (`bytes`).
            isolates: [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates] batch or 1D
                `Int32Array` of positive isolate IDs.

        Returns:
            [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates] batch aligned 1-to-1 with
            `isolates`.

        Raises:
            TypeError: If `database` is not `bytes` or `isolates` is not `BigsdbIsolates` /
                1D integer array.
            KeyError: If any requested isolate is not found.
        """
        db_q = self._quote_bytes(database, "database")
        raw_ids = isolates.isolate_ids if isinstance(isolates, BigsdbIsolates) else isolates
        uniq, inv = self.unique_i32(raw_ids, label="BIGSdb isolate")
        if len(uniq) == 0:
            return BigsdbIsolates.empty()

        async def _fetch_one(iid: int) -> Mapping[str, Any]:
            data = await self.aget_json(f"db/{db_q}/isolates/{iid}", allow_404=True)
            if not isinstance(data, Mapping):
                raise KeyError(f"BIGSdb isolate {iid} not found")
            return data

        payloads = self.map_concurrent(_fetch_one, [int(x) for x in uniq])
        batch = BigsdbIsolates.from_raw_items(payloads)
        return self.scatter_i32(batch, batch.isolate_ids, uniq, inv, label="BIGSdb isolate")

    def stream_isolate_contigs(
        self,
        database: bytes,
        isolate_id: int,
        *,
        header: str | None = None,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> FastaReader:
        """Open a streaming [`FastaReader`][baclib.io.fasta.FastaReader] over a [BIGSdb](https://bigsdb.readthedocs.io/) isolate's [FASTA](https://en.wikipedia.org/wiki/FASTA_format) contigs.

        Args:
            database: BIGSdb isolates database slug (`bytes`).
            isolate_id: Positive numeric isolate identifier.
            header: BIGSdb `header` query mode (for example `"original_designation"`).
            truncate_id: If `True`, keep only the first whitespace-delimited FASTA header token.
            uppercase: If `True`, uppercase nucleotide bases.

        Returns:
            Context-managed [`FastaReader`][baclib.io.fasta.FastaReader] streaming assembled
            contigs.

        Raises:
            TypeError: If `database` is not `bytes` or `isolate_id` is a `bool`.
            ValueError: If `isolate_id <= 0`.
        """
        if isinstance(isolate_id, bool):
            raise TypeError("BIGSdb isolate_id must be an integer, not bool.")
        iid = int(isolate_id)
        if iid <= 0:
            raise ValueError(f"BIGSdb isolate_id must be strictly positive, got {iid}.")
        ep = f"db/{self._quote_bytes(database, 'database')}/isolates/{iid}/contigs_fasta"
        return self._stream_fasta(
            ep, params={"header": header} if header is not None else None, truncate_id=truncate_id, uppercase=uppercase
        )

    def fetch_isolate_contigs(
        self,
        database: bytes,
        isolates: BigsdbIsolates | Types.Int32Array,
        *,
        header: str | None = None,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        """Download assembled [FASTA](https://en.wikipedia.org/wiki/FASTA_format) contigs for one or more [BIGSdb](https://bigsdb.readthedocs.io/) isolates.

        Prefixes each isolate's contig IDs with `b"{isolate_id}|"` vectorially so contig names
        never collide across isolates.

        Args:
            database: BIGSdb isolates database slug (`bytes`).
            isolates: [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates] batch or 1D
                `Int32Array` of positive isolate IDs.
            header: BIGSdb FASTA header format query parameter.
            truncate_id: If `True`, truncate FASTA header IDs at whitespace.
            uppercase: If `True`, uppercase nucleotide bases.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch of assembled contigs with `b"{iso_id}|"`
            prefixed IDs.

        Raises:
            KeyError: If any requested isolate returns no contigs.
        """
        db_q = self._quote_bytes(database, "database")
        raw_ids = isolates.isolate_ids if isinstance(isolates, BigsdbIsolates) else isolates
        uniq, _ = self.unique_i32(raw_ids, label="BIGSdb isolate")
        if len(uniq) == 0:
            return Seqs.empty()
        params = {"header": header} if header is not None else None
        hdrs = {"Accept": "text/plain"}

        async def _fetch_one(iid: int) -> tuple[int, bytes]:
            raw = await self.aget_bytes(
                f"db/{db_q}/isolates/{iid}/contigs_fasta",
                params=params,
                headers=hdrs,
                allow_404=True,
                decompress=True,
            )
            if not raw.strip():
                raise KeyError(f"BIGSdb isolate contigs {iid} not found")
            return iid, raw

        fetched = self.map_concurrent(_fetch_one, [int(x) for x in uniq])
        parts: list[Seqs] = []
        for iid, raw in fetched:
            seqs = FastaReader.parse_bytes(raw, truncate_id=truncate_id, uppercase=uppercase)
            if len(seqs) == 0:
                raise KeyError(f"BIGSdb isolate contigs {iid} not found")
            parts.append(seqs.replace(ids=self._prefix_ids(seqs.ids, f"{iid}|".encode("ascii"))))
        return parts[0] if len(parts) == 1 else Seqs.concat(parts)

    # Sequence & Profile Designation Queries ---------------------------------------------------------------------------
    def query_sequence(
        self,
        database: bytes,
        seqs: Seqs[Any],
        *,
        locus: bytes | None = None,
        scheme_id: int | None = None,
        details: bool = True,
        partial_matches: bool = False,
    ) -> AlleleHits:
        """Query nucleotide or peptide `Seqs` against [BIGSdb](https://bigsdb.readthedocs.io/) to call matching alleles.

        Routes to the locus, scheme, or whole-database sequence endpoint depending on whether
        `locus` or `scheme_id` is specified.

        Args:
            database: BIGSdb seqdef database slug (`bytes`).
            seqs: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            locus: Single locus name (`bytes`) restricting the search (mutually exclusive with
                `scheme_id`).
            scheme_id: Scheme ID restricting the search (mutually exclusive with `locus`).
            details: If `True`, request alignment coordinates, strand, and contig metadata.
            partial_matches: If `True` with `scheme_id`, include nearest partial allele matches.

        Returns:
            [`AlleleHits`][baclib.client.bigsdb.AlleleHits] batch.

        Raises:
            TypeError: If `database` or `locus` is not `bytes`, or `seqs` is not `Seqs`.
            ValueError: If both `locus` and `scheme_id` are specified simultaneously.
        """
        if not isinstance(seqs, Seqs):
            raise TypeError(f"query_sequence expects a Seqs batch, got {type(seqs).__name__}.")
        if locus is not None and scheme_id is not None:
            raise ValueError("Specify at most one of locus or scheme_id in BIGSdbClient.query_sequence().")
        db_q = self._quote_bytes(database, "database")
        default_loc_b = b""
        if locus is not None:
            loc_q = self._quote_bytes(locus, "locus")
            default_loc_b = bytes(locus).strip()
            endpoint = f"db/{db_q}/loci/{loc_q}/sequence"
        elif scheme_id is not None:
            endpoint = f"db/{db_q}/schemes/{int(scheme_id)}/sequence"
        else:
            endpoint = f"db/{db_q}/sequence"
        if len(seqs) == 0:
            return AlleleHits.empty()

        body: dict[str, Any] = {"sequence": FastaWriter.to_bytes(seqs).decode("ascii"), "details": bool(details)}
        if scheme_id is not None:
            body["partial_matches"] = bool(partial_matches)
        return AlleleHits.from_query_payload(self.post_json(endpoint, json=body), default_locus=default_loc_b)

    @staticmethod
    def _parse_designation_response(res: Any) -> tuple[bytes, dict[bytes, bytes]]:
        """Extract resolved `(profile_id, scheme_fields)` from a BIGSdb `/designations` JSON payload."""
        fields: dict[bytes, bytes] = {}
        pk_key = b""
        pid = b""
        if isinstance(res, Mapping):
            if isinstance(fields_obj := res.get("fields"), Mapping):
                for fk, fv in fields_obj.items():
                    if fv is not None and (k_b := Client.clean_bytes(fk)):
                        v_raw = fv[0] if isinstance(fv, list) and fv else fv
                        fields[k_b] = Client.clean_bytes(v_raw)
            if isinstance(exact_list := res.get("exact_matches"), list) and exact_list:
                first = exact_list[0]
                if isinstance(first, Mapping):
                    for fk, fv in first.items():
                        if fk != "href" and fv is not None and (k_b := Client.clean_bytes(fk)):
                            v_raw = fv[0] if isinstance(fv, list) and fv else fv
                            v_b = Client.clean_bytes(v_raw)
                            if not pk_key and v_b:
                                pk_key, pid = k_b, v_b
                            fields.setdefault(k_b, v_b)
                elif isinstance(first, (str, bytes, int)) and not isinstance(first, bool):
                    pid = Client.clean_bytes(first)
        if not pid and fields:
            for cand_k in fields:
                if cand_k.lower() in (b"profile_id", b"st", b"rst", b"cgst", b"id"):
                    pk_key, pid = cand_k, fields[cand_k]
                    break
            if not pid:
                for cand_k in fields:
                    if cand_k.lower() not in SchemeProfiles.KNOWN_SCHEME_FIELDS:
                        pk_key, pid = cand_k, fields[cand_k]
                        break
        if pk_key:
            fields.pop(pk_key, None)
        elif pid:
            for cand_k in list(fields):
                if cand_k.lower() in (b"profile_id", b"st", b"rst", b"cgst", b"id") and fields[cand_k] == pid:
                    fields.pop(cand_k, None)
                    break
        return pid, fields

    def query_profiles(
        self,
        database: bytes,
        scheme_id: int,
        profiles: SchemeProfiles,
    ) -> SchemeProfiles:
        """Resolve [BIGSdb](https://bigsdb.readthedocs.io/) primary keys and scheme fields for every row in `profiles`.

        Concurrently posts each row's non-empty allele designations to
        `POST db/{database}/schemes/{scheme_id}/designations` and returns a new
        [`SchemeProfiles`][baclib.client.bigsdb.SchemeProfiles] aligned 1-to-1 with `profiles`
        (preserving `profiles.alleles` and `profiles.loci`).

        Args:
            database: BIGSdb seqdef database slug (`bytes`).
            scheme_id: Scheme identifier.
            profiles: Input [`SchemeProfiles`][baclib.client.bigsdb.SchemeProfiles] matrix whose
                `alleles` and `loci` define per-row allele designations.

        Returns:
            [`SchemeProfiles`][baclib.client.bigsdb.SchemeProfiles] batch with resolved
            `profile_ids`, `field_keys`, and `field_values` aligned 1-to-1 with `profiles`.

        Raises:
            TypeError: If `database` is not `bytes` or `profiles` is not `SchemeProfiles`.
        """
        db_q = self._quote_bytes(database, "database")
        if not isinstance(profiles, SchemeProfiles):
            raise TypeError(f"query_profiles expects a SchemeProfiles batch, got {type(profiles).__name__}.")
        n_rows = len(profiles)
        if n_rows == 0:
            return SchemeProfiles(
                profile_ids=Types.EMPTY_BYTES,
                alleles=profiles.alleles,
                field_values=np.empty((0, 0), dtype="|S1"),
                loci=profiles.loci,
                field_keys=Types.EMPTY_BYTES,
            )

        loci_strs = [bytes(loc).decode("utf-8") for loc in profiles.loci]
        endpoint = f"db/{db_q}/schemes/{int(scheme_id)}/designations"

        async def _query_row(row_idx: int) -> tuple[bytes, dict[bytes, bytes]]:
            desig: dict[str, list[dict[str, str]]] = {}
            row_alleles = profiles.alleles[row_idx]
            for col_j, loc_s in enumerate(loci_strs):
                if loc_s and (val_b := bytes(row_alleles[col_j]).strip()):
                    desig[loc_s] = [{"allele": val_b.decode("utf-8")}]
            if not desig:
                return b"", {}
            res = await self.apost_json(endpoint, json={"designations": desig}, allow_404=True)
            return self._parse_designation_response(res)

        parsed = self.map_concurrent(_query_row, range(n_rows))
        all_fkeys = list(dict.fromkeys(k for _, row_f in parsed for k in row_f))
        pid_arr = SchemeProfiles._to_1d_bytes_array([pid for pid, _ in parsed])
        fk_arr = SchemeProfiles._to_1d_bytes_array(all_fkeys)
        if all_fkeys:
            fv_raw = np.array([[row_f.get(k, b"") for k in all_fkeys] for _, row_f in parsed], dtype="S").reshape(
                n_rows, len(all_fkeys)
            )
            fv_arr = fv_raw if fv_raw.dtype.itemsize > 0 else fv_raw.astype("|S1")
        else:
            fv_arr = np.empty((n_rows, 0), dtype="|S1")
        return SchemeProfiles(
            profile_ids=pid_arr,
            alleles=profiles.alleles,
            field_values=fv_arr,
            loci=profiles.loci,
            field_keys=fk_arr,
        )
