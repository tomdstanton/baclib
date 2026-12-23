r"""Binary-first BIGSdb REST API client (PubMLST & Institut Pasteur) and SoA typing models.

Queries BIGSdb-powered sequence-definition (`seqdef`) and isolate databases, including
PubMLST (`https://rest.pubmlst.org`) and Institut Pasteur (`https://bigsdb.pasteur.fr/api`),
for database catalogs ([`BigsdbDatabases`][baclib.client.bigsdb.BigsdbDatabases]), MLST/cgMLST/rMLST
typing schemes ([`BigsdbSchemes`][baclib.client.bigsdb.BigsdbSchemes]), locus definitions
([`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci]), streaming and batched allele FASTA files
([`Seqs`][baclib.seq.models.Seqs]), 2D allelic profile matrices
([`SchemeProfiles`][baclib.client.bigsdb.SchemeProfiles]), isolate provenance and genome
contigs ([`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates]), and server-side sequence
or allele-designation typing ([`AlleleHits`][baclib.client.bigsdb.AlleleHits]).

No API key is required for public BIGSdb REST endpoints. [`BIGSdbClient`][baclib.client.bigsdb.BIGSdbClient]
applies conservative default pacing (`polite_delay=0.34` s, `max_concurrency=4`).

Examples:
    Parse a BIGSdb allelic profile TSV and sequence-query hit payload offline:

    ```python
    from baclib.client.bigsdb import AlleleHits, SchemeProfiles

    tsv = b"ST\tadk\tfumC\tgyrB\tclonal_complex\n1\t10\t11\t4\tST10 Cplx\n"
    profiles = SchemeProfiles.from_tsv_bytes(tsv)
    assert len(profiles) == 1
    assert profiles[0].profile_id == b"1"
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

    Query PubMLST typing schemes, loci, and allele profiles over the network:

    <!-- live-network -->
    ```python
    from baclib.client.bigsdb import BIGSdbClient

    with BIGSdbClient.pubmlst() as client:
        schemes = client.list_schemes("pubmlst_rmlst_seqdef")
        loci = client.list_loci("pubmlst_rmlst_seqdef", scheme_id=1, page_size=10)
        assert len(schemes) >= 1
        assert len(loci) >= 1
    ```
"""

import urllib.parse
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, ClassVar, Self

import numpy as np

from baclib.client.base import Client
from baclib.hashing import KeyedBase
from baclib.interval import Interval, Intervals, LocusBase, Strand
from baclib.io.fasta import FastaReader, FastaWriter
from baclib.seq.models import Seq, Seqs
from baclib.struct import Batch, Column, View
from baclib.types import Types


class BigsdbDatabase(View["BigsdbDatabases"]):
    """Zero-copy scalar cursor for a BIGSdb database in [`BigsdbDatabases`][baclib.client.bigsdb.BigsdbDatabases].

    Attributes:
        name: BIGSdb database configuration slug (e.g. `b"pubmlst_rmlst_seqdef"`).
        description: Human-readable database description bytes.
        db_type: Inferred or explicit database type (`b"seqdef"`, `b"isolates"`, or `b""`).
        href: Canonical REST URI bytes for the database resource.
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
    """Contiguous Structure-of-Arrays (SoA) batch of BIGSdb database configurations.

    Attributes:
        names: 1D fixed-width byte array of database configuration slugs.
        descriptions: 1D fixed-width byte array of database descriptions.
        db_types: 1D fixed-width byte array of database roles (`b"seqdef"`, `b"isolates"`).
        hrefs: 1D fixed-width byte array of REST endpoint URIs.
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
        if explicit := Client._clean_bytes(item.get("db_type") or item.get("type")):
            return explicit
        low_name, low_desc = name_b.lower(), desc_b.lower()
        if low_name.endswith(b"_seqdef") or b"seqdef" in low_name or b"sequence definition" in low_desc:
            return b"seqdef"
        if low_name.endswith(b"_isolates") or b"isolate" in low_name or b"isolate" in low_desc:
            return b"isolates"
        return b""

    @classmethod
    def from_raw_dicts(cls, items: Iterable[Mapping[str, Any]]) -> Self:
        """Pack flat or resource-grouped BIGSdb `/db` JSON dictionaries into `BigsdbDatabases`.

        Flattens nested `"databases"` lists returned by organism-grouped endpoints and infers
        `db_types` (`b"seqdef"` / `b"isolates"`) when omitted by the server.

        Args:
            items: Iterable of JSON mappings representing resource groups or database entries.

        Returns:
            Contiguous [`BigsdbDatabases`][baclib.client.bigsdb.BigsdbDatabases] batch.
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
            href_b = Client._clean_bytes(db_obj.get("href") or db_obj.get("database"))
            if not (
                name_b := Client._clean_bytes(db_obj.get("name")) or cls._trailing_uri_token(href_b).encode("utf-8")
            ):
                continue
            desc_b = Client._clean_bytes(db_obj.get("description"))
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

    @classmethod
    def from_raw_payload(cls, payload: Any) -> Self:
        """Parse a raw `/db` JSON response object or list into `BigsdbDatabases`.

        Args:
            payload: Raw JSON payload returned by `GET /db`.

        Returns:
            Contiguous [`BigsdbDatabases`][baclib.client.bigsdb.BigsdbDatabases] batch.
        """
        return cls.from_raw_dicts(cls._extract_payload_items(payload, "databases"))


class BigsdbScheme(View["BigsdbSchemes"]):
    """Zero-copy scalar cursor for a typing scheme in [`BigsdbSchemes`][baclib.client.bigsdb.BigsdbSchemes].

    Attributes:
        scheme_id: Non-negative BIGSdb scheme numeric identifier.
        description: Scheme title bytes (e.g. `b"MLST"`, `b"rMLST"`, `b"cgMLST"`).
        locus_count: Number of loci belonging to the scheme.
        profile_count: Number of curated allelic profiles (STs) in the scheme.
        has_primary_key: Whether the scheme defines a primary key field such as `ST`.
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
    """Contiguous Structure-of-Arrays (SoA) batch of BIGSdb sequence-typing schemes.

    Attributes:
        scheme_ids: 1D `int32` array of scheme numeric IDs.
        descriptions: 1D fixed-width byte array of scheme descriptions.
        locus_counts: 1D `int32` array of locus counts per scheme.
        profile_counts: 1D `int32` array of defined profile counts per scheme.
        has_primary_key: 1D boolean array flagging schemes with primary keys.
    """

    scheme_ids: Types.Int32Array
    descriptions: Types.BytesArray
    locus_counts: Types.Int32Array
    profile_counts: Types.Int32Array
    has_primary_key: Types.BoolArray

    @staticmethod
    def _parse_int(val: Any, default: int = 0) -> int:
        if val is None or isinstance(val, bool):
            return default
        if isinstance(val, int):
            return val
        return int(s) if (s := str(val).strip()).lstrip("-").isdigit() else default

    @classmethod
    def from_raw_dicts(cls, items: Iterable[Mapping[str, Any]]) -> Self:
        """Pack BIGSdb `/schemes` JSON dictionaries into a `BigsdbSchemes` SoA batch.

        Args:
            items: Iterable of JSON mappings from `/db/{database}/schemes`.

        Returns:
            Contiguous [`BigsdbSchemes`][baclib.client.bigsdb.BigsdbSchemes] batch.
        """
        sid_list: list[int] = []
        desc_list: list[bytes] = []
        lcnt_list: list[int] = []
        pcnt_list: list[int] = []
        pk_list: list[bool] = []

        for item in items:
            if not isinstance(item, Mapping):
                continue
            sid = cls._parse_int(item.get("id") if item.get("id") is not None else item.get("scheme_id"), -1)
            if (
                sid < 0
                and (tail := BigsdbDatabases._trailing_uri_token(item.get("scheme") or item.get("href"))).isdigit()
            ):
                sid = int(tail)
            if sid < 0:
                continue

            desc_b = Client._clean_bytes(item.get("description") or item.get("name"))
            if (lc_raw := item.get("locus_count")) is not None:
                lcnt = max(0, cls._parse_int(lc_raw, 0))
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
            pcnt_list.append(max(0, cls._parse_int(pc_raw, 0)))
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

    @classmethod
    def from_raw_payload(cls, payload: Any) -> Self:
        """Parse a raw BIGSdb `/schemes` JSON response into `BigsdbSchemes`.

        Args:
            payload: Raw JSON object or list returned by `/db/{database}/schemes`.

        Returns:
            Contiguous [`BigsdbSchemes`][baclib.client.bigsdb.BigsdbSchemes] batch.
        """
        return cls.from_raw_dicts(BigsdbDatabases._extract_payload_items(payload, "schemes"))


class BigsdbLocus(View["BigsdbLoci"]):
    """Zero-copy scalar cursor for a locus definition in [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci].

    Attributes:
        id: Locus name bytes (e.g. `b"adk"`, `b"BACT000001"`).
        data_type: Sequence alphabet label bytes (`b"DNA"` or `b"peptide"`).
        allele_count: Number of defined alleles for this locus (`0` if summary-only).
        length: Expected allele length in residues/bp (`0` if variable or unreported).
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
    """Contiguous Structure-of-Arrays (SoA) batch of BIGSdb locus metadata records.

    Attributes:
        ids: 1D fixed-width byte array of locus identifiers.
        data_types: 1D fixed-width byte array of sequence types (`b"DNA"` / `b"peptide"`).
        allele_counts: 1D `int32` array of allele counts per locus.
        lengths: 1D `int32` array of expected sequence lengths.
        length_varies: 1D boolean array indicating variable-length loci.
    """

    ids: Types.BytesArray
    data_types: Types.BytesArray
    allele_counts: Types.Int32Array
    lengths: Types.Int32Array
    length_varies: Types.BoolArray

    @classmethod
    def from_raw_items(cls, items: Iterable[Any]) -> Self:
        """Pack BIGSdb locus dictionaries or locus URI strings into `BigsdbLoci`.

        Args:
            items: Iterable of locus JSON mappings or trailing-token locus URI strings.

        Returns:
            Contiguous [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci] batch.
        """
        rows: list[tuple[bytes, bytes, int, int, bool]] = []
        for item in items:
            if isinstance(item, (str, bytes)):
                if tok := BigsdbDatabases._trailing_uri_token(item):
                    rows.append((tok.encode("utf-8"), b"DNA", 0, 0, False))
                continue
            if not isinstance(item, Mapping):
                continue
            loc_id = Client._clean_bytes(item.get("id") or item.get("name")) or (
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
                    Client._clean_bytes(item.get("data_type")) or b"DNA",
                    max(0, BigsdbSchemes._parse_int(ac_raw, 0)),
                    max(0, BigsdbSchemes._parse_int(item.get("length"), 0)),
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

    @classmethod
    def from_raw_payload(cls, payload: Any) -> Self:
        """Parse a BIGSdb `/loci` or `/schemes/{id}/loci` JSON payload into `BigsdbLoci`.

        Args:
            payload: Raw JSON response returned by a BIGSdb loci endpoint.

        Returns:
            Contiguous [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci] batch.
        """
        return cls.from_raw_items(BigsdbDatabases._extract_payload_items(payload, "loci"))


class SchemeProfile(View["SchemeProfiles"]):
    """Zero-copy scalar cursor for a single allelic profile row in [`SchemeProfiles`][baclib.client.bigsdb.SchemeProfiles].

    Attributes:
        profile_id: Primary profile identifier bytes (e.g. sequence type `b"131"`).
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
        """Zero-copy 1D `(L,)` `bytes` slice of allele designations aligned with `self.loci`."""
        return self._batch.alleles[self._index]

    @property
    def field_values(self) -> Types.BytesArray:
        """Zero-copy 1D `(F,)` `bytes` slice of scheme metadata values aligned with `self.field_keys`."""
        return self._batch.field_values[self._index]

    @property
    def loci(self) -> Types.BytesArray:
        """Shared 1D `(L,)` `bytes` array of scheme locus names."""
        return self._batch.loci

    @property
    def field_keys(self) -> Types.BytesArray:
        """Shared 1D `(F,)` `bytes` array of scheme metadata field names."""
        return self._batch.field_keys


class SchemeProfiles(Batch[SchemeProfile]):
    """Columnar SoA allelic profile matrix `(N, L)` with shared `loci` and `field_keys` headers.

    Stores `N` sequence types across `L` typing loci and `F` associated scheme metadata fields
    (such as `clonal_complex` or `lineage`).

    Attributes:
        KNOWN_SCHEME_FIELDS: Lowercase column header names automatically classified as scheme
            metadata fields rather than loci when `loci` is not passed explicitly to
            [`from_tsv_bytes`][baclib.client.bigsdb.SchemeProfiles.from_tsv_bytes].
        profile_ids: 1D fixed-width byte array of profile primary keys `(N,)`.
        alleles: 2D fixed-width byte array `(N, L)` of allele designations aligned to `loci`.
        field_values: 2D fixed-width byte array `(N, F)` of scheme metadata values aligned to
            `field_keys`.
        loci: Shared 1D fixed-width byte array `(L,)` of locus names.
        field_keys: Shared 1D fixed-width byte array `(F,)` of metadata column names.
    """

    _shared_fields: ClassVar[tuple[str, ...]] = ("loci", "field_keys")
    KNOWN_SCHEME_FIELDS: ClassVar[frozenset[bytes]] = frozenset(
        b"clonal_complex cc lineage sublineage clonal_group cg complex species clade mlst_clade group ebg serogroup serovar comments".split()
    )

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
            return np.empty(0, dtype="S1")
        return np.array(b_list, dtype=f"|S{max(max(len(x) for x in b_list), 1)}")

    @classmethod
    def from_tsv_bytes(cls, raw: bytes, *, loci: Sequence[bytes | str] | Types.BytesArray | None = None) -> Self:
        """Parse a BIGSdb `/schemes/{id}/profiles_csv` tab-delimited buffer into `SchemeProfiles`.

        Treats column 0 as `profile_ids` and partitions remaining columns into `loci` versus
        `field_keys` using `loci` when supplied, or `KNOWN_SCHEME_FIELDS` otherwise.

        Args:
            raw: Raw tab-delimited profile table bytes (`#` comment lines and blank lines are
                ignored).
            loci: Optional explicit set/sequence of locus names used to separate allele columns
                from scheme metadata columns.

        Returns:
            Contiguous [`SchemeProfiles`][baclib.client.bigsdb.SchemeProfiles] batch.
        """
        if not raw:
            if loci is None:
                return cls.empty()
            loc_arr = cls._to_1d_bytes_array(loci)
            return cls(
                np.empty(0, dtype="S1"),
                np.empty((0, len(loc_arr)), dtype="S1"),
                np.empty((0, 0), dtype="S1"),
                loc_arr,
                np.empty(0, dtype="S1"),
            )

        lines = [ln.rstrip(b"\r") for ln in raw.splitlines() if ln.strip() and not ln.lstrip().startswith(b"#")]
        if not lines or not (headers := [h.strip() for h in lines[0].split(b"\t")]):
            return cls.empty()

        explicit_loci: set[bytes] | None = None
        if loci is not None:
            raw_loci = loci.tolist() if isinstance(loci, np.ndarray) else loci
            explicit_loci = {
                tok for x in raw_loci if (tok := (x.encode("utf-8") if isinstance(x, str) else bytes(x)).strip())
            }

        locus_cols: list[int] = []
        locus_names: list[bytes] = []
        field_cols: list[int] = []
        field_names: list[bytes] = []
        for col_idx in range(1, len(headers)):
            if not (col_name := headers[col_idx]):
                continue
            is_loc = (
                (col_name in explicit_loci)
                if explicit_loci is not None
                else (col_name.lower() not in cls.KNOWN_SCHEME_FIELDS)
            )
            if is_loc:
                locus_cols.append(col_idx)
                locus_names.append(col_name)
            else:
                field_cols.append(col_idx)
                field_names.append(col_name)

        loci_arr, fields_arr = cls._to_1d_bytes_array(locus_names), cls._to_1d_bytes_array(field_names)
        n_l, n_f = len(locus_cols), len(field_cols)
        pid_list: list[bytes] = []
        allele_rows: list[list[bytes]] = []
        field_rows: list[list[bytes]] = []

        for line in lines[1:]:
            parts = line.split(b"\t")
            n_parts = len(parts)
            if n_parts == 0 or not (pid := parts[0].strip()):
                continue
            pid_list.append(pid)
            allele_rows.append([parts[c].strip() if c < n_parts else b"" for c in locus_cols])
            field_rows.append([parts[c].strip() if c < n_parts else b"" for c in field_cols])

        n_rows = len(pid_list)
        if n_rows == 0:
            return cls(
                np.empty(0, dtype="S1"),
                np.empty((0, n_l), dtype="S1"),
                np.empty((0, n_f), dtype="S1"),
                loci_arr,
                fields_arr,
            )

        alleles_arr = (
            np.array(allele_rows, dtype="S").reshape(n_rows, n_l) if n_l > 0 else np.empty((n_rows, 0), dtype="S1")
        )
        fvals_arr = (
            np.array(field_rows, dtype="S").reshape(n_rows, n_f) if n_f > 0 else np.empty((n_rows, 0), dtype="S1")
        )
        return cls(
            profile_ids=cls._to_1d_bytes_array(pid_list),
            alleles=alleles_arr if alleles_arr.dtype.itemsize > 0 else alleles_arr.astype("|S1"),
            field_values=fvals_arr if fvals_arr.dtype.itemsize > 0 else fvals_arr.astype("|S1"),
            loci=loci_arr,
            field_keys=fields_arr,
        )


class BigsdbIsolate(View["BigsdbIsolates"]):
    """Zero-copy scalar cursor for an isolate record in [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates].

    Attributes:
        isolate_id: Non-negative BIGSdb isolate numeric identifier.
        name: Isolate or strain designation bytes.
        provenance_code: Region, continent, or provenance code bytes.
        country: Country label bytes reported in isolate provenance.
        year: Collection year integer (`0` if unrecorded).
        contig_count: Number of contigs in the isolate's `sequence_bin`.
        total_length: Total assembly length in base pairs (`0` if absent).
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
    """Contiguous Structure-of-Arrays (SoA) batch of BIGSdb isolate provenance and assembly stats.

    Attributes:
        isolate_ids: 1D `int32` array of BIGSdb isolate IDs.
        names: 1D fixed-width byte array of isolate names.
        provenance_codes: 1D fixed-width byte array of geographic/provenance codes.
        countries: 1D fixed-width byte array of country labels.
        years: 1D `int32` array of sampling years.
        contig_counts: 1D `int32` array of assembled contig counts.
        total_lengths: 1D `int64` array of total assembly lengths in base pairs.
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
        """Pack BIGSdb isolate dictionaries or isolate URI strings into `BigsdbIsolates`.

        Args:
            items: Iterable of isolate JSON objects or trailing-ID isolate URI strings.

        Returns:
            Contiguous [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates] batch.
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
            iso_id = BigsdbSchemes._parse_int(raw_id, -1)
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
            nm = Client._clean_bytes(prov.get("isolate") or prov.get("strain") or prov.get("name") or item.get("name"))
            pc = Client._clean_bytes(
                prov.get("provenance_code")
                or prov.get("region")
                or prov.get("continent")
                or item.get("provenance_code")
            )
            ct = Client._clean_bytes(prov.get("country") or item.get("country"))
            yr = max(0, BigsdbSchemes._parse_int(prov.get("year") or item.get("year"), 0))
            rows.append(
                (
                    iso_id,
                    nm,
                    pc,
                    ct,
                    yr,
                    max(0, BigsdbSchemes._parse_int(ccnt_raw, 0)),
                    max(0, BigsdbSchemes._parse_int(tlen_raw, 0)),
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

    @classmethod
    def from_raw_payload(cls, payload: Any) -> Self:
        """Parse a BIGSdb `/isolates` or `/isolates/search` JSON payload into `BigsdbIsolates`.

        Args:
            payload: Raw JSON response from an isolate listing or search endpoint.

        Returns:
            Contiguous [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates] batch.
        """
        return cls.from_raw_items(BigsdbDatabases._extract_payload_items(payload, "isolates"))


class AlleleHit(View["AlleleHits"]):
    """Zero-copy scalar cursor for an allele match in [`AlleleHits`][baclib.client.bigsdb.AlleleHits].

    Attributes:
        locus: Matched locus identifier bytes.
        allele_id: Matched allele designation bytes (e.g. `b"10"`).
        identity: Percent sequence identity reported by BIGSdb (`100.0` for exact matches).
        alignment_length: Aligned length in base pairs/residues.
        contig: Query contig identifier bytes where the match occurred.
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
        """Zero-copy 0-based half-open [`Interval`][baclib.interval.Interval] view on the query contig."""
        return self._batch.intervals[self._index]


class AlleleHits(Batch[AlleleHit], LocusBase):
    """Contiguous Structure-of-Arrays (SoA) batch of BIGSdb allele sequence-match calls.

    Attributes:
        loci: 1D fixed-width byte array of matched locus names.
        allele_ids: 1D fixed-width byte array of called allele designations.
        identities: 1D `float32` array of percent identities.
        alignment_lengths: 1D `int32` array of aligned lengths.
        contigs: 1D fixed-width byte array of query contig names.
        intervals: 0-based half-open [`Intervals`][baclib.interval.Intervals] batch on the query
            sequence.
    """

    _score_field: ClassVar[str | None] = "identities"
    loci: Types.BytesArray
    allele_ids: Types.BytesArray
    identities: Types.Float32Array
    alignment_lengths: Types.Int32Array
    contigs: Types.BytesArray
    intervals: Intervals

    @staticmethod
    def _parse_strand(raw_orient: Any) -> Strand:
        match str(raw_orient or "").strip().lower():
            case "forward" | "fwd" | "+" | "1" | "sense":
                return Strand.FORWARD
            case "reverse" | "rev" | "-" | "-1" | "antisense":
                return Strand.REVERSE
            case _:
                return Strand.UNSTRANDED

    @classmethod
    def _parse_single_hit(
        cls, hit: Any, *, default_locus: bytes, default_identity: float
    ) -> tuple[bytes, bytes, float, int, bytes, int, int, Strand] | None:
        if isinstance(hit, (str, bytes, int)) and not isinstance(hit, bool):
            aid = Client._clean_bytes(hit)
            return (
                (default_locus, aid, float(default_identity), 0, b"", 0, 0, Strand.UNSTRANDED)
                if (aid and default_locus)
                else None
            )
        if not isinstance(hit, Mapping):
            return None

        loc_b = Client._clean_bytes(hit.get("locus")) or default_locus
        aid_b = Client._clean_bytes(hit.get("allele_id") if hit.get("allele_id") is not None else hit.get("allele"))
        if not loc_b or not aid_b:
            return None

        try:
            ident = float(hit["identity"]) if hit.get("identity") is not None else float(default_identity)
        except ValueError, TypeError:
            ident = float(default_identity)

        aln_raw = (
            hit.get("alignment")
            if hit.get("alignment") is not None
            else (hit.get("alignment_length") if hit.get("alignment_length") is not None else hit.get("length"))
        )
        aln_len = max(0, BigsdbSchemes._parse_int(aln_raw, 0))
        contig_b = Client._clean_bytes(hit.get("contig"))
        strand = cls._parse_strand(hit.get("orientation") or hit.get("strand"))

        raw_s = hit.get("start") if hit.get("start") is not None else hit.get("query_start")
        raw_e = hit.get("end") if hit.get("end") is not None else hit.get("query_end")
        if raw_s is not None and raw_e is not None:
            s_i, e_i = BigsdbSchemes._parse_int(raw_s, 0), BigsdbSchemes._parse_int(raw_e, 0)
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
        """Parse BIGSdb `exact_matches`, `best_match`, and `partial_matches` JSON into `AlleleHits`.

        Deduplicates calls by `(locus, allele_id, start, end)` and converts 1-based inclusive
        BIGSdb query coordinates into 0-based half-open [`Intervals`][baclib.interval.Intervals].

        Args:
            payload: Parsed JSON dictionary returned by a BIGSdb `/sequence` query endpoint.
            default_locus: Fallback locus name bytes used for single-locus query responses that
                omit a per-hit `"locus"` field.

        Returns:
            Contiguous [`AlleleHits`][baclib.client.bigsdb.AlleleHits] batch.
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
                    lb = Client._clean_bytes(loc_k) or default_locus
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
    """Binary-first REST client for BIGSdb sequence-definition and isolate databases.

    Supports both PubMLST ([`pubmlst`][baclib.client.bigsdb.BIGSdbClient.pubmlst]) and
    Institut Pasteur ([`pasteur`][baclib.client.bigsdb.BIGSdbClient.pasteur]) instances as well
    as custom self-hosted BIGSdb servers.

    Attributes:
        PUBMLST_URL: Default PubMLST REST API root URL (`https://rest.pubmlst.org`).
        PASTEUR_URL: Default Institut Pasteur BIGSdb REST API root URL
            (`https://bigsdb.pasteur.fr/api`).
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

    def __init__(
        self,
        base_url: str | bytes = DEFAULT_BASE_URL,
        *,
        timeout: float = 30.0,
        max_concurrency: int = 4,
        polite_delay: float = 0.34,
        recorder: Any | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            base_url=base_url,
            user_agent="baclib-bigsdb-client/0.1",
            timeout=timeout,
            max_concurrency=max_concurrency,
            polite_delay=polite_delay,
            recorder=recorder,
            headers={"Accept": "application/json"},
            **kwargs,
        )

    @classmethod
    def pubmlst(cls, **kwargs: Any) -> Self:
        """Construct a `BIGSdbClient` targeting PubMLST (`https://rest.pubmlst.org`).

        Args:
            **kwargs: Optional client parameters forwarded to `BIGSdbClient.__init__`
                (`timeout`, `max_concurrency`, `polite_delay`, `recorder`).

        Returns:
            Configured [`BIGSdbClient`][baclib.client.bigsdb.BIGSdbClient] for PubMLST.
        """
        return cls(base_url=cls.PUBMLST_URL, **kwargs)

    @classmethod
    def pasteur(cls, **kwargs: Any) -> Self:
        """Construct a `BIGSdbClient` targeting Institut Pasteur (`https://bigsdb.pasteur.fr/api`).

        Args:
            **kwargs: Optional client parameters forwarded to `BIGSdbClient.__init__`.

        Returns:
            Configured [`BIGSdbClient`][baclib.client.bigsdb.BIGSdbClient] for Institut Pasteur.
        """
        return cls(base_url=cls.PASTEUR_URL, **kwargs)

    def _quote_token(self, token: bytes | str, label: str) -> str:
        if not (clean := self._to_str(token).strip()):
            raise ValueError(f"BIGSdb {label} must not be empty.")
        return urllib.parse.quote(clean, safe="")

    @staticmethod
    def _paging_params(
        *,
        page: int | None = None,
        page_size: int | None = None,
        return_all: bool = False,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, str] | None:
        p: dict[str, str] = {}
        if extra:
            for k, v in extra.items():
                if v is not None:
                    p[str(k)] = ("1" if v else "0") if isinstance(v, bool) else str(v)
        if page is not None:
            p["page"] = str(int(page))
        if page_size is not None:
            p["page_size"] = str(int(page_size))
        if return_all:
            p["return_all"] = "1"
        return p or None

    def _stream_fasta(
        self, endpoint: str, *, params: dict[str, str] | None = None, truncate_id: bool = True, uppercase: bool = True
    ) -> FastaReader:
        stream = self.stream_reader("GET", endpoint, params=params, headers={"Accept": "text/plain"}, decompress=True)
        return FastaReader(stream, truncate_id=truncate_id, uppercase=uppercase)

    def _fetch_fasta_batch(
        self,
        items: Sequence[tuple[str, str]],
        *,
        label: str,
        params: dict[str, str] | None = None,
        allow_missing: bool = False,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        if not items:
            return Seqs.empty()
        hdrs = {"Accept": "text/plain"}
        blobs = (
            [self.get_bytes(items[0][1], params=params, headers=hdrs, allow_404=True, decompress=True)]
            if len(items) == 1
            else self.map_concurrent(
                lambda pair: self.get_bytes(pair[1], params=params, headers=hdrs, allow_404=True, decompress=True),
                items,
            )
        )
        missing = [tok for (tok, _), raw in zip(items, blobs, strict=True) if not raw.strip()]
        self._check_missing(missing, label=label, allow_missing=allow_missing)
        joined = b"\n".join(raw for raw in blobs if raw.strip())
        return FastaReader.parse_bytes(joined, truncate_id=truncate_id, uppercase=uppercase) if joined else Seqs.empty()

    # Databases & Schemes ----------------------------------------------------------------------------------------------
    def list_databases(self) -> BigsdbDatabases:
        """List all BIGSdb databases hosted on this server as `BigsdbDatabases`.

        Returns:
            Contiguous [`BigsdbDatabases`][baclib.client.bigsdb.BigsdbDatabases] batch.
        """
        return BigsdbDatabases.from_raw_payload(self.get_json("db"))

    def get_database_info(self, database: bytes | str) -> dict[str, Any]:
        """Fetch top-level resource URIs and summary counts for a specific database.

        Args:
            database: BIGSdb database slug (e.g. `"pubmlst_rmlst_seqdef"`).

        Returns:
            Parsed JSON dictionary from `/db/{database}`, or `{}` when non-mapping.

        Raises:
            ValueError: If `database` is empty.
        """
        res = self.get_json(f"db/{self._quote_token(database, 'database')}")
        return dict(res) if isinstance(res, Mapping) else {}

    def list_schemes(self, database: bytes | str, *, with_pk: bool = False) -> BigsdbSchemes:
        """List typing schemes defined in `database` as `BigsdbSchemes`.

        Args:
            database: BIGSdb database slug.
            with_pk: If `True`, request only schemes that define a primary key (`with_pk=1`).

        Returns:
            Contiguous [`BigsdbSchemes`][baclib.client.bigsdb.BigsdbSchemes] batch.
        """
        params = {"with_pk": "1"} if with_pk else None
        return BigsdbSchemes.from_raw_payload(
            self.get_json(f"db/{self._quote_token(database, 'database')}/schemes", params=params)
        )

    def list_loci(
        self,
        database: bytes | str,
        *,
        scheme_id: int | None = None,
        page: int | None = None,
        page_size: int | None = None,
        return_all: bool = False,
    ) -> BigsdbLoci:
        """List loci defined in `database`, optionally restricted to `scheme_id`.

        Args:
            database: BIGSdb database slug.
            scheme_id: Optional scheme ID scoping `/db/{database}/schemes/{scheme_id}/loci`.
            page: Optional 1-based page number.
            page_size: Optional number of records per page.
            return_all: If `True`, pass `return_all=1` to bypass server-side pagination.

        Returns:
            Contiguous [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci] batch.
        """
        db_q = self._quote_token(database, "database")
        params = self._paging_params(page=page, page_size=page_size, return_all=return_all)
        endpoint = f"db/{db_q}/schemes/{int(scheme_id)}/loci" if scheme_id is not None else f"db/{db_q}/loci"
        return BigsdbLoci.from_raw_payload(self.get_json(endpoint, params=params))

    def fetch_loci(
        self,
        database: bytes | str,
        loci: Client.IdInput | Types.BytesArray,
        *,
        allow_missing: bool = False,
    ) -> BigsdbLoci:
        """Concurrently fetch detailed locus metadata for one or more locus names.

        Args:
            database: BIGSdb `seqdef` database slug.
            loci: Single locus name, sequence of locus names, or 1D `BytesArray`.
            allow_missing: If `False` (default), raise `KeyError` when any locus returns HTTP
                404; if `True`, silently skip missing loci.

        Returns:
            Contiguous [`BigsdbLoci`][baclib.client.bigsdb.BigsdbLoci] batch populated with
            per-locus `data_type`, `allele_count`, and length fields.

        Raises:
            KeyError: If any locus is missing while `allow_missing=False`.
        """
        if not (clean_loci := self._normalize_tokens(loci)):
            return BigsdbLoci.empty()
        db_q = self._quote_token(database, "database")
        payloads = self.map_concurrent(
            lambda loc: self.get_json(f"db/{db_q}/loci/{self._quote_token(loc, 'locus')}", allow_404=True),
            clean_loci,
        )
        missing = [loc for loc, p in zip(clean_loci, payloads, strict=True) if not isinstance(p, Mapping)]
        self._check_missing(missing, label="BIGSdb locus", allow_missing=allow_missing)
        return BigsdbLoci.from_raw_items(p for p in payloads if isinstance(p, Mapping))

    # Allele FASTA & Profile Matrices ----------------------------------------------------------------------------------
    def stream_locus_alleles(
        self, database: bytes | str, locus: bytes | str, *, truncate_id: bool = True, uppercase: bool = True
    ) -> FastaReader:
        """Open a streaming `FastaReader` over `/db/{database}/loci/{locus}/alleles_fasta`.

        Args:
            database: BIGSdb `seqdef` database slug.
            locus: Target locus name.
            truncate_id: If `True`, store only the first whitespace-delimited header token.
            uppercase: If `True`, normalize bases/residues to ASCII uppercase.

        Returns:
            Context-managed [`FastaReader`][baclib.io.fasta.FastaReader] streaming allele
            sequences directly from the HTTP socket.
        """
        ep = f"db/{self._quote_token(database, 'database')}/loci/{self._quote_token(locus, 'locus')}/alleles_fasta"
        return self._stream_fasta(ep, truncate_id=truncate_id, uppercase=uppercase)

    def fetch_locus_alleles(
        self,
        database: bytes | str,
        loci: Client.IdInput | Types.BytesArray,
        *,
        allow_missing: bool = False,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        """Download allele sequences for one or more loci into a contiguous `Seqs` batch.

        Args:
            database: BIGSdb `seqdef` database slug.
            loci: Single locus name (e.g. `"BACT000001"` or `"adk"`), sequence of locus names,
                or 1D `BytesArray`.
            allow_missing: If `False` (default), raise `KeyError` when any locus yields no
                FASTA payload; if `True`, silently skip missing loci.
            truncate_id: If `True`, truncate FASTA IDs at the first whitespace character.
            uppercase: If `True`, uppercase sequence bytes.

        Returns:
            Contiguous [`Seqs`][baclib.seq.models.Seqs] batch of allele sequences.

        Raises:
            KeyError: If any locus is missing while `allow_missing=False`.
        """
        if not (clean_loci := self._normalize_tokens(loci)):
            return Seqs.empty()
        db_q = self._quote_token(database, "database")
        items = [(loc, f"db/{db_q}/loci/{self._quote_token(loc, 'locus')}/alleles_fasta") for loc in clean_loci]
        return self._fetch_fasta_batch(
            items,
            label="BIGSdb locus alleles",
            allow_missing=allow_missing,
            truncate_id=truncate_id,
            uppercase=uppercase,
        )

    def fetch_scheme_alleles(
        self, database: bytes | str, scheme_id: int, *, truncate_id: bool = True, uppercase: bool = True
    ) -> dict[bytes, Seqs]:
        """Concurrently download FASTA alleles for every locus in `scheme_id`.

        Args:
            database: BIGSdb `seqdef` database slug.
            scheme_id: Integer scheme identifier.
            truncate_id: If `True`, truncate FASTA IDs at whitespace.
            uppercase: If `True`, uppercase sequence bytes.

        Returns:
            Dictionary mapping each locus name `bytes` to its parsed
            [`Seqs`][baclib.seq.models.Seqs] batch.
        """
        loci_names = [bytes(loc) for loc in self.list_loci(database, scheme_id=int(scheme_id)).ids]
        if not loci_names:
            return {}
        db_q = self._quote_token(database, "database")

        def _fetch_raw(loc_b: bytes) -> tuple[bytes, bytes]:
            ep = f"db/{db_q}/loci/{self._quote_token(loc_b, 'locus')}/alleles_fasta"
            return loc_b, self.get_bytes(ep, headers={"Accept": "text/plain"}, allow_404=True, decompress=True)

        pairs = self.map_concurrent(_fetch_raw, loci_names)
        return {
            loc_b: FastaReader.parse_bytes(raw_fa, truncate_id=truncate_id, uppercase=uppercase)
            for loc_b, raw_fa in pairs
        }

    def fetch_scheme_profiles(
        self,
        database: bytes | str,
        scheme_id: int,
        *,
        loci: Sequence[bytes | str] | Types.BytesArray | None = None,
        **filters: Any,
    ) -> SchemeProfiles:
        """Download `/schemes/{scheme_id}/profiles_csv` into a columnar `SchemeProfiles` batch.

        Args:
            database: BIGSdb `seqdef` database slug.
            scheme_id: Integer scheme identifier.
            loci: Optional explicit locus names used to distinguish allele columns from scheme
                metadata columns.
            **filters: Additional query parameters forwarded to `profiles_csv` (e.g.
                `added_after`).

        Returns:
            Contiguous [`SchemeProfiles`][baclib.client.bigsdb.SchemeProfiles] batch.
        """
        ep = f"db/{self._quote_token(database, 'database')}/schemes/{int(scheme_id)}/profiles_csv"
        raw = self.get_bytes(
            ep,
            params=self._paging_params(extra=filters),
            headers={"Accept": "text/plain"},
            allow_404=True,
            decompress=True,
        )
        return SchemeProfiles.from_tsv_bytes(raw, loci=loci)

    # Isolates & Contig Assemblies -------------------------------------------------------------------------------------
    def list_isolates(
        self,
        database: bytes | str,
        *,
        page: int | None = None,
        page_size: int | None = None,
        return_all: bool = False,
        **filters: Any,
    ) -> BigsdbIsolates:
        """List isolate records in `database` as a `BigsdbIsolates` SoA batch.

        Args:
            database: BIGSdb `isolates` database slug.
            page: Optional 1-based page number.
            page_size: Optional number of isolates per page.
            return_all: If `True`, request all isolates in one response (`return_all=1`).
            **filters: Optional BIGSdb query filters (`added_after`, `updated_after`, etc.).

        Returns:
            Contiguous [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates] batch.
        """
        params = self._paging_params(page=page, page_size=page_size, return_all=return_all, extra=filters)
        return BigsdbIsolates.from_raw_payload(
            self.get_json(f"db/{self._quote_token(database, 'database')}/isolates", params=params)
        )

    def search_isolates(
        self,
        database: bytes | str,
        query: Mapping[str, Any],
        *,
        page: int | None = None,
        page_size: int | None = None,
        return_all: bool = False,
    ) -> BigsdbIsolates:
        """Search isolates via `POST /db/{database}/isolates/search` into `BigsdbIsolates`.

        Args:
            database: BIGSdb `isolates` database slug.
            query: BIGSdb JSON search body mapping (e.g. `{"filters": [...]}`).
            page: Optional 1-based page number.
            page_size: Optional page size limit.
            return_all: If `True`, pass `return_all=1`.

        Returns:
            Contiguous [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates] batch.
        """
        params = self._paging_params(page=page, page_size=page_size, return_all=return_all)
        res = self.post_json(
            f"db/{self._quote_token(database, 'database')}/isolates/search", params=params, json=dict(query)
        )
        return BigsdbIsolates.from_raw_payload(res)

    def fetch_isolates(
        self,
        database: bytes | str,
        isolate_ids: Client.IntIdInput | Types.Int32Array | Types.UInt32Array,
        *,
        allow_missing: bool = False,
    ) -> BigsdbIsolates:
        """Concurrently fetch provenance and assembly statistics for specific `isolate_ids`.

        Args:
            database: BIGSdb `isolates` database slug.
            isolate_ids: Single integer isolate ID, sequence of IDs, or `int32`/`uint32` array.
            allow_missing: If `False` (default), raise `KeyError` when any isolate returns HTTP
                404; if `True`, silently skip missing isolates.

        Returns:
            Contiguous [`BigsdbIsolates`][baclib.client.bigsdb.BigsdbIsolates] batch.

        Raises:
            KeyError: If any isolate is missing while `allow_missing=False`.
        """
        if not (id_list := self._normalize_int_ids(isolate_ids)):
            return BigsdbIsolates.empty()
        db_q = self._quote_token(database, "database")
        payloads = self.map_concurrent(lambda iid: self.get_json(f"db/{db_q}/isolates/{iid}", allow_404=True), id_list)
        missing = [str(iid) for iid, p in zip(id_list, payloads, strict=True) if not isinstance(p, Mapping)]
        self._check_missing(missing, label="BIGSdb isolate", allow_missing=allow_missing)
        return BigsdbIsolates.from_raw_items(p for p in payloads if isinstance(p, Mapping))

    def stream_isolate_contigs(
        self,
        database: bytes | str,
        isolate_id: int,
        *,
        header: str | None = None,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> FastaReader:
        """Open a streaming `FastaReader` over an isolate's `contigs_fasta` endpoint.

        Args:
            database: BIGSdb `isolates` database slug.
            isolate_id: Integer isolate identifier.
            header: Optional BIGSdb `header` query mode (`"original_designation"` etc.).
            truncate_id: If `True`, keep only the first whitespace-delimited FASTA header token.
            uppercase: If `True`, uppercase nucleotide bases.

        Returns:
            Context-managed [`FastaReader`][baclib.io.fasta.FastaReader] streaming assembled
            contigs.
        """
        ep = f"db/{self._quote_token(database, 'database')}/isolates/{int(isolate_id)}/contigs_fasta"
        return self._stream_fasta(
            ep, params={"header": header} if header is not None else None, truncate_id=truncate_id, uppercase=uppercase
        )

    def fetch_isolate_contigs(
        self,
        database: bytes | str,
        isolate_ids: Client.IntIdInput | Types.Int32Array | Types.UInt32Array,
        *,
        allow_missing: bool = False,
        header: str | None = None,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        """Download assembled genome contigs for one or more `isolate_ids` into `Seqs`.

        Args:
            database: BIGSdb `isolates` database slug.
            isolate_ids: Single integer isolate ID, sequence of IDs, or `int32`/`uint32` array.
            allow_missing: If `False` (default), raise `KeyError` when any isolate yields no
                FASTA contigs; if `True`, silently skip missing isolates.
            header: Optional BIGSdb FASTA header format query parameter.
            truncate_id: If `True`, truncate FASTA header IDs at whitespace.
            uppercase: If `True`, uppercase nucleotide bases.

        Returns:
            Contiguous [`Seqs`][baclib.seq.models.Seqs] batch of assembled contigs.

        Raises:
            KeyError: If any isolate is missing while `allow_missing=False`.
        """
        if not (id_list := self._normalize_int_ids(isolate_ids)):
            return Seqs.empty()
        db_q = self._quote_token(database, "database")
        items = [(str(iid), f"db/{db_q}/isolates/{iid}/contigs_fasta") for iid in id_list]
        return self._fetch_fasta_batch(
            items,
            label="BIGSdb isolate contigs",
            params={"header": header} if header is not None else None,
            allow_missing=allow_missing,
            truncate_id=truncate_id,
            uppercase=uppercase,
        )

    # Sequence & Profile Designation Queries ---------------------------------------------------------------------------
    def query_sequence(
        self,
        database: bytes | str,
        sequence: Seqs | Seq | bytes | str,
        *,
        locus: bytes | str | None = None,
        scheme_id: int | None = None,
        details: bool = True,
        partial_matches: bool = False,
    ) -> AlleleHits:
        """Query nucleotide or peptide sequence(s) against BIGSdb to call matching alleles.

        Dispatches to `/db/{database}/loci/{locus}/sequence`,
        `/db/{database}/schemes/{scheme_id}/sequence`, or `/db/{database}/sequence` depending on
        whether `locus` or `scheme_id` is specified.

        Args:
            database: BIGSdb `seqdef` database slug.
            sequence: [`Seqs`][baclib.seq.models.Seqs] batch, scalar
                [`Seq`][baclib.seq.models.Seq] cursor, or raw FASTA/bare sequence bytes/string.
            locus: Optional single locus name restricting the search (mutually exclusive with
                `scheme_id`).
            scheme_id: Optional integer scheme ID restricting the search (mutually exclusive
                with `locus`).
            details: If `True`, request alignment coordinates, strand, and contig metadata.
            partial_matches: If `True` with `scheme_id`, include nearest partial allele matches.

        Returns:
            Contiguous [`AlleleHits`][baclib.client.bigsdb.AlleleHits] batch.

        Raises:
            ValueError: If both `locus` and `scheme_id` are specified simultaneously.
        """
        if locus is not None and scheme_id is not None:
            raise ValueError("Specify at most one of locus or scheme_id in BIGSdbClient.query_sequence().")
        if isinstance(sequence, Seqs) and len(sequence) == 0:
            return AlleleHits.empty()
        if isinstance(sequence, (Seqs, Seq)):
            seq_str = FastaWriter.to_bytes(sequence).decode("ascii")
        elif not (seq_str := self._to_str(sequence).strip()):
            return AlleleHits.empty()

        db_q = self._quote_token(database, "database")
        body: dict[str, Any] = {"sequence": seq_str, "details": bool(details)}
        default_loc_b = b""
        if locus is not None:
            default_loc_b = self._to_bytes(locus).strip()
            endpoint = f"db/{db_q}/loci/{self._quote_token(locus, 'locus')}/sequence"
        elif scheme_id is not None:
            body["partial_matches"] = bool(partial_matches)
            endpoint = f"db/{db_q}/schemes/{int(scheme_id)}/sequence"
        else:
            endpoint = f"db/{db_q}/sequence"
        return AlleleHits.from_query_payload(self.post_json(endpoint, json=body), default_locus=default_loc_b)

    def query_designations(
        self,
        database: bytes | str,
        scheme_id: int,
        designations: Mapping[bytes | str, bytes | str | int | Sequence[bytes | str | int | Mapping[str, Any]]],
    ) -> dict[bytes, bytes]:
        """Resolve scheme fields (e.g. `ST`, `clonal_complex`) from locus allele designations.

        Posts allele numbers to `/db/{database}/schemes/{scheme_id}/designations` and flattens
        returned `fields` and first `exact_matches` entries into a `bytes -> bytes` mapping.

        Args:
            database: BIGSdb `seqdef` database slug.
            scheme_id: Integer scheme identifier.
            designations: Mapping of locus name to a single allele ID (int/str/bytes) or a
                sequence of allele IDs / `{"allele": ...}` dicts.

        Returns:
            Dictionary mapping resolved scheme field names (`b"ST"`, `b"clonal_complex"`, etc.)
            to UTF-8 value bytes (empty dictionary when no profile matches).
        """
        if not designations:
            return {}
        formatted: dict[str, list[dict[str, str]]] = {}
        for loc_key, raw_val in designations.items():
            if not (loc_str := self._to_str(loc_key).strip()):
                continue
            if isinstance(raw_val, (str, bytes, int)) and not isinstance(raw_val, bool):
                tok = str(raw_val) if isinstance(raw_val, int) else self._to_str(raw_val).strip()
                formatted[loc_str] = [{"allele": tok}]
            elif isinstance(raw_val, Sequence):
                entries: list[dict[str, str]] = []
                for elem in raw_val:
                    if isinstance(elem, Mapping):
                        a_val = elem.get("allele") if elem.get("allele") is not None else elem.get("allele_id")
                        if a_val is not None:
                            entries.append({"allele": str(a_val).strip()})
                    elif tok := (str(elem) if isinstance(elem, int) else self._to_str(elem).strip()):
                        entries.append({"allele": tok})
                if entries:
                    formatted[loc_str] = entries

        if not formatted:
            return {}
        ep = f"db/{self._quote_token(database, 'database')}/schemes/{int(scheme_id)}/designations"
        res = self.post_json(ep, json={"designations": formatted})
        if not isinstance(res, Mapping):
            return {}

        out: dict[bytes, bytes] = {}
        if isinstance(fields_obj := res.get("fields"), Mapping):
            for fk, fv in fields_obj.items():
                if fv is not None:
                    out[self._to_bytes(str(fk))] = self._to_bytes(str(fv[0] if isinstance(fv, list) and fv else fv))
        if isinstance(exact_list := res.get("exact_matches"), list) and exact_list:
            first = exact_list[0]
            if isinstance(first, Mapping):
                for fk, fv in first.items():
                    if fk != "href" and fv is not None:
                        out.setdefault(self._to_bytes(str(fk)), self._to_bytes(str(fv)))
            elif isinstance(first, (str, int)):
                out.setdefault(b"profile_id", self._to_bytes(str(first)))
        return out
