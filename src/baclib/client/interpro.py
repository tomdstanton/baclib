"""EMBL-EBI [InterPro](https://www.ebi.ac.uk/interpro/) v7 REST client, entry catalogs, and HMM retrieval.

Queries the EMBL-EBI InterPro v7 REST API for protein family, domain, and active-site metadata
across InterPro (IPR003439) and 14 member signature databases (Pfam PF00005, NCBIfam/TIGRFAM
NF000181, PANTHER, PIRSF, SFLD, AntiFam, CATH-Gene3D, SUPERFAMILY, CDD, PROSITE, SMART, PRINTS,
HAMAP).

Key capabilities:

- **Canonical accession parsing and filtering**:
  [`InterProEntries`][baclib.client.interpro.InterProEntries] normalizes versioned accessions
  and filters by source database, entry classification, and exact Gene Ontology (GO) term.
- **Lazy cursor search**:
  [`InterProClient.search_entries`][baclib.client.interpro.InterProClient.search_entries]
  filters entries by keyword, `source_db`, `entry_type`, `go_term`, `signature_in`, or
  `integrated` umbrella ID.
- **Curated profile-HMM retrieval**:
  [`InterProClient.fetch_hmms`][baclib.client.interpro.InterProClient.fetch_hmms] resolves
  member accessions, IPR umbrella accessions, or pre-fetched
  [`InterProEntries`][baclib.client.interpro.InterProEntries] into prioritized HMMER3 `.hmm`
  profiles and parses them into [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles].

No API key is required. Programmatic queries are subject to the
[EMBL-EBI Terms of Use](https://www.ebi.ac.uk/about/terms-of-use/).

Examples:
    Parse accessions and filter an `InterProEntries` catalog offline:

    ```python
    from baclib.client.interpro import InterProDb, InterProEntries, InterProType

    db, acc = InterProEntries.parse_accession("PF00005.31")
    assert (db, acc) == (InterProDb.PFAM, "PF00005")

    entries = InterProEntries.from_raw_dicts(
        [
            {
                "metadata": {
                    "accession": "IPR003439",
                    "name": {"name": "ABC transporter-like, ATP-binding domain", "short": "ABC_transporter-like_ATP-bd"},
                    "source_database": "interpro",
                    "type": "domain",
                    "member_databases": {"pfam": {"PF00005": "ABC_tran"}},
                    "go_terms": [{"identifier": "GO:0005524"}],
                }
            }
        ]
    )
    assert len(entries.filter_type(InterProType.DOMAIN).filter_go_term(b"GO:0005524")) == 1
    assert entries[0].member_accessions == b"PF00005"
    ```

    Fetch InterPro entry metadata and curated HMMER3 profiles over the network:

    <!-- live-network -->
    ```python
    import numpy as np
    from baclib.client.interpro import InterProClient

    with InterProClient() as client:
        entries = client.fetch_entries(np.array([b"IPR003439", b"PF00005"], dtype="S"))
        hmms = client.fetch_hmms(np.array([b"PF00005"], dtype="S"))
        assert len(entries) == 2
        assert len(hmms) == 1
    ```
"""

import urllib.parse
from collections.abc import Iterable, Mapping, Sequence
from enum import IntEnum
from json import loads as json_loads
from typing import Any, ClassVar, Self

import numpy as np

from baclib.client.base import Client
from baclib.hashing import KeyedBase
from baclib.io.hmm import HmmReader
from baclib.seq.align.hmm import HmmProfiles
from baclib.struct import Batch, Column, View
from baclib.types import Types


class InterProDb(IntEnum):
    """Canonical [InterPro](https://www.ebi.ac.uk/interpro/) and integrated member-database identifier codes."""

    UNKNOWN = 0
    INTERPRO = 1
    PFAM = 2
    NCBIFAM = 3
    PANTHER = 4
    PIRSF = 5
    SFLD = 6
    ANTIFAM = 7
    CATHGENE3D = 8
    SSF = 9
    CDD = 10
    PROFILE = 11
    SMART = 12
    PROSITE = 13
    PRINTS = 14
    HAMAP = 15

    @property
    def has_hmmer3_profile(self) -> bool:
        """Whether [InterPro](https://www.ebi.ac.uk/interpro/) serves HMMER3 ASCII `.hmm` profiles for this database."""
        return self in (
            InterProDb.PFAM,
            InterProDb.NCBIFAM,
            InterProDb.PANTHER,
            InterProDb.PIRSF,
            InterProDb.SFLD,
            InterProDb.ANTIFAM,
            InterProDb.CATHGENE3D,
            InterProDb.SSF,
        )

    def to_api_str(self) -> str:
        """Return the lowercase [InterPro](https://www.ebi.ac.uk/interpro/) v7 REST `source_db` path slug.

        Returns:
            API path slug (for example `"interpro"` or `"pfam"`), or `""` for `InterProDb.UNKNOWN`.
        """
        match self:
            case InterProDb.INTERPRO:
                return "interpro"
            case InterProDb.PFAM:
                return "pfam"
            case InterProDb.NCBIFAM:
                return "ncbifam"
            case InterProDb.PANTHER:
                return "panther"
            case InterProDb.PIRSF:
                return "pirsf"
            case InterProDb.SFLD:
                return "sfld"
            case InterProDb.ANTIFAM:
                return "antifam"
            case InterProDb.CATHGENE3D:
                return "cathgene3d"
            case InterProDb.SSF:
                return "ssf"
            case InterProDb.CDD:
                return "cdd"
            case InterProDb.PROFILE:
                return "profile"
            case InterProDb.SMART:
                return "smart"
            case InterProDb.PROSITE:
                return "prosite"
            case InterProDb.PRINTS:
                return "prints"
            case InterProDb.HAMAP:
                return "hamap"
            case _:
                return ""

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> InterProDb:
        """Parse an [InterPro](https://www.ebi.ac.uk/interpro/) `source_database` slug or alias.

        Recognizes aliases including `"ipr"`, `"tigrfam"`/`"tigrfams"` (`NCBIFAM`),
        `"gene3d"`/`"cath-gene3d"` (`CATHGENE3D`), `"superfamily"` (`SSF`), and
        `"prosite_profiles"` (`PROFILE`).

        Args:
            raw: Database slug string/bytes, or `None`.

        Returns:
            Matching [`InterProDb`][baclib.client.interpro.InterProDb], or `InterProDb.UNKNOWN`.
        """
        if not raw or not isinstance(raw, (str, bytes)):
            return cls.UNKNOWN
        norm = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw).strip().lower()
        match norm:
            case "interpro" | "ipr":
                return cls.INTERPRO
            case "pfam":
                return cls.PFAM
            case "ncbifam" | "ncbifams" | "tigrfam" | "tigrfams":
                return cls.NCBIFAM
            case "panther":
                return cls.PANTHER
            case "pirsf":
                return cls.PIRSF
            case "sfld":
                return cls.SFLD
            case "antifam":
                return cls.ANTIFAM
            case "cathgene3d" | "gene3d" | "cath-gene3d":
                return cls.CATHGENE3D
            case "ssf" | "superfamily":
                return cls.SSF
            case "cdd":
                return cls.CDD
            case "profile" | "prosite_profiles":
                return cls.PROFILE
            case "smart":
                return cls.SMART
            case "prosite" | "prosite_patterns":
                return cls.PROSITE
            case "prints":
                return cls.PRINTS
            case "hamap":
                return cls.HAMAP
            case _:
                return cls.UNKNOWN


class InterProType(IntEnum):
    """Standardized [InterPro](https://www.ebi.ac.uk/interpro/) entry classification type.

    Distinguishes families, domains, homologous superfamilies, repeats, functional sites, and
    post-translational modifications (PTMs).
    """

    UNKNOWN = 0
    FAMILY = 1
    DOMAIN = 2
    HOMOLOGOUS_SUPERFAMILY = 3
    REPEAT = 4
    ACTIVE_SITE = 5
    BINDING_SITE = 6
    CONSERVED_SITE = 7
    PTM = 8

    def to_api_str(self) -> str:
        """Return the [InterPro](https://www.ebi.ac.uk/interpro/) v7 REST `type` query filter string.

        Returns:
            Lowercase filter token (for example `"family"` or `"ptms"`), or `""` for
            `InterProType.UNKNOWN`.
        """
        match self:
            case InterProType.FAMILY:
                return "family"
            case InterProType.DOMAIN:
                return "domain"
            case InterProType.HOMOLOGOUS_SUPERFAMILY:
                return "homologous_superfamily"
            case InterProType.REPEAT:
                return "repeat"
            case InterProType.ACTIVE_SITE:
                return "active_site"
            case InterProType.BINDING_SITE:
                return "binding_site"
            case InterProType.CONSERVED_SITE:
                return "conserved_site"
            case InterProType.PTM:
                return "ptms"
            case _:
                return ""

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> InterProType:
        """Parse an [InterPro](https://www.ebi.ac.uk/interpro/) `type` string into `InterProType`.

        Args:
            raw: Type name string/bytes (hyphens and spaces normalized to underscores), or `None`.

        Returns:
            Matching [`InterProType`][baclib.client.interpro.InterProType], or
            `InterProType.UNKNOWN`.
        """
        if not raw or not isinstance(raw, (str, bytes)):
            return cls.UNKNOWN
        norm = (
            (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw)
            .strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )
        match norm:
            case "family":
                return cls.FAMILY
            case "domain":
                return cls.DOMAIN
            case "homologous_superfamily":
                return cls.HOMOLOGOUS_SUPERFAMILY
            case "repeat":
                return cls.REPEAT
            case "active_site":
                return cls.ACTIVE_SITE
            case "binding_site":
                return cls.BINDING_SITE
            case "conserved_site":
                return cls.CONSERVED_SITE
            case "ptm" | "ptms":
                return cls.PTM
            case _:
                return cls.UNKNOWN


class InterProEntry(View["InterProEntries"]):
    """Row view for an entry in [`InterProEntries`][baclib.client.interpro.InterProEntries].

    Attributes:
        accession: Canonical unversioned accession (for example IPR003439 or PF00005).
        short_name: Short mnemonic entry name.
        name: Full descriptive entry name.
        source_db: Originating database as [`InterProDb`][baclib.client.interpro.InterProDb].
        entry_type: Classification as [`InterProType`][baclib.client.interpro.InterProType].
        integrated_ipr: Parent IPR umbrella accession for member signatures, or `b""`.
        member_accessions: Semicolon-delimited member signature accessions ordered by
            `DEFAULT_MEMBER_PRIORITY`.
        go_terms: Semicolon-delimited Gene Ontology identifiers.
    """

    __slots__ = ()
    _batch: InterProEntries

    accession = Column("accessions", bytes)
    short_name = Column("short_names", bytes)
    name = Column("names", bytes)
    source_db = Column("source_dbs", InterProDb)
    entry_type = Column("entry_types", InterProType)
    integrated_ipr = Column("integrated_iprs", bytes)
    member_accessions = Column("member_accessions", bytes)
    go_terms = Column("go_terms", bytes)

    def __init__(
        self,
        accession: bytes,
        short_name: bytes = b"",
        name: bytes = b"",
        source_db: InterProDb | int = InterProDb.INTERPRO,
        entry_type: InterProType | int = InterProType.UNKNOWN,
        integrated_ipr: bytes = b"",
        member_accessions: bytes = b"",
        go_terms: bytes = b"",
    ) -> None:
        self._bind_row(
            accessions=bytes(accession),
            short_names=bytes(short_name),
            names=bytes(name),
            source_dbs=int(InterProDb(int(source_db))),
            entry_types=int(InterProType(int(entry_type))),
            integrated_iprs=bytes(integrated_ipr),
            member_accessions=bytes(member_accessions),
            go_terms=bytes(go_terms),
        )


class InterProEntries(Batch[InterProEntry], KeyedBase):
    """Columnar batch of [InterPro](https://www.ebi.ac.uk/interpro/) and member-database entries.

    Attributes:
        DEFAULT_MEMBER_PRIORITY: Member-database precedence order used when flattening
            `member_databases` mappings.
        accessions: Canonical entry accessions.
        short_names: Short entry names.
        names: Full entry descriptions.
        source_dbs: [`InterProDb`][baclib.client.interpro.InterProDb] codes.
        entry_types: [`InterProType`][baclib.client.interpro.InterProType] codes.
        integrated_iprs: Parent InterPro umbrella accessions.
        member_accessions: Semicolon-delimited member accessions.
        go_terms: Semicolon-delimited Gene Ontology identifiers.
    """

    _PREFIX2_DB: ClassVar[dict[str, InterProDb]] = {
        "PF": InterProDb.PFAM,
        "NF": InterProDb.NCBIFAM,
        "SM": InterProDb.SMART,
        "PR": InterProDb.PRINTS,
        "PS": InterProDb.PROFILE,
        "CD": InterProDb.CDD,
        "SD": InterProDb.CDD,
    }
    _PREFIX3_DB: ClassVar[dict[str, InterProDb]] = {
        "IPR": InterProDb.INTERPRO,
        "ANF": InterProDb.ANTIFAM,
        "SSF": InterProDb.SSF,
        "MF_": InterProDb.HAMAP,
        "COG": InterProDb.CDD,
        "PRK": InterProDb.CDD,
        "CHL": InterProDb.CDD,
        "PLN": InterProDb.CDD,
        "PHA": InterProDb.CDD,
        "PTZ": InterProDb.CDD,
    }

    DEFAULT_MEMBER_PRIORITY: ClassVar[tuple[InterProDb, ...]] = (
        InterProDb.NCBIFAM,
        InterProDb.PFAM,
        InterProDb.PANTHER,
        InterProDb.PIRSF,
        InterProDb.SFLD,
        InterProDb.ANTIFAM,
        InterProDb.CATHGENE3D,
        InterProDb.SSF,
        InterProDb.CDD,
        InterProDb.SMART,
        InterProDb.HAMAP,
        InterProDb.PROFILE,
        InterProDb.PROSITE,
        InterProDb.PRINTS,
    )

    _key_field: ClassVar[str] = "accessions"
    accessions: Types.BytesArray
    short_names: Types.BytesArray
    names: Types.BytesArray
    source_dbs: Types.UInt8Array
    entry_types: Types.UInt8Array
    integrated_iprs: Types.BytesArray
    member_accessions: Types.BytesArray
    go_terms: Types.BytesArray

    @classmethod
    def parse_accession(
        cls,
        raw: str | bytes,
        *,
        source_db: InterProDb | None = None,
    ) -> tuple[InterProDb, str]:
        """Resolve `(InterProDb, canonical_accession)` from a raw or prefixed [InterPro](https://www.ebi.ac.uk/interpro/) token.

        Strips trailing version suffixes from versioned signatures (for example PF00005.31 maps
        to `(InterProDb.PFAM, "PF00005")`) while preserving four-part CATH-Gene3D identifiers
        (G3DSA:3.40.50.300).

        Args:
            raw: Accession token, optionally prefixed with `"{source_db}:"`.
            source_db: Explicit [`InterProDb`][baclib.client.interpro.InterProDb] hint overriding
                prefix inference.

        Returns:
            Tuple `(InterProDb, canonical_accession)`, or `(InterProDb.UNKNOWN, stripped)` when
            unrecognized.
        """
        if source_db is not None and not isinstance(source_db, InterProDb):
            raise TypeError(f"source_db must be an InterProDb or None, got {type(source_db).__name__}.")
        s = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)).strip()
        if not s:
            return InterProDb.UNKNOWN, ""

        explicit_db = InterProDb.UNKNOWN if source_db is None else source_db
        if ":" in s:
            lhs, _, rhs = s.partition(":")
            cand_db = InterProDb.from_str(lhs)
            if cand_db != InterProDb.UNKNOWN and rhs.strip():
                if explicit_db == InterProDb.UNKNOWN:
                    explicit_db = cand_db
                s = rhs.strip()

        up = s.upper()
        if up.startswith("G3DSA:"):
            parts = up[6:].split(".")
            if len(parts) == 4 and all(p.isascii() and p.isdigit() for p in parts):
                return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.CATHGENE3D), up

        if up.startswith("PTHR"):
            head, dot, tail = up.partition(".")
            if not dot or tail:
                rest = head[4:]
                if ":" in rest:
                    fam, _, sf = rest.partition(":")
                    panther_ok = (
                        fam.isascii()
                        and fam.isdigit()
                        and sf.startswith("SF")
                        and sf[2:].isascii()
                        and sf[2:].isdigit()
                    )
                else:
                    panther_ok = rest.isascii() and rest.isdigit()
                if panther_ok:
                    return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.PANTHER), head

        stem, dot, ver = up.partition(".")
        if (not dot or (ver.isascii() and ver.isdigit())) and len(stem) >= 3:
            p2 = stem[:2]
            if (db2 := cls._PREFIX2_DB.get(p2)) is not None and stem[2:].isascii() and stem[2:].isdigit():
                canon = stem.lower() if p2 in ("CD", "SD") else stem
                return (explicit_db if explicit_db != InterProDb.UNKNOWN else db2), canon

            p3 = stem[:3]
            if (db3 := cls._PREFIX3_DB.get(p3)) is not None and stem[3:].isascii() and stem[3:].isdigit():
                return (explicit_db if explicit_db != InterProDb.UNKNOWN else db3), stem

            if stem.startswith("TIGR") and stem[4:].isascii() and stem[4:].isdigit():
                return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.NCBIFAM), stem

            if stem.startswith("PIRSF") and stem[5:].isascii() and stem[5:].isdigit():
                return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.PIRSF), stem

            if (
                stem.startswith("SFLD")
                and len(stem) >= 6
                and stem[4].isascii()
                and stem[4].isalnum()
                and stem[5:].isascii()
                and stem[5:].isdigit()
            ):
                return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.SFLD), stem

        if explicit_db != InterProDb.UNKNOWN:
            if explicit_db != InterProDb.CATHGENE3D:
                base, rdot, rver = s.rpartition(".")
                if (
                    rdot
                    and base
                    and rver.isascii()
                    and rver.isdigit()
                    and base.isascii()
                    and all(ch.isalnum() or ch in "_:-" for ch in base)
                ):
                    return explicit_db, base
            return explicit_db, s
        return InterProDb.UNKNOWN, s

    @classmethod
    def _extract_member_accessions(cls, raw_members: Any) -> bytes:
        """Flatten an [InterPro](https://www.ebi.ac.uk/interpro/) `member_databases` mapping or sequence into semicolon-delimited accessions."""
        if not raw_members:
            return b""
        seen: dict[bytes, None] = {}
        if isinstance(raw_members, Mapping):
            db_buckets: dict[InterProDb, list[bytes]] = {}
            other_tokens: list[bytes] = []
            for db_key, sigs in raw_members.items():
                db_enum = InterProDb.from_str(db_key)
                acc_iter: Iterable[Any]
                if isinstance(sigs, Mapping):
                    acc_iter = sigs.keys()
                elif isinstance(sigs, Sequence) and not isinstance(sigs, (str, bytes)):
                    acc_iter = sigs
                else:
                    acc_iter = (sigs,)
                for raw_acc in acc_iter:
                    _, canon = cls.parse_accession(str(raw_acc), source_db=db_enum)
                    if not canon:
                        continue
                    b_acc = canon.encode("ascii", errors="ignore")
                    if not b_acc:
                        continue
                    if db_enum != InterProDb.UNKNOWN:
                        db_buckets.setdefault(db_enum, []).append(b_acc)
                    else:
                        other_tokens.append(b_acc)
            for prio_db in cls.DEFAULT_MEMBER_PRIORITY:
                for b_acc in db_buckets.get(prio_db, ()):
                    seen.setdefault(b_acc, None)
            for b_acc in other_tokens:
                seen.setdefault(b_acc, None)
        elif isinstance(raw_members, Sequence) and not isinstance(raw_members, (str, bytes)):
            for item in raw_members:
                _, canon = cls.parse_accession(str(item))
                if canon:
                    seen.setdefault(canon.encode("ascii", errors="ignore"), None)
        return b";".join(seen)

    @classmethod
    def _extract_go_terms(cls, raw_go: Any) -> bytes:
        """Flatten an [InterPro](https://www.ebi.ac.uk/interpro/) `go_terms` sequence into semicolon-delimited Gene Ontology tokens."""
        if not raw_go or not isinstance(raw_go, Sequence) or isinstance(raw_go, (str, bytes)):
            return b""
        seen: dict[bytes, None] = {}
        for item in raw_go:
            tok_raw = item.get("identifier") if isinstance(item, Mapping) else item
            if b_tok := Client.clean_bytes(tok_raw, collapse_whitespace=True):
                seen.setdefault(b_tok, None)
        return b";".join(seen)

    @classmethod
    def from_raw_dicts(cls, items: Iterable[Mapping[str, Any]]) -> Self:
        """Pack EMBL-EBI [InterPro](https://www.ebi.ac.uk/interpro/) v7 entry JSON mappings into `InterProEntries`.

        Accepts both top-level search result items (`{"metadata": ..., "extra_fields": ...}`) and
        unwrapped metadata objects.

        Args:
            items: JSON mappings returned by InterPro entry endpoints.

        Returns:
            [`InterProEntries`][baclib.client.interpro.InterProEntries] batch.
        """
        acc_list: list[bytes] = []
        short_list: list[bytes] = []
        name_list: list[bytes] = []
        db_list: list[int] = []
        type_list: list[int] = []
        ipr_list: list[bytes] = []
        mem_list: list[bytes] = []
        go_list: list[bytes] = []

        for item in items:
            if not isinstance(item, Mapping):
                continue
            raw_meta = item.get("metadata")
            meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else item
            raw_extra = item.get("extra_fields")
            extra: Mapping[str, Any] = raw_extra if isinstance(raw_extra, Mapping) else {}

            raw_acc = meta.get("accession")
            if not raw_acc:
                continue
            db_enum = InterProDb.from_str(meta.get("source_database"))
            resolved_db, canon_acc = cls.parse_accession(str(raw_acc), source_db=db_enum)
            if not canon_acc:
                continue

            raw_name = meta.get("name")
            if isinstance(raw_name, Mapping):
                full_name_b = Client.clean_bytes(raw_name.get("name"), collapse_whitespace=True)
                short_name_b = Client.clean_bytes(
                    raw_name.get("short") or meta.get("short_name") or extra.get("short_name"),
                    collapse_whitespace=True,
                )
            else:
                full_name_b = Client.clean_bytes(raw_name, collapse_whitespace=True)
                short_name_b = Client.clean_bytes(
                    meta.get("short_name") or extra.get("short_name"), collapse_whitespace=True
                )

            entry_t = InterProType.from_str(meta.get("type"))

            raw_int = meta.get("integrated")
            if isinstance(raw_int, Mapping):
                int_ipr_b = Client.clean_bytes(raw_int.get("accession"), collapse_whitespace=True).upper()
            else:
                int_ipr_b = Client.clean_bytes(raw_int, collapse_whitespace=True).upper()

            mem_b = cls._extract_member_accessions(meta.get("member_databases"))
            go_b = cls._extract_go_terms(meta.get("go_terms"))

            acc_list.append(
                canon_acc.encode("ascii", errors="ignore") or Client.clean_bytes(raw_acc, collapse_whitespace=True)
            )
            short_list.append(short_name_b)
            name_list.append(full_name_b)
            db_list.append(int(resolved_db))
            type_list.append(int(entry_t))
            ipr_list.append(int_ipr_b)
            mem_list.append(mem_b)
            go_list.append(go_b)

        if not acc_list:
            return cls.empty()

        return cls(
            accessions=np.array(acc_list, dtype="S"),
            short_names=np.array(short_list, dtype="S"),
            names=np.array(name_list, dtype="S"),
            source_dbs=np.array(db_list, dtype=np.uint8),
            entry_types=np.array(type_list, dtype=np.uint8),
            integrated_iprs=np.array(ipr_list, dtype="S"),
            member_accessions=np.array(mem_list, dtype="S"),
            go_terms=np.array(go_list, dtype="S"),
        )

    def filter_source(self, source_db: InterProDb) -> Self:
        """Return the subset of entries belonging to `source_db`.

        Args:
            source_db: Target [`InterProDb`][baclib.client.interpro.InterProDb] member.

        Returns:
            Filtered [`InterProEntries`][baclib.client.interpro.InterProEntries] batch.
        """
        if not isinstance(source_db, InterProDb):
            raise TypeError(f"source_db must be an InterProDb, got {type(source_db).__name__}.")
        if len(self) == 0:
            return self
        return self._get_slice(np.flatnonzero(self.source_dbs == int(source_db)))

    def filter_type(self, entry_type: InterProType) -> Self:
        """Return the subset of entries matching `entry_type`.

        Args:
            entry_type: Target [`InterProType`][baclib.client.interpro.InterProType] member.

        Returns:
            Filtered [`InterProEntries`][baclib.client.interpro.InterProEntries] batch.
        """
        if not isinstance(entry_type, InterProType):
            raise TypeError(f"entry_type must be an InterProType, got {type(entry_type).__name__}.")
        if len(self) == 0:
            return self
        return self._get_slice(np.flatnonzero(self.entry_types == int(entry_type)))

    def filter_go_term(self, go_term: bytes) -> Self:
        """Return the subset of entries annotated with exact Gene Ontology term `go_term`.

        Performs vectorized byte-window matching on semicolon-bounded tokens so partial prefix
        collisions cannot match.

        Args:
            go_term: Exact Gene Ontology identifier bytes (for example `b"GO:0005524"`).

        Returns:
            Filtered [`InterProEntries`][baclib.client.interpro.InterProEntries] batch.
        """
        if not isinstance(go_term, (bytes, np.bytes_)):
            raise TypeError(f"go_term must be bytes, got {type(go_term).__name__}.")
        n = len(self)
        if n == 0:
            return self
        tok = bytes(go_term).strip().upper()
        w = int(self.go_terms.dtype.itemsize)
        if not tok or b";" in tok or w < len(tok):
            return self.empty()
        raw_2d = np.ascontiguousarray(self.go_terms).view(np.uint8).reshape(n, w)
        padded = np.full((n, w + 2), ord(";"), dtype=np.uint8)
        body = np.where(raw_2d == 0, np.uint8(ord(";")), raw_2d)
        padded[:, 1 : w + 1] = np.where((body >= 97) & (body <= 122), body - np.uint8(32), body)
        needle = np.frombuffer(b";" + tok + b";", dtype=np.uint8)
        windows = np.lib.stride_tricks.sliding_window_view(padded, len(needle), axis=1)
        keep = np.any(np.all(windows == needle, axis=2), axis=1)
        return self.filter(keep)


class InterProClient(Client):
    """Rate-limited HTTP/1.1 client for EMBL-EBI [InterPro](https://www.ebi.ac.uk/interpro/) v7 metadata and profile HMMs.

    Attributes:
        DEFAULT_BASE_URL: Default EMBL-EBI InterPro v7 API root URL.
        DEFAULT_PAGE_SIZE: Maximum server page size used for cursor pagination in
            [`search_entries`][baclib.client.interpro.InterProClient.search_entries].
        DEFAULT_HMM_SOURCES: Default prioritized HMMER3 member databases consulted when expanding
            InterPro umbrella accessions.
        DEFAULT_RETRY_STATUSES: HTTP status codes retried automatically.

    Examples:
        <!-- live-network -->
        ```python
        from baclib.client.interpro import InterProClient, InterProDb

        with InterProClient() as client:
            entries = client.search_entries(query="ATP-binding", source_db=InterProDb.PFAM, limit=5)
            assert len(entries) >= 1
        ```
    """

    DEFAULT_BASE_URL: ClassVar[str] = "https://www.ebi.ac.uk/interpro/api"
    DEFAULT_USER_AGENT: ClassVar[str] = "baclib-interpro-client/0.1"
    DEFAULT_TIMEOUT: ClassVar[float] = 60.0
    DEFAULT_MAX_CONCURRENCY: ClassVar[int] = 4
    DEFAULT_POLITE_DELAY: ClassVar[float] = 0.1
    DEFAULT_MAX_RETRIES: ClassVar[int] = 4
    DEFAULT_RETRY_BACKOFF: ClassVar[float] = 1.5
    DEFAULT_RETRY_STATUSES: ClassVar[frozenset[int]] = frozenset((408, 429, 502, 503, 504))
    DEFAULT_PAGE_SIZE: ClassVar[int] = 200
    DEFAULT_HMM_SOURCES: ClassVar[tuple[InterProDb, ...]] = (
        InterProDb.NCBIFAM,
        InterProDb.PFAM,
        InterProDb.PANTHER,
    )

    def __init__(self, *, base_url: str | None = None, **kwargs: Any) -> None:
        super().__init__(base_url=base_url, **kwargs)

    @classmethod
    def _normalize_hmm_sources(cls, sources: Sequence[InterProDb] | None) -> tuple[InterProDb, ...]:
        """Validate and deduplicate an ordered sequence of HMMER3-capable member databases."""
        if sources is None:
            return cls.DEFAULT_HMM_SOURCES
        if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence):
            raise TypeError(f"sources must be a Sequence[InterProDb] or None, got {type(sources).__name__}.")
        resolved: dict[InterProDb, None] = {}
        for s in sources:
            if not isinstance(s, InterProDb):
                raise TypeError(f"sources must contain InterProDb members, got {type(s).__name__}.")
            if s == InterProDb.UNKNOWN or not s.has_hmmer3_profile:
                raise ValueError(
                    f"Database {s!r} does not provide HMMER3 '.hmm' profiles via InterPro '?annotation=hmm'."
                )
            resolved.setdefault(s, None)
        if not resolved:
            raise ValueError("'sources' must contain at least one HMMER3-backed InterPro member database.")
        return tuple(resolved)

    def _get_interpro_json(
        self,
        endpoint: str,
        *,
        params: Mapping[str, str] | None = None,
        allow_404: bool = False,
    ) -> dict[str, Any] | None:
        """Fetch JSON from [InterPro](https://www.ebi.ac.uk/interpro/), returning `None` on HTTP 204 or 404."""
        raw = self.get_bytes(
            endpoint,
            params=params,
            headers={"Accept": "application/json"},
            allow_404=allow_404,
            decompress=True,
        )
        if not raw or not raw.strip():
            return None
        parsed = json_loads(raw)
        return parsed if isinstance(parsed, dict) else None

    async def _aget_interpro_json(
        self,
        endpoint: str,
        *,
        params: Mapping[str, str] | None = None,
        allow_404: bool = False,
    ) -> dict[str, Any] | None:
        """Asynchronously fetch JSON from [InterPro](https://www.ebi.ac.uk/interpro/), returning `None` on HTTP 204 or 404."""
        raw = await self.aget_bytes(
            endpoint,
            params=params,
            headers={"Accept": "application/json"},
            allow_404=allow_404,
            decompress=True,
        )
        if not raw or not raw.strip():
            return None
        parsed = json_loads(raw)
        return parsed if isinstance(parsed, dict) else None

    def fetch_entries(self, accessions: Types.BytesArray) -> InterProEntries:
        """Concurrently fetch [InterPro](https://www.ebi.ac.uk/interpro/) or member-database entries by accession.

        Routes each unique accession to its source database endpoint using
        [`InterProEntries.parse_accession`][baclib.client.interpro.InterProEntries.parse_accession]
        and scatters results 1-to-1 back to input order.

        Args:
            accessions: 1D `BytesArray` of InterPro or member accessions (for example
                `b"IPR003439"`, `b"PF00005.31"`, or `b"ncbifam:NF000181"`).

        Returns:
            [`InterProEntries`][baclib.client.interpro.InterProEntries] batch aligned 1-to-1 with
            `accessions`.

        Raises:
            TypeError: If `accessions` is not a 1D `BytesArray`.
            ValueError: If `accessions` contains empty or whitespace-only tokens.
            KeyError: If any accession cannot be parsed or is not found.
        """
        uniq, inv = self.unique_bytes(accessions, label="InterPro accession")
        if len(uniq) == 0:
            return InterProEntries.empty()

        targets: list[tuple[InterProDb, str]] = []
        seen: set[tuple[InterProDb, str]] = set()
        uniq_canon_list: list[bytes] = []
        invalid: list[str] = []

        for tok in uniq:
            raw_b = bytes(tok)
            db, canon = InterProEntries.parse_accession(raw_b)
            if db == InterProDb.UNKNOWN or not canon:
                invalid.append(raw_b.decode("utf-8", errors="replace"))
                continue
            uniq_canon_list.append(canon.encode("ascii", errors="ignore"))
            key = (db, canon)
            if key not in seen:
                seen.add(key)
                targets.append(key)

        if invalid:
            raise KeyError(f"Unrecognized InterPro accession(s): {', '.join(invalid)}")

        async def _fetch_one(pair: tuple[InterProDb, str]) -> dict[str, Any] | None:
            return await self._aget_interpro_json(
                f"entry/{pair[0].to_api_str()}/{urllib.parse.quote(pair[1], safe=':')}",
                allow_404=True,
            )

        payloads: list[dict[str, Any] | None] = self.map_concurrent(_fetch_one, targets)
        missing = [
            f"{db.to_api_str()}:{canon}"
            for (db, canon), payload in zip(targets, payloads, strict=True)
            if payload is None
        ]
        if missing:
            raise KeyError(f"InterPro entry not found: {', '.join(missing)}")

        fetched = InterProEntries.from_raw_dicts(p for p in payloads if p is not None)
        uniq_canon = np.array(uniq_canon_list, dtype="S")
        return self.scatter_keyed(fetched, uniq_canon, inv, label="InterPro entry")

    def search_entries(
        self,
        *,
        query: str | None = None,
        source_db: InterProDb = InterProDb.INTERPRO,
        entry_type: InterProType | None = None,
        go_term: bytes | None = None,
        go_category: str | None = None,
        signature_in: InterProDb | None = None,
        integrated: bytes | None = None,
        limit: int | None = 200,
    ) -> InterProEntries:
        """Search [InterPro](https://www.ebi.ac.uk/interpro/) entries with cursor pagination into `InterProEntries`.

        Follows `next` pagination URLs lazily until exhausted or `limit` entries are collected.

        Args:
            query: Free-text search term passed as `search`.
            source_db: Target [`InterProDb`][baclib.client.interpro.InterProDb].
            entry_type: Entry [`InterProType`][baclib.client.interpro.InterProType] filter.
            go_term: Exact Gene Ontology identifier bytes filter (for example `b"GO:0005524"`).
            go_category: Gene Ontology aspect filter (`"biological_process"`,
                `"molecular_function"`, or `"cellular_component"`).
            signature_in: Member database filter (valid only with `source_db=InterProDb.INTERPRO`).
            integrated: Parent InterPro umbrella accession bytes filter (valid only when querying
                a member database).
            limit: Maximum entries to retrieve; pass `None` to paginate through all matches.

        Returns:
            [`InterProEntries`][baclib.client.interpro.InterProEntries] batch.

        Raises:
            TypeError: If an enum or byte-string argument has an invalid type.
            ValueError: If `source_db`, `entry_type`, or cross-database filter arguments are
                invalid.
        """
        if not isinstance(source_db, InterProDb):
            raise TypeError(f"source_db must be an InterProDb, got {type(source_db).__name__}.")
        if source_db == InterProDb.UNKNOWN:
            raise ValueError(f"Unknown InterPro source_db {source_db!r}.")
        if limit is not None and limit <= 0:
            return InterProEntries.empty()

        init_page_size = min(int(limit), self.DEFAULT_PAGE_SIZE) if limit is not None else self.DEFAULT_PAGE_SIZE
        params: dict[str, str] | None = {
            "page_size": str(max(1, min(init_page_size, 200))),
            "extra_fields": "short_name",
        }
        if query is not None:
            if not isinstance(query, str):
                raise TypeError(f"query must be str or None, got {type(query).__name__}.")
            if q_str := query.strip():
                params["search"] = q_str
        if entry_type is not None:
            if not isinstance(entry_type, InterProType):
                raise TypeError(f"entry_type must be an InterProType or None, got {type(entry_type).__name__}.")
            if entry_type == InterProType.UNKNOWN:
                raise ValueError(f"Unknown InterPro entry_type {entry_type!r}.")
            params["type"] = entry_type.to_api_str()
        if go_term is not None:
            if not isinstance(go_term, (bytes, np.bytes_)):
                raise TypeError(f"go_term must be bytes or None, got {type(go_term).__name__}.")
            if go_str := bytes(go_term).decode("ascii", errors="ignore").strip():
                params["go_term"] = go_str.upper()
        if go_category is not None:
            if not isinstance(go_category, str):
                raise TypeError(f"go_category must be str or None, got {type(go_category).__name__}.")
            if cat_str := go_category.strip():
                params["go_category"] = cat_str.lower()
        if signature_in is not None:
            if not isinstance(signature_in, InterProDb):
                raise TypeError(f"signature_in must be an InterProDb or None, got {type(signature_in).__name__}.")
            if signature_in in (InterProDb.UNKNOWN, InterProDb.INTERPRO):
                raise ValueError(f"signature_in must be a valid member database, got {signature_in!r}.")
            if source_db != InterProDb.INTERPRO:
                raise ValueError("signature_in filter is only supported when source_db=InterProDb.INTERPRO.")
            params["signature_in"] = signature_in.to_api_str()
        if integrated is not None:
            if not isinstance(integrated, (bytes, np.bytes_)):
                raise TypeError(f"integrated must be bytes or None, got {type(integrated).__name__}.")
            if int_str := bytes(integrated).decode("ascii", errors="ignore").strip():
                if source_db == InterProDb.INTERPRO:
                    raise ValueError("integrated filter is only supported when querying a member database.")
                params["integrated"] = int_str

        cur_endpoint: str | None = f"entry/{source_db.to_api_str()}"
        collected: list[Mapping[str, Any]] = []

        while cur_endpoint:
            data = self._get_interpro_json(cur_endpoint, params=params, allow_404=True)
            params = None
            if data is None:
                break
            results = data.get("results")
            if isinstance(results, list):
                for row in results:
                    if isinstance(row, Mapping):
                        collected.append(row)
                        if limit is not None and len(collected) >= limit:
                            return InterProEntries.from_raw_dicts(collected)
                next_url = data.get("next")
                cur_endpoint = str(next_url).strip() if next_url else None
            else:
                collected.append(data)
                break

        return InterProEntries.from_raw_dicts(collected) if collected else InterProEntries.empty()

    @staticmethod
    def _canonicalize_parsed_hmms(profs: HmmProfiles, canonical_accessions: Sequence[bytes]) -> HmmProfiles:
        """Rewrite `HmmProfiles.accessions` to canonical unversioned accessions while preserving `.hmm` NAME in `ids`."""
        if len(profs) == 0:
            return profs
        canon_arr = np.array(list(canonical_accessions), dtype="S")
        ids_arr = np.where(profs.ids == b"", canon_arr, profs.ids)
        return profs.replace(ids=ids_arr, accessions=canon_arr)

    def fetch_hmms(
        self,
        entries: InterProEntries | Types.BytesArray,
        *,
        sources: Sequence[InterProDb] | None = None,
        prefer_single: bool = False,
    ) -> HmmProfiles:
        """Concurrently fetch curated [InterPro](https://www.ebi.ac.uk/interpro/) HMMER3 profiles into `HmmProfiles`.

        Accepts either pre-fetched [`InterProEntries`][baclib.client.interpro.InterProEntries]
        (expanding `InterProDb.INTERPRO` umbrella rows directly from `entries.member_accessions`
        with zero extra metadata HTTP requests) or a 1D `BytesArray` of member/umbrella accessions.
        Canonicalizes `HmmProfiles.accessions` to unversioned accessions while preserving each
        model's `.hmm` NAME field in `HmmProfiles.ids`.

        Args:
            entries: Pre-fetched [`InterProEntries`][baclib.client.interpro.InterProEntries] batch
                or 1D `BytesArray` of member or InterPro umbrella accessions.
            sources: Ordered HMMER3-backed [`InterProDb`][baclib.client.interpro.InterProDb]
                members consulted when expanding umbrella entries; uses `DEFAULT_HMM_SOURCES` when
                `None`.
            prefer_single: If `True`, keep only the highest-priority member database per umbrella.

        Returns:
            [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch ready for profile-HMM scanning.

        Raises:
            TypeError: If `entries` or `sources` has an invalid type.
            ValueError: If `sources` contains a non-HMMER3 database or `entries` has empty tokens.
            KeyError: If any entry or accession fails resolution or returns no valid HMMER3 payload.

        Examples:
            <!-- live-network -->
            ```python
            import numpy as np
            from baclib.client.interpro import InterProClient, InterProDb

            with InterProClient() as client:
                hmms = client.fetch_hmms(
                    np.array([b"IPR003439"], dtype="S"),
                    sources=[InterProDb.PFAM],
                    prefer_single=True,
                )
                assert len(hmms) >= 1
            ```
        """
        resolved_sources = self._normalize_hmm_sources(sources)
        source_set = frozenset(resolved_sources)
        targets: dict[tuple[InterProDb, str], None] = {}

        if isinstance(entries, InterProEntries):
            if len(entries) == 0:
                return HmmProfiles.empty()
            unresolved: list[str] = []
            for sd_code, acc_b, mem_b in zip(
                entries.source_dbs.tolist(),
                entries.accessions.tolist(),
                entries.member_accessions.tolist(),
                strict=True,
            ):
                sd = InterProDb(int(sd_code))
                acc_str = bytes(acc_b).decode("ascii", errors="ignore").strip()
                if sd == InterProDb.INTERPRO:
                    db_to_accs: dict[InterProDb, list[str]] = {}
                    for raw_tok in bytes(mem_b).split(b";"):
                        if not (tok := raw_tok.strip()):
                            continue
                        m_db, sig_canon = InterProEntries.parse_accession(tok)
                        if m_db in source_set and sig_canon:
                            db_to_accs.setdefault(m_db, []).append(sig_canon)
                    matched = False
                    for prio_db in resolved_sources:
                        if sig_list := db_to_accs.get(prio_db):
                            for sig_canon in sig_list:
                                targets.setdefault((prio_db, sig_canon), None)
                            matched = True
                            if prefer_single:
                                break
                    if not matched:
                        unresolved.append(acc_str or "<empty>")
                elif sd.has_hmmer3_profile and acc_str:
                    targets.setdefault((sd, acc_str), None)
                else:
                    unresolved.append(acc_str or "<empty>")
            if unresolved:
                src_names = ", ".join(s.to_api_str() for s in resolved_sources)
                raise KeyError(
                    f"InterPro entries cannot resolve to HMMER3 sources ({src_names}): {', '.join(unresolved)}"
                )
        else:
            uniq, _ = self.unique_bytes(entries, label="InterPro accession")
            if len(uniq) == 0:
                return HmmProfiles.empty()

            parsed_inputs: list[tuple[InterProDb, str]] = []
            ipr_keys: list[str] = []
            ipr_seen: set[str] = set()
            invalid: list[str] = []

            for tok in uniq:
                raw_b = bytes(tok)
                db, canon = InterProEntries.parse_accession(raw_b)
                if db == InterProDb.INTERPRO and canon:
                    parsed_inputs.append((db, canon))
                    if canon not in ipr_seen:
                        ipr_seen.add(canon)
                        ipr_keys.append(canon)
                elif db != InterProDb.UNKNOWN and db.has_hmmer3_profile and canon:
                    parsed_inputs.append((db, canon))
                else:
                    invalid.append(raw_b.decode("utf-8", errors="replace"))

            if invalid:
                raise KeyError(f"Accession(s) do not map to an HMMER3-backed InterPro database: {', '.join(invalid)}")

            ipr_map: dict[str, dict[str, Any] | None] = {}
            if ipr_keys:

                async def _fetch_ipr(ipr: str) -> dict[str, Any] | None:
                    return await self._aget_interpro_json(f"entry/interpro/{ipr}", allow_404=True)

                ipr_payloads: list[dict[str, Any] | None] = self.map_concurrent(_fetch_ipr, ipr_keys)
                ipr_map = dict(zip(ipr_keys, ipr_payloads, strict=True))

            unresolved_iprs: list[str] = []
            for db, canon in parsed_inputs:
                if db != InterProDb.INTERPRO:
                    targets.setdefault((db, canon), None)
                    continue
                payload = ipr_map.get(canon)
                meta = payload.get("metadata") if isinstance(payload, Mapping) else None
                members = meta.get("member_databases") if isinstance(meta, Mapping) else None
                if not isinstance(members, Mapping):
                    unresolved_iprs.append(canon)
                    continue
                db_to_accs = {}
                for raw_db_name, sig_map in members.items():
                    m_db = InterProDb.from_str(raw_db_name)
                    if m_db not in source_set or not isinstance(sig_map, Mapping):
                        continue
                    for raw_sig_acc in sig_map:
                        _, sig_canon = InterProEntries.parse_accession(str(raw_sig_acc), source_db=m_db)
                        if sig_canon:
                            db_to_accs.setdefault(m_db, []).append(sig_canon)
                matched = False
                for prio_db in resolved_sources:
                    if sig_list := db_to_accs.get(prio_db):
                        for sig_canon in sig_list:
                            targets.setdefault((prio_db, sig_canon), None)
                        matched = True
                        if prefer_single:
                            break
                if not matched:
                    unresolved_iprs.append(canon)

            if unresolved_iprs:
                src_names = ", ".join(s.to_api_str() for s in resolved_sources)
                raise KeyError(
                    f"InterPro umbrella accession(s) missing or have no member HMMs in ({src_names}): "
                    f"{', '.join(unresolved_iprs)}"
                )

        target_list = list(targets)
        if not target_list:
            return HmmProfiles.empty()

        async def _fetch_hmm(pair: tuple[InterProDb, str]) -> bytes:
            ep = f"entry/{pair[0].to_api_str()}/{urllib.parse.quote(pair[1], safe=':')}"
            raw = await self.aget_bytes(ep, params={"annotation": "hmm"}, allow_404=True, decompress=True)
            return raw if (raw and HmmReader.sniff(raw)) else b""

        blobs: list[bytes] = self.map_concurrent(_fetch_hmm, target_list)
        missing = [f"{db.to_api_str()}:{acc}" for (db, acc), blob in zip(target_list, blobs, strict=True) if not blob]
        if missing:
            raise KeyError(f"InterPro HMM not found: {', '.join(missing)}")

        valid_pairs = [(acc.encode("ascii"), blob) for (_, acc), blob in zip(target_list, blobs, strict=True)]
        joined = b"\n".join(blob.rstrip(b"\r\n") + b"\n" for _, blob in valid_pairs)
        parsed_all = HmmProfiles.from_p7hmm(joined)
        if len(parsed_all) == len(valid_pairs):
            return self._canonicalize_parsed_hmms(parsed_all, [acc_b for acc_b, _ in valid_pairs])

        batches: list[HmmProfiles] = []
        for acc_b, blob in valid_pairs:
            sub = HmmProfiles.from_p7hmm(blob)
            if len(sub) > 0:
                batches.append(self._canonicalize_parsed_hmms(sub, [acc_b] * len(sub)))
        return HmmProfiles.concat(batches) if batches else HmmProfiles.empty()
