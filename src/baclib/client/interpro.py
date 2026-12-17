"""Binary-first EMBL-EBI InterPro v7 REST API client, SoA entry catalogs, and HMM retrieval.

Queries the EMBL-EBI InterPro v7 REST API (`https://www.ebi.ac.uk/interpro/api`) for protein
family, domain, and active-site metadata across InterPro (`IPR003439`) and 14 member signature
databases (`Pfam` `PF00005`, `NCBIfam`/`TIGRFAM` `NF000181`, `PANTHER`, `PIRSF`, `SFLD`,
`AntiFam`, `CATH-Gene3D`, `SUPERFAMILY`, `CDD`, `PROSITE`, `SMART`, `PRINTS`, `HAMAP`).

Key capabilities:

- **Canonical accession parsing & SoA filtering**:
  [`InterProEntries`][baclib.client.interpro.InterProEntries] normalizes versioned accessions
  and supports vectorized filtering by source database, entry classification, and exact Gene
  Ontology (`GO:`) term.
- **Lazy cursor search & exact counts**:
  [`InterProClient.count_entries`][baclib.client.interpro.InterProClient.count_entries] and
  [`InterProClient.search_entries`][baclib.client.interpro.InterProClient.search_entries]
  filter entries by keyword, `source_db`, `entry_type`, `go_term`, `signature_in`, or
  `integrated` umbrella ID.
- **Curated Profile-HMM hydration**:
  [`InterProClient.fetch_hmms`][baclib.client.interpro.InterProClient.fetch_hmms] resolves
  member or `IPR*` umbrella accessions into prioritized HMMER3 `.hmm` profiles and parses them
  directly into a contiguous [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] SoA batch.

No API key is required. Programmatic queries against `https://www.ebi.ac.uk/interpro/api` are
subject to EMBL-EBI's Terms of Use (`https://www.ebi.ac.uk/about/terms-of-use/`); default
pacing uses `polite_delay=0.1` s, `max_concurrency=4`, and retries on HTTP `408`/`429`/`5xx`.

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
    assert len(entries.filter_type(InterProType.DOMAIN).filter_go_term("GO:0005524")) == 1
    assert entries[0].member_accessions == b"PF00005"
    ```

    Fetch InterPro entry metadata and curated HMMER3 profiles over the network:

    <!-- live-network -->
    ```python
    from baclib.client.interpro import InterProClient

    with InterProClient() as client:
        entries = client.fetch_entries(["IPR003439", "PF00005"])
        hmms = client.fetch_hmms(["PF00005"])
        assert len(entries) == 2
        assert len(hmms) == 1
    ```
"""

import re
import urllib.parse
from collections.abc import Iterable, Mapping, Sequence
from enum import IntEnum
from json import loads as json_loads
from typing import Any, ClassVar, Self

import numpy as np

from baclib.client.base import Client
from baclib.io.hmm import HmmReader
from baclib.seq.align.hmm import HmmProfiles
from baclib.struct import Batch, Column, View
from baclib.types import Types


class InterProDb(IntEnum):
    """Canonical InterPro and member-database identifier codes (`uint8` column representation).

    Encodes InterPro (`INTERPRO = 1`) and 14 integrated member signature databases (`PFAM`,
    `NCBIFAM`, `PANTHER`, `PIRSF`, `SFLD`, `ANTIFAM`, `CATHGENE3D`, `SSF`, `CDD`, `PROFILE`,
    `SMART`, `PROSITE`, `PRINTS`, `HAMAP`).
    """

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
        """Whether EBI InterPro serves HMMER3 ASCII `.hmm` profiles (`?annotation=hmm`) for this database."""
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
        """Return the lowercase EBI InterPro v7 REST `source_db` path slug.

        Returns:
            API path slug such as `"interpro"`, `"pfam"`, or `"ncbifam"`, or `""` for
            `InterProDb.UNKNOWN`.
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
    def from_str(cls, raw: str | bytes | InterProDb | int | None) -> InterProDb:
        """Parse an InterPro `source_database` slug, alias, or integer code into `InterProDb`.

        Recognizes aliases including `"ipr"`, `"tigrfam"`/`"tigrfams"` (`NCBIFAM`),
        `"gene3d"`/`"cath-gene3d"` (`CATHGENE3D`), `"superfamily"` (`SSF`), and
        `"prosite_profiles"` (`PROFILE`).

        Args:
            raw: Database slug string/bytes, integer code `0..15`, existing `InterProDb`, or `None`.

        Returns:
            Matching [`InterProDb`][baclib.client.interpro.InterProDb], or `InterProDb.UNKNOWN`.
        """
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, int) and not isinstance(raw, bool):
            return cls(raw) if 0 <= raw <= 15 else cls.UNKNOWN
        if not raw:
            return cls.UNKNOWN
        norm = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)).strip().lower()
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
    """Standardized InterPro entry classification type (`uint8` column representation).

    Distinguishes families, domains, homologous superfamilies, repeats, functional sites, and
    post-translational modifications (`PTM`).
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
        """Return the EBI InterPro v7 REST `type` query filter string.

        Returns:
            Lowercase filter token (e.g. `"family"`, `"domain"`, `"ptms"`), or `""` for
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
    def from_str(cls, raw: str | bytes | InterProType | int | None) -> InterProType:
        """Parse an InterPro `type` string or integer code into an `InterProType` member.

        Args:
            raw: Type name string/bytes (hyphens/spaces normalized to underscores), integer
                code `0..8`, existing `InterProType`, or `None`.

        Returns:
            Matching [`InterProType`][baclib.client.interpro.InterProType], or
            `InterProType.UNKNOWN`.
        """
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, int) and not isinstance(raw, bool):
            return cls(raw) if 0 <= raw <= 8 else cls.UNKNOWN
        if not raw:
            return cls.UNKNOWN
        norm = (
            (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw))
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
    """Zero-copy scalar cursor over a record in [`InterProEntries`][baclib.client.interpro.InterProEntries].

    Attributes:
        accession: Canonical unversioned accession bytes (e.g. `b"IPR003439"`, `b"PF00005"`).
        short_name: Short mnemonic entry name bytes.
        name: Full descriptive entry name bytes.
        source_db: Originating database as [`InterProDb`][baclib.client.interpro.InterProDb].
        entry_type: Classification as [`InterProType`][baclib.client.interpro.InterProType].
        integrated_ipr: Parent `IPR*` umbrella accession bytes for member signatures, or `b""`.
        member_accessions: Semicolon-delimited (`;`) member signature accessions ordered by
            `DEFAULT_MEMBER_PRIORITY`.
        go_terms: Semicolon-delimited (`;`) `GO:#######` Gene Ontology identifiers.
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


class InterProEntries(Batch[InterProEntry]):
    """Contiguous Structure-of-Arrays (SoA) batch of InterPro and member-database entries.

    Attributes:
        RE_IPR: Regex matching versioned or unversioned InterPro (`IPR*`) accessions.
        RE_PFAM: Regex matching Pfam (`PF*`) accessions.
        RE_NCBIFAM: Regex matching NCBIfam (`NF*`) and TIGRFAM (`TIGR*`) accessions.
        RE_PANTHER: Regex matching PANTHER family/subfamily (`PTHR*[:SF*]`) accessions.
        RE_PIRSF: Regex matching PIRSF (`PIRSF*`) accessions.
        RE_SFLD: Regex matching SFLD (`SFLD*`) accessions.
        RE_ANTIFAM: Regex matching AntiFam (`ANF*`) accessions.
        RE_CATH: Regex matching CATH-Gene3D (`G3DSA:w.x.y.z`) accessions.
        RE_SSF: Regex matching SUPERFAMILY (`SSF*`) accessions.
        RE_SMART: Regex matching SMART (`SM*`) accessions.
        RE_CDD: Regex matching CDD (`cd*`, `COG*`, `PRK*`, etc.) accessions.
        RE_HAMAP: Regex matching HAMAP (`MF_*`) accessions.
        RE_PRINTS: Regex matching PRINTS (`PR*`) accessions.
        RE_PROSITE: Regex matching PROSITE (`PS*`) accessions.
        RE_GENERIC_VER: Fallback regex stripping trailing `.version` suffixes.
        DEFAULT_MEMBER_PRIORITY: Default member-database precedence order used when flattening
            `member_databases` mappings.
        accessions: 1D fixed-width byte array of canonical entry accessions.
        short_names: 1D fixed-width byte array of short names.
        names: 1D fixed-width byte array of full entry descriptions.
        source_dbs: 1D `uint8` array of [`InterProDb`][baclib.client.interpro.InterProDb] codes.
        entry_types: 1D `uint8` array of [`InterProType`][baclib.client.interpro.InterProType]
            codes.
        integrated_iprs: 1D fixed-width byte array of parent `IPR*` umbrella accessions.
        member_accessions: 1D fixed-width byte array of `;`-delimited member accessions.
        go_terms: 1D fixed-width byte array of `;`-delimited `GO:` identifiers.
    """

    RE_IPR: ClassVar[re.Pattern[str]] = re.compile(r"^(IPR\d+)(?:\.\d+)?$", re.IGNORECASE)
    RE_PFAM: ClassVar[re.Pattern[str]] = re.compile(r"^(PF\d+)(?:\.\d+)?$", re.IGNORECASE)
    RE_NCBIFAM: ClassVar[re.Pattern[str]] = re.compile(r"^((?:NF|TIGR)\d+)(?:\.\d+)?$", re.IGNORECASE)
    RE_PANTHER: ClassVar[re.Pattern[str]] = re.compile(r"^(PTHR\d+(?::SF\d+)?)(?:\..+)?$", re.IGNORECASE)
    RE_PIRSF: ClassVar[re.Pattern[str]] = re.compile(r"^(PIRSF\d+)(?:\.\d+)?$", re.IGNORECASE)
    RE_SFLD: ClassVar[re.Pattern[str]] = re.compile(r"^(SFLD[A-Z0-9]\d+)(?:\.\d+)?$", re.IGNORECASE)
    RE_ANTIFAM: ClassVar[re.Pattern[str]] = re.compile(r"^(ANF\d+)(?:\.\d+)?$", re.IGNORECASE)
    RE_CATH: ClassVar[re.Pattern[str]] = re.compile(r"^G3DSA:([0-9]+(?:\.[0-9]+){3})$", re.IGNORECASE)
    RE_SSF: ClassVar[re.Pattern[str]] = re.compile(r"^(SSF\d+)(?:\.\d+)?$", re.IGNORECASE)
    RE_SMART: ClassVar[re.Pattern[str]] = re.compile(r"^(SM\d+)(?:\.\d+)?$", re.IGNORECASE)
    RE_CDD: ClassVar[re.Pattern[str]] = re.compile(r"^((?:cd|COG|PRK|CHL|PLN|PHA|PTZ|sd)\d+)(?:\.\d+)?$", re.IGNORECASE)
    RE_HAMAP: ClassVar[re.Pattern[str]] = re.compile(r"^(MF_\d+)(?:\.\d+)?$", re.IGNORECASE)
    RE_PRINTS: ClassVar[re.Pattern[str]] = re.compile(r"^(PR\d+)(?:\.\d+)?$", re.IGNORECASE)
    RE_PROSITE: ClassVar[re.Pattern[str]] = re.compile(r"^(PS\d+)(?:\.\d+)?$", re.IGNORECASE)
    RE_GENERIC_VER: ClassVar[re.Pattern[str]] = re.compile(r"^([A-Za-z0-9_:-]+?)\.\d+$")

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
        source_db: InterProDb | str | bytes | int | None = None,
    ) -> tuple[InterProDb, str]:
        """Resolve `(InterProDb, canonical_accession)` from a raw or `'db:accession'` token.

        Strips `.version` suffixes from versioned signatures (e.g. `"PF00005.31"` ->
        `(InterProDb.PFAM, "PF00005")`) while preserving four-part CATH-Gene3D identifiers
        (`"G3DSA:3.40.50.300"`).

        Args:
            raw: Accession string or UTF-8 bytes, optionally prefixed with `"{source_db}:"`.
            source_db: Optional explicit database hint overriding prefix inference.

        Returns:
            Tuple of `(InterProDb, canonical_unversioned_accession)`, or
            `(InterProDb.UNKNOWN, raw_stripped)` when unrecognized.
        """
        s = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)).strip()
        if not s:
            return InterProDb.UNKNOWN, ""

        explicit_db = InterProDb.from_str(source_db) if source_db is not None else InterProDb.UNKNOWN
        if ":" in s:
            lhs, _, rhs = s.partition(":")
            cand_db = InterProDb.from_str(lhs)
            if cand_db != InterProDb.UNKNOWN and rhs.strip():
                if explicit_db == InterProDb.UNKNOWN:
                    explicit_db = cand_db
                s = rhs.strip()

        if m := cls.RE_CATH.match(s):
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.CATHGENE3D), f"G3DSA:{m.group(1)}"
        if m := cls.RE_PANTHER.match(s):
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.PANTHER), m.group(1).upper()
        if m := cls.RE_IPR.match(s):
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.INTERPRO), m.group(1).upper()
        if m := cls.RE_PFAM.match(s):
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.PFAM), m.group(1).upper()
        if m := cls.RE_NCBIFAM.match(s):
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.NCBIFAM), m.group(1).upper()
        if m := cls.RE_PIRSF.match(s):
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.PIRSF), m.group(1).upper()
        if m := cls.RE_SFLD.match(s):
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.SFLD), m.group(1).upper()
        if m := cls.RE_ANTIFAM.match(s):
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.ANTIFAM), m.group(1).upper()
        if m := cls.RE_SSF.match(s):
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.SSF), m.group(1).upper()
        if m := cls.RE_SMART.match(s):
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.SMART), m.group(1).upper()
        if m := cls.RE_CDD.match(s):
            tok = m.group(1)
            canon = tok.lower() if tok[:2].lower() in ("cd", "sd") else tok.upper()
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.CDD), canon
        if m := cls.RE_HAMAP.match(s):
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.HAMAP), m.group(1).upper()
        if m := cls.RE_PRINTS.match(s):
            return (explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.PRINTS), m.group(1).upper()
        if m := cls.RE_PROSITE.match(s):
            db = explicit_db if explicit_db != InterProDb.UNKNOWN else InterProDb.PROFILE
            return db, m.group(1).upper()

        if explicit_db != InterProDb.UNKNOWN:
            if explicit_db != InterProDb.CATHGENE3D and (mv := cls.RE_GENERIC_VER.match(s)):
                return explicit_db, mv.group(1)
            return explicit_db, s
        return InterProDb.UNKNOWN, s

    @classmethod
    def _extract_member_accessions(cls, raw_members: Any) -> bytes:
        """Flatten an InterPro `member_databases` mapping or sequence into `;`-delimited canonical accessions."""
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
        """Flatten an InterPro `go_terms` sequence into `;`-delimited `GO:#######` byte tokens."""
        if not raw_go or not isinstance(raw_go, Sequence) or isinstance(raw_go, (str, bytes)):
            return b""
        seen: dict[bytes, None] = {}
        for item in raw_go:
            tok_raw = item.get("identifier") if isinstance(item, Mapping) else item
            if b_tok := Client._clean_bytes(tok_raw, collapse_whitespace=True):
                seen.setdefault(b_tok, None)
        return b";".join(seen)

    @classmethod
    def from_raw_dicts(cls, items: Iterable[Mapping[str, Any]]) -> Self:
        """Pack EBI InterPro v7 entry JSON dictionaries into an `InterProEntries` SoA batch.

        Accepts both top-level search result items (`{"metadata": {...}, "extra_fields": {...}}`)
        and unwrapped metadata objects.

        Args:
            items: Iterable of JSON mappings returned by `/entry/{source_db}` endpoints.

        Returns:
            Contiguous [`InterProEntries`][baclib.client.interpro.InterProEntries] batch.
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
                full_name_b = Client._clean_bytes(raw_name.get("name"), collapse_whitespace=True)
                short_name_b = Client._clean_bytes(
                    raw_name.get("short") or meta.get("short_name") or extra.get("short_name"),
                    collapse_whitespace=True,
                )
            else:
                full_name_b = Client._clean_bytes(raw_name, collapse_whitespace=True)
                short_name_b = Client._clean_bytes(
                    meta.get("short_name") or extra.get("short_name"), collapse_whitespace=True
                )

            entry_t = InterProType.from_str(meta.get("type"))

            raw_int = meta.get("integrated")
            if isinstance(raw_int, Mapping):
                int_ipr_b = Client._clean_bytes(raw_int.get("accession"), collapse_whitespace=True).upper()
            else:
                int_ipr_b = Client._clean_bytes(raw_int, collapse_whitespace=True).upper()

            mem_b = cls._extract_member_accessions(meta.get("member_databases"))
            go_b = cls._extract_go_terms(meta.get("go_terms"))

            acc_list.append(
                canon_acc.encode("ascii", errors="ignore") or Client._clean_bytes(raw_acc, collapse_whitespace=True)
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

    def filter_source(self, source_db: InterProDb | str | bytes | int) -> Self:
        """Return the subset of entries belonging to `source_db`.

        Args:
            source_db: Target [`InterProDb`][baclib.client.interpro.InterProDb] enum, slug, or
                integer code.

        Returns:
            Filtered [`InterProEntries`][baclib.client.interpro.InterProEntries] batch.
        """
        if len(self) == 0:
            return self
        target = int(InterProDb.from_str(source_db))
        return self._get_slice(np.flatnonzero(self.source_dbs == target))

    def filter_type(self, entry_type: InterProType | str | bytes | int) -> Self:
        """Return the subset of entries matching `entry_type`.

        Args:
            entry_type: Target [`InterProType`][baclib.client.interpro.InterProType] enum,
                slug (e.g. `"family"`, `"domain"`), or integer code.

        Returns:
            Filtered [`InterProEntries`][baclib.client.interpro.InterProEntries] batch.
        """
        if len(self) == 0:
            return self
        target = int(InterProType.from_str(entry_type))
        return self._get_slice(np.flatnonzero(self.entry_types == target))

    def filter_go_term(self, go_term: str | bytes) -> Self:
        """Return the subset of entries annotated with exact Gene Ontology term `go_term`.

        Performs vectorized byte-window matching on `;`-bounded tokens so partial prefix
        collisions cannot match.

        Args:
            go_term: Exact Gene Ontology identifier string or bytes (e.g. `"GO:0005524"`).

        Returns:
            Filtered [`InterProEntries`][baclib.client.interpro.InterProEntries] batch.
        """
        n = len(self)
        if n == 0:
            return self
        tok = (go_term.encode("ascii") if isinstance(go_term, str) else bytes(go_term)).strip().upper()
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
    """Rate-limited HTTP/1.1 keep-alive client for EMBL-EBI InterPro v7 metadata and Profile-HMMs.

    Attributes:
        DEFAULT_BASE_URL: Default EMBL-EBI InterPro v7 API root URL
            (`https://www.ebi.ac.uk/interpro/api`).
        DEFAULT_PAGE_SIZE: Default page size (`200`, the EBI server maximum) for cursor
            pagination in [`search_entries`][baclib.client.interpro.InterProClient.search_entries].
        DEFAULT_HMM_SOURCES: Default prioritized HMMER3 member databases
            (`NCBIFAM`, `PFAM`, `PANTHER`) used when expanding `IPR*` umbrella accessions.
        RETRY_STATUSES: HTTP status codes retried automatically (`408`, `429`, `502`, `503`, `504`).

    Examples:
        <!-- live-network -->
        ```python
        from baclib.client.interpro import InterProClient, InterProDb

        with InterProClient() as client:
            n = client.count_entries(query="ATP-binding", source_db=InterProDb.PFAM)
            assert n >= 1
        ```
    """

    DEFAULT_BASE_URL: ClassVar[str] = "https://www.ebi.ac.uk/interpro/api"
    DEFAULT_PAGE_SIZE: ClassVar[int] = 200
    DEFAULT_HMM_SOURCES: ClassVar[tuple[InterProDb, ...]] = (
        InterProDb.NCBIFAM,
        InterProDb.PFAM,
        InterProDb.PANTHER,
    )
    RETRY_STATUSES: ClassVar[tuple[int, ...]] = (408, 429, 502, 503, 504)

    def __init__(
        self,
        *,
        base_url: str | bytes = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        max_concurrency: int = 4,
        polite_delay: float = 0.1,
        max_retries: int = 4,
        retry_backoff: float = 1.5,
        recorder: Any | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            user_agent="baclib-interpro-client/0.1",
            timeout=timeout,
            max_concurrency=max_concurrency,
            polite_delay=polite_delay,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            retry_statuses=self.RETRY_STATUSES,
            recorder=recorder,
        )

    @classmethod
    def _normalize_hmm_sources(
        cls,
        sources: Sequence[InterProDb | str | bytes | int] | None,
    ) -> tuple[InterProDb, ...]:
        """Validate and deduplicate an ordered sequence of HMMER3-capable member databases."""
        if sources is None:
            return cls.DEFAULT_HMM_SOURCES
        resolved: dict[InterProDb, None] = {}
        for s in sources:
            db = InterProDb.from_str(s)
            if db == InterProDb.UNKNOWN or not db.has_hmmer3_profile:
                raise ValueError(
                    f"Database {s!r} does not provide HMMER3 '.hmm' profiles via InterPro '?annotation=hmm'."
                )
            resolved.setdefault(db, None)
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
        """Fetch JSON from InterPro, returning `None` on `HTTP 204 No Content` (or `404` when `allow_404=True`)."""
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

    @staticmethod
    def _build_entry_search_params(
        *,
        query: str | bytes | None = None,
        source_db: InterProDb = InterProDb.INTERPRO,
        entry_type: InterProType | str | bytes | int | None = None,
        go_term: str | bytes | None = None,
        go_category: str | bytes | None = None,
        signature_in: InterProDb | str | bytes | int | None = None,
        integrated: str | bytes | None = None,
        page_size: int = 200,
        include_short_name: bool = True,
    ) -> dict[str, str]:
        params: dict[str, str] = {"page_size": str(max(1, min(int(page_size), 200)))}
        if include_short_name:
            params["extra_fields"] = "short_name"
        if query is not None and (q_str := Client._to_str(query).strip()):
            params["search"] = q_str
        if entry_type is not None:
            t_enum = InterProType.from_str(entry_type)
            if t_enum == InterProType.UNKNOWN:
                raise ValueError(f"Unknown InterPro entry_type {entry_type!r}.")
            params["type"] = t_enum.to_api_str()
        if go_term is not None and (go_str := Client._to_str(go_term).strip()):
            params["go_term"] = go_str.upper()
        if go_category is not None and (cat_str := Client._to_str(go_category).strip()):
            params["go_category"] = cat_str.lower()
        if signature_in is not None:
            sig_db = InterProDb.from_str(signature_in)
            if sig_db in (InterProDb.UNKNOWN, InterProDb.INTERPRO):
                raise ValueError(f"signature_in must be a valid member database, got {signature_in!r}.")
            if source_db != InterProDb.INTERPRO:
                raise ValueError("signature_in filter is only supported when source_db='interpro'.")
            params["signature_in"] = sig_db.to_api_str()
        if integrated is not None and (int_str := Client._to_str(integrated).strip()):
            if source_db == InterProDb.INTERPRO:
                raise ValueError("integrated filter is only supported when querying a member database.")
            params["integrated"] = int_str
        return params

    @staticmethod
    def _coerce_accessions_seq(accessions: str | bytes | Sequence[str | bytes] | Types.BytesArray) -> Sequence[Any]:
        if isinstance(accessions, (str, bytes, np.bytes_)):
            return (accessions,)
        return accessions.tolist() if isinstance(accessions, np.ndarray) else accessions

    def fetch_entries(
        self,
        accessions: str | bytes | Sequence[str | bytes] | Types.BytesArray,
        *,
        allow_missing: bool = False,
    ) -> InterProEntries:
        """Concurrently fetch InterPro or member-database entries by accession.

        Automatically routes each accession to `/entry/{source_db}/{accession}` using
        [`InterProEntries.parse_accession`][baclib.client.interpro.InterProEntries.parse_accession].

        Args:
            accessions: Single accession (`"IPR003439"`, `"PF00005.31"`, `"ncbifam:NF000181"`),
                sequence of accessions, or 1D `BytesArray`.
            allow_missing: If `False` (default), raise `ValueError` for unrecognized accessions
                or HTTP 404/204 misses; if `True`, silently skip missing entries.

        Returns:
            Contiguous [`InterProEntries`][baclib.client.interpro.InterProEntries] batch.

        Raises:
            ValueError: If any accession cannot be parsed or is not found when
                `allow_missing=False`.
        """
        raw_seq = self._coerce_accessions_seq(accessions)
        targets: list[tuple[InterProDb, str]] = []
        seen: set[tuple[InterProDb, str]] = set()
        invalid: list[str] = []

        for item in raw_seq:
            raw_tok = self._to_str(item).strip()
            if not raw_tok:
                continue
            db, canon = InterProEntries.parse_accession(raw_tok)
            if db == InterProDb.UNKNOWN or not canon:
                invalid.append(raw_tok)
                continue
            key = (db, canon)
            if key not in seen:
                seen.add(key)
                targets.append(key)

        if invalid and not allow_missing:
            raise ValueError(f"Unrecognized InterPro accession(s): {', '.join(invalid)}")
        if not targets:
            return InterProEntries.empty()

        payloads = self.map_concurrent(
            lambda pair: self._get_interpro_json(
                f"entry/{pair[0].to_api_str()}/{urllib.parse.quote(pair[1], safe=':')}",
                allow_404=True,
            ),
            targets,
        )

        missing = [
            f"{db.to_api_str()}:{acc}" for (db, acc), data in zip(targets, payloads, strict=True) if data is None
        ]
        if missing and not allow_missing:
            raise ValueError(f"InterPro entries not found (HTTP 404/204): {', '.join(missing)}")

        valid_dicts = [d for d in payloads if d is not None]
        return InterProEntries.from_raw_dicts(valid_dicts) if valid_dicts else InterProEntries.empty()

    def count_entries(
        self,
        *,
        query: str | bytes | None = None,
        source_db: InterProDb | str | bytes | int = InterProDb.INTERPRO,
        entry_type: InterProType | str | bytes | int | None = None,
        go_term: str | bytes | None = None,
        go_category: str | bytes | None = None,
        signature_in: InterProDb | str | bytes | int | None = None,
        integrated: str | bytes | None = None,
    ) -> int:
        """Return the exact server-side entry count matching the search filters.

        Issues a single lightweight request with `page_size=1` and zero cursor pagination.

        Args:
            query: Optional free-text search string passed as `search`.
            source_db: Target InterPro or member database (defaults to `InterProDb.INTERPRO`).
            entry_type: Optional entry classification filter (e.g. `InterProType.DOMAIN`).
            go_term: Optional exact `GO:` identifier filter.
            go_category: Optional Gene Ontology aspect (`"biological_process"`,
                `"molecular_function"`, or `"cellular_component"`).
            signature_in: Optional member database filter (valid only when
                `source_db=InterProDb.INTERPRO`).
            integrated: Optional parent `IPR*` umbrella accession filter (valid only when
                querying a member database).

        Returns:
            Integer count of matching entries (`0` on HTTP 204/404).

        Raises:
            ValueError: If `source_db`, `entry_type`, or `signature_in` is invalid or mutually
                incompatible with `source_db`.
        """
        db = InterProDb.from_str(source_db)
        if db == InterProDb.UNKNOWN:
            raise ValueError(f"Unknown InterPro source_db {source_db!r}.")
        params = self._build_entry_search_params(
            query=query,
            source_db=db,
            entry_type=entry_type,
            go_term=go_term,
            go_category=go_category,
            signature_in=signature_in,
            integrated=integrated,
            page_size=1,
            include_short_name=False,
        )
        data = self._get_interpro_json(f"entry/{db.to_api_str()}", params=params, allow_404=True)
        return int(data.get("count", 0)) if data is not None else 0

    def search_entries(
        self,
        *,
        query: str | bytes | None = None,
        source_db: InterProDb | str | bytes | int = InterProDb.INTERPRO,
        entry_type: InterProType | str | bytes | int | None = None,
        go_term: str | bytes | None = None,
        go_category: str | bytes | None = None,
        signature_in: InterProDb | str | bytes | int | None = None,
        integrated: str | bytes | None = None,
        limit: int | None = 200,
    ) -> InterProEntries:
        """Search `/entry/{source_db}` with cursor pagination and pack results into `InterProEntries`.

        Follows EBI `next` pagination URLs lazily until exhausted or `limit` entries have been
        collected.

        Args:
            query: Optional free-text search term passed as `search`.
            source_db: Target InterPro or member database (defaults to `InterProDb.INTERPRO`).
            entry_type: Optional classification filter (`InterProType` or string slug).
            go_term: Optional exact `GO:` identifier filter.
            go_category: Optional Gene Ontology aspect filter.
            signature_in: Optional member database filter (only valid with
                `source_db=InterProDb.INTERPRO`).
            integrated: Optional `IPR*` umbrella filter (only valid when querying a member
                database).
            limit: Maximum number of entries to retrieve (defaults to `200`; pass `None` to
                paginate through all matches).

        Returns:
            Contiguous [`InterProEntries`][baclib.client.interpro.InterProEntries] batch.

        Raises:
            ValueError: If `source_db`, `entry_type`, or cross-database filter arguments are
                invalid.
        """
        if limit is not None and limit <= 0:
            return InterProEntries.empty()
        db = InterProDb.from_str(source_db)
        if db == InterProDb.UNKNOWN:
            raise ValueError(f"Unknown InterPro source_db {source_db!r}.")

        init_page_size = min(int(limit), self.DEFAULT_PAGE_SIZE) if limit is not None else self.DEFAULT_PAGE_SIZE
        params: Mapping[str, str] | None = self._build_entry_search_params(
            query=query,
            source_db=db,
            entry_type=entry_type,
            go_term=go_term,
            go_category=go_category,
            signature_in=signature_in,
            integrated=integrated,
            page_size=init_page_size,
            include_short_name=True,
        )

        cur_endpoint: str | None = f"entry/{db.to_api_str()}"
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
        """Rewrite `HmmProfiles.accessions` to canonical unversioned accessions while preserving `.hmm` `NAME` in `ids`."""
        if len(profs) == 0:
            return profs
        canon_arr = np.array(list(canonical_accessions), dtype="S")
        ids_arr = np.where(profs.ids == b"", canon_arr, profs.ids)
        return profs.replace(ids=ids_arr, accessions=canon_arr)

    def _fetch_single_hmm_bytes(self, db: InterProDb, canon_acc: str) -> bytes:
        """Fetch decompressed HMMER3 `.hmm` bytes for a single canonical member accession (`b''` on 404/204)."""
        ep = f"entry/{db.to_api_str()}/{urllib.parse.quote(canon_acc, safe=':')}"
        raw = self.get_bytes(ep, params={"annotation": "hmm"}, allow_404=True, decompress=True)
        return raw if (raw and HmmReader.sniff(raw)) else b""

    def resolve_hmm_targets(
        self,
        accessions: str | bytes | Sequence[str | bytes] | Types.BytesArray,
        *,
        sources: Sequence[InterProDb | str | bytes | int] | None = None,
        prefer_single: bool = False,
        allow_missing: bool = False,
    ) -> list[tuple[InterProDb, str]]:
        """Resolve member and `IPR*` umbrella accessions into deduplicated HMMER3 download targets.

        Expands `IPR*` umbrella entries via `/entry/interpro/{ipr}` into member signatures
        belonging to `sources`, preserving the precedence order of `sources`.

        Args:
            accessions: One or more member (`PF00005`, `NF000181`) or umbrella (`IPR003439`)
                accessions.
            sources: Ordered sequence of HMMER3-capable member databases used to expand `IPR*`
                umbrellas. Defaults to `DEFAULT_HMM_SOURCES` (`NCBIFAM`, `PFAM`, `PANTHER`).
            prefer_single: If `True`, stop expanding an `IPR*` entry after the highest-priority
                source database with at least one signature is matched.
            allow_missing: If `True`, ignore unsupported accessions and unresolved `IPR*`
                umbrellas instead of raising `ValueError`.

        Returns:
            Deduplicated list of `(InterProDb, canonical_accession)` pairs ready for HMM
            download.

        Raises:
            ValueError: If `sources` contains a non-HMMER3 database or if any input cannot be
                resolved when `allow_missing=False`.
        """
        resolved_sources = self._normalize_hmm_sources(sources)
        raw_seq = self._coerce_accessions_seq(accessions)

        parsed_inputs: list[tuple[InterProDb, str, str]] = []
        ipr_keys: list[str] = []
        ipr_seen: set[str] = set()
        invalid: list[str] = []

        for item in raw_seq:
            raw_tok = self._to_str(item).strip()
            if not raw_tok:
                continue
            db, canon = InterProEntries.parse_accession(raw_tok)
            if db == InterProDb.INTERPRO:
                parsed_inputs.append((db, canon, raw_tok))
                if canon not in ipr_seen:
                    ipr_seen.add(canon)
                    ipr_keys.append(canon)
            elif db != InterProDb.UNKNOWN and db.has_hmmer3_profile and canon:
                parsed_inputs.append((db, canon, raw_tok))
            else:
                invalid.append(raw_tok)

        if invalid and not allow_missing:
            raise ValueError(f"Accession(s) do not map to an HMMER3-backed InterPro database: {', '.join(invalid)}")

        ipr_map: dict[str, dict[str, Any] | None] = {}
        if ipr_keys:
            ipr_payloads = self.map_concurrent(
                lambda ipr: self._get_interpro_json(f"entry/interpro/{ipr}", allow_404=True),
                ipr_keys,
            )
            ipr_map = dict(zip(ipr_keys, ipr_payloads, strict=True))

        targets: dict[tuple[InterProDb, str], None] = {}
        unresolved_iprs: list[str] = []

        for db, canon, _ in parsed_inputs:
            if db != InterProDb.INTERPRO:
                targets.setdefault((db, canon), None)
                continue

            payload = ipr_map.get(canon)
            meta = payload.get("metadata") if isinstance(payload, Mapping) else None
            members = meta.get("member_databases") if isinstance(meta, Mapping) else None
            if not isinstance(members, Mapping):
                unresolved_iprs.append(canon)
                continue

            db_to_accs: dict[InterProDb, list[str]] = {}
            for raw_db_name, sig_map in members.items():
                m_db = InterProDb.from_str(raw_db_name)
                if m_db not in resolved_sources or not isinstance(sig_map, Mapping):
                    continue
                for raw_sig_acc in sig_map:
                    _, sig_canon = InterProEntries.parse_accession(str(raw_sig_acc), source_db=m_db)
                    if sig_canon:
                        db_to_accs.setdefault(m_db, []).append(sig_canon)

            matched_for_ipr = False
            for prio_db in resolved_sources:
                if sig_list := db_to_accs.get(prio_db):
                    for sig_canon in sig_list:
                        targets.setdefault((prio_db, sig_canon), None)
                    matched_for_ipr = True
                    if prefer_single:
                        break

            if not matched_for_ipr:
                unresolved_iprs.append(canon)

        if unresolved_iprs and not allow_missing:
            src_names = ", ".join(s.to_api_str() for s in resolved_sources)
            raise ValueError(
                f"InterPro umbrella accession(s) missing or have no member HMMs in ({src_names}): "
                f"{', '.join(unresolved_iprs)}"
            )

        return list(targets)

    def fetch_hmms(
        self,
        accessions: str | bytes | Sequence[str | bytes] | Types.BytesArray,
        *,
        sources: Sequence[InterProDb | str | bytes | int] | None = None,
        prefer_single: bool = False,
        allow_missing: bool = False,
    ) -> HmmProfiles:
        """Concurrently fetch curated HMMER3 Profile-HMMs into an `HmmProfiles` SoA batch.

        Supports direct member accessions (`PF00005`, `NF000181`, `PTHR*`) as well as `IPR*`
        umbrella accessions expanded through
        [`resolve_hmm_targets`][baclib.client.interpro.InterProClient.resolve_hmm_targets].
        Canonicalizes `HmmProfiles.accessions` to unversioned accessions while preserving each
        model's `.hmm` `NAME` field in `HmmProfiles.ids`.

        Args:
            accessions: Single accession, sequence of accessions, or 1D `BytesArray`.
            sources: Ordered HMMER3 member databases consulted when expanding `IPR*` umbrellas.
            prefer_single: If `True`, keep only the highest-priority member database per `IPR*`.
            allow_missing: If `True`, skip missing or non-HMMER3 entries instead of raising.

        Returns:
            Contiguous [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch ready for SIMD
            profile-HMM scanning.

        Raises:
            ValueError: If any target fails resolution or returns no valid HMMER3 payload when
                `allow_missing=False`.

        Examples:
            <!-- live-network -->
            ```python
            from baclib.client.interpro import InterProClient, InterProDb

            with InterProClient() as client:
                hmms = client.fetch_hmms(
                    ["IPR003439"],
                    sources=[InterProDb.PFAM],
                    prefer_single=True,
                )
                assert len(hmms) >= 1
            ```
        """
        targets = self.resolve_hmm_targets(
            accessions,
            sources=sources,
            prefer_single=prefer_single,
            allow_missing=allow_missing,
        )
        if not targets:
            return HmmProfiles.empty()

        raw_blobs = self.map_concurrent(
            lambda pair: self._fetch_single_hmm_bytes(pair[0], pair[1]),
            targets,
        )

        missing = [f"{db.to_api_str()}:{acc}" for (db, acc), blob in zip(targets, raw_blobs, strict=True) if not blob]
        if missing and not allow_missing:
            raise ValueError(f"HMMER3 profile(s) not found on InterPro: {', '.join(missing)}")

        valid_pairs = [(acc.encode("ascii"), blob) for (_, acc), blob in zip(targets, raw_blobs, strict=True) if blob]
        if not valid_pairs:
            return HmmProfiles.empty()

        # Fast single-FFI parse across the concatenated HMMER3 stream when each blob contains one model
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
