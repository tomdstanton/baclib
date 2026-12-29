"""[NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 and [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) Nucleotide (nuccore) REST clients and models.

Provides two complementary NCBI clients:

- [`NcbiDatasetsClient`][baclib.client.ncbi.NcbiDatasetsClient] queries NCBI Datasets v2 for
  RefSeq and [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) prokaryotic assembly metadata
  ([`AssemblyReports`][baclib.client.ncbi.AssemblyReports]) and extracts ZIP archives in memory
  into [`Seqs`][baclib.seq.models.Seqs], [`Features`][baclib.seq.models.Features], and
  [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs].
- [`NcbiNuccoreClient`][baclib.client.ncbi.NcbiNuccoreClient] queries NCBI Entrez E-utilities
  for INSDC nucleotide accessions with optional server-side 1-based coordinate slicing and
  strand selection parsed by [`NuccoreQuery`][baclib.client.ncbi.NuccoreQuery].

Both clients automatically read the optional `NCBI_API_KEY` environment variable (or an explicit
`api_key` argument) and adjust default `polite_delay` spacing accordingly: 0.11 s with a key
(0.22 s anonymous) on Datasets v2, and 0.12 s with a key (0.35 s anonymous) on E-utilities.

Examples:
    Parse coordinate-sliced nuccore queries and pack assembly reports offline:

    ```python
    from baclib.client.ncbi import AssemblyLevel, AssemblyReports, NuccoreQuery
    from baclib.interval import Strand

    q = NuccoreQuery.parse("NC_000913.3:2098447-2115600(-)")
    assert q.accession == "NC_000913.3"
    assert (q.seq_start, q.seq_stop, q.strand) == (2098447, 2115600, Strand.REVERSE)

    reports = AssemblyReports.from_raw_dicts(
        [
            {
                "accession": "GCF_000005845.2",
                "organism": {"organism_name": "Escherichia coli str. K-12 substr. MG1655", "tax_id": 511145},
                "assembly_info": {"assembly_level": "Complete Genome"},
                "assembly_stats": {"number_of_contigs": 1, "total_sequence_length": 4641652},
            }
        ]
    )
    assert reports[0].assembly_level == AssemblyLevel.COMPLETE_GENOME
    assert reports[0].total_length == 4641652
    ```

    Fetch RefSeq assembly metadata and annotated GenBank records over the network:

    <!-- live-network -->
    ```python
    from baclib.client.ncbi import NcbiDatasetsClient, NcbiNuccoreClient

    with NcbiDatasetsClient() as datasets:
        reports = datasets.fetch_reports(["GCF_000005845.2"])
        assert len(reports) == 1

    with NcbiNuccoreClient() as nuccore:
        region = nuccore.fetch_annotated_seqs("NC_000913.3:1-5000")
        assert len(region) == 1
    ```
"""

import asyncio
import io
import re
import urllib.parse
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from enum import IntEnum
from typing import Any, ClassVar, Literal, Self
from urllib.error import HTTPError

import numpy as np

from baclib.client.base import Client
from baclib.hashing import KeyedBase
from baclib.interval import Strand
from baclib.io.fasta import FastaReader
from baclib.io.genbank import GenBankReader
from baclib.io.gff import GffReader
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.models import Features, Seqs
from baclib.struct import Batch, Column, Struct, View
from baclib.types import Types


class AssemblyLevel(IntEnum):
    """Standardized [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 genome assembly completeness level.

    Stored in [`AssemblyReports.assembly_levels`][baclib.client.ncbi.AssemblyReports].
    """

    UNKNOWN = 0
    CONTIG = 1
    SCAFFOLD = 2
    CHROMOSOME = 3
    COMPLETE_GENOME = 4

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> AssemblyLevel:
        """Parse an [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) `assembly_level` string into `AssemblyLevel`.

        Args:
            raw: Assembly level label (for example `"Complete Genome"` or `"scaffold"`), or `None`.

        Returns:
            Matching [`AssemblyLevel`][baclib.client.ncbi.AssemblyLevel], or
            `AssemblyLevel.UNKNOWN` when unrecognized.
        """
        if not raw:
            return AssemblyLevel.UNKNOWN
        norm = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)).strip().lower()
        match norm:
            case "complete genome" | "complete_genome" | "complete":
                return AssemblyLevel.COMPLETE_GENOME
            case "chromosome":
                return AssemblyLevel.CHROMOSOME
            case "scaffold":
                return AssemblyLevel.SCAFFOLD
            case "contig":
                return AssemblyLevel.CONTIG
            case _:
                return AssemblyLevel.UNKNOWN

    def to_api_str(self) -> str:
        """Return the [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 query filter slug for this assembly level.

        Returns:
            Lowercase API filter token (for example `"complete_genome"`), or `""` for
            `AssemblyLevel.UNKNOWN`.
        """
        match self:
            case AssemblyLevel.COMPLETE_GENOME:
                return "complete_genome"
            case AssemblyLevel.CHROMOSOME:
                return "chromosome"
            case AssemblyLevel.SCAFFOLD:
                return "scaffold"
            case AssemblyLevel.CONTIG:
                return "contig"
            case _:
                return ""


class AssemblyStatus(IntEnum):
    """[NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 `assembly_info.assembly_status` lifecycle state.

    Stored in [`AssemblyReports.assembly_statuses`][baclib.client.ncbi.AssemblyReports]. Suppressed
    and retired assemblies are withdrawn from the public RefSeq or GenBank sets and should not be
    used as references.
    """

    UNKNOWN = 0
    CURRENT = 1
    PREVIOUS = 2
    SUPPRESSED = 3
    RETIRED = 4

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> AssemblyStatus:
        """Parse an `assembly_status` label (for example `"current"` or `"suppressed"`), or return `UNKNOWN`."""
        norm = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw or "")).strip().upper()
        return cls.__members__.get(norm, cls.UNKNOWN)


class TaxonomyCheck(IntEnum):
    """[NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 average nucleotide identity `taxonomy_check_status`.

    Stored in [`AssemblyReports.taxonomy_checks`][baclib.client.ncbi.AssemblyReports]. `FAILED`
    flags assemblies whose submitted species disagrees with their best type-strain ANI match (for
    example mislabelled members of a species complex).
    """

    UNKNOWN = 0
    OK = 1
    INCONCLUSIVE = 2
    FAILED = 3

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> TaxonomyCheck:
        """Parse a `taxonomy_check_status` label (for example `"OK"` or `"Failed"`), or return `UNKNOWN`."""
        norm = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw or "")).strip().upper()
        return cls.__members__.get(norm, cls.UNKNOWN)


class AssemblyReport(View["AssemblyReports"]):
    """Row view for an [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 assembly report in [`AssemblyReports`][baclib.client.ncbi.AssemblyReports].

    Attributes:
        accession: Primary assembly accession (for example GCF_000005845.2).
        paired_accession: Paired [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) or RefSeq
            assembly accession, or `b""`.
        taxon_name: Organism name reported in the assembly report.
        ncbi_taxid: NCBI Taxonomy numeric identifier (0 if absent).
        strain: Cleaned strain or culture-collection identifier.
        serovar: Cleaned serovar or serotype token, if annotated.
        isolate: Cleaned isolate label from organism or BioSample attributes.
        biosample: Linked BioSample accession, or `b""`.
        assembly_level: Completeness level as [`AssemblyLevel`][baclib.client.ncbi.AssemblyLevel].
        contig_count: Total contig (or scaffold fallback) count.
        total_length: Total assembly sequence length in base pairs.
        contig_n50: Contig N50 in base pairs (0 if absent).
        sequencing_tech: Submitter-reported sequencing technologies, or `b""`.
        assembly_status: Lifecycle state as [`AssemblyStatus`][baclib.client.ncbi.AssemblyStatus].
        taxonomy_check: ANI species check as [`TaxonomyCheck`][baclib.client.ncbi.TaxonomyCheck].
        checkm_completeness: [CheckM](https://github.com/Ecogenomics/CheckM) completeness
            percentage (NaN if absent).
        checkm_contamination: CheckM contamination percentage (NaN if absent).
        is_atypical: Whether NCBI flags the assembly as atypical.
        atypical_warnings: `b"; "`-joined atypical warnings, or `b""`.
    """

    __slots__ = ()
    _batch: AssemblyReports

    accession = Column("accessions", bytes)
    paired_accession = Column("paired_accessions", bytes)
    taxon_name = Column("taxon_names", bytes)
    ncbi_taxid = Column("ncbi_taxids", int)
    strain = Column("strains", bytes)
    serovar = Column("serovars", bytes)
    isolate = Column("isolates", bytes)
    biosample = Column("biosamples", bytes)
    assembly_level = Column("assembly_levels", AssemblyLevel)
    contig_count = Column("contig_counts", int)
    total_length = Column("total_lengths", int)
    contig_n50 = Column("contig_n50s", int)
    sequencing_tech = Column("sequencing_techs", bytes)
    assembly_status = Column("assembly_statuses", AssemblyStatus)
    taxonomy_check = Column("taxonomy_checks", TaxonomyCheck)
    checkm_completeness = Column("checkm_completeness", float)
    checkm_contamination = Column("checkm_contamination", float)
    is_atypical = Column("is_atypical", bool)
    atypical_warnings = Column("atypical_warnings", bytes)

    def __init__(
        self,
        accession: bytes,
        paired_accession: bytes = b"",
        taxon_name: bytes = b"",
        ncbi_taxid: int = 0,
        strain: bytes = b"",
        serovar: bytes = b"",
        isolate: bytes = b"",
        biosample: bytes = b"",
        assembly_level: AssemblyLevel | int = AssemblyLevel.UNKNOWN,
        contig_count: int = 0,
        total_length: int = 0,
        contig_n50: int = 0,
        sequencing_tech: bytes = b"",
        assembly_status: AssemblyStatus | int = AssemblyStatus.UNKNOWN,
        taxonomy_check: TaxonomyCheck | int = TaxonomyCheck.UNKNOWN,
        checkm_completeness: float = float("nan"),
        checkm_contamination: float = float("nan"),
        is_atypical: bool = False,
        atypical_warnings: bytes = b"",
    ) -> None:
        self._bind_row(
            accessions=bytes(accession),
            paired_accessions=bytes(paired_accession),
            taxon_names=bytes(taxon_name),
            ncbi_taxids=int(ncbi_taxid),
            strains=bytes(strain),
            serovars=bytes(serovar),
            isolates=bytes(isolate),
            biosamples=bytes(biosample),
            assembly_levels=int(AssemblyLevel(int(assembly_level))),
            contig_counts=int(contig_count),
            total_lengths=int(total_length),
            contig_n50s=int(contig_n50),
            sequencing_techs=bytes(sequencing_tech),
            assembly_statuses=int(AssemblyStatus(int(assembly_status))),
            taxonomy_checks=int(TaxonomyCheck(int(taxonomy_check))),
            checkm_completeness=float(checkm_completeness),
            checkm_contamination=float(checkm_contamination),
            is_atypical=bool(is_atypical),
            atypical_warnings=bytes(atypical_warnings),
        )


class AssemblyReports(Batch[AssemblyReport], KeyedBase):
    """Columnar batch of [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 genome assembly reports.

    Attributes:
        BAD_META_VALUES: Lowercase placeholder tokens normalized to `b""` during JSON ingestion.
        accessions: Primary assembly accessions.
        paired_accessions: Paired [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) or RefSeq
            accessions.
        taxon_names: Organism names.
        ncbi_taxids: NCBI Taxonomy IDs.
        strains: Strain designations.
        serovars: Serovar labels.
        isolates: Isolate identifiers.
        biosamples: BioSample accessions.
        assembly_levels: [`AssemblyLevel`][baclib.client.ncbi.AssemblyLevel] codes.
        contig_counts: Contig counts.
        total_lengths: Total sequence lengths in base pairs.
        contig_n50s: Contig N50 values in base pairs (0 if absent).
        sequencing_techs: Submitter-reported sequencing technologies.
        assembly_statuses: [`AssemblyStatus`][baclib.client.ncbi.AssemblyStatus] codes.
        taxonomy_checks: [`TaxonomyCheck`][baclib.client.ncbi.TaxonomyCheck] codes.
        checkm_completeness: [CheckM](https://github.com/Ecogenomics/CheckM) completeness
            percentages (NaN if absent).
        checkm_contamination: CheckM contamination percentages (NaN if absent).
        is_atypical: NCBI atypical-assembly flags.
        atypical_warnings: `b"; "`-joined atypical warnings.
    """

    BAD_META_VALUES: ClassVar[frozenset[str]] = frozenset(
        {
            "",
            "-",
            "?",
            "na",
            "n/a",
            "nd",
            "nt",
            "none",
            "missing",
            "unknown",
            "not known",
            "not available",
            "not applicable",
            "not collected",
            "not determined",
            "not provided",
        }
    )

    _key_field: ClassVar[str] = "accessions"
    accessions: Types.BytesArray
    paired_accessions: Types.BytesArray
    taxon_names: Types.BytesArray
    ncbi_taxids: Types.Int32Array
    strains: Types.BytesArray
    serovars: Types.BytesArray
    isolates: Types.BytesArray
    biosamples: Types.BytesArray
    assembly_levels: Types.UInt8Array
    contig_counts: Types.Int32Array
    total_lengths: Types.Int64Array
    contig_n50s: Types.Int64Array
    sequencing_techs: Types.BytesArray
    assembly_statuses: Types.UInt8Array
    taxonomy_checks: Types.UInt8Array
    checkm_completeness: Types.Float32Array
    checkm_contamination: Types.Float32Array
    is_atypical: Types.BoolArray
    atypical_warnings: Types.BytesArray

    @classmethod
    def from_raw_dicts(cls, items: Iterable[Mapping[str, Any]]) -> Self:
        """Pack [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 report JSON mappings into `AssemblyReports`.

        Extracts infraspecific metadata from `organism.infraspecific_names`,
        `assembly_info.biosample`, and BioSample `attributes`, assembly QC from `assembly_stats`,
        `checkm_info`, `average_nucleotide_identity`, and `assembly_info.atypical`, replacing
        placeholder tokens in `BAD_META_VALUES` with `b""`.

        Args:
            items: Report JSON mappings returned by the NCBI Datasets assembly report endpoint.

        Returns:
            [`AssemblyReports`][baclib.client.ncbi.AssemblyReports] batch.

        Examples:
            ```python
            from baclib.client.ncbi import AssemblyReports, AssemblyStatus, TaxonomyCheck

            batch = AssemblyReports.from_raw_dicts(
                [
                    {
                        "accession": "GCF_000005845.2",
                        "paired_accession": "GCA_000005845.2",
                        "organism": {"tax_id": 511145, "infraspecific_names": {"strain": "K-12"}},
                        "assembly_info": {
                            "assembly_level": "Complete Genome",
                            "assembly_status": "current",
                            "atypical": {"is_atypical": True, "warnings": ["genome length too large"]},
                        },
                        "assembly_stats": {"number_of_contigs": 1, "total_sequence_length": 4641652},
                        "checkm_info": {"completeness": 99.9, "contamination": 0.1},
                        "average_nucleotide_identity": {"taxonomy_check_status": "OK"},
                    }
                ]
            )
            assert batch[0].accession == b"GCF_000005845.2"
            assert batch[0].strain == b"K-12"
            assert batch[0].assembly_status == AssemblyStatus.CURRENT
            assert batch[0].taxonomy_check == TaxonomyCheck.OK
            assert batch[0].is_atypical and batch[0].atypical_warnings == b"genome length too large"
            ```
        """
        rows: list[tuple[Any, ...]] = []

        def _clean(val: Any) -> bytes:
            return Client.clean_bytes(
                val,
                collapse_whitespace=True,
                ignore_values=cls.BAD_META_VALUES,
                ignore_prefixes=("not available",),
            )

        for rep in items:
            if not isinstance(rep, Mapping) or not (
                acc_b := _clean(rep.get("accession") or rep.get("current_accession"))
            ):
                continue
            paired_b = _clean(rep.get("paired_accession"))

            org_map = org if isinstance(org := rep.get("organism"), Mapping) else {}
            tax_name_b = _clean(org_map.get("organism_name"))
            taxid = max(0, Client.clean_int(org_map.get("tax_id"), 0))

            infra_map = infraspec if isinstance(infraspec := org_map.get("infraspecific_names"), Mapping) else {}
            asm_map = asm_info if isinstance(asm_info := rep.get("assembly_info"), Mapping) else {}
            bs_map = biosample if isinstance(biosample := asm_map.get("biosample"), Mapping) else {}

            bs_attrs: dict[str, bytes] = {}
            for attr in bs_map.get("attributes") or ():
                if (
                    isinstance(attr, Mapping)
                    and (k := str(attr.get("name") or "").strip().lower())
                    and (v := _clean(attr.get("value")))
                ):
                    bs_attrs.setdefault(k, v)

            strain_b = (
                _clean(infra_map.get("strain"))
                or _clean(bs_map.get("strain"))
                or bs_attrs.get("strain", b"")
                or bs_attrs.get("culture_collection", b"")
            )
            serovar_b = (
                _clean(infra_map.get("serovar"))
                or _clean(bs_map.get("serovar"))
                or bs_attrs.get("serovar", b"")
                or bs_attrs.get("serotype", b"")
            )
            isolate_b = (
                _clean(infra_map.get("isolate")) or _clean(bs_map.get("isolate")) or bs_attrs.get("isolate", b"")
            )
            biosample_b = _clean(bs_map.get("accession"))
            level = int(AssemblyLevel.from_str(asm_map.get("assembly_level")))

            stats_map = stats if isinstance(stats := rep.get("assembly_stats"), Mapping) else {}
            contig_cnt = max(
                0,
                Client.clean_int(stats_map.get("number_of_contigs") or stats_map.get("number_of_scaffolds"), 0),
            )
            total_len = max(
                0,
                Client.clean_int(stats_map.get("total_sequence_length") or stats_map.get("total_ungapped_length"), 0),
            )
            checkm_map = checkm if isinstance(checkm := rep.get("checkm_info"), Mapping) else {}
            ani_map = ani if isinstance(ani := rep.get("average_nucleotide_identity"), Mapping) else {}
            atyp_map = atyp if isinstance(atyp := asm_map.get("atypical"), Mapping) else {}
            warnings = atyp_map.get("warnings")
            warn_parts = [w for w in map(_clean, warnings if isinstance(warnings, list) else ()) if w]

            rows.append(
                (
                    acc_b,
                    paired_b,
                    tax_name_b,
                    taxid,
                    strain_b,
                    serovar_b,
                    isolate_b,
                    biosample_b,
                    level,
                    contig_cnt,
                    total_len,
                    max(0, Client.clean_int(stats_map.get("contig_n50"), 0)),
                    _clean(asm_map.get("sequencing_tech")),
                    int(AssemblyStatus.from_str(asm_map.get("assembly_status"))),
                    int(TaxonomyCheck.from_str(ani_map.get("taxonomy_check_status"))),
                    Client.clean_float(checkm_map.get("completeness")),
                    Client.clean_float(checkm_map.get("contamination")),
                    bool(atyp_map.get("is_atypical")) or bool(warn_parts),
                    b"; ".join(warn_parts),
                )
            )

        if not rows:
            return cls.empty()
        cols = list(zip(*rows, strict=True))
        return cls(
            accessions=np.array(cols[0], dtype="S"),
            paired_accessions=np.array(cols[1], dtype="S"),
            taxon_names=np.array(cols[2], dtype="S"),
            ncbi_taxids=np.array(cols[3], dtype=np.int32),
            strains=np.array(cols[4], dtype="S"),
            serovars=np.array(cols[5], dtype="S"),
            isolates=np.array(cols[6], dtype="S"),
            biosamples=np.array(cols[7], dtype="S"),
            assembly_levels=np.array(cols[8], dtype=np.uint8),
            contig_counts=np.array(cols[9], dtype=np.int32),
            total_lengths=np.array(cols[10], dtype=np.int64),
            contig_n50s=np.array(cols[11], dtype=np.int64),
            sequencing_techs=np.array(cols[12], dtype="S"),
            assembly_statuses=np.array(cols[13], dtype=np.uint8),
            taxonomy_checks=np.array(cols[14], dtype=np.uint8),
            checkm_completeness=np.array(cols[15], dtype=np.float32),
            checkm_contamination=np.array(cols[16], dtype=np.float32),
            is_atypical=np.array(cols[17], dtype=np.bool_),
            atypical_warnings=np.array(cols[18], dtype="S"),
        )


class NcbiDatasetsClient(Client):
    """Client for the [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 REST API.

    Supports batched accession report retrieval, cursor-paginated taxon queries with assembly
    level filters, and in-memory ZIP extraction of genomic and protein
    [FASTA](https://en.wikipedia.org/wiki/FASTA_format),
    [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md)
    annotations, and [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) flatfiles.

    Authentication is optional: pass `api_key` or set the `NCBI_API_KEY` environment variable to
    attach the `api-key` header and lower the default `polite_delay` from 0.22 s to 0.11 s.

    Attributes:
        DEFAULT_BASE_URL: Default NCBI Datasets v2 REST API root URL.

    Examples:
        <!-- live-network -->
        ```python
        from baclib.client.ncbi import AssemblyLevel, NcbiDatasetsClient

        with NcbiDatasetsClient() as client:
            reports = client.search_by_taxon(
                511145,
                reference_only=True,
                assembly_level=AssemblyLevel.COMPLETE_GENOME,
                limit=5,
            )
            assert len(reports) >= 1
        ```
    """

    type SeqType = Literal["genome", "protein", "cds", "rna"]
    type AssemblySource = Literal["all", "refseq", "genbank"]

    DEFAULT_BASE_URL: ClassVar[str] = "https://api.ncbi.nlm.nih.gov/datasets/v2"
    DEFAULT_USER_AGENT: ClassVar[str] = "baclib-ncbi-datasets-client/0.1"
    DEFAULT_TIMEOUT: ClassVar[float] = 60.0
    DEFAULT_MAX_CONCURRENCY: ClassVar[int] = 4
    DEFAULT_POLITE_DELAY: ClassVar[float] = 0.22
    DEFAULT_HEADERS: ClassVar[dict[str, str]] = {"Accept": "application/json"}
    API_KEY_HEADER: ClassVar[str | None] = "api-key"
    API_KEY_ENV_VARS: ClassVar[tuple[str, ...]] = ("NCBI_API_KEY",)
    _SEQ_ARCHIVE_SPEC: ClassVar[dict[str, tuple[str, tuple[str, ...]]]] = {
        "genome": ("GENOME_FASTA", (".fna", ".fa", ".fasta")),
        "protein": ("PROT_FASTA", (".faa", ".fa", ".fasta")),
        "cds": ("CDS_FASTA", (".fna", ".fa", ".fasta")),
        "rna": ("RNA_FASTA", (".fna", ".fa", ".fasta")),
    }

    def __init__(
        self,
        api_key: str | bytes | None = None,
        *,
        base_url: str | bytes | None = None,
        polite_delay: float | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_key = self._resolve_api_key(api_key)
        eff_delay = (0.11 if resolved_key else self.DEFAULT_POLITE_DELAY) if polite_delay is None else polite_delay
        super().__init__(base_url=base_url, api_key=api_key, polite_delay=eff_delay, **kwargs)

    # 1. Assembly Report Queries ---------------------------------------------------------------------------------------
    def fetch_reports(
        self,
        accessions: Client.IdInput | Types.BytesArray,
        *,
        allow_missing: bool = False,
        batch_size: int = 100,
    ) -> AssemblyReports:
        """Batch-fetch [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) assembly reports for one or more GCF_/GCA_ accessions.

        Deduplicates accessions, partitions them into chunks of `batch_size`, and dispatches
        dataset report requests concurrently.

        Args:
            accessions: One or more assembly accessions.
            allow_missing: If `True`, skip accessions with no report instead of raising `KeyError`.
            batch_size: Maximum accessions combined into each HTTP request.

        Returns:
            [`AssemblyReports`][baclib.client.ncbi.AssemblyReports] batch.

        Raises:
            KeyError: If one or more accessions are not found while `allow_missing=False`.

        Examples:
            <!-- live-network -->
            ```python
            from baclib.client.ncbi import NcbiDatasetsClient

            with NcbiDatasetsClient() as client:
                reports = client.fetch_reports(["GCF_000005845.2"])
                assert reports[0].accession == b"GCF_000005845.2"
            ```
        """
        if not (unique_accs := self._normalize_tokens(accessions)):
            return AssemblyReports.empty()

        async def _fetch_chunk(chunk: Sequence[str]) -> list[Mapping[str, Any]]:
            joined = ",".join(urllib.parse.quote(acc) for acc in chunk)
            payload = await self.aget_json(
                f"genome/accession/{joined}/dataset_report",
                params={"page_size": str(len(chunk))},
                allow_404=True,
            )
            if isinstance(payload, Mapping) and isinstance(reps := payload.get("reports"), list):
                return [r for r in reps if isinstance(r, Mapping)]
            return []

        batches = self.map_batches(unique_accs, batch_size, _fetch_chunk)
        all_raw = [r for batch_res in batches for r in batch_res]
        if not allow_missing:
            returned = (
                val
                for rep in all_raw
                for key in ("accession", "current_accession", "paired_accession")
                if (val := rep.get(key))
            )
            self._verify_fetched_keys(
                unique_accs, returned, label="NCBI Datasets assembly", allow_missing=False, strip_version=True
            )
        return AssemblyReports.from_raw_dicts(all_raw)

    def search_by_taxon(
        self,
        taxon: str | bytes | int,
        *,
        reference_only: bool = False,
        assembly_level: AssemblyLevel | Sequence[AssemblyLevel] | None = None,
        source: AssemblySource = "all",
        exclude_atypical: bool = False,
        page_size: int = 1000,
        limit: int | None = None,
    ) -> AssemblyReports:
        """Query [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) assembly reports for a taxon name or NCBI TaxID.

        Follows `next_page_token` cursors until exhaustion or `limit` is reached.

        Args:
            taxon: Scientific taxon name or NCBI TaxID (for example 511145).
            reference_only: If `True`, return only NCBI reference or representative assemblies.
            assembly_level: One or more [`AssemblyLevel`][baclib.client.ncbi.AssemblyLevel]
                filters restricting assembly completeness.
            source: Restrict to `"refseq"` (GCF_) or `"genbank"` (GCA_) assemblies, or keep
                `"all"`.
            exclude_atypical: If `True`, drop assemblies NCBI flags as atypical.
            page_size: Reports requested per page (clamped to 1 through 1000).
            limit: Hard cap on total assembly reports returned.

        Returns:
            [`AssemblyReports`][baclib.client.ncbi.AssemblyReports] batch.

        Raises:
            ValueError: If `source` is not `"all"`, `"refseq"`, or `"genbank"`.
        """
        if source not in ("all", "refseq", "genbank"):
            raise ValueError(f"source must be 'all', 'refseq', or 'genbank', got {source!r}.")
        if limit is not None and limit <= 0:
            return AssemblyReports.empty()
        if not (taxon_str := str(taxon) if isinstance(taxon, int) else self.to_str(taxon).strip()):
            return AssemblyReports.empty()

        encoded_taxon = urllib.parse.quote(taxon_str)
        base_params: list[tuple[str, str]] = [("page_size", str(min(max(1, int(page_size)), 1000)))]
        if reference_only:
            base_params.append(("filters.reference_only", "true"))
        if source != "all":
            base_params.append(("filters.assembly_source", source))
        if exclude_atypical:
            base_params.append(("filters.exclude_atypical", "true"))
        if assembly_level is not None:
            levels = [assembly_level] if isinstance(assembly_level, AssemblyLevel) else list(assembly_level)
            for lvl in levels:
                if api_s := AssemblyLevel(int(lvl)).to_api_str():
                    base_params.append(("filters.assembly_level", api_s))

        raw_reports: list[Mapping[str, Any]] = []
        page_token: str | None = None

        while isinstance(
            payload := self.get_json(
                f"genome/taxon/{encoded_taxon}/dataset_report",
                params=[*base_params, ("page_token", page_token)] if page_token else list(base_params),
                allow_404=True,
            ),
            Mapping,
        ):
            if isinstance(reps := payload.get("reports"), list) and reps:
                for r in reps:
                    if isinstance(r, Mapping):
                        raw_reports.append(r)
                        if limit is not None and len(raw_reports) >= limit:
                            return AssemblyReports.from_raw_dicts(raw_reports[:limit])
            if not (next_tok := payload.get("next_page_token")) or not isinstance(reps, list) or not reps:
                break
            page_token = str(next_tok)

        return AssemblyReports.from_raw_dicts(raw_reports)

    # 2. In-Memory Sequence & Annotation Downloads ---------------------------------------------------------------------
    @staticmethod
    def _extract_zip_members(
        zip_bytes: bytes,
        requested: Sequence[str],
        suffixes: tuple[str, ...],
    ) -> tuple[list[bytes], list[str]]:
        """Extract matching non-empty archive members and detect unresolved accessions."""
        try:
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                extracted = [
                    (info.filename, payload)
                    for info in zf.infolist()
                    if not info.is_dir()
                    and info.filename.lower().endswith(suffixes)
                    and (payload := zf.read(info.filename)).strip()
                ]
        except zipfile.BadZipFile:
            return [], list(requested)
        if not extracted:
            return [], list(requested)
        payloads = [p for _, p in extracted]
        if len(requested) == 1:
            return payloads, []
        found_tokens: list[str] = []
        for fname, _ in extracted:
            for seg in fname.replace("\\", "/").split("/"):
                low = seg.lower()
                found_tokens.append(low)
                if low.partition(".")[0].startswith(("gcf_", "gca_")):
                    parts = low.split("_")
                    if len(parts) >= 2:
                        found_tokens.append(f"{parts[0]}_{parts[1]}")
        missing = Client._verify_fetched_keys(
            requested, found_tokens, label="NCBI Datasets assembly", allow_missing=True, strip_version=True
        )
        return payloads, missing

    def _download_archive_members(
        self,
        accessions: Client.IdInput | Types.BytesArray,
        annotation_type: str,
        suffixes: tuple[str, ...],
        *,
        allow_missing: bool = False,
        batch_size: int = 20,
    ) -> list[bytes]:
        """Download [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 ZIP packages in batches and extract matching file payloads."""
        if not (unique_accs := self._normalize_tokens(accessions)):
            return []

        async def _fetch_zip(accs: Sequence[str]) -> bytes:
            joined = ",".join(urllib.parse.quote(acc) for acc in accs)
            try:
                return await self.aget_bytes(
                    f"genome/accession/{joined}/download",
                    params={"include_annotation_type": annotation_type},
                    headers={"Accept": "application/zip"},
                    allow_404=True,
                )
            except HTTPError as exc:
                if exc.code == 400 and len(accs) > 1:
                    return b""
                raise

        async def _fetch_chunk(chunk: Sequence[str]) -> tuple[list[bytes], list[str]]:
            raw_zip = await _fetch_zip(chunk)
            chunks, missing = self._extract_zip_members(raw_zip, chunk, suffixes) if raw_zip else ([], list(chunk))
            if missing and len(chunk) > 1 and not chunks:
                chunks, missing = [], []
                for acc in chunk:
                    one_zip = await _fetch_zip((acc,))
                    one_chunks, one_missing = (
                        self._extract_zip_members(one_zip, (acc,), suffixes) if one_zip else ([], [acc])
                    )
                    chunks.extend(one_chunks)
                    missing.extend(one_missing)
            return chunks, missing

        results = self.map_batches(unique_accs, max(1, int(batch_size)), _fetch_chunk)
        all_chunks: list[bytes] = []
        all_missing: list[str] = []
        for chunks, missing in results:
            all_chunks.extend(chunks)
            all_missing.extend(missing)
        self._check_missing(all_missing, label="NCBI Datasets assembly", allow_missing=allow_missing)
        return all_chunks

    def fetch_seqs(
        self,
        accessions: Client.IdInput | Types.BytesArray,
        *,
        seq_type: SeqType = "genome",
        allow_missing: bool = False,
        batch_size: int = 20,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        """Download and parse [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) [FASTA](https://en.wikipedia.org/wiki/FASTA_format) sequences into `Seqs`.

        Batches one or more RefSeq (GCF_) or [GenBank](https://www.ncbi.nlm.nih.gov/genbank/)
        (GCA_) assembly accessions into concurrent ZIP downloads extracted in memory.

        Args:
            accessions: One or more assembly accessions.
            seq_type: Sequence archive type to extract from the dataset package.
            allow_missing: If `True`, skip accessions lacking matching FASTA payloads instead of
                raising `KeyError`.
            batch_size: Maximum accessions combined per ZIP download request.
            truncate_id: If `True`, keep only the first whitespace-delimited FASTA header token.
            uppercase: If `True`, normalize sequence bytes to ASCII uppercase.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch.

        Raises:
            ValueError: If `seq_type` is unsupported.
            KeyError: If any accession is missing while `allow_missing=False`.
        """
        if (spec := self._SEQ_ARCHIVE_SPEC.get(seq_type)) is None:
            valid = ", ".join(repr(k) for k in self._SEQ_ARCHIVE_SPEC)
            raise ValueError(f"Unsupported NCBI Datasets seq_type {seq_type!r}; expected one of: {valid}.")
        ann_type, suffixes = spec
        chunks = self._download_archive_members(
            accessions, ann_type, suffixes, allow_missing=allow_missing, batch_size=batch_size
        )
        if not chunks:
            return Seqs.empty()
        return FastaReader.parse_bytes(b"\n".join(chunks), truncate_id=truncate_id, uppercase=uppercase)

    def fetch_features(
        self,
        accessions: Client.IdInput | Types.BytesArray,
        *,
        allow_missing: bool = False,
        batch_size: int = 20,
    ) -> Features:
        """Download and parse [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) annotations in memory.

        Args:
            accessions: One or more assembly accessions.
            allow_missing: If `True`, skip accessions lacking GFF3 annotations instead of raising
                `KeyError`.
            batch_size: Maximum accessions combined per ZIP download request.

        Returns:
            [`Features`][baclib.seq.models.Features] batch parsed from GFF3 archive entries.

        Raises:
            KeyError: If any accession is missing while `allow_missing=False`.
        """
        chunks = self._download_archive_members(
            accessions, "GENOME_GFF", (".gff", ".gff3"), allow_missing=allow_missing, batch_size=batch_size
        )
        batches = [b for chunk in chunks if len(b := GffReader.parse_features(chunk)) > 0]
        if not batches:
            return Features.empty()
        return batches[0] if len(batches) == 1 else Features.concat(batches)

    def fetch_annotated_seqs(
        self,
        accessions: Client.IdInput | Types.BytesArray,
        *,
        allow_missing: bool = False,
        batch_size: int = 20,
    ) -> AnnotatedSeqs:
        """Download and parse [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) records in memory.

        Args:
            accessions: One or more assembly accessions.
            allow_missing: If `True`, skip accessions lacking GenBank records instead of raising
                `KeyError`.
            batch_size: Maximum accessions combined per ZIP download request.

        Returns:
            [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] batch pairing contig sequences,
            circularity flags, and GenBank features.

        Raises:
            KeyError: If any accession is missing while `allow_missing=False`.
        """
        chunks = self._download_archive_members(
            accessions, "GENOME_GBFF", (".gbff", ".gbk", ".gb"), allow_missing=allow_missing, batch_size=batch_size
        )
        if not chunks:
            return AnnotatedSeqs.empty()
        return GenBankReader.parse_bytes(b"\n".join(chunks))


class NuccoreQuery(Struct):
    """Parsed [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) Nucleotide (nuccore) accession with optional 1-based slice and strand.

    Supports plain accessions (AB811596.1, NZ_CP009273.1), inclusive 1-based ranges separated by
    `-` or `..` (NC_000913.3:2098447-2115600), reverse-complement indicators (`c`, `(-)`, or
    descending coordinates), and comma-grouped thousands.

    Attributes:
        RE_ASSEMBLY: Compiled pattern matching GCF_/GCA_ assembly accessions.
        RE_ACCESSION: Compiled pattern validating INSDC nuccore accession syntax.
        RE_RANGE: Compiled pattern parsing 1-based slice bounds and strand indicators.
        RE_SPLIT_SPECS: Compiled pattern splitting comma- or semicolon-separated query specs.
        accession: Normalized INSDC nucleotide accession.
        seq_start: 1-based inclusive start coordinate (`None` for full record).
        seq_stop: 1-based inclusive end coordinate (`None` for full record).
        strand: Target orientation as [`Strand`][baclib.interval.Strand].

    Examples:
        ```python
        from baclib.client.ncbi import NuccoreQuery
        from baclib.interval import Strand

        queries = NuccoreQuery.parse_many("AB811596.1; NC_000913.3:c1000..2500")
        assert len(queries) == 2
        assert queries[0].is_sliced is False
        assert queries[1].strand == Strand.REVERSE
        assert queries[1].canonical_spec == "NC_000913.3:1000-2500(-)"
        ```
    """

    RE_ASSEMBLY: ClassVar[re.Pattern[str]] = re.compile(r"^GC[AF]_\d+(?:\.\d+)?$", re.IGNORECASE)
    RE_ACCESSION: ClassVar[re.Pattern[str]] = re.compile(r"^[A-Za-z]{1,8}_?[A-Za-z0-9]+(?:\.\d+)?$")
    RE_RANGE: ClassVar[re.Pattern[str]] = re.compile(
        r"^(?P<comp>c)?(?P<s1>[\d,]+)(?:\.\.|-)(?P<s2>[\d,]+)(?:\((?P<st>[+-])\))?$",
        re.IGNORECASE,
    )
    RE_SPLIT_SPECS: ClassVar[re.Pattern[str]] = re.compile(r"\s*[,;]\s*(?=[A-Za-z])")

    accession: str
    seq_start: int | None = None
    seq_stop: int | None = None
    strand: Strand = Strand.FORWARD

    def __post_init__(self) -> None:
        acc = str(self.accession).strip()
        if not acc:
            raise ValueError("NuccoreQuery.accession must not be empty.")
        object.__setattr__(self, "accession", acc)
        if (self.seq_start is None) != (self.seq_stop is None):
            raise ValueError("NuccoreQuery.seq_start and seq_stop must both be set or both be None.")
        if self.seq_start is not None and self.seq_stop is not None:
            if isinstance(self.seq_start, bool) or isinstance(self.seq_stop, bool):
                raise ValueError("NuccoreQuery coordinate bounds must be integers, not bool.")
            s, e = int(self.seq_start), int(self.seq_stop)
            if s < 1 or e < s:
                raise ValueError(f"NuccoreQuery requires 1 <= seq_start <= seq_stop, got ({s}, {e}).")
            object.__setattr__(self, "seq_start", s)
            object.__setattr__(self, "seq_stop", e)

    @property
    def is_sliced(self) -> bool:
        """Whether 1-based coordinate slicing (`seq_start` to `seq_stop`) is active."""
        return self.seq_start is not None and self.seq_stop is not None

    @property
    def canonical_spec(self) -> str:
        """Canonical accession or `accession:start-stop` string (with `(-)` suffix when reversed)."""
        sfx = "(-)" if self.strand == Strand.REVERSE else ""
        if not self.is_sliced:
            return f"{self.accession}{sfx}"
        return f"{self.accession}:{self.seq_start}-{self.seq_stop}{sfx}"

    @classmethod
    def is_assembly_accession(cls, raw: str | bytes) -> bool:
        """Check whether `raw` is a single [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) GCF_/GCA_ assembly accession.

        Args:
            raw: Candidate accession.

        Returns:
            `True` when `raw` matches a versioned or unversioned GCF_ or GCA_ accession.
        """
        s = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)).strip()
        return bool(cls.RE_ASSEMBLY.match(s))

    @classmethod
    def parse(cls, raw: str | bytes) -> Self:
        """Parse an [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) nuccore accession specification with optional 1-based slice.

        Descending ranges (`start > stop`) automatically normalize `seq_start <= seq_stop` and
        toggle strand orientation.

        Args:
            raw: Accession or range specification (for example AB811596.1 or
                NC_000913.3:2098447-2115600).

        Returns:
            Validated [`NuccoreQuery`][baclib.client.ncbi.NuccoreQuery].

        Raises:
            ValueError: If `raw` is empty, is a GCF_/GCA_ assembly accession, contains an invalid
                accession token, or specifies malformed or non-positive coordinates.
        """
        s = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)).strip()
        if not s:
            raise ValueError("Nuccore accession spec must not be empty.")
        if cls.is_assembly_accession(s):
            raise ValueError(f"Expected nuccore accession, got NCBI assembly accession {s!r}.")
        acc_raw, has_colon, rng_raw = s.partition(":")
        acc = acc_raw.strip()
        if not cls.RE_ACCESSION.match(acc):
            raise ValueError(f"Invalid NCBI nuccore accession {acc!r}.")
        if not has_colon:
            return cls(accession=acc)
        m = cls.RE_RANGE.match(rng_raw.strip())
        if m is None:
            raise ValueError(f"Invalid 1-based coordinate range {rng_raw!r} in {s!r} (expected e.g. '1000-20000').")
        p1 = int(m.group("s1").replace(",", ""))
        p2 = int(m.group("s2").replace(",", ""))
        if p1 < 1 or p2 < 1:
            raise ValueError(f"Coordinate bounds must be >= 1 in {s!r}.")
        rev = bool(m.group("comp")) or (m.group("st") == "-")
        if p1 > p2:
            p1, p2 = p2, p1
            rev = not rev
        return cls(accession=acc, seq_start=p1, seq_stop=p2, strand=Strand.REVERSE if rev else Strand.FORWARD)

    @classmethod
    def parse_many(cls, raw: str | bytes) -> tuple[Self, ...]:
        """Parse one or more comma- or semicolon-separated [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) nuccore specifications.

        Args:
            raw: Delimited specification containing one or more nuccore queries.

        Returns:
            Tuple of parsed [`NuccoreQuery`][baclib.client.ncbi.NuccoreQuery] objects.

        Raises:
            ValueError: If `raw` is empty or any constituent specification is invalid.
        """
        s = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)).strip()
        if not s:
            raise ValueError("Accession input must not be empty.")
        parts = [tok.strip() for tok in cls.RE_SPLIT_SPECS.split(s) if tok.strip()]
        if not parts:
            raise ValueError("Accession input must not be empty.")
        return tuple(cls.parse(p) for p in parts)


class NcbiNuccoreClient(Client):
    """[NCBI Entrez E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/) nuccore client with server-side coordinate slicing.

    Retrieves [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) (`gbwithparts`) and
    [FASTA](https://en.wikipedia.org/wiki/FASTA_format) records via `efetch.fcgi` into
    [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] and [`Seqs`][baclib.seq.models.Seqs].
    Reads `NCBI_API_KEY` from the environment (or `api_key`) and lowers the default `polite_delay`
    from 0.35 s (anonymous) to 0.12 s (authenticated).

    Attributes:
        DEFAULT_BASE_URL: Default NCBI Entrez E-utilities root URL.

    Examples:
        <!-- live-network -->
        ```python
        from baclib.client.ncbi import NcbiNuccoreClient

        with NcbiNuccoreClient() as client:
            ann = client.fetch_annotated_seqs("NC_000913.3:390-1900")
            assert len(ann) == 1
        ```
    """

    type QueryInput = Client.IdLike | NuccoreQuery | Sequence[Client.IdLike | NuccoreQuery]

    DEFAULT_BASE_URL: ClassVar[str] = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    DEFAULT_USER_AGENT: ClassVar[str] = "baclib-ncbi-nuccore-client/0.1"
    DEFAULT_TIMEOUT: ClassVar[float] = 60.0
    DEFAULT_MAX_CONCURRENCY: ClassVar[int] = 2
    DEFAULT_POLITE_DELAY: ClassVar[float] = 0.35
    API_KEY_ENV_VARS: ClassVar[tuple[str, ...]] = ("NCBI_API_KEY",)

    def __init__(
        self,
        api_key: str | bytes | None = None,
        *,
        base_url: str | bytes | None = None,
        polite_delay: float | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_key = self._resolve_api_key(api_key)
        eff_delay = (0.12 if resolved_key else self.DEFAULT_POLITE_DELAY) if polite_delay is None else polite_delay
        super().__init__(base_url=base_url, api_key=api_key, polite_delay=eff_delay, **kwargs)

    @classmethod
    def _normalize_queries(cls, queries: QueryInput | Types.BytesArray) -> list[NuccoreQuery]:
        if isinstance(queries, NuccoreQuery):
            return [queries]
        if isinstance(queries, (str, bytes, np.bytes_)):
            return list(dict.fromkeys(NuccoreQuery.parse_many(queries))) if cls.to_str(queries).strip() else []
        raw_iter = queries.tolist() if isinstance(queries, np.ndarray) else queries
        parsed: list[NuccoreQuery] = []
        for item in raw_iter:
            if isinstance(item, NuccoreQuery):
                parsed.append(item)
            elif tok := cls.to_str(item).strip():
                parsed.extend(NuccoreQuery.parse_many(tok))
        return list(dict.fromkeys(parsed))

    def _efetch_params(
        self,
        accession: str | bytes | NuccoreQuery,
        rettype: str,
        *,
        seq_start: int | None = None,
        seq_stop: int | None = None,
        strand: Strand | int | None = None,
    ) -> dict[str, str]:
        if isinstance(accession, NuccoreQuery):
            acc = accession.accession
            eff_start = accession.seq_start if seq_start is None else seq_start
            eff_stop = accession.seq_stop if seq_stop is None else seq_stop
            eff_strand = int(accession.strand) if strand is None else int(strand)
        else:
            raw_s = self.to_str(accession).strip()
            if ":" in raw_s:
                q = NuccoreQuery.parse(raw_s)
                acc = q.accession
                eff_start = q.seq_start if seq_start is None else seq_start
                eff_stop = q.seq_stop if seq_stop is None else seq_stop
                eff_strand = int(q.strand) if strand is None else int(strand)
            else:
                acc = raw_s
                eff_start, eff_stop = seq_start, seq_stop
                eff_strand = 1 if strand is None else int(strand)
        if not acc:
            return {}
        params: dict[str, str] = {"db": "nuccore", "id": acc, "rettype": rettype, "retmode": "text"}
        if eff_start is not None and eff_stop is not None:
            params["seq_start"] = str(int(eff_start))
            params["seq_stop"] = str(int(eff_stop))
            params["strand"] = "2" if eff_strand < 0 else "1"
        elif strand is not None and int(strand) < 0:
            params["strand"] = "2"
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def fetch_genbank_bytes(
        self,
        accession: str | bytes | NuccoreQuery,
        *,
        seq_start: int | None = None,
        seq_stop: int | None = None,
        strand: Strand | int | None = None,
    ) -> bytes:
        """Fetch [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) flatfile bytes from [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) for a nuccore accession or slice.

        Args:
            accession: Accession (optionally containing `:start-stop`) or
                [`NuccoreQuery`][baclib.client.ncbi.NuccoreQuery].
            seq_start: 1-based inclusive start coordinate overriding `accession`.
            seq_stop: 1-based inclusive stop coordinate overriding `accession`.
            strand: Strand override (`Strand.FORWARD` or `Strand.REVERSE`).

        Returns:
            Raw GenBank flatfile bytes beginning with a LOCUS header, or `b""` if not found.
        """
        params = self._efetch_params(accession, "gbwithparts", seq_start=seq_start, seq_stop=seq_stop, strand=strand)
        if not params:
            return b""
        raw = self.get_bytes("efetch.fcgi", params=params, allow_404=True)
        return raw if (raw and b"LOCUS" in raw[:512]) else b""

    def fetch_fasta_bytes(
        self,
        accession: str | bytes | NuccoreQuery,
        *,
        seq_start: int | None = None,
        seq_stop: int | None = None,
        strand: Strand | int | None = None,
    ) -> bytes:
        """Fetch [FASTA](https://en.wikipedia.org/wiki/FASTA_format) nucleotide bytes from [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) for a nuccore accession or slice.

        Args:
            accession: Accession (optionally containing `:start-stop`) or
                [`NuccoreQuery`][baclib.client.ncbi.NuccoreQuery].
            seq_start: 1-based inclusive start coordinate overriding `accession`.
            seq_stop: 1-based inclusive stop coordinate overriding `accession`.
            strand: Strand override (`Strand.FORWARD` or `Strand.REVERSE`).

        Returns:
            Raw FASTA bytes beginning with `b">"`, or `b""` if unavailable.
        """
        params = self._efetch_params(accession, "fasta", seq_start=seq_start, seq_stop=seq_stop, strand=strand)
        if not params:
            return b""
        raw = self.get_bytes("efetch.fcgi", params=params, allow_404=True)
        return raw if (raw and raw.lstrip().startswith(b">")) else b""

    def fetch_seqs(
        self,
        queries: QueryInput | Types.BytesArray,
        *,
        allow_missing: bool = False,
        batch_size: int = 100,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        """Fetch one or more [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) nuccore [FASTA](https://en.wikipedia.org/wiki/FASTA_format) sequences or slices into `Seqs`.

        Batches unsliced forward accessions into comma-separated `efetch.fcgi` requests and
        fetches sliced or reverse-complemented queries concurrently.

        Args:
            queries: One or more accession or slice specifications (supporting comma- or
                semicolon-separated specs) or [`NuccoreQuery`][baclib.client.ncbi.NuccoreQuery]
                instances.
            allow_missing: If `True`, skip missing records instead of raising `KeyError`.
            batch_size: Maximum unsliced accessions combined into one `efetch.fcgi` call.
            truncate_id: If `True`, keep only the first whitespace-delimited FASTA header token
                and rewrite single sliced records to `canonical_spec`.
            uppercase: If `True`, normalize sequence bytes to ASCII uppercase.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch.

        Raises:
            ValueError: If any specification fails `NuccoreQuery.parse`.
            KeyError: If any query is missing while `allow_missing=False`.
        """
        if not (qs := self._normalize_queries(queries)):
            return Seqs.empty()

        def _fetch_one(q: NuccoreQuery) -> Seqs | None:
            raw_fa = self.fetch_fasta_bytes(q)
            if not raw_fa:
                return None
            fa_seqs = FastaReader.parse_bytes(raw_fa, truncate_id=truncate_id, uppercase=uppercase)
            if len(fa_seqs) == 0:
                return None
            if truncate_id and (q.is_sliced or q.strand == Strand.REVERSE) and len(fa_seqs) == 1:
                spec_b = q.canonical_spec.encode("ascii")
                fa_seqs = fa_seqs.replace(ids=np.array([spec_b], dtype=f"|S{len(spec_b)}"))
            return fa_seqs

        if all(not q.is_sliced and q.strand == Strand.FORWARD for q in qs):

            async def _fetch_chunk(chunk: Sequence[NuccoreQuery]) -> tuple[Seqs, list[str]]:
                params: dict[str, str] = {
                    "db": "nuccore",
                    "id": ",".join(q.accession for q in chunk),
                    "rettype": "fasta",
                    "retmode": "text",
                }
                if self.api_key:
                    params["api_key"] = self.api_key
                try:
                    raw = await self.aget_bytes("efetch.fcgi", params=params, allow_404=True)
                except HTTPError as exc:
                    if exc.code == 400 and len(chunk) > 1:
                        raw = b""
                    else:
                        raise
                if raw and raw.lstrip().startswith(b">"):
                    parsed = FastaReader.parse_bytes(raw, truncate_id=truncate_id, uppercase=uppercase)
                    missing = self._verify_fetched_keys(
                        [q.accession for q in chunk],
                        parsed.ids.tolist(),
                        label="NCBI nuccore",
                        allow_missing=True,
                        split_pipe=True,
                        strip_version=True,
                    )
                    return parsed, missing
                if len(chunk) == 1:
                    return Seqs.empty(), [chunk[0].canonical_spec]
                parts: list[Seqs] = []
                miss_list: list[str] = []
                for q in chunk:
                    one_seqs = await asyncio.to_thread(_fetch_one, q)
                    if one_seqs is not None:
                        parts.append(one_seqs)
                    else:
                        miss_list.append(q.canonical_spec)
                combined = parts[0] if len(parts) == 1 else (Seqs.concat(parts) if parts else Seqs.empty())
                return combined, miss_list

            batch_res = self.map_batches(qs, max(1, int(batch_size)), _fetch_chunk)
            batches = [s for s, _ in batch_res if len(s) > 0]
            all_missing = [m for _, ms in batch_res for m in ms]
            self._check_missing(all_missing, label="NCBI nuccore", allow_missing=allow_missing)
            if not batches:
                return Seqs.empty()
            return batches[0] if len(batches) == 1 else Seqs.concat(batches)

        valid = self._fetch_optional_items(
            qs,
            _fetch_one,
            label="NCBI nuccore",
            allow_missing=allow_missing,
            format_key=lambda q: q.canonical_spec,
        )
        batches = [s for _, s in valid]
        if not batches:
            return Seqs.empty()
        return batches[0] if len(batches) == 1 else Seqs.concat(batches)

    def _fetch_single_annotated(self, q: NuccoreQuery) -> AnnotatedSeqs:
        raw_gb = self.fetch_genbank_bytes(q)
        ann = GenBankReader.parse_bytes(raw_gb) if raw_gb else AnnotatedSeqs.empty()
        if len(ann) > 0 and int(ann.seqs.lengths.sum()) > 0:
            if q.is_sliced and len(ann) == 1:
                spec_b = q.canonical_spec.encode("ascii")
                return ann.replace(seqs=ann.seqs.replace(ids=np.array([spec_b], dtype=f"|S{len(spec_b)}")))
            return ann
        raw_fa = self.fetch_fasta_bytes(q)
        if not raw_fa:
            return AnnotatedSeqs.empty()
        fa_seqs = FastaReader.parse_bytes(raw_fa)
        if len(fa_seqs) == 0:
            return AnnotatedSeqs.empty()
        if q.is_sliced and len(fa_seqs) == 1:
            spec_b = q.canonical_spec.encode("ascii")
            fa_seqs = fa_seqs.replace(ids=np.array([spec_b], dtype=f"|S{len(spec_b)}"))
        if len(ann) == len(fa_seqs):
            return ann.replace(seqs=fa_seqs)
        return AnnotatedSeqs.from_parts(fa_seqs)

    def fetch_annotated_seqs(
        self,
        queries: QueryInput | Types.BytesArray,
        *,
        allow_missing: bool = False,
    ) -> AnnotatedSeqs:
        """Fetch and parse one or more [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) nuccore records into `AnnotatedSeqs`.

        Requests [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) (`gbwithparts`) annotations
        first and falls back to [FASTA](https://en.wikipedia.org/wiki/FASTA_format) when a GenBank
        record omits embedded bases (such as master WGS records). For single-record sliced
        queries, sets the sequence identifier to `canonical_spec`.

        Args:
            queries: One or more accession or slice specifications (supporting comma- or
                semicolon-separated specs) or [`NuccoreQuery`][baclib.client.ncbi.NuccoreQuery]
                instances.
            allow_missing: If `True`, skip missing records instead of raising `KeyError`.

        Returns:
            [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] batch.

        Raises:
            ValueError: If any specification fails
                [`NuccoreQuery.parse`][baclib.client.ncbi.NuccoreQuery.parse].
            KeyError: If any query is missing while `allow_missing=False`.
        """
        if not (qs := self._normalize_queries(queries)):
            return AnnotatedSeqs.empty()
        valid = self._fetch_optional_items(
            qs,
            lambda q: ann if len(ann := self._fetch_single_annotated(q)) > 0 else None,
            label="NCBI nuccore",
            allow_missing=allow_missing,
            format_key=lambda q: q.canonical_spec,
        )
        non_empty = [ann for _, ann in valid]
        if not non_empty:
            return AnnotatedSeqs.empty()
        return non_empty[0] if len(non_empty) == 1 else AnnotatedSeqs.concat(non_empty)
