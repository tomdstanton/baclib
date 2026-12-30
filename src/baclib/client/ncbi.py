"""[NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 and [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) Nucleotide (nuccore) REST clients and models.

Provides two complementary NCBI clients:

- [`NcbiDatasetsClient`][baclib.client.ncbi.NcbiDatasetsClient] queries NCBI Datasets v2 via
  POST endpoints for RefSeq and [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) prokaryotic
  assembly metadata ([`AssemblyReports`][baclib.client.ncbi.AssemblyReports]) and extracts ZIP
  archives in memory into [`Seqs`][baclib.seq.models.Seqs],
  [`Features`][baclib.seq.models.Features], and
  [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs].
- [`NcbiNuccoreClient`][baclib.client.ncbi.NcbiNuccoreClient] queries NCBI Entrez E-utilities
  for INSDC nucleotide accessions with optional vectorized 0-based half-open
  [`Intervals`][baclib.interval.Intervals] coordinate slicing and strand selection.

Both clients automatically read the optional `NCBI_API_KEY` environment variable (or an explicit
`api_key` argument) and adjust default `polite_delay` spacing accordingly: 0.11 s with a key
(0.22 s anonymous) on Datasets v2, and 0.12 s with a key (0.35 s anonymous) on E-utilities.

Examples:
    Pack assembly report mappings offline into columnar `AssemblyReports`:

    ```python
    from baclib.client.ncbi import AssemblyLevel, AssemblyReports

    reports = AssemblyReports.from_raw_dicts(
        [
            {
                "accession": "GCF_000005845.2",
                "organism": {"organism_name": "Taxon 511145", "tax_id": 511145},
                "assembly_info": {"assembly_level": "Complete Genome"},
                "assembly_stats": {"number_of_contigs": 1, "total_sequence_length": 4641652},
            }
        ]
    )
    assert reports[0].assembly_level == AssemblyLevel.COMPLETE_GENOME
    assert reports[0].total_length == 4641652
    ```

    Fetch RefSeq assembly metadata and sliced annotated GenBank records over the network:

    <!-- live-network -->
    ```python
    import numpy as np
    from baclib.client.ncbi import NcbiDatasetsClient, NcbiNuccoreClient
    from baclib.interval import Intervals, Strand

    with NcbiDatasetsClient() as datasets:
        reports = datasets.fetch_reports(np.array([b"GCF_000005845.2"], dtype="S"))
        assert len(reports) == 1

    with NcbiNuccoreClient() as nuccore:
        ivs = Intervals(
            starts=np.array([0], dtype=np.int32),
            ends=np.array([5000], dtype=np.int32),
            strands=np.array([Strand.FORWARD], dtype=np.int8),
        )
        region = nuccore.fetch_annotated_seqs(np.array([b"NC_000913.3"], dtype="S"), intervals=ivs)
        assert len(region) == 1
    ```
"""

import io
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from enum import IntEnum
from typing import Any, ClassVar, Literal, Self, cast

import numpy as np

from baclib.client.base import Client
from baclib.hashing import BytesIndex, KeyedBase
from baclib.interval import Intervals
from baclib.io.fasta import FastaReader
from baclib.io.genbank import GenBankReader
from baclib.io.gff import GffReader
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.models import Features, Seqs
from baclib.struct import Batch, Column, View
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
        BAD_META_VALUES: Lowercase placeholder byte tokens normalized to `b""` during JSON ingestion.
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

    BAD_META_VALUES: ClassVar[frozenset[bytes]] = frozenset(
        {
            b"",
            b"-",
            b"?",
            b"na",
            b"n/a",
            b"nd",
            b"nt",
            b"none",
            b"missing",
            b"unknown",
            b"not known",
            b"not available",
            b"not applicable",
            b"not collected",
            b"not determined",
            b"not provided",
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
                ignore_prefixes=(b"not available",),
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

    Supports batched POST accession report retrieval, cursor-paginated POST taxon queries with
    assembly level filters, and in-memory ZIP extraction of genomic and protein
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
        import numpy as np
        from baclib.client.ncbi import AssemblyLevel, NcbiDatasetsClient

        with NcbiDatasetsClient() as client:
            reports = client.search_by_taxon(
                np.array([511145], dtype=np.int32),
                reference_only=True,
                assembly_levels=(AssemblyLevel.COMPLETE_GENOME,),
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
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        polite_delay: float | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_key = self._resolve_api_key(api_key)
        eff_delay = (0.11 if resolved_key else self.DEFAULT_POLITE_DELAY) if polite_delay is None else polite_delay
        super().__init__(base_url=base_url, api_key=api_key, polite_delay=eff_delay, **kwargs)

    @staticmethod
    def _strip_version_array(arr: Types.BytesArray) -> Types.BytesArray:
        """Strip trailing `.version` suffixes from a 1D `BytesArray` vectorially."""
        n = len(arr)
        if n == 0 or (w := int(arr.dtype.itemsize)) == 0:
            return Types.EMPTY_BYTES
        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(n, w)
        is_dot = raw == ord(".")
        has_dot = np.any(is_dot, axis=1)
        if not bool(np.any(has_dot)):
            return arr
        last_dot = (w - 1) - np.argmax(is_dot[:, ::-1], axis=1)
        cols = np.arange(w, dtype=np.int32)
        keep = (~has_dot[:, None]) | (cols[None, :] < last_dot[:, None])
        return np.ascontiguousarray(np.where(keep, raw, np.uint8(0))).view(f"|S{w}").reshape(n)

    # 1. Assembly Report Queries ---------------------------------------------------------------------------------------
    def fetch_reports(
        self,
        accessions: Types.BytesArray,
        *,
        batch_size: int = 1000,
    ) -> AssemblyReports:
        """Batch-fetch [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) assembly reports aligned 1-to-1 with `accessions`.

        Deduplicates accessions, dispatches concurrent `POST genome/dataset_report` requests in
        chunks of `batch_size`, resolves both primary `accessions` and `paired_accessions`, and
        scatters rows back 1-to-1 in input order.

        Args:
            accessions: 1D `BytesArray` of GCF_/GCA_ assembly accessions.
            batch_size: Maximum unique accessions combined into each POST request (clamped to
                at least 1).

        Returns:
            [`AssemblyReports`][baclib.client.ncbi.AssemblyReports] batch aligned 1-to-1 with
            `accessions`.

        Raises:
            TypeError: If `accessions` is not a 1D `BytesArray`.
            ValueError: If `accessions` contains empty or whitespace-only entries.
            KeyError: If any requested accession is not found.

        Examples:
            <!-- live-network -->
            ```python
            import numpy as np
            from baclib.client.ncbi import NcbiDatasetsClient

            with NcbiDatasetsClient() as client:
                reports = client.fetch_reports(np.array([b"GCF_000005845.2"], dtype="S"))
                assert reports[0].accession == b"GCF_000005845.2"
            ```
        """
        uniq, inv = self.unique_bytes(accessions, label="NCBI Datasets accession")
        if len(uniq) == 0:
            return AssemblyReports.empty()

        async def _fetch_chunk(chunk: Types.BytesArray) -> list[Mapping[str, Any]]:
            acc_list = [bytes(a).decode("utf-8") for a in chunk]
            body: dict[str, Any] = {"accessions": acc_list, "page_size": len(acc_list)}
            out: list[Mapping[str, Any]] = []
            while isinstance(
                payload := await self.apost_json("genome/dataset_report", json=body, allow_404=True),
                Mapping,
            ):
                reps = payload.get("reports")
                if isinstance(reps, list) and reps:
                    out.extend(r for r in reps if isinstance(r, Mapping))
                if not (next_tok := payload.get("next_page_token")) or not isinstance(reps, list) or not reps:
                    break
                body = {"accessions": acc_list, "page_size": len(acc_list), "page_token": str(next_tok)}
            return out

        batches = self.map_batches(uniq, max(1, int(batch_size)), _fetch_chunk)
        all_raw = [r for batch_res in batches for r in batch_res]
        reports = AssemblyReports.from_raw_dicts(all_raw)

        pos = reports.key_index().lookup_batch(uniq)
        if not bool(np.any(pos < 0)):
            return reports[pos[inv]]

        pos = pos.copy()
        miss = pos < 0
        pos[miss] = BytesIndex.build(reports.paired_accessions, skip_empty=True).lookup_batch(uniq[miss])
        if bool(np.any(miss := pos < 0)):
            acc_sv = self._strip_version_array(reports.accessions)
            pos[miss] = BytesIndex.build(acc_sv, skip_empty=True).lookup_batch(uniq[miss])
        if bool(np.any(miss := pos < 0)):
            paired_sv = self._strip_version_array(reports.paired_accessions)
            pos[miss] = BytesIndex.build(paired_sv, skip_empty=True).lookup_batch(uniq[miss])
        if bool(np.any(miss := pos < 0)):
            bad = [bytes(x) for x in uniq[miss]]
            if len(bad) == 1:
                raise KeyError(f"NCBI Datasets assembly {bad[0]!r} not found")
            raise KeyError(f"NCBI Datasets assemblies not found: {bad!r}")
        return reports[pos[inv]]

    def search_by_taxon(
        self,
        taxons: Types.BytesArray | Types.Int32Array,
        *,
        reference_only: bool = False,
        assembly_levels: Sequence[AssemblyLevel] | None = None,
        source: AssemblySource = "all",
        exclude_atypical: bool = False,
        page_size: int = 1000,
        limit: int | None = None,
    ) -> AssemblyReports:
        """Query [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) assembly reports for one or more taxa via POST pagination.

        Follows `next_page_token` cursors on `POST genome/dataset_report` until exhaustion or
        `limit` is reached.

        Args:
            taxons: 1D `BytesArray` of taxon names/IDs or 1D `Int32Array` of positive NCBI TaxIDs.
            reference_only: If `True`, return only NCBI reference or representative assemblies.
            assembly_levels: Sequence of [`AssemblyLevel`][baclib.client.ncbi.AssemblyLevel]
                filters restricting assembly completeness.
            source: Restrict to `"refseq"` (GCF_) or `"genbank"` (GCA_) assemblies, or keep
                `"all"`.
            exclude_atypical: If `True`, drop assemblies NCBI flags as atypical.
            page_size: Reports requested per page (clamped to 1 through 1000).
            limit: Hard cap on total assembly reports returned.

        Returns:
            [`AssemblyReports`][baclib.client.ncbi.AssemblyReports] batch.

        Raises:
            TypeError: If `taxons` is not a 1D `BytesArray` or 1D integer array.
            ValueError: If `source` is unsupported or `taxons` contains invalid entries.
        """
        if source not in ("all", "refseq", "genbank"):
            raise ValueError(f"source must be 'all', 'refseq', or 'genbank', got {source!r}.")
        if isinstance(taxons, np.ndarray) and taxons.ndim == 1 and taxons.dtype.kind == "S":
            uniq_b, _ = self.unique_bytes(cast(Types.BytesArray, taxons), label="NCBI Datasets taxon")
            taxon_list = [bytes(t).decode("utf-8") for t in uniq_b]
        elif (
            isinstance(taxons, np.ndarray)
            and taxons.ndim == 1
            and np.issubdtype(taxons.dtype, np.integer)
            and taxons.dtype != np.bool_
        ):
            uniq_i, _ = self.unique_i32(cast(Types.Int32Array, taxons), label="NCBI Datasets taxon")
            taxon_list = [str(int(t)) for t in uniq_i]
        else:
            raise TypeError(
                f"NCBI Datasets taxon must be a 1D BytesArray or 1D integer array, got {type(taxons).__name__}."
            )
        if not taxon_list or (limit is not None and limit <= 0):
            return AssemblyReports.empty()

        filters: dict[str, Any] = {}
        if reference_only:
            filters["reference_only"] = True
        if source != "all":
            filters["assembly_source"] = source
        if exclude_atypical:
            filters["exclude_atypical"] = True
        if assembly_levels is not None:
            lvl_strs = [api_s for lvl in assembly_levels if (api_s := AssemblyLevel(int(lvl)).to_api_str())]
            if lvl_strs:
                filters["assembly_level"] = lvl_strs

        base_body: dict[str, Any] = {
            "taxons": taxon_list,
            "page_size": min(max(1, int(page_size)), 1000),
        }
        if filters:
            base_body["filters"] = filters

        raw_reports: list[Mapping[str, Any]] = []
        page_token: str | None = None

        while isinstance(
            payload := self.post_json(
                "genome/dataset_report",
                json={**base_body, "page_token": page_token} if page_token else base_body,
                allow_404=True,
            ),
            Mapping,
        ):
            reps = payload.get("reports")
            if isinstance(reps, list) and reps:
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
    @classmethod
    def _extract_zip_members(
        cls,
        zip_bytes: bytes,
        requested: Types.BytesArray,
        suffixes: tuple[str, ...],
    ) -> list[bytes]:
        """Extract matching non-empty archive members and raise `KeyError` if any accession is missing."""
        if not zip_bytes:
            bad = [bytes(a) for a in requested]
            if len(bad) == 1:
                raise KeyError(f"NCBI Datasets assembly {bad[0]!r} not found")
            raise KeyError(f"NCBI Datasets assemblies not found: {bad!r}")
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
            extracted = []

        if not extracted:
            bad = [bytes(a) for a in requested]
            if len(bad) == 1:
                raise KeyError(f"NCBI Datasets assembly {bad[0]!r} not found")
            raise KeyError(f"NCBI Datasets assemblies not found: {bad!r}")

        payloads = [p for _, p in extracted]
        if len(requested) == 1:
            return payloads

        found_tokens: list[bytes] = []
        for fname, _ in extracted:
            for seg in fname.replace("\\", "/").split("/"):
                if not seg:
                    continue
                seg_b = seg.encode("utf-8")
                found_tokens.append(seg_b)
                head = seg.partition(".")[0]
                if head.upper().startswith(("GCF_", "GCA_")):
                    parts = seg.split("_")
                    if len(parts) >= 2:
                        found_tokens.append(f"{parts[0]}_{parts[1]}".encode())

        found_arr = np.array(found_tokens, dtype="S") if found_tokens else Types.EMPTY_BYTES
        pos = BytesIndex.build(found_arr, skip_empty=True).lookup_batch(requested)
        if bool(np.any(miss := pos < 0)):
            pos = pos.copy()
            found_sv = cls._strip_version_array(found_arr)
            pos[miss] = BytesIndex.build(found_sv, skip_empty=True).lookup_batch(requested[miss])
        if bool(np.any(miss := pos < 0)):
            bad = [bytes(a) for a in requested[miss]]
            if len(bad) == 1:
                raise KeyError(f"NCBI Datasets assembly {bad[0]!r} not found")
            raise KeyError(f"NCBI Datasets assemblies not found: {bad!r}")
        return payloads

    def _download_archive_members(
        self,
        assemblies: AssemblyReports | Types.BytesArray,
        annotation_type: str,
        suffixes: tuple[str, ...],
        *,
        batch_size: int = 20,
    ) -> list[bytes]:
        """Download [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 ZIP packages via POST and extract matching files."""
        raw_accs = assemblies.accessions if isinstance(assemblies, AssemblyReports) else assemblies
        uniq, _ = self.unique_bytes(raw_accs, label="NCBI Datasets accession")
        if len(uniq) == 0:
            return []

        async def _fetch_chunk(chunk: Types.BytesArray) -> list[bytes]:
            chunk_list = [bytes(a).decode("utf-8") for a in chunk]
            raw_zip = await self.apost_bytes(
                "genome/download",
                json={"accessions": chunk_list, "include_annotation_type": [annotation_type]},
                headers={"Accept": "application/zip"},
                allow_404=True,
            )
            return self._extract_zip_members(raw_zip, chunk, suffixes)

        results = self.map_batches(uniq, max(1, int(batch_size)), _fetch_chunk)
        return [payload for chunk_payloads in results for payload in chunk_payloads]

    def fetch_seqs(
        self,
        assemblies: AssemblyReports | Types.BytesArray,
        *,
        seq_type: SeqType = "genome",
        batch_size: int = 20,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        """Download and parse [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) [FASTA](https://en.wikipedia.org/wiki/FASTA_format) sequences into `Seqs`.

        Batches RefSeq (GCF_) or [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) (GCA_) assembly
        accessions into concurrent `POST genome/download` ZIP archives extracted in memory and
        parsed in a single Rust FFI pass.

        Args:
            assemblies: [`AssemblyReports`][baclib.client.ncbi.AssemblyReports] batch or 1D
                `BytesArray` of assembly accessions.
            seq_type: Sequence archive type to extract from the dataset package.
            batch_size: Maximum unique accessions combined per ZIP download request.
            truncate_id: If `True`, keep only the first whitespace-delimited FASTA header token.
            uppercase: If `True`, normalize sequence bytes to ASCII uppercase.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch.

        Raises:
            TypeError: If `assemblies` is not `AssemblyReports` or a 1D `BytesArray`.
            ValueError: If `seq_type` is unsupported or accessions contain empty tokens.
            KeyError: If any requested accession produces no matching FASTA payload.
        """
        if (spec := self._SEQ_ARCHIVE_SPEC.get(seq_type)) is None:
            valid = ", ".join(repr(k) for k in self._SEQ_ARCHIVE_SPEC)
            raise ValueError(f"Unsupported NCBI Datasets seq_type {seq_type!r}; expected one of: {valid}.")
        ann_type, suffixes = spec
        chunks = self._download_archive_members(assemblies, ann_type, suffixes, batch_size=batch_size)
        if not chunks:
            return Seqs.empty()
        return FastaReader.parse_bytes(b"\n".join(chunks), truncate_id=truncate_id, uppercase=uppercase)

    def fetch_features(
        self,
        assemblies: AssemblyReports | Types.BytesArray,
        *,
        batch_size: int = 20,
    ) -> Features:
        """Download and parse [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) annotations in memory.

        Args:
            assemblies: [`AssemblyReports`][baclib.client.ncbi.AssemblyReports] batch or 1D
                `BytesArray` of assembly accessions.
            batch_size: Maximum unique accessions combined per ZIP download request.

        Returns:
            [`Features`][baclib.seq.models.Features] batch parsed in a single Rust FFI pass.

        Raises:
            TypeError: If `assemblies` is not `AssemblyReports` or a 1D `BytesArray`.
            KeyError: If any requested accession lacks GFF3 annotations.
        """
        chunks = self._download_archive_members(assemblies, "GENOME_GFF", (".gff", ".gff3"), batch_size=batch_size)
        cleaned: list[bytes] = []
        for chunk in chunks:
            if chunk.lstrip(b" \t\r\n").startswith(b"##FASTA"):
                continue
            cleaned.append(chunk[:fa_pos] if (fa_pos := chunk.find(b"\n##FASTA")) >= 0 else chunk)
        if not cleaned:
            return Features.empty()
        return GffReader.parse_features(b"\n".join(cleaned))

    def fetch_annotated_seqs(
        self,
        assemblies: AssemblyReports | Types.BytesArray,
        *,
        batch_size: int = 20,
    ) -> AnnotatedSeqs:
        """Download and parse [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) records in memory.

        Args:
            assemblies: [`AssemblyReports`][baclib.client.ncbi.AssemblyReports] batch or 1D
                `BytesArray` of assembly accessions.
            batch_size: Maximum unique accessions combined per ZIP download request.

        Returns:
            [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] batch pairing contig sequences,
            circularity flags, and GenBank features.

        Raises:
            TypeError: If `assemblies` is not `AssemblyReports` or a 1D `BytesArray`.
            KeyError: If any requested accession lacks GenBank records.
        """
        chunks = self._download_archive_members(
            assemblies, "GENOME_GBFF", (".gbff", ".gbk", ".gb"), batch_size=batch_size
        )
        if not chunks:
            return AnnotatedSeqs.empty()
        return GenBankReader.parse_bytes(b"\n".join(chunks))


class NcbiNuccoreClient(Client):
    """[NCBI Entrez E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/) nuccore client with vectorized coordinate slicing.

    Retrieves [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) (`gbwithparts`) and
    [FASTA](https://en.wikipedia.org/wiki/FASTA_format) records via `efetch.fcgi` into
    [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] and [`Seqs`][baclib.seq.models.Seqs]
    aligned 1-to-1 with input `accessions` (and optional 0-based half-open
    [`Intervals`][baclib.interval.Intervals]). Reads `NCBI_API_KEY` from the environment (or
    `api_key`) and lowers the default `polite_delay` from 0.35 s (anonymous) to 0.12 s
    (authenticated).

    Attributes:
        DEFAULT_BASE_URL: Default NCBI Entrez E-utilities root URL.

    Examples:
        <!-- live-network -->
        ```python
        import numpy as np
        from baclib.client.ncbi import NcbiNuccoreClient
        from baclib.interval import Intervals, Strand

        with NcbiNuccoreClient() as client:
            ivs = Intervals(
                starts=np.array([389], dtype=np.int32),
                ends=np.array([1900], dtype=np.int32),
                strands=np.array([Strand.FORWARD], dtype=np.int8),
            )
            ann = client.fetch_annotated_seqs(np.array([b"NC_000913.3"], dtype="S"), intervals=ivs)
            assert len(ann) == 1
        ```
    """

    DEFAULT_BASE_URL: ClassVar[str] = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    DEFAULT_USER_AGENT: ClassVar[str] = "baclib-ncbi-nuccore-client/0.1"
    DEFAULT_TIMEOUT: ClassVar[float] = 60.0
    DEFAULT_MAX_CONCURRENCY: ClassVar[int] = 2
    DEFAULT_POLITE_DELAY: ClassVar[float] = 0.35
    API_KEY_ENV_VARS: ClassVar[tuple[str, ...]] = ("NCBI_API_KEY",)

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        polite_delay: float | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_key = self._resolve_api_key(api_key)
        eff_delay = (0.12 if resolved_key else self.DEFAULT_POLITE_DELAY) if polite_delay is None else polite_delay
        super().__init__(base_url=base_url, api_key=api_key, polite_delay=eff_delay, **kwargs)

    @staticmethod
    def _first_token_array(arr: Types.BytesArray) -> Types.BytesArray:
        """Extract the first whitespace-delimited token from each element of a 1D `BytesArray`."""
        n = len(arr)
        if n == 0 or (w := int(arr.dtype.itemsize)) == 0:
            return Types.EMPTY_BYTES
        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(n, w)
        is_ws = (raw == 32) | (raw == 9) | (raw == 10) | (raw == 13)
        has_ws = np.any(is_ws, axis=1)
        if not bool(np.any(has_ws)):
            return arr
        first_ws = np.argmax(is_ws, axis=1)
        cols = np.arange(w, dtype=np.int32)
        keep = (~has_ws[:, None]) | (cols[None, :] < first_ws[:, None])
        return np.ascontiguousarray(np.where(keep, raw, np.uint8(0))).view(f"|S{w}").reshape(n)

    @staticmethod
    def _extract_pipe_tokens(arr: Types.BytesArray) -> Types.BytesArray:
        """Extract bare accession tokens from pipe-delimited INSDC FASTA headers when present."""
        if len(arr) == 0 or int(arr.dtype.itemsize) == 0:
            return arr
        if not bool(np.any(np.ascontiguousarray(arr).view(np.uint8) == ord("|"))):
            return arr
        out: list[bytes] = []
        for item in arr:
            tok = bytes(item)
            if b"|" in tok:
                parts = tok.split(b"|")
                if len(parts) >= 4 and parts[0].lower() == b"gi" and parts[3]:
                    tok = parts[3]
                elif len(parts) >= 2 and parts[1]:
                    tok = parts[1]
            out.append(tok)
        res = np.array(out, dtype="S")
        return res if res.dtype.itemsize > 0 else res.astype("|S1")

    @classmethod
    def _resolve_nuccore_positions(
        cls,
        ids: Types.BytesArray,
        uniq: Types.BytesArray,
        *,
        label: str,
    ) -> Types.Int32Array:
        """Resolve `uniq` accessions against parsed FASTA or GenBank `ids` via `BytesIndex`."""
        base = cls._extract_pipe_tokens(cls._first_token_array(ids))
        pos = BytesIndex.build(base, skip_empty=True).lookup_batch(uniq)
        if not bool(np.any(pos < 0)):
            return pos
        pos = pos.copy()
        if bool(np.any(miss := pos < 0)):
            base_sv = NcbiDatasetsClient._strip_version_array(base)
            pos[miss] = BytesIndex.build(base_sv, skip_empty=True).lookup_batch(uniq[miss])
        if bool(np.any(miss := pos < 0)):
            uniq_sv = NcbiDatasetsClient._strip_version_array(uniq[miss])
            pos[miss] = BytesIndex.build(base, skip_empty=True).lookup_batch(uniq_sv)
        if bool(np.any(miss := pos < 0)):
            bad = [bytes(x) for x in uniq[miss]]
            if len(bad) == 1:
                raise KeyError(f"{label} {bad[0]!r} not found")
            raise KeyError(f"{label} not found: {bad!r}")
        return pos

    @staticmethod
    def _dedup_slices(
        clean: Types.BytesArray,
        intervals: Intervals,
    ) -> tuple[np.ndarray[Any, Any], Types.Int32Array]:
        """Validate 0-based half-open `intervals` against `clean` and deduplicate `(acc, start, end, strand)`."""
        if not isinstance(intervals, Intervals):
            raise TypeError(f"intervals must be an Intervals batch, got {type(intervals).__name__}.")
        if len(intervals) != len(clean):
            raise ValueError(f"intervals length ({len(intervals)}) must match accessions length ({len(clean)}).")
        if len(clean) == 0:
            return np.empty(0, dtype=np.uint8), Types.EMPTY_I32
        if bool(np.any(intervals.starts < 0)) or bool(np.any(intervals.ends <= intervals.starts)):
            raise ValueError("intervals must satisfy 0 <= start < end.")
        rec_dt = np.dtype([("acc", clean.dtype), ("start", np.int32), ("end", np.int32), ("strand", np.int8)])
        keys = np.empty(len(clean), dtype=rec_dt)
        keys["acc"] = clean
        keys["start"] = intervals.starts
        keys["end"] = intervals.ends
        keys["strand"] = np.where(intervals.strands < 0, np.int8(-1), np.int8(1))
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        return uniq_keys, inv.astype(np.int32, copy=False)

    def fetch_seqs(
        self,
        accessions: Types.BytesArray,
        *,
        intervals: Intervals | None = None,
        batch_size: int = 200,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        """Fetch [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) nuccore [FASTA](https://en.wikipedia.org/wiki/FASTA_format) sequences or slices aligned 1-to-1 with `accessions`.

        Unsliced requests deduplicate `accessions`, batch up to `batch_size` IDs per `efetch.fcgi`
        call, parse in a single Rust FFI pass, and scatter 1-to-1. When `intervals` is provided,
        deduplicates `(accession, start, end, strand)` slices and converts 0-based half-open
        `[start, end)` bounds to Entrez 1-based inclusive `seq_start` / `seq_stop` parameters.

        Args:
            accessions: 1D `BytesArray` of INSDC nuccore accessions (for example `b"NC_000913.3"`).
            intervals: Optional 0-based half-open [`Intervals`][baclib.interval.Intervals] batch
                aligned 1-to-1 with `accessions`.
            batch_size: Maximum unique unsliced accessions combined into one `efetch.fcgi` call.
            truncate_id: If `True`, keep only the first whitespace-delimited FASTA header token.
            uppercase: If `True`, normalize sequence bytes to ASCII uppercase.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch aligned 1-to-1 with `accessions`.

        Raises:
            TypeError: If `accessions` is not a 1D `BytesArray` or `intervals` is not `Intervals`.
            ValueError: If `accessions` contains empty entries, `intervals` length mismatches
                `accessions`, or any interval fails `0 <= start < end`.
            KeyError: If any requested accession or slice is missing.
        """
        clean = self.require_bytes_array(accessions, label="NCBI nuccore accession")
        if intervals is None:
            uniq, inv = self.unique_bytes(clean, label="NCBI nuccore accession")
            if len(uniq) == 0:
                return Seqs.empty()

            async def _fetch_chunk(chunk: Types.BytesArray) -> bytes:
                params: dict[str, str] = {
                    "db": "nuccore",
                    "id": ",".join(bytes(a).decode("utf-8") for a in chunk),
                    "rettype": "fasta",
                    "retmode": "text",
                }
                if self.api_key:
                    params["api_key"] = self.api_key
                raw = await self.aget_bytes("efetch.fcgi", params=params, allow_404=True)
                return raw if (raw and raw.lstrip().startswith(b">")) else b""

            raws = [r for r in self.map_batches(uniq, max(1, int(batch_size)), _fetch_chunk) if r]
            seqs = (
                FastaReader.parse_bytes(b"\n".join(raws), truncate_id=truncate_id, uppercase=uppercase)
                if raws
                else Seqs.empty()
            )
            pos = self._resolve_nuccore_positions(seqs.ids, uniq, label="NCBI nuccore")
            return seqs[pos[inv]]

        uniq_keys, inv_i32 = self._dedup_slices(clean, intervals)
        if len(uniq_keys) == 0:
            return Seqs.empty()

        async def _fetch_slice(row: Any) -> bytes:
            acc_b = bytes(row["acc"])
            st, en, strnd = int(row["start"]), int(row["end"]), int(row["strand"])
            params: dict[str, str] = {
                "db": "nuccore",
                "id": acc_b.decode("utf-8"),
                "rettype": "fasta",
                "retmode": "text",
                "seq_start": str(st + 1),
                "seq_stop": str(en),
                "strand": "2" if strnd < 0 else "1",
            }
            if self.api_key:
                params["api_key"] = self.api_key
            raw = await self.aget_bytes("efetch.fcgi", params=params, allow_404=True)
            if not raw or not raw.lstrip().startswith(b">"):
                raise KeyError(f"NCBI nuccore slice {acc_b!r}:{st}-{en} not found")
            return raw

        raw_slices = self.map_concurrent(_fetch_slice, uniq_keys)
        unique_seqs = FastaReader.parse_bytes(b"\n".join(raw_slices), truncate_id=truncate_id, uppercase=uppercase)
        if len(unique_seqs) != len(uniq_keys):
            parts: list[Seqs] = []
            for row, raw in zip(uniq_keys, raw_slices, strict=True):
                one = FastaReader.parse_bytes(raw, truncate_id=truncate_id, uppercase=uppercase)
                if len(one) == 0:
                    raise KeyError(
                        f"NCBI nuccore slice {bytes(row['acc'])!r}:{int(row['start'])}-{int(row['end'])} not found"
                    )
                parts.append(one[0:1])
            unique_seqs = parts[0] if len(parts) == 1 else Seqs.concat(parts)
        return unique_seqs[inv_i32]

    def fetch_annotated_seqs(
        self,
        accessions: Types.BytesArray,
        *,
        intervals: Intervals | None = None,
        batch_size: int = 50,
    ) -> AnnotatedSeqs:
        """Fetch and parse [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) nuccore records aligned 1-to-1 into `AnnotatedSeqs`.

        Requests [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) (`gbwithparts`) annotations
        first and hydrates any records omitting embedded `ORIGIN` bases (such as master WGS
        records) with `rettype=fasta`. Supports optional 0-based half-open
        [`Intervals`][baclib.interval.Intervals] coordinate slicing.

        Args:
            accessions: 1D `BytesArray` of INSDC nuccore accessions.
            intervals: Optional 0-based half-open [`Intervals`][baclib.interval.Intervals] batch
                aligned 1-to-1 with `accessions`.
            batch_size: Maximum unique unsliced accessions combined per `gbwithparts` call.

        Returns:
            [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] batch aligned 1-to-1 with
            `accessions`.

        Raises:
            TypeError: If `accessions` is not a 1D `BytesArray` or `intervals` is not `Intervals`.
            ValueError: If `accessions` contains empty entries, `intervals` length mismatches
                `accessions`, or any interval fails `0 <= start < end`.
            KeyError: If any requested accession or slice is missing.
        """
        clean = self.require_bytes_array(accessions, label="NCBI nuccore accession")
        if intervals is None:
            uniq, inv = self.unique_bytes(clean, label="NCBI nuccore accession")
            if len(uniq) == 0:
                return AnnotatedSeqs.empty()

            async def _fetch_gb_chunk(chunk: Types.BytesArray) -> bytes:
                params: dict[str, str] = {
                    "db": "nuccore",
                    "id": ",".join(bytes(a).decode("utf-8") for a in chunk),
                    "rettype": "gbwithparts",
                    "retmode": "text",
                }
                if self.api_key:
                    params["api_key"] = self.api_key
                raw = await self.aget_bytes("efetch.fcgi", params=params, allow_404=True)
                return raw if (raw and b"LOCUS" in raw[:512]) else b""

            valid_gbs = [r for r in self.map_batches(uniq, max(1, int(batch_size)), _fetch_gb_chunk) if r]
            ann = GenBankReader.parse_bytes(b"\n".join(valid_gbs)) if valid_gbs else AnnotatedSeqs.empty()
            if len(ann) > 0 and bool(np.any(empty_mask := ann.seqs.lengths == 0)):
                hydrated = self.fetch_seqs(ann.seqs.ids[empty_mask])
                if bool(np.all(empty_mask)):
                    ann = ann.replace(seqs=hydrated.replace(ids=ann.seqs.ids))
                else:
                    n_ann = len(ann)
                    take_idx = np.arange(n_ann, dtype=np.int32)
                    take_idx[empty_mask] = np.arange(n_ann, n_ann + len(hydrated), dtype=np.int32)
                    merged_seqs = Seqs.concat([ann.seqs, hydrated])[take_idx].replace(ids=ann.seqs.ids)
                    ann = ann.replace(seqs=merged_seqs)
            pos = self._resolve_nuccore_positions(ann.seqs.ids, uniq, label="NCBI nuccore")
            return ann[pos[inv]]

        uniq_keys, inv_i32 = self._dedup_slices(clean, intervals)
        if len(uniq_keys) == 0:
            return AnnotatedSeqs.empty()

        async def _fetch_ann_slice(row: Any) -> AnnotatedSeqs:
            acc_b = bytes(row["acc"])
            st, en, strnd = int(row["start"]), int(row["end"]), int(row["strand"])
            base_params: dict[str, str] = {
                "db": "nuccore",
                "id": acc_b.decode("utf-8"),
                "retmode": "text",
                "seq_start": str(st + 1),
                "seq_stop": str(en),
                "strand": "2" if strnd < 0 else "1",
            }
            if self.api_key:
                base_params["api_key"] = self.api_key
            raw_gb = await self.aget_bytes(
                "efetch.fcgi", params={**base_params, "rettype": "gbwithparts"}, allow_404=True
            )
            ann = GenBankReader.parse_bytes(raw_gb) if (raw_gb and b"LOCUS" in raw_gb[:512]) else AnnotatedSeqs.empty()
            if len(ann) > 0 and bool(np.all(ann.seqs.lengths > 0)):
                return ann
            raw_fa = await self.aget_bytes("efetch.fcgi", params={**base_params, "rettype": "fasta"}, allow_404=True)
            if not raw_fa or not raw_fa.lstrip().startswith(b">"):
                if len(ann) > 0:
                    return ann
                raise KeyError(f"NCBI nuccore slice {acc_b!r}:{st}-{en} not found")
            fa_seqs = FastaReader.parse_bytes(raw_fa)
            if len(fa_seqs) == 0:
                if len(ann) > 0:
                    return ann
                raise KeyError(f"NCBI nuccore slice {acc_b!r}:{st}-{en} not found")
            if len(ann) == len(fa_seqs):
                return ann.replace(seqs=fa_seqs)
            return AnnotatedSeqs.from_parts(fa_seqs)

        parts = self.map_concurrent(_fetch_ann_slice, uniq_keys)
        unique_ann = parts[0] if len(parts) == 1 else AnnotatedSeqs.concat(parts)
        return unique_ann[inv_i32]
