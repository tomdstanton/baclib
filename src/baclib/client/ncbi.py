"""Binary-first NCBI Datasets v2 (`datasets/v2`) and Entrez Nucleotide (`nuccore`) REST clients and SoA models."""

import io
import os
import re
import urllib.parse
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, ClassVar, Self

import numpy as np

from baclib.client.base import Client
from baclib.client.progress import ProgressReporter
from baclib.interval import Strand
from baclib.io.fasta import FastaReader
from baclib.io.genbank import GenBankReader
from baclib.io.gff import GffReader
from baclib.seq.genome import AnnotatedSeqs
from baclib.seq.models import Features, Seqs
from baclib.struct import Batch, Column, Struct, View
from baclib.types import Types


class AssemblyLevel(IntEnum):
    """Standardized NCBI Datasets v2 genome assembly completeness level."""

    UNKNOWN = 0
    CONTIG = 1
    SCAFFOLD = 2
    CHROMOSOME = 3
    COMPLETE_GENOME = 4

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> AssemblyLevel:
        """Parse an NCBI Datasets `assembly_level` string into an `AssemblyLevel` token."""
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
        """Return the NCBI Datasets v2 filter string for this assembly level."""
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


class AssemblyReport(View["AssemblyReports"]):
    """Zero-copy scalar cursor for an NCBI Datasets v2 genome assembly report in [`AssemblyReports`][baclib.client.ncbi.AssemblyReports]."""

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
        )


@dataclass(frozen=True, slots=True)
class AssemblyReports(Batch[AssemblyReport]):
    """Contiguous Structure-of-Arrays (SoA) batch of NCBI Datasets v2 genome assembly reports."""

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

    @classmethod
    def _clean_bytes(cls, val: Any) -> bytes:
        """Normalize a JSON string field to UTF-8 `bytes`, filtering out placeholder values."""
        if not (raw_b := Client._clean_bytes(val, collapse_whitespace=True)):
            return b""
        low = raw_b.decode("utf-8", errors="ignore").lower()
        if low in cls.BAD_META_VALUES or low.startswith("not available"):
            return b""
        return raw_b

    @classmethod
    def from_raw_dicts(cls, items: Iterable[Mapping[str, Any]]) -> Self:
        """Pack an iterable of NCBI Datasets v2 `reports` objects into an `AssemblyReports` SoA batch."""
        acc_list: list[bytes] = []
        paired_list: list[bytes] = []
        tax_name_list: list[bytes] = []
        taxid_list: list[int] = []
        strain_list: list[bytes] = []
        serovar_list: list[bytes] = []
        isolate_list: list[bytes] = []
        biosample_list: list[bytes] = []
        level_list: list[int] = []
        contig_list: list[int] = []
        length_list: list[int] = []

        for rep in items:
            if not isinstance(rep, Mapping) or not (
                acc_b := cls._clean_bytes(rep.get("accession") or rep.get("current_accession"))
            ):
                continue
            paired_b = cls._clean_bytes(rep.get("paired_accession"))

            org_map = org if isinstance(org := rep.get("organism"), Mapping) else {}
            tax_name_b = cls._clean_bytes(org_map.get("organism_name"))
            taxid = int(raw_tid_str) if (raw_tid_str := str(org_map.get("tax_id") or "")).isdigit() else 0

            infra_map = infraspec if isinstance(infraspec := org_map.get("infraspecific_names"), Mapping) else {}
            asm_map = asm_info if isinstance(asm_info := rep.get("assembly_info"), Mapping) else {}
            bs_map = biosample if isinstance(biosample := asm_map.get("biosample"), Mapping) else {}

            bs_attrs: dict[str, bytes] = {}
            for attr in bs_map.get("attributes") or ():
                if (
                    isinstance(attr, Mapping)
                    and (k := str(attr.get("name") or "").strip().lower())
                    and (v := cls._clean_bytes(attr.get("value")))
                ):
                    bs_attrs.setdefault(k, v)

            strain_b = (
                cls._clean_bytes(infra_map.get("strain"))
                or cls._clean_bytes(bs_map.get("strain"))
                or bs_attrs.get("strain", b"")
                or bs_attrs.get("culture_collection", b"")
            )
            serovar_b = (
                cls._clean_bytes(infra_map.get("serovar"))
                or cls._clean_bytes(bs_map.get("serovar"))
                or bs_attrs.get("serovar", b"")
                or bs_attrs.get("serotype", b"")
            )
            isolate_b = (
                cls._clean_bytes(infra_map.get("isolate"))
                or cls._clean_bytes(bs_map.get("isolate"))
                or bs_attrs.get("isolate", b"")
            )
            biosample_b = cls._clean_bytes(bs_map.get("accession"))
            level = int(AssemblyLevel.from_str(asm_map.get("assembly_level")))

            stats_map = stats if isinstance(stats := rep.get("assembly_stats"), Mapping) else {}
            contig_cnt = (
                int(raw_contigs_str)
                if (
                    raw_contigs_str := str(
                        stats_map.get("number_of_contigs") or stats_map.get("number_of_scaffolds") or ""
                    )
                ).isdigit()
                else 0
            )
            total_len = (
                int(raw_len_str)
                if (
                    raw_len_str := str(
                        stats_map.get("total_sequence_length") or stats_map.get("total_ungapped_length") or ""
                    )
                ).isdigit()
                else 0
            )

            acc_list.append(acc_b)
            paired_list.append(paired_b)
            tax_name_list.append(tax_name_b)
            taxid_list.append(taxid)
            strain_list.append(strain_b)
            serovar_list.append(serovar_b)
            isolate_list.append(isolate_b)
            biosample_list.append(biosample_b)
            level_list.append(level)
            contig_list.append(contig_cnt)
            length_list.append(total_len)

        if not acc_list:
            return cls.empty()
        return cls(
            accessions=np.array(acc_list, dtype="S"),
            paired_accessions=np.array(paired_list, dtype="S"),
            taxon_names=np.array(tax_name_list, dtype="S"),
            ncbi_taxids=np.array(taxid_list, dtype=np.int32),
            strains=np.array(strain_list, dtype="S"),
            serovars=np.array(serovar_list, dtype="S"),
            isolates=np.array(isolate_list, dtype="S"),
            biosamples=np.array(biosample_list, dtype="S"),
            assembly_levels=np.array(level_list, dtype=np.uint8),
            contig_counts=np.array(contig_list, dtype=np.int32),
            total_lengths=np.array(length_list, dtype=np.int64),
        )


class NcbiDatasetsClient(Client):
    """Binary-first client for the NCBI Datasets v2 REST API (`https://api.ncbi.nlm.nih.gov/datasets/v2`)."""

    DEFAULT_BASE_URL: ClassVar[str] = "https://api.ncbi.nlm.nih.gov/datasets/v2"

    def __init__(
        self,
        api_key: str | bytes | None = None,
        *,
        base_url: str | bytes = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        max_concurrency: int = 4,
        polite_delay: float | None = None,
        recorder: Any | None = None,
    ) -> None:
        raw_key = self._to_str(api_key).strip() if api_key is not None else os.environ.get("NCBI_API_KEY", "").strip()
        eff_delay = (0.11 if raw_key else 0.22) if polite_delay is None else float(polite_delay)
        super().__init__(
            base_url=base_url,
            api_key_header="api-key" if raw_key else None,
            api_key=raw_key or None,
            user_agent="baclib-ncbi-datasets-client/0.1",
            timeout=timeout,
            max_concurrency=max_concurrency,
            polite_delay=eff_delay,
            recorder=recorder,
            headers={"Accept": "application/json"},
        )

    @staticmethod
    def _normalize_accessions(
        accessions: str | bytes | Sequence[str | bytes] | Types.BytesArray,
    ) -> list[str]:
        if isinstance(accessions, (str, bytes, np.bytes_)):
            return [s] if (s := Client._to_str(accessions).strip()) else []
        raw_iter = accessions.tolist() if isinstance(accessions, np.ndarray) else accessions
        return list(dict.fromkeys(s for item in raw_iter if (s := Client._to_str(item).strip())))

    # 1. Assembly Report Queries ---------------------------------------------------------------------------------------
    def fetch_reports(
        self,
        accessions: str | bytes | Sequence[str | bytes] | Types.BytesArray,
        *,
        batch_size: int = 100,
    ) -> AssemblyReports:
        """Batch-fetch [`AssemblyReports`][baclib.client.ncbi.AssemblyReports] for one or more `GCF_`/`GCA_` accessions."""
        if not (unique_accs := self._normalize_accessions(accessions)):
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

        batches = self.map_batches(
            unique_accs, batch_size, _fetch_chunk, label="NCBI Datasets reports", report_single=True
        )
        return AssemblyReports.from_raw_dicts(r for batch_res in batches for r in batch_res)

    def fetch_report(self, accession: str | bytes) -> AssemblyReport | None:
        """Fetch a single [`AssemblyReport`][baclib.client.ncbi.AssemblyReport] by accession (`None` if not found)."""
        reports = self.fetch_reports(accession, batch_size=1)
        return reports[0] if len(reports) > 0 else None

    def search_by_taxon(
        self,
        taxon: str | bytes | int,
        *,
        reference_only: bool = False,
        assembly_level: AssemblyLevel | Sequence[AssemblyLevel] | None = None,
        page_size: int = 1000,
        max_results: int | None = None,
    ) -> AssemblyReports:
        """Query genome assembly reports for a taxonomic name or NCBI TaxID across paginated results."""
        if not (taxon_str := str(taxon) if isinstance(taxon, int) else self._to_str(taxon).strip()):
            return AssemblyReports.empty()

        encoded_taxon = urllib.parse.quote(taxon_str)
        base_params: list[tuple[str, str]] = [("page_size", str(min(max(1, int(page_size)), 1000)))]
        if reference_only:
            base_params.append(("filters.reference_only", "true"))
        if assembly_level is not None:
            levels = [assembly_level] if isinstance(assembly_level, AssemblyLevel) else list(assembly_level)
            for lvl in levels:
                if api_s := AssemblyLevel(int(lvl)).to_api_str():
                    base_params.append(("filters.assembly_level", api_s))

        raw_reports: list[Mapping[str, Any]] = []
        page_token: str | None = None
        prog = ProgressReporter.current()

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
                        if max_results is not None and len(raw_reports) >= max_results:
                            return AssemblyReports.from_raw_dicts(raw_reports[:max_results])
            if prog.is_active and (total_count := int(payload.get("total_count") or 0)) > 0:
                prog.report(
                    min(1.0, len(raw_reports) / total_count),
                    detail=f"NCBI Datasets taxon '{taxon_str}': {len(raw_reports):,}/{total_count:,} assemblies",
                )
            if not (next_tok := payload.get("next_page_token")) or not isinstance(reps, list) or not reps:
                break
            page_token = str(next_tok)

        return AssemblyReports.from_raw_dicts(raw_reports)

    # 2. In-Memory Sequence & Annotation Downloads ---------------------------------------------------------------------
    def _download_archive_payload(
        self,
        accession: str | bytes,
        annotation_type: str,
        suffixes: tuple[str, ...],
    ) -> bytes:
        """Stream an NCBI Datasets v2 ZIP package into memory and extract files matching `suffixes`."""
        if not (acc_s := urllib.parse.quote(self._to_str(accession).strip())):
            return b""
        if not (
            zip_bytes := self.get_bytes(
                f"genome/accession/{acc_s}/download",
                params={"include_annotation_type": annotation_type},
                headers={"Accept": "application/zip"},
                allow_404=True,
            )
        ):
            return b""
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            chunks = [
                zf.read(info.filename)
                for info in zf.infolist()
                if not info.is_dir() and info.filename.lower().endswith(suffixes)
            ]
        return b"\n".join(chunks)

    def fetch_genome_seqs(self, accession: str | bytes) -> Seqs:
        """Download and parse genomic contig sequences (`GENOME_FASTA`) in memory into a [`Seqs`][baclib.seq.models.Seqs] batch."""
        if not (raw_fna := self._download_archive_payload(accession, "GENOME_FASTA", (".fna", ".fa", ".fasta"))):
            return Seqs.empty()
        return FastaReader.parse_bytes(raw_fna)

    def fetch_protein_seqs(self, accession: str | bytes) -> Seqs:
        """Download and parse annotated protein sequences (`PROT_FASTA`) in memory into a [`Seqs`][baclib.seq.models.Seqs] batch."""
        if not (raw_faa := self._download_archive_payload(accession, "PROT_FASTA", (".faa", ".fa", ".fasta"))):
            return Seqs.empty()
        return FastaReader.parse_bytes(raw_faa)

    def fetch_features(self, accession: str | bytes) -> Features:
        """Download and parse GFF3 genomic annotations (`GENOME_GFF`) in memory into a [`Features`][baclib.seq.models.Features] batch."""
        if not (raw_gff := self._download_archive_payload(accession, "GENOME_GFF", (".gff", ".gff3"))):
            return Features.empty()
        return GffReader.parse_features(raw_gff)

    def fetch_annotated_seqs(self, accession: str | bytes) -> AnnotatedSeqs:
        """Download and parse GenBank genomic records (`GENOME_GBFF`) in memory into an [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch."""
        if not (raw_gbff := self._download_archive_payload(accession, "GENOME_GBFF", (".gbff", ".gbk", ".gb"))):
            return AnnotatedSeqs.empty()
        return GenBankReader.parse_bytes(raw_gbff)


@dataclass(frozen=True, slots=True)
class NuccoreQuery(Struct):
    """Parsed NCBI Nucleotide (`nuccore`) accession with optional 1-based coordinate slice and strand."""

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

    @property
    def is_sliced(self) -> bool:
        """Whether 1-based `seq_start`..`seq_stop` slicing is active."""
        return self.seq_start is not None and self.seq_stop is not None

    @property
    def canonical_spec(self) -> str:
        """Canonical accession or `accession:start-stop` (`(-)` when reverse) string."""
        if not self.is_sliced:
            return self.accession
        sfx = "(-)" if self.strand == Strand.REVERSE else ""
        return f"{self.accession}:{self.seq_start}-{self.seq_stop}{sfx}"

    @classmethod
    def is_assembly_accession(cls, raw: str | bytes) -> bool:
        """Return `True` when `raw` is a single NCBI Datasets `GCF_`/`GCA_` assembly accession."""
        s = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)).strip()
        return bool(cls.RE_ASSEMBLY.match(s))

    @classmethod
    def parse(cls, raw: str | bytes) -> Self:
        """Parse `'AB811596.1'` or `'NC_000913.3:2098447-2115600'` (`..` or `(-)` supported) into a `NuccoreQuery`."""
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
        """Parse one or more comma/semicolon-separated `nuccore` accession specs."""
        s = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)).strip()
        if not s:
            raise ValueError("Accession input must not be empty.")
        parts = [tok.strip() for tok in cls.RE_SPLIT_SPECS.split(s) if tok.strip()]
        if not parts:
            raise ValueError("Accession input must not be empty.")
        return tuple(cls.parse(p) for p in parts)


class NcbiNuccoreClient(Client):
    """NCBI Entrez E-utilities `nuccore` client supporting server-side coordinate slicing and `AnnotatedSeqs` hydration."""

    DEFAULT_BASE_URL: ClassVar[str] = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def __init__(
        self,
        api_key: str | bytes | None = None,
        *,
        base_url: str | bytes = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        polite_delay: float | None = None,
        recorder: Any | None = None,
    ) -> None:
        raw_key = self._to_str(api_key).strip() if api_key is not None else os.environ.get("NCBI_API_KEY", "").strip()
        eff_delay = (0.12 if raw_key else 0.35) if polite_delay is None else float(polite_delay)
        self._ncbi_api_key = raw_key
        super().__init__(
            base_url=base_url,
            user_agent="baclib-ncbi-nuccore-client/0.1",
            timeout=timeout,
            max_concurrency=2,
            polite_delay=eff_delay,
            recorder=recorder,
        )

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
            raw_s = self._to_str(accession).strip()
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
        if self._ncbi_api_key:
            params["api_key"] = self._ncbi_api_key
        return params

    def fetch_genbank_bytes(
        self,
        accession: str | bytes | NuccoreQuery,
        *,
        seq_start: int | None = None,
        seq_stop: int | None = None,
        strand: Strand | int | None = None,
    ) -> bytes:
        """Fetch INSDC GenBank (`gbwithparts`) flatfile bytes for a `nuccore` accession or `NuccoreQuery`."""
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
        """Fetch FASTA nucleotide bytes for a `nuccore` accession or `NuccoreQuery`."""
        params = self._efetch_params(accession, "fasta", seq_start=seq_start, seq_stop=seq_stop, strand=strand)
        if not params:
            return b""
        raw = self.get_bytes("efetch.fcgi", params=params, allow_404=True)
        return raw if (raw and raw.lstrip().startswith(b">")) else b""

    def fetch_annotated_seqs(self, query: str | bytes | NuccoreQuery) -> AnnotatedSeqs:
        """Fetch and parse `query` into an [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch (GenBank first, FASTA fallback)."""
        q = query if isinstance(query, NuccoreQuery) else NuccoreQuery.parse(query)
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
