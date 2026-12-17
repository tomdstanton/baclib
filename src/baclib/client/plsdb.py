"""Binary-first PLSDB 2025 REST API client, SoA plasmid models, and feature/search parsers.

Queries the PLSDB 2025 REST API (`https://ccb-microbe.cs.uni-saarland.de/plsdb2025/api`) for
curated bacterial plasmid sequences (`NZ_CP009273.1`), replicon incompatibility (`Inc`) types,
MOB-suite relaxase/MPF/oriT/mobility predictions, plasmid MLST (`pMLST`) profiles,
coordinate-bearing [`Features`][baclib.seq.models.Features] (`AMR`, `MOB`, `BGC`), and
server-side sequence/sketch similarity jobs (`mash_screen`, `mash_dist`, `blastn`, `tblastn`).

Key capabilities:

- **Multi-endpoint metadata filtering**:
  [`PlsdbClient.filter_accessions`][baclib.client.plsdb.PlsdbClient.filter_accessions] queries
  `/filter_nuccore`, `/filter_biosample`, and `/filter_taxonomy` concurrently and intersects
  the resulting `NUCCORE_ACC` sets.
- **Ragged SoA plasmid metadata & annotations**:
  [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids] stores per-plasmid scalar metadata
  alongside ragged 0-based half-open [`Features`][baclib.seq.models.Features] and pairs
  zero-copy with [`Seqs`][baclib.seq.models.Seqs] via
  [`to_annotated_seqs`][baclib.client.plsdb.PlsdbPlasmids.to_annotated_seqs].
- **Asynchronous job polling**:
  [`PlsdbClient.fetch_seqs`][baclib.client.plsdb.PlsdbClient.fetch_seqs] and
  [`PlsdbClient.search_seqs`][baclib.client.plsdb.PlsdbClient.search_seqs] submit multipart
  jobs to `/fasta` and `/sequence`, poll until completion, and emit status updates to
  [`ProgressReporter`][baclib.client.progress.ProgressReporter].

No API key is required. Default pacing uses `polite_delay=0.1` s and `max_concurrency=4`.

Examples:
    Parse PLSDB summary records and Mash search payloads offline into SoA batches:

    ```python
    from baclib.client.plsdb import PlsdbHits, PlsdbMobility, PlsdbPlasmids, PlsdbSearchType

    plasmids = PlsdbPlasmids.from_raw_dicts(
        [
            {
                "Metadata_annotations": {
                    "NUCCORE": {
                        "NUCCORE_ACC": "NZ_CP009273.1",
                        "Length": 93500,
                        "NUCCORE_GC": 0.51,
                        "NUCCORE_Topology": "circular",
                        "NUCCORE_Source": "RefSeq",
                    },
                    "Typing": {
                        "rep_type": "IncFII",
                        "relaxase_type": "MOBF",
                        "predicted_mobility": "conjugative",
                    },
                }
            }
        ]
    )
    assert len(plasmids) == 1
    assert plasmids[0].rep_types == b"IncFII"
    assert plasmids[0].mobility == PlsdbMobility.CONJUGATIVE

    hits = PlsdbHits.from_search_response(
        {
            "params": {"search_type": "mash_screen"},
            "sketch_size": 1000,
            "result": [
                {
                    "NUCCORE_ACC": "NZ_CP009273.1",
                    "identity": 0.998,
                    "shared_hashes": 950,
                    "pvalue": 0.0,
                    "median_multiplicity": 1,
                }
            ],
            "table_result": [{"NUCCORE_ACC": "NZ_CP009273.1", "MOB__rep_type": "IncFII"}],
        }
    )
    assert hits[0].search_type == PlsdbSearchType.MASH_SCREEN
    assert hits[0].plasmid.rep_types == b"IncFII"
    ```

    Filter plasmid accessions and download annotated plasmid records over the network:

    <!-- live-network -->
    ```python
    from baclib.client.plsdb import PlsdbClient, PlsdbSource
    from baclib.phylo.ranks import TaxonomicRank

    with PlsdbClient() as client:
        accs = client.filter_accessions(
            source=PlsdbSource.REFSEQ,
            circular=True,
            taxon=562,
            taxon_rank=TaxonomicRank.SPECIES,
        )
        plasmids = client.fetch_plasmids(accs[:3])
        assert len(plasmids) <= 3
    ```
"""

import json
import math
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from enum import IntEnum
from pathlib import Path
from typing import Any, ClassVar, Self
from urllib.error import HTTPError

import numpy as np

from baclib.client.base import Client
from baclib.client.progress import ProgressReporter
from baclib.hashing import BytesIndex
from baclib.interval import Interval, Intervals, Strand
from baclib.io.fasta import FastaReader, FastaWriter
from baclib.phylo.ranks import TaxonomicRank
from baclib.seq.genome import AnnotatedSeqs
from baclib.seq.models import FeatureKey, Features, Qualifiers, Seq, Seqs
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class PlsdbSearchType(IntEnum):
    """Supported PLSDB 2025 `/sequence` similarity search backends.

    Encodes `MASH_SCREEN` (`0`), `MASH_DIST` (`1`), `BLASTN` (`2`), and `TBLASTN` (`3`) as
    `uint8` codes in [`PlsdbHits.search_types`][baclib.client.plsdb.PlsdbHits].
    """

    MASH_SCREEN = 0
    MASH_DIST = 1
    BLASTN = 2
    TBLASTN = 3

    def to_api_str(self) -> str:
        """Return the lowercase PLSDB API `search_type` form value.

        Returns:
            One of `"mash_screen"`, `"mash_dist"`, `"blastn"`, or `"tblastn"`.
        """
        return self.name.lower()

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> PlsdbSearchType:
        """Parse a PLSDB `search_type` string or bytes token into `PlsdbSearchType`.

        Args:
            raw: Case-insensitive backend name (e.g. `"mash_screen"`, `"blastn"`).

        Returns:
            Matching [`PlsdbSearchType`][baclib.client.plsdb.PlsdbSearchType] member.

        Raises:
            ValueError: If `raw` is not a recognized PLSDB search backend.
        """
        norm = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw or "")).strip().upper()
        try:
            return cls[norm]
        except KeyError as exc:
            raise ValueError(f"Unsupported PLSDB search_type: {raw!r}") from exc


class PlsdbSource(IntEnum):
    """Primary nucleotide archive source recorded in PLSDB (`NUCCORE_Source`).

    Distinguishes unknown (`0`), RefSeq (`1`), and INSDC (`2`) records.
    """

    UNKNOWN = 0
    REFSEQ = 1
    INSDC = 2

    def to_api_str(self) -> str:
        """Return the `/filter_nuccore` `NUCCORE_Source` query parameter value.

        Returns:
            `"RefSeq"`, `"INSDC"`, or `""` for `PlsdbSource.UNKNOWN`.
        """
        return ("", "RefSeq", "INSDC")[self]

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> PlsdbSource:
        """Parse a PLSDB `NUCCORE_Source` label into a `PlsdbSource` member.

        Args:
            raw: Case-insensitive archive label (`"refseq"`, `"insd"`, `"insdc"`), or `None`.

        Returns:
            Matching [`PlsdbSource`][baclib.client.plsdb.PlsdbSource], or `PlsdbSource.UNKNOWN`.
        """
        norm = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw or "")).strip().lower()
        return {"refseq": cls.REFSEQ, "insd": cls.INSDC, "insdc": cls.INSDC}.get(norm, cls.UNKNOWN)


class PlsdbMobility(IntEnum):
    """MOB-suite predicted plasmid conjugative mobility class (`predicted_mobility`).

    Encodes `UNKNOWN` (`0`), `CONJUGATIVE` (`1`), `MOBILIZABLE` (`2`), and
    `NON_MOBILIZABLE` (`3`).
    """

    UNKNOWN = 0
    CONJUGATIVE = 1
    MOBILIZABLE = 2
    NON_MOBILIZABLE = 3

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> PlsdbMobility:
        """Parse a MOB-suite `predicted_mobility` string into a `PlsdbMobility` member.

        Args:
            raw: Mobility label such as `"conjugative"`, `"mobilizable"`, or
                `"non-mobilizable"`, or `None`.

        Returns:
            Matching [`PlsdbMobility`][baclib.client.plsdb.PlsdbMobility], or
            `PlsdbMobility.UNKNOWN`.
        """
        norm = (
            (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw or ""))
            .strip()
            .upper()
            .replace("-", "_")
        )
        return cls.__members__.get(norm, cls.UNKNOWN)


# SoA Plasmid & Search Hit Models --------------------------------------------------------------------------------------
class PlsdbPlasmid(View["PlsdbPlasmids"]):
    """Zero-copy scalar cursor for a plasmid record in [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids].

    Attributes:
        accession: INSDC/RefSeq nucleotide accession (`NUCCORE_ACC`, e.g. `b"NZ_CP009273.1"`).
        description: Record description line bytes.
        seq_length: Plasmid length in base pairs.
        gc: Fractional GC content (`float32`, `NaN` when absent).
        is_circular: Whether the replicon topology is circular.
        completeness: Completeness annotation bytes (`b"complete"`, etc.).
        source: Primary archive source as [`PlsdbSource`][baclib.client.plsdb.PlsdbSource].
        create_date: Record creation date bytes.
        biosample: Linked BioSample accession bytes.
        assembly: Linked genome assembly accession (`GCA_`/`GCF_`) bytes.
        taxid: NCBI Taxonomy numeric identifier (`0` if absent).
        taxon_name: Taxon name bytes reported in PLSDB.
        taxon_rank: Rank as [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank].
        location: Geographic location string bytes from BioSample metadata.
        latitude: Geographic latitude in decimal degrees (`NaN` if absent).
        longitude: Geographic longitude in decimal degrees (`NaN` if absent).
        ecosystem_tags: BioSample ecosystem classification tags bytes.
        disease: Associated Disease Ontology (`DOID`) term or identifier bytes.
        rep_types: MOB-suite replicon incompatibility (`Inc`) type annotations bytes.
        relaxase_types: MOB-suite relaxase family annotations (`MOBF`, `MOBP`, etc.).
        mpf_types: Mate-pair formation (`MPF`) system annotations bytes.
        orit_types: Origin-of-transfer (`oriT`) type annotations bytes.
        mobility: Predicted conjugative mobility as
            [`PlsdbMobility`][baclib.client.plsdb.PlsdbMobility].
        primary_cluster: MOB-suite primary cluster ID bytes.
        secondary_cluster: MOB-suite secondary cluster ID bytes.
        pmlst_scheme: Plasmid MLST scheme identifier bytes.
        pmlst_alleles: Plasmid MLST allele call profile bytes.
        amr_genes: Summary resistance-gene annotation symbols bytes.
        bgc_types: Summary antiSMASH biosynthetic gene cluster type labels bytes.
    """

    __slots__ = ()
    _batch: PlsdbPlasmids

    accession: Column[bytes] = Column("accessions", bytes)
    description: Column[bytes] = Column("descriptions", bytes)
    seq_length: Column[int] = Column("seq_lengths", int)
    gc: Column[float] = Column("gc_contents", float)
    is_circular: Column[bool] = Column("circular", bool)
    completeness: Column[bytes] = Column("completeness", bytes)
    source: Column[PlsdbSource] = Column("sources", lambda v: PlsdbSource(int(v)))
    create_date: Column[bytes] = Column("create_dates", bytes)
    biosample: Column[bytes] = Column("biosamples", bytes)
    assembly: Column[bytes] = Column("assemblies", bytes)
    taxid: Column[int] = Column("taxids", int)
    taxon_name: Column[bytes] = Column("taxon_names", bytes)
    taxon_rank: Column[TaxonomicRank] = Column("taxon_ranks", lambda v: TaxonomicRank(int(v)))
    location: Column[bytes] = Column("locations", bytes)
    latitude: Column[float] = Column("latitudes", float)
    longitude: Column[float] = Column("longitudes", float)
    ecosystem_tags: Column[bytes] = Column("ecosystem_tags", bytes)
    disease: Column[bytes] = Column("diseases", bytes)
    rep_types: Column[bytes] = Column("rep_types", bytes)
    relaxase_types: Column[bytes] = Column("relaxase_types", bytes)
    mpf_types: Column[bytes] = Column("mpf_types", bytes)
    orit_types: Column[bytes] = Column("orit_types", bytes)
    mobility: Column[PlsdbMobility] = Column("mobilities", lambda v: PlsdbMobility(int(v)))
    primary_cluster: Column[bytes] = Column("primary_clusters", bytes)
    secondary_cluster: Column[bytes] = Column("secondary_clusters", bytes)
    pmlst_scheme: Column[bytes] = Column("pmlst_schemes", bytes)
    pmlst_alleles: Column[bytes] = Column("pmlst_alleles", bytes)
    amr_genes: Column[bytes] = Column("amr_genes", bytes)
    bgc_types: Column[bytes] = Column("bgc_types", bytes)

    def __init__(
        self,
        accession: bytes,
        description: bytes = b"",
        seq_length: int = 0,
        gc: float = float("nan"),
        is_circular: bool = False,
        completeness: bytes = b"",
        source: PlsdbSource = PlsdbSource.UNKNOWN,
        create_date: bytes = b"",
        biosample: bytes = b"",
        assembly: bytes = b"",
        taxid: int = 0,
        taxon_name: bytes = b"",
        taxon_rank: TaxonomicRank = TaxonomicRank.NO_RANK,
        location: bytes = b"",
        latitude: float = float("nan"),
        longitude: float = float("nan"),
        ecosystem_tags: bytes = b"",
        disease: bytes = b"",
        rep_types: bytes = b"",
        relaxase_types: bytes = b"",
        mpf_types: bytes = b"",
        orit_types: bytes = b"",
        mobility: PlsdbMobility = PlsdbMobility.UNKNOWN,
        primary_cluster: bytes = b"",
        secondary_cluster: bytes = b"",
        pmlst_scheme: bytes = b"",
        pmlst_alleles: bytes = b"",
        amr_genes: bytes = b"",
        bgc_types: bytes = b"",
        features: Features | None = None,
    ) -> None:
        feats = Features.empty() if features is None else features
        self._bind_row(
            accessions=accession,
            descriptions=description,
            seq_lengths=int(seq_length),
            gc_contents=float(gc),
            circular=bool(is_circular),
            completeness=completeness,
            sources=int(PlsdbSource(int(source))),
            create_dates=create_date,
            biosamples=biosample,
            assemblies=assembly,
            taxids=int(taxid),
            taxon_names=taxon_name,
            taxon_ranks=int(TaxonomicRank(int(taxon_rank))),
            locations=location,
            latitudes=float(latitude),
            longitudes=float(longitude),
            ecosystem_tags=ecosystem_tags,
            diseases=disease,
            rep_types=rep_types,
            relaxase_types=relaxase_types,
            mpf_types=mpf_types,
            orit_types=orit_types,
            mobilities=int(PlsdbMobility(int(mobility))),
            primary_clusters=primary_cluster,
            secondary_clusters=secondary_cluster,
            pmlst_schemes=pmlst_scheme,
            pmlst_alleles=pmlst_alleles,
            amr_genes=amr_genes,
            bgc_types=bgc_types,
            features=feats,
            offsets=0,
            lengths=len(feats),
        )

    @property
    def features(self) -> Features:
        """Zero-copy slice of coordinate-bearing [`Features`][baclib.seq.models.Features] (`AMR`, `MOB`, `BGC`)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.features[off : off + int(self._batch.lengths[self._index])]


class PlsdbPlasmids(RaggedBatch[PlsdbPlasmid]):
    """Ragged Structure-of-Arrays (SoA) batch of PLSDB 2025 plasmids and coordinate features.

    Stores scalar metadata arrays aligned 1-to-1 per plasmid alongside a flattened ragged
    [`Features`][baclib.seq.models.Features] tape indexed by `offsets` and `lengths`.

    Attributes:
        accessions: 1D fixed-width byte array of `NUCCORE_ACC` accessions.
        descriptions: 1D fixed-width byte array of plasmid descriptions.
        seq_lengths: 1D `int32` array of plasmid lengths in base pairs.
        gc_contents: 1D `float32` array of GC fractions.
        circular: 1D boolean array flagging circular plasmid topologies.
        completeness: 1D fixed-width byte array of completeness labels.
        sources: 1D `uint8` array of [`PlsdbSource`][baclib.client.plsdb.PlsdbSource] codes.
        create_dates: 1D fixed-width byte array of creation date strings.
        biosamples: 1D fixed-width byte array of BioSample accessions.
        assemblies: 1D fixed-width byte array of linked assembly accessions.
        taxids: 1D `int32` array of NCBI Taxonomy IDs.
        taxon_names: 1D fixed-width byte array of taxon names.
        taxon_ranks: 1D `uint8` array of [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank]
            codes.
        locations: 1D fixed-width byte array of geographic location labels.
        latitudes: 1D `float32` array of decimal latitudes.
        longitudes: 1D `float32` array of decimal longitudes.
        ecosystem_tags: 1D fixed-width byte array of BioSample ecosystem tags.
        diseases: 1D fixed-width byte array of Disease Ontology (`DOID`) annotations.
        rep_types: 1D fixed-width byte array of Inc replicon types.
        relaxase_types: 1D fixed-width byte array of MOB relaxase families.
        mpf_types: 1D fixed-width byte array of MPF types.
        orit_types: 1D fixed-width byte array of `oriT` types.
        mobilities: 1D `uint8` array of [`PlsdbMobility`][baclib.client.plsdb.PlsdbMobility]
            codes.
        primary_clusters: 1D fixed-width byte array of MOB-suite primary cluster IDs.
        secondary_clusters: 1D fixed-width byte array of MOB-suite secondary cluster IDs.
        pmlst_schemes: 1D fixed-width byte array of pMLST scheme names.
        pmlst_alleles: 1D fixed-width byte array of pMLST allele profiles.
        amr_genes: 1D fixed-width byte array of summary AMR gene symbols.
        bgc_types: 1D fixed-width byte array of summary BGC types.
        features: Flattened [`Features`][baclib.seq.models.Features] batch of `AMR`, `MOB`,
            and `BGC` coordinate annotations across all plasmids.
        offsets: 1D `int32` array of starting indices into `features` per plasmid.
        lengths: 1D `int32` array of feature counts per plasmid.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("features",)

    accessions: Types.BytesArray
    descriptions: Types.BytesArray
    seq_lengths: Types.Int32Array
    gc_contents: Types.Float32Array
    circular: Types.BoolArray
    completeness: Types.BytesArray
    sources: Types.UInt8Array
    create_dates: Types.BytesArray
    biosamples: Types.BytesArray
    assemblies: Types.BytesArray
    taxids: Types.Int32Array
    taxon_names: Types.BytesArray
    taxon_ranks: Types.UInt8Array
    locations: Types.BytesArray
    latitudes: Types.Float32Array
    longitudes: Types.Float32Array
    ecosystem_tags: Types.BytesArray
    diseases: Types.BytesArray
    rep_types: Types.BytesArray
    relaxase_types: Types.BytesArray
    mpf_types: Types.BytesArray
    orit_types: Types.BytesArray
    mobilities: Types.UInt8Array
    primary_clusters: Types.BytesArray
    secondary_clusters: Types.BytesArray
    pmlst_schemes: Types.BytesArray
    pmlst_alleles: Types.BytesArray
    amr_genes: Types.BytesArray
    bgc_types: Types.BytesArray
    features: Features
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @staticmethod
    def _as_bytes(val: Any) -> bytes:
        if val is None or val == "":
            return b""
        if isinstance(val, (bytes, bytearray, np.bytes_)):
            return bytes(val).strip()
        return str(val).strip().encode("utf-8")

    @staticmethod
    def _as_int(val: Any, default: int = 0) -> int:
        if val is None or val == "":
            return default
        try:
            return int(float(val))
        except TypeError, ValueError:
            return default

    @staticmethod
    def _as_float(val: Any, default: float = float("nan")) -> float:
        if val is None or val == "":
            return default
        try:
            out = float(val)
            return default if math.isnan(out) else out
        except TypeError, ValueError:
            return default

    @staticmethod
    def _parse_strand(raw: Any) -> Strand:
        if raw is None:
            return Strand.UNSTRANDED
        s = str(raw).strip().lower()
        match s:
            case "+" | "plus" | "1" | "+1" | "forward":
                return Strand.FORWARD
            case "-" | "minus" | "-1" | "reverse":
                return Strand.REVERSE
            case _:
                return Strand.UNSTRANDED

    @classmethod
    def _parse_sequence_annotations(cls, seq_ann: Any) -> Features:
        if not isinstance(seq_ann, Mapping):
            return Features.empty()
        f_keys: list[int] = []
        starts: list[int] = []
        ends: list[int] = []
        strands: list[int] = []
        q_batches: list[Qualifiers] = []
        q_lens: list[int] = []

        def _append_feat(
            fkey: FeatureKey,
            raw_start: Any,
            raw_end: Any,
            strand: Strand,
            pairs: list[tuple[bytes, bytes]],
        ) -> None:
            s_val = cls._as_int(raw_start, 0)
            e_val = cls._as_int(raw_end, 0)
            if s_val <= 0 or e_val <= 0:
                return
            lo, hi = (s_val, e_val) if s_val <= e_val else (e_val, s_val)
            if strand is Strand.UNSTRANDED and s_val != e_val:
                strand = Strand.FORWARD if s_val < e_val else Strand.REVERSE
            non_empty = [(k, v) for k, v in pairs if v]
            quals = Qualifiers.from_mapping(non_empty) if non_empty else Qualifiers.empty()
            f_keys.append(int(fkey))
            starts.append(lo - 1)
            ends.append(hi)
            strands.append(int(strand))
            q_batches.append(quals)
            q_lens.append(len(quals))

        for amr in seq_ann.get("AMR") or ():
            if not isinstance(amr, Mapping):
                continue
            _append_feat(
                FeatureKey.CDS,
                amr.get("input_gene_start"),
                amr.get("input_gene_stop"),
                cls._parse_strand(amr.get("strand_orientation")),
                [
                    (b"source", cls._as_bytes(amr.get("analysis_software_name") or b"amrfinderplus")),
                    (b"gene", cls._as_bytes(amr.get("gene_symbol"))),
                    (b"product", cls._as_bytes(amr.get("gene_name"))),
                    (b"drug_class", cls._as_bytes(amr.get("drug_class"))),
                    (b"antimicrobial_agent", cls._as_bytes(amr.get("antimicrobial_agent"))),
                    (b"identity", cls._as_bytes(amr.get("sequence_identity"))),
                    (b"coverage", cls._as_bytes(amr.get("coverage_percentage"))),
                ],
            )

        for mob in seq_ann.get("MOB_details") or ():
            if not isinstance(mob, Mapping):
                continue
            biomarker = cls._as_bytes(mob.get("biomarker"))
            fkey = FeatureKey.REGULATORY if biomarker.lower() == b"orit" else FeatureKey.MOBILE_ELEMENT
            _append_feat(
                fkey,
                mob.get("sstart"),
                mob.get("send"),
                cls._parse_strand(mob.get("sstrand")),
                [
                    (b"source", b"mob_suite"),
                    (b"biomarker", biomarker),
                    (b"element", cls._as_bytes(mob.get("element"))),
                    (b"mob_suite_id", cls._as_bytes(mob.get("MOB_suite_ID"))),
                    (b"identity", cls._as_bytes(mob.get("pident"))),
                    (b"coverage", cls._as_bytes(mob.get("qcovhsp"))),
                    (b"evalue", cls._as_bytes(mob.get("evalue"))),
                    (b"bitscore", cls._as_bytes(mob.get("bitscore"))),
                ],
            )

        for bgc in seq_ann.get("BGC") or ():
            if not isinstance(bgc, Mapping):
                continue
            _append_feat(
                FeatureKey.BIOSYNTHETIC_GENE_CLUSTER,
                bgc.get("start"),
                bgc.get("end"),
                cls._parse_strand(bgc.get("strand")),
                [
                    (b"source", b"antismash"),
                    (b"bgc_type", cls._as_bytes(bgc.get("bgc_type"))),
                    (b"completeness", cls._as_bytes(bgc.get("completeness"))),
                    (b"gene_count", cls._as_bytes(bgc.get("gene_count"))),
                ],
            )

        if not f_keys:
            return Features.empty()
        q_lens_arr = np.array(q_lens, dtype=np.int32)
        return Features(
            keys=np.array(f_keys, dtype=np.uint8),
            intervals=Intervals(
                starts=np.array(starts, dtype=np.int32),
                ends=np.array(ends, dtype=np.int32),
                strands=np.array(strands, dtype=np.int8),
            ),
            qualifiers=Qualifiers.concat(q_batches),
            offsets=Features.lengths_to_offsets(q_lens_arr),
            lengths=q_lens_arr,
        )

    @staticmethod
    def _field(sec: Mapping[str, Any], prefix: str, key: str, *, is_flat: bool) -> Any:
        return sec.get(f"{prefix}__{key}" if is_flat else key)

    @classmethod
    def from_raw_dicts(cls, items: Iterable[Mapping[str, Any]]) -> Self:
        """Pack PLSDB `/summary` payloads or `/sequence` `table_result` dicts into `PlsdbPlasmids`.

        Handles both nested `/summary` objects (with `Metadata_annotations` and
        `Sequence_annotations`) and flattened `PREFIX__field` rows from `/sequence` search
        tables.

        Args:
            items: Iterable of JSON mappings representing PLSDB plasmid records.

        Returns:
            Contiguous [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids] batch.
        """
        rows: list[tuple[Any, ...]] = []
        feat_batches: list[Features] = []
        feat_lens: list[int] = []

        for raw in items:
            if not isinstance(raw, Mapping):
                continue
            if isinstance(meta := raw.get("Metadata_annotations"), Mapping):
                nuc = meta.get("NUCCORE") if isinstance(meta.get("NUCCORE"), Mapping) else {}
                bio = meta.get("BIOSAMPLE") if isinstance(meta.get("BIOSAMPLE"), Mapping) else {}
                asm = meta.get("ASSEMBLY") if isinstance(meta.get("ASSEMBLY"), Mapping) else {}
                tax = meta.get("TAXONOMY") if isinstance(meta.get("TAXONOMY"), Mapping) else {}
                typ = meta.get("Typing") if isinstance(meta.get("Typing"), Mapping) else {}
                is_flat = False
                feats = cls._parse_sequence_annotations(raw.get("Sequence_annotations"))
            else:
                nuc = bio = asm = tax = typ = raw
                is_flat = True
                feats = Features.empty()

            acc = cls._as_bytes(nuc.get("NUCCORE_ACC"))
            if not acc:
                continue
            f = cls._field
            rows.append(
                (
                    acc,
                    cls._as_bytes(nuc.get("NUCCORE_Description")),
                    cls._as_int(nuc.get("Length")),
                    cls._as_float(nuc.get("NUCCORE_GC")),
                    str(nuc.get("NUCCORE_Topology") or "").strip().lower() == "circular",
                    cls._as_bytes(nuc.get("NUCCORE_Completeness")),
                    int(PlsdbSource.from_str(nuc.get("NUCCORE_Source"))),
                    cls._as_bytes(nuc.get("NUCCORE_CreateDate")),
                    cls._as_bytes(f(bio, "BIOSAMPLE", "BIOSAMPLE_ACC", is_flat=is_flat)),
                    cls._as_bytes(f(asm, "ASSEMBLY", "ASSEMBLY_ACC", is_flat=is_flat)),
                    cls._as_int(f(tax, "TAXONOMY", "TAXONOMY_UID", is_flat=is_flat)),
                    cls._as_bytes(f(tax, "TAXONOMY", "TAXONOMY_taxon_name", is_flat=is_flat)),
                    int(TaxonomicRank.from_str(f(tax, "TAXONOMY", "TAXONOMY_taxon_rank", is_flat=is_flat))),
                    cls._as_bytes(f(bio, "BIOSAMPLE", "LOCATION_name", is_flat=is_flat)),
                    cls._as_float(f(bio, "BIOSAMPLE", "LOCATION_lat", is_flat=is_flat)),
                    cls._as_float(f(bio, "BIOSAMPLE", "LOCATION_lng", is_flat=is_flat)),
                    cls._as_bytes(f(bio, "BIOSAMPLE", "ECOSYSTEM_tags", is_flat=is_flat)),
                    cls._as_bytes(
                        f(bio, "BIOSAMPLE", "DISEASE_ontid_name", is_flat=is_flat)
                        or f(bio, "BIOSAMPLE", "DISEASE_ontid", is_flat=is_flat)
                    ),
                    cls._as_bytes(f(typ, "MOB", "rep_type", is_flat=is_flat)),
                    cls._as_bytes(f(typ, "MOB", "relaxase_type", is_flat=is_flat)),
                    cls._as_bytes(f(typ, "MOB", "mpf_type", is_flat=is_flat)),
                    cls._as_bytes(f(typ, "MOB", "orit_type", is_flat=is_flat)),
                    int(PlsdbMobility.from_str(f(typ, "MOB", "predicted_mobility", is_flat=is_flat))),
                    cls._as_bytes(f(typ, "MOB", "primary_cluster_id", is_flat=is_flat)),
                    cls._as_bytes(f(typ, "MOB", "secondary_cluster_id", is_flat=is_flat)),
                    cls._as_bytes(f(typ, "MOB", "PMLST_scheme", is_flat=is_flat)),
                    cls._as_bytes(f(typ, "MOB", "PMLST_alleles", is_flat=is_flat)),
                    cls._as_bytes(nuc.get("AMR_genes")),
                    cls._as_bytes(nuc.get("BGC_types")),
                )
            )
            feat_batches.append(feats)
            feat_lens.append(len(feats))

        if not rows:
            return cls.empty()
        cols = tuple(zip(*rows, strict=True))
        lens_arr = np.array(feat_lens, dtype=np.int32)
        kwargs: dict[str, Any] = {
            fname: np.array(col, dtype="S" if cls._field_dtypes[fname].kind == "S" else cls._field_dtypes[fname])
            for fname, col in zip(cls._record_fields, cols, strict=True)
        }
        return cls(
            **kwargs,
            features=Features.concat(feat_batches),
            offsets=cls.lengths_to_offsets(lens_arr),
            lengths=lens_arr,
        )

    def to_annotated_seqs(self, seqs: Seqs) -> AnnotatedSeqs:
        """Pair this batch's `circular` topology and `features` zero-copy with matching `seqs`.

        Reorders `seqs` by accession via [`BytesIndex`][baclib.hashing.BytesIndex] when sequence
        IDs do not already match `self.accessions` positionally.

        Args:
            seqs: [`Seqs`][baclib.seq.models.Seqs] batch containing nucleotide sequences keyed
                by `NUCCORE_ACC` accession IDs.

        Returns:
            Contiguous [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch aligned to
            `self.accessions`.

        Raises:
            KeyError: If any accession in `self.accessions` is missing from `seqs.ids`.
        """
        if len(self) == 0:
            return AnnotatedSeqs.empty()
        if len(seqs) == len(self) and np.array_equal(seqs.ids, self.accessions):
            aligned = seqs
        else:
            aligned = seqs[BytesIndex.build(seqs.ids).resolve_batch(self.accessions, label="PLSDB accession")]
        s, e = self.active_bounds
        active_feats = self.features if (s == 0 and e == len(self.features)) else self.features[s:e]
        norm_offs = self.offsets if s == 0 else np.ascontiguousarray(self.offsets - s, dtype=np.int32)
        return AnnotatedSeqs(
            seqs=aligned,
            circular=self.circular,
            features=active_feats,
            offsets=norm_offs,
            lengths=self.lengths,
        )


class PlsdbHit(View["PlsdbHits"]):
    """Zero-copy scalar cursor for a `/sequence` search hit in [`PlsdbHits`][baclib.client.plsdb.PlsdbHits].

    Attributes:
        search_type: Backend producing this hit as
            [`PlsdbSearchType`][baclib.client.plsdb.PlsdbSearchType].
        query_id: Query sequence identifier bytes (`qseqid` / `query`).
        accession: Matched plasmid `NUCCORE_ACC` bytes.
        identity: Fractional sequence identity in `[0.0, 1.0]` (BLAST `pident` scaled by `1/100`).
        distance: Mash distance estimate (`NaN` for BLAST hits).
        query_coverage: Fractional overall query coverage in `[0.0, 1.0]` (`NaN` for Mash hits).
        hsp_coverage: Fractional per-HSP query coverage in `[0.0, 1.0]` (`NaN` for Mash hits).
        pvalue: Statistical p-value (Mash) or E-value (BLAST).
        bitscore: BLAST alignment bitscore (`NaN` for Mash hits).
        shared_hashes: Count of shared MinHash sketches (`0` for BLAST hits).
        sketch_size: Total MinHash sketch size reported for Mash hits (`0` for BLAST hits).
        median_multiplicity: Median k-mer multiplicity for `mash_screen` hits.
        query_interval: 0-based half-open alignment [`Interval`][baclib.interval.Interval] on
            the query sequence.
        target_interval: 0-based half-open alignment [`Interval`][baclib.interval.Interval] on
            the target plasmid sequence.
        plasmid: Paired [`PlsdbPlasmid`][baclib.client.plsdb.PlsdbPlasmid] metadata view.
    """

    __slots__ = ()
    _batch: PlsdbHits

    search_type: Column[PlsdbSearchType] = Column("search_types", lambda v: PlsdbSearchType(int(v)))
    query_id: Column[bytes] = Column("query_ids", bytes)
    accession: Column[bytes] = Column("accessions", bytes)
    identity: Column[float] = Column("identities", float)
    distance: Column[float] = Column("distances", float)
    query_coverage: Column[float] = Column("query_coverages", float)
    hsp_coverage: Column[float] = Column("hsp_coverages", float)
    pvalue: Column[float] = Column("pvalues", float)
    bitscore: Column[float] = Column("bitscores", float)
    shared_hashes: Column[int] = Column("shared_hashes", int)
    sketch_size: Column[int] = Column("sketch_sizes", int)
    median_multiplicity: Column[int] = Column("median_multiplicities", int)
    query_interval: Column[Interval] = Column("query_intervals")
    target_interval: Column[Interval] = Column("target_intervals")
    plasmid: Column[PlsdbPlasmid] = Column("plasmids")

    def __init__(
        self,
        accession: bytes,
        search_type: PlsdbSearchType = PlsdbSearchType.MASH_SCREEN,
        query_id: bytes = b"",
        identity: float = float("nan"),
        distance: float = float("nan"),
        query_coverage: float = float("nan"),
        hsp_coverage: float = float("nan"),
        pvalue: float = float("nan"),
        bitscore: float = float("nan"),
        shared_hashes: int = 0,
        sketch_size: int = 0,
        median_multiplicity: int = 0,
        query_interval: Interval | None = None,
        target_interval: Interval | None = None,
        plasmid: PlsdbPlasmid | None = None,
    ) -> None:
        q_iv = Interval(0, 0, Strand.UNSTRANDED) if query_interval is None else query_interval
        t_iv = Interval(0, 0, Strand.UNSTRANDED) if target_interval is None else target_interval
        pls = PlsdbPlasmid(accession=accession) if plasmid is None else plasmid
        self._bind_row(
            search_types=int(PlsdbSearchType(int(search_type))),
            query_ids=query_id,
            accessions=accession,
            identities=float(identity),
            distances=float(distance),
            query_coverages=float(query_coverage),
            hsp_coverages=float(hsp_coverage),
            pvalues=float(pvalue),
            bitscores=float(bitscore),
            shared_hashes=int(shared_hashes),
            sketch_sizes=int(sketch_size),
            median_multiplicities=int(median_multiplicity),
            query_intervals=q_iv.to_batch(),
            target_intervals=t_iv.to_batch(),
            plasmids=pls.to_batch(),
        )


class PlsdbHits(Batch[PlsdbHit]):
    """Structure-of-Arrays (SoA) batch of PLSDB `/sequence` hits paired 1-to-1 with `PlsdbPlasmids`.

    Unifies Mash (`mash_screen`, `mash_dist`) and BLAST (`blastn`, `tblastn`) hits under a
    single columnar schema with 0-based half-open alignment intervals and embedded plasmid
    metadata.

    Attributes:
        search_types: 1D `uint8` array of
            [`PlsdbSearchType`][baclib.client.plsdb.PlsdbSearchType] codes.
        query_ids: 1D fixed-width byte array of query sequence identifiers.
        accessions: 1D fixed-width byte array of matched plasmid `NUCCORE_ACC` accessions.
        identities: 1D `float32` array of fractional identities in `[0.0, 1.0]`.
        distances: 1D `float32` array of Mash distances (`NaN` for BLAST).
        query_coverages: 1D `float32` array of fractional query coverages (`NaN` for Mash).
        hsp_coverages: 1D `float32` array of fractional HSP coverages (`NaN` for Mash).
        pvalues: 1D `float64` array of Mash p-values or BLAST E-values.
        bitscores: 1D `float32` array of BLAST bitscores (`NaN` for Mash).
        shared_hashes: 1D `int32` array of shared sketch hash counts.
        sketch_sizes: 1D `int32` array of sketch sizes.
        median_multiplicities: 1D `int32` array of median sketch multiplicities.
        query_intervals: [`Intervals`][baclib.interval.Intervals] batch of query hit coordinates.
        target_intervals: [`Intervals`][baclib.interval.Intervals] batch of target plasmid
            coordinates.
        plasmids: Embedded [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids] batch joined
            1-to-1 by matched `NUCCORE_ACC`.
    """

    search_types: Types.UInt8Array
    query_ids: Types.BytesArray
    accessions: Types.BytesArray
    identities: Types.Float32Array
    distances: Types.Float32Array
    query_coverages: Types.Float32Array
    hsp_coverages: Types.Float32Array
    pvalues: Types.Float64Array
    bitscores: Types.Float32Array
    shared_hashes: Types.Int32Array
    sketch_sizes: Types.Int32Array
    median_multiplicities: Types.Int32Array
    query_intervals: Intervals
    target_intervals: Intervals
    plasmids: PlsdbPlasmids

    @staticmethod
    def _parse_blast_interval(raw_start: Any, raw_end: Any) -> tuple[int, int, int]:
        s = PlsdbPlasmids._as_int(raw_start, 0)
        e = PlsdbPlasmids._as_int(raw_end, 0)
        if s <= 0 or e <= 0:
            return 0, 0, int(Strand.UNSTRANDED)
        if s <= e:
            return s - 1, e, int(Strand.FORWARD)
        return e - 1, s, int(Strand.REVERSE)

    @classmethod
    def from_search_response(
        cls,
        payload: Mapping[str, Any],
        *,
        search_type: PlsdbSearchType | None = None,
    ) -> Self:
        """Parse a completed PLSDB 2025 `GET /sequence` JSON payload into `PlsdbHits`.

        Joins each record in `result` with its matching plasmid metadata row in `table_result`
        and scales BLAST percentage identity/coverage fields into `[0.0, 1.0]`.

        Args:
            payload: Parsed JSON dictionary returned by `POST /sequence` or `GET /sequence`.
            search_type: Optional explicit [`PlsdbSearchType`][baclib.client.plsdb.PlsdbSearchType]
                overriding `payload["params"]["search_type"]`.

        Returns:
            Contiguous [`PlsdbHits`][baclib.client.plsdb.PlsdbHits] batch (empty when no hits
            are reported).
        """
        inner = payload["results"] if isinstance(payload.get("results"), Mapping) else payload
        if not isinstance(inner, Mapping):
            return cls.empty()

        params_obj = raw_p if isinstance(raw_p := inner.get("params"), Mapping) else {}
        resolved_type = (
            PlsdbSearchType.from_str(params_obj.get("search_type"))
            if search_type is None and params_obj.get("search_type")
            else (PlsdbSearchType.MASH_SCREEN if search_type is None else search_type)
        )
        sketch_sz = PlsdbPlasmids._as_int(inner.get("sketch_size"), 0)

        meta_by_acc: dict[bytes, Mapping[str, Any]] = {}
        for row in inner.get("table_result") or ():
            if isinstance(row, Mapping) and (acc_b := PlsdbPlasmids._as_bytes(row.get("NUCCORE_ACC"))):
                meta_by_acc[acc_b] = row

        raw_hits = inner.get("result")
        if not isinstance(raw_hits, list) or not raw_hits:
            return cls.empty()

        n_type = int(resolved_type)
        is_blast = resolved_type in (PlsdbSearchType.BLASTN, PlsdbSearchType.TBLASTN)
        nan = float("nan")
        unstranded = int(Strand.UNSTRANDED)
        rows: list[tuple[Any, ...]] = []
        meta_rows: list[Mapping[str, Any]] = []

        for hit in raw_hits:
            if not isinstance(hit, Mapping):
                continue
            acc_b = PlsdbPlasmids._as_bytes(hit.get("NUCCORE_ACC") or hit.get("ACC_NUCCORE"))
            if not acc_b:
                continue
            qid_b = PlsdbPlasmids._as_bytes(hit.get("qseqid") or hit.get("query"))
            if is_blast:
                pident = PlsdbPlasmids._as_float(hit.get("pident"))
                qcov = PlsdbPlasmids._as_float(hit.get("qcov") if hit.get("qcov") is not None else hit.get("qcovs"))
                qcovhsp = PlsdbPlasmids._as_float(hit.get("qcovhsp"))
                q_iv = cls._parse_blast_interval(hit.get("qstart"), hit.get("qend"))
                t_iv = cls._parse_blast_interval(hit.get("sstart"), hit.get("send"))
                metrics = (
                    pident / 100.0 if not math.isnan(pident) else nan,
                    nan,
                    qcov / 100.0 if not math.isnan(qcov) else nan,
                    qcovhsp / 100.0 if not math.isnan(qcovhsp) else nan,
                    PlsdbPlasmids._as_float(hit.get("evalue")),
                    PlsdbPlasmids._as_float(hit.get("bitscore")),
                    0,
                    0,
                    0,
                )
            else:
                q_iv = t_iv = (0, 0, unstranded)
                metrics = (
                    PlsdbPlasmids._as_float(hit.get("identity")),
                    PlsdbPlasmids._as_float(hit.get("distance")),
                    nan,
                    nan,
                    PlsdbPlasmids._as_float(hit.get("pvalue")),
                    nan,
                    PlsdbPlasmids._as_int(hit.get("shared_hashes")),
                    sketch_sz,
                    PlsdbPlasmids._as_int(hit.get("median_multiplicity")),
                )
            rows.append((n_type, qid_b, acc_b, *metrics, *q_iv, *t_iv))
            meta_rows.append(meta_by_acc.get(acc_b, {"NUCCORE_ACC": acc_b.decode("ascii", errors="ignore")}))

        if not rows:
            return cls.empty()
        cols = tuple(zip(*rows, strict=True))
        scalar_names = cls._all_fields[:12]
        scalar_kw: dict[str, Any] = {
            fname: np.array(col, dtype="S" if cls._field_dtypes[fname].kind == "S" else cls._field_dtypes[fname])
            for fname, col in zip(scalar_names, cols[:12], strict=True)
        }
        return cls(
            **scalar_kw,
            query_intervals=Intervals(
                np.array(cols[12], dtype=np.int32),
                np.array(cols[13], dtype=np.int32),
                np.array(cols[14], dtype=np.int8),
            ),
            target_intervals=Intervals(
                np.array(cols[15], dtype=np.int32),
                np.array(cols[16], dtype=np.int32),
                np.array(cols[17], dtype=np.int8),
            ),
            plasmids=PlsdbPlasmids.from_raw_dicts(meta_rows),
        )


# PLSDB 2025 REST API Client -------------------------------------------------------------------------------------------
class PlsdbClient(Client):
    """Rate-limited HTTP/1.1 client for the PLSDB 2025 REST API.

    Supports concurrent multi-endpoint filtering, plasmid summary hydration, asynchronous
    FASTA archive polling, zero-copy `AnnotatedSeqs` assembly, and server-side Mash/BLAST
    similarity searches.

    Attributes:
        DEFAULT_BASE_URL: Default PLSDB 2025 REST API root URL
            (`https://ccb-microbe.cs.uni-saarland.de/plsdb2025/api`).

    Examples:
        <!-- live-network -->
        ```python
        from baclib.client.plsdb import PlsdbClient

        with PlsdbClient() as client:
            plasmids = client.fetch_plasmids(["NZ_CP009273.1"])
            assert len(plasmids) == 1
        ```
    """

    DEFAULT_BASE_URL: ClassVar[str] = "https://ccb-microbe.cs.uni-saarland.de/plsdb2025/api"
    _RUNNING_LABELS: ClassVar[frozenset[str]] = frozenset({"started", "running", "queued", "pending"})
    _TAXON_RANK_PARAM: ClassVar[dict[TaxonomicRank, str]] = {
        TaxonomicRank.DOMAIN: "TAXONOMY_superkingdom",
        TaxonomicRank.PHYLUM: "TAXONOMY_phylum",
        TaxonomicRank.CLASS: "TAXONOMY_class",
        TaxonomicRank.ORDER: "TAXONOMY_order",
        TaxonomicRank.FAMILY: "TAXONOMY_family",
        TaxonomicRank.GENUS: "TAXONOMY_genus",
        TaxonomicRank.SPECIES: "TAXONOMY_species",
        TaxonomicRank.STRAIN: "TAXONOMY_strain",
    }

    def __init__(
        self,
        *,
        base_url: str | bytes = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        max_concurrency: int = 4,
        polite_delay: float = 0.1,
        max_retries: int = 3,
        recorder: Any | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            user_agent="baclib-plsdb-client/0.1",
            timeout=timeout,
            max_concurrency=max_concurrency,
            polite_delay=polite_delay,
            max_retries=max_retries,
            recorder=recorder,
            headers={"Accept": "application/json"},
        )

    @classmethod
    def _normalize_accessions(
        cls,
        accessions: str | bytes | Sequence[str | bytes] | Types.BytesArray,
    ) -> list[str]:
        if isinstance(accessions, (str, bytes, np.bytes_)):
            raw_items: Sequence[Any] = (accessions,)
        elif isinstance(accessions, np.ndarray):
            raw_items = accessions.tolist()
        else:
            raw_items = accessions
        seen: dict[str, None] = {}
        for item in raw_items:
            if acc := cls._to_str(item).strip():
                seen.setdefault(acc, None)
        return list(seen)

    @classmethod
    def _join_csv(cls, value: str | bytes | Sequence[str | bytes] | None) -> str:
        if value is None:
            return ""
        if isinstance(value, (str, bytes, np.bytes_)):
            return cls._to_str(value).strip()
        return ",".join(s for x in value if (s := cls._to_str(x).strip()))

    @classmethod
    def _as_str(cls, val: int | str | bytes) -> str:
        return cls._to_str(val) if isinstance(val, (str, bytes)) else str(int(val))

    @staticmethod
    def _is_int_token(val: int | str | bytes) -> bool:
        if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            return True
        text = (val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else str(val)).strip()
        return text.isdigit()

    @staticmethod
    def _encode_multipart(
        fields: Mapping[str, str],
        *,
        file_field: tuple[str, str, bytes, str] | None = None,
    ) -> tuple[bytes, str]:
        boundary = f"----baclib-{uuid.uuid4().hex}"
        b_bnd = boundary.encode("ascii")
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{val}\r\n'.encode()
            for name, val in fields.items()
        ]
        if file_field is not None:
            f_name, filename, payload, content_type = file_field
            hdr = (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{f_name}"; filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode()
            parts.extend((hdr, payload, b"\r\n"))
        parts.append(b"--" + b_bnd + b"--\r\n")
        return b"".join(parts), f"multipart/form-data; boundary={boundary}"

    @staticmethod
    def _wait_poll(
        prog: ProgressReporter, detail: str, job_id: str, poll_interval: float, max_wait: float, deadline: float
    ) -> None:
        if prog.is_active:
            prog.report(0.0, detail=detail)
        if time.monotonic() >= deadline:
            raise TimeoutError(f"PLSDB job {job_id} timed out after {max_wait:.1f}s.")
        time.sleep(min(max(0.0, float(poll_interval)), max(0.0, deadline - time.monotonic())))

    @staticmethod
    def _serialize_queries(queries: Seqs | Seq | str | bytes | Path) -> tuple[bytes, str]:
        if isinstance(queries, Seqs):
            if len(queries) == 0:
                raise ValueError("queries Seqs batch is empty.")
            return FastaWriter.to_bytes(queries), "queries.fasta"
        if isinstance(queries, Seq):
            return FastaWriter.to_bytes(queries), "query.fasta"
        if isinstance(queries, Path):
            raw = queries.read_bytes()
            if not raw.strip():
                raise ValueError(f"Query FASTA file {queries} is empty.")
            return raw, queries.name
        raw_b = queries.encode("utf-8") if isinstance(queries, str) else bytes(queries)
        stripped = raw_b.lstrip()
        if not stripped:
            raise ValueError("Query sequence payload is empty.")
        if stripped.startswith(b">"):
            return raw_b, "queries.fasta"
        return b">query\n" + stripped + b"\n", "query.fasta"

    @staticmethod
    def _validate_unit_range(name: str, val: float, *, upper: float) -> None:
        if not (0.0 <= float(val) <= upper):
            raise ValueError(f"{name} must lie in [0, {upper}], got {val!r}.")

    # 1. Filtering (/filter_nuccore, /filter_biosample, /filter_taxonomy) ----------------------------------------------
    def filter_accessions(
        self,
        *,
        source: PlsdbSource | None = None,
        circular: bool | None = None,
        has_identical: bool | None = None,
        amr_genes: str | bytes | Sequence[str | bytes] | None = None,
        bgc_types: str | bytes | Sequence[str | bytes] | None = None,
        biosample_uid: int | str | bytes | None = None,
        location: str | bytes | None = None,
        ecosystem_tags: str | bytes | Sequence[str | bytes] | None = None,
        host_taxon: int | str | bytes | None = None,
        disease: str | bytes | None = None,
        taxon: int | str | bytes | Mapping[TaxonomicRank, int | str | bytes] | None = None,
        taxon_rank: TaxonomicRank = TaxonomicRank.SPECIES,
    ) -> Types.BytesArray:
        """Filter PLSDB plasmids across nuccore, biosample, and taxonomy criteria.

        Dispatches `/filter_nuccore`, `/filter_biosample`, and `/filter_taxonomy` concurrently
        for every populated filter group and returns the ordered intersection of matching
        `NUCCORE_ACC` accessions.

        Args:
            source: Primary archive filter (`PlsdbSource.REFSEQ` or `PlsdbSource.INSDC`).
            circular: If specified, restrict to `"circular"` (`True`) or `"linear"` (`False`)
                topology.
            has_identical: If `True`, pass `NUCCORE_has_identical=yes`.
            amr_genes: Gene symbol or sequence of resistance-gene symbols joined as CSV for
                `AMR_genes`.
            bgc_types: Single or multiple antiSMASH BGC type tokens joined as CSV for `BGC_types`.
            biosample_uid: Numeric or string BioSample UID filter (`BIOSAMPLE_UID`).
            location: Geographic location filter (`LOCATION_name`).
            ecosystem_tags: One or more BioSample ecosystem tags (`ECOSYSTEM_tags`).
            host_taxon: Associated BioSample ecosystem NCBI TaxID (integer/digits, mapped to
                `ECOSYSTEM_taxid`) or taxon name (`ECOSYSTEM_taxid_name`).
            disease: Disease Ontology identifier starting with `"DOID:"` (`DISEASE_ontid`) or
                ontology term name (`DISEASE_ontid_name`).
            taxon: Single NCBI TaxID / taxon name (paired with `taxon_rank`), or a mapping of
                `{TaxonomicRank: taxid_or_name}` across multiple ranks.
            taxon_rank: [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank] applied when `taxon`
                is scalar (defaults to `TaxonomicRank.SPECIES`).

        Returns:
            1D fixed-width `BytesArray` of intersected `NUCCORE_ACC` accessions (`EMPTY_BYTES`
            when any active filter yields zero matches).

        Raises:
            ValueError: If no filter criteria are provided or `taxon` specifies an unsupported
                `TaxonomicRank`.
        """
        nuccore_params: dict[str, str] = {}
        if source is not None and source is not PlsdbSource.UNKNOWN:
            nuccore_params["NUCCORE_Source"] = source.to_api_str()
        if circular is not None:
            nuccore_params["NUCCORE_Topology"] = "circular" if circular else "linear"
        if has_identical is True:
            nuccore_params["NUCCORE_has_identical"] = "yes"
        if amr_s := self._join_csv(amr_genes):
            nuccore_params["AMR_genes"] = amr_s
        if bgc_s := self._join_csv(bgc_types):
            nuccore_params["BGC_types"] = bgc_s

        biosample_params: dict[str, str] = {}
        if biosample_uid is not None and (bs_s := self._as_str(biosample_uid).strip()):
            biosample_params["BIOSAMPLE_UID"] = bs_s
        if location is not None and (loc_s := self._to_str(location).strip()):
            biosample_params["LOCATION_name"] = loc_s
        if eco_s := self._join_csv(ecosystem_tags):
            biosample_params["ECOSYSTEM_tags"] = eco_s
        if host_taxon is not None and (ht_s := self._as_str(host_taxon).strip()):
            key = "ECOSYSTEM_taxid" if self._is_int_token(host_taxon) else "ECOSYSTEM_taxid_name"
            biosample_params[key] = ht_s
        if disease is not None and (dis_s := self._to_str(disease).strip()):
            key = "DISEASE_ontid" if dis_s.upper().startswith("DOID:") else "DISEASE_ontid_name"
            biosample_params[key] = dis_s

        tax_params: dict[str, str] = {}
        if taxon is not None:
            tax_map = taxon if isinstance(taxon, Mapping) else {taxon_rank: taxon}
            for rank, val in tax_map.items():
                if (prefix := self._TAXON_RANK_PARAM.get(rank)) is None:
                    supported = ", ".join(r.name for r in self._TAXON_RANK_PARAM)
                    raise ValueError(f"Unsupported PLSDB taxonomic rank {rank!r}; expected one of: {supported}.")
                if not (val_s := self._as_str(val).strip()):
                    continue
                tax_params[f"{prefix}_id" if self._is_int_token(val) else prefix] = val_s

        calls: list[tuple[str, dict[str, str]]] = []
        if nuccore_params:
            calls.append(("filter_nuccore", nuccore_params))
        if biosample_params:
            calls.append(("filter_biosample", biosample_params))
        if tax_params:
            calls.append(("filter_taxonomy", tax_params))
        if not calls:
            raise ValueError("Provide at least one PLSDB filter criterion.")

        def _fetch_filter(call: tuple[str, dict[str, str]]) -> list[bytes]:
            endpoint, params = call
            try:
                data = self.get_json(endpoint, params=params, allow_404=True)
            except HTTPError as exc:
                if exc.code == 401:
                    return []
                raise
            if not isinstance(data, Mapping) or not isinstance(raw_accs := data.get("NUCCORE_ACC"), list):
                return []
            return [b for x in raw_accs if (b := PlsdbPlasmids._as_bytes(x))]

        acc_lists: list[list[bytes]] = self.map_concurrent(_fetch_filter, calls)
        if not acc_lists or any(not lst for lst in acc_lists):
            return Types.EMPTY_BYTES

        result = list(dict.fromkeys(acc_lists[0]))
        for other in acc_lists[1:]:
            allowed = set(other)
            result = [a for a in result if a in allowed]
            if not result:
                return Types.EMPTY_BYTES
        return np.array(result, dtype="S")

    # 2. Plasmid Summaries (/summary) ----------------------------------------------------------------------------------
    def fetch_plasmids(
        self,
        accessions: str | bytes | Sequence[str | bytes] | Types.BytesArray,
        *,
        allow_missing: bool = False,
    ) -> PlsdbPlasmids:
        """Concurrently fetch plasmid metadata and coordinate annotations via `GET /summary`.

        Args:
            accessions: Single `NUCCORE_ACC` accession, sequence of accessions, or 1D `BytesArray`.
            allow_missing: If `False` (default), raise `KeyError` when any accession is not found
                or returns HTTP 401/404; if `True`, silently skip missing accessions.

        Returns:
            Ragged [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids] batch containing scalar
            metadata and `AMR`/`MOB`/`BGC` [`Features`][baclib.seq.models.Features].

        Raises:
            KeyError: If one or more accessions are missing when `allow_missing=False`.
        """
        acc_list = self._normalize_accessions(accessions)
        if not acc_list:
            return PlsdbPlasmids.empty()

        def _fetch_one(acc: str) -> tuple[str, Mapping[str, Any] | None]:
            try:
                data = self.get_json("summary", params={"NUCCORE_ACC": acc}, allow_404=True)
            except HTTPError as exc:
                if exc.code == 401:
                    return acc, None
                raise
            if isinstance(data, Mapping) and isinstance(data.get("Metadata_annotations"), Mapping):
                return acc, data
            return acc, None

        fetched: list[tuple[str, Mapping[str, Any] | None]] = self.map_concurrent(_fetch_one, acc_list)
        missing = [acc for acc, rec in fetched if rec is None]
        if missing and not allow_missing:
            raise KeyError(f"PLSDB accession(s) not found or ambiguous: {', '.join(missing)}")
        return PlsdbPlasmids.from_raw_dicts(rec for _, rec in fetched if rec is not None)

    # 3. FASTA Downloads (POST/GET /fasta) -----------------------------------------------------------------------------
    def fetch_seqs(
        self,
        accessions: str | bytes | Sequence[str | bytes] | Types.BytesArray,
        *,
        allow_missing: bool = False,
        poll_interval: float = 2.0,
        max_wait: float = 300.0,
    ) -> Seqs:
        """Fetch plasmid nucleotide sequences via asynchronous `POST/GET /fasta` job polling.

        Submits a multipart accession list to `POST /fasta`, polls `GET /fasta?job_id=...`
        until the FASTA archive is ready, and parses the payload directly into `Seqs`. When
        `allow_missing=True` and the server reports `notfound` accessions, automatically
        resubmits the remaining valid accessions.

        Args:
            accessions: Single `NUCCORE_ACC` accession, sequence of accessions, or 1D `BytesArray`.
            allow_missing: If `False` (default), raise `KeyError` when the server reports
                unknown accessions; if `True`, omit missing accessions and retry.
            poll_interval: Seconds to sleep between polling requests while the job runs.
            max_wait: Maximum total seconds to wait before raising `TimeoutError`.

        Returns:
            Contiguous [`Seqs`][baclib.seq.models.Seqs] batch of plasmid nucleotide sequences.

        Raises:
            KeyError: If any accession is reported in `notfound` while `allow_missing=False`.
            TimeoutError: If the server job does not complete within `max_wait` seconds.
            RuntimeError: If the server returns an unexpected payload or terminal error state.
        """
        pending = self._normalize_accessions(accessions)
        if not pending:
            return Seqs.empty()

        prog = ProgressReporter.current()
        while pending:
            body, ctype = self._encode_multipart({"fastas": ";".join(pending) + ";"})
            submitted = self.post_json("fasta", content=body, headers={"Content-Type": ctype})
            if not isinstance(submitted, Mapping) or not (job_id := str(submitted.get("job_id") or "")):
                raise RuntimeError(f"Unexpected PLSDB POST /fasta response: {submitted!r}")

            deadline = time.monotonic() + max(0.0, float(max_wait))
            retry_subset: list[str] | None = None
            while True:
                raw = self.get_bytes(
                    "fasta",
                    params={"job_id": job_id},
                    decompress=True,
                    headers={"Accept": "*/*"},
                )
                if raw.lstrip().startswith(b"{"):
                    status = json.loads(raw)
                    label = str(status.get("label") or "").strip().lower()
                    if label in self._RUNNING_LABELS:
                        self._wait_poll(
                            prog, f"PLSDB FASTA job {job_id}: {label}", job_id, poll_interval, max_wait, deadline
                        )
                        continue
                    if isinstance(nf := status.get("notfound"), list) and nf:
                        missing_list = [str(x) for x in nf]
                        if not allow_missing:
                            raise KeyError(f"PLSDB accession(s) not found: {', '.join(missing_list)}")
                        missing_set = set(missing_list)
                        remaining = [a for a in pending if a not in missing_set]
                        if len(remaining) == len(pending) or not remaining:
                            return Seqs.empty()
                        retry_subset = remaining
                        break
                    raise RuntimeError(f"PLSDB FASTA job {job_id} failed with label {label!r}: {status!r}")
                return FastaReader.parse_bytes(raw)
            pending = retry_subset or []
        return Seqs.empty()

    # 4. Annotated Sequences (/summary + /fasta -> AnnotatedSeqs) ------------------------------------------------------
    def fetch_annotated_seqs(
        self,
        accessions: str | bytes | Sequence[str | bytes] | Types.BytesArray,
        *,
        allow_missing: bool = False,
        poll_interval: float = 2.0,
        max_wait: float = 300.0,
    ) -> AnnotatedSeqs:
        """Fetch plasmid sequences, circularity flags, and `AMR`/`MOB`/`BGC` features together.

        Combines [`fetch_plasmids`][baclib.client.plsdb.PlsdbClient.fetch_plasmids] and
        [`fetch_seqs`][baclib.client.plsdb.PlsdbClient.fetch_seqs] and aligns them zero-copy
        via [`PlsdbPlasmids.to_annotated_seqs`][baclib.client.plsdb.PlsdbPlasmids.to_annotated_seqs].

        Args:
            accessions: Single `NUCCORE_ACC` accession, sequence of accessions, or 1D `BytesArray`.
            allow_missing: If `True`, skip accessions missing from either `/summary` or `/fasta`.
            poll_interval: Polling interval in seconds forwarded to
                [`fetch_seqs`][baclib.client.plsdb.PlsdbClient.fetch_seqs].
            max_wait: Maximum total polling wait in seconds forwarded to
                [`fetch_seqs`][baclib.client.plsdb.PlsdbClient.fetch_seqs].

        Returns:
            Contiguous [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch.
        """
        plasmids = self.fetch_plasmids(accessions, allow_missing=allow_missing)
        if len(plasmids) == 0:
            return AnnotatedSeqs.empty()
        seqs = self.fetch_seqs(
            plasmids.accessions,
            allow_missing=allow_missing,
            poll_interval=poll_interval,
            max_wait=max_wait,
        )
        if len(seqs) == 0:
            return AnnotatedSeqs.empty()
        if allow_missing and len(seqs) < len(plasmids):
            idx = BytesIndex.build(seqs.ids).lookup_batch(plasmids.accessions)
            plasmids = plasmids[idx >= 0]
        return plasmids.to_annotated_seqs(seqs)

    # 5. Sequence Search (POST/GET /sequence) --------------------------------------------------------------------------
    def search_seqs(
        self,
        queries: Seqs | Seq | str | bytes | Path,
        *,
        search_type: PlsdbSearchType = PlsdbSearchType.MASH_SCREEN,
        mash_max_v: float = 0.1,
        mash_max_d: float = 0.1,
        mash_min_i: float = 0.99,
        mash_screen_w: bool = True,
        mash_dist_i: bool = True,
        blastn_min_i: float = 60.0,
        blastn_min_c: float = 90.0,
        tblastn_min_c: float = 90.0,
        poll_interval: float = 2.0,
        max_wait: float = 300.0,
    ) -> PlsdbHits:
        """Run a server-side Mash or BLAST similarity search against PLSDB 2025.

        Uploads `queries` as multipart FASTA to `POST /sequence`, polls `GET /sequence` until
        finished, and parses results into a unified [`PlsdbHits`][baclib.client.plsdb.PlsdbHits]
        batch paired with matched plasmid metadata.

        Args:
            queries: Query sequence(s) as a [`Seqs`][baclib.seq.models.Seqs] batch, scalar
                [`Seq`][baclib.seq.models.Seq], raw FASTA or bare sequence `str`/`bytes`, or
                a local FASTA `Path`.
            search_type: Similarity backend (`MASH_SCREEN`, `MASH_DIST`, `BLASTN`, or `TBLASTN`).
            mash_max_v: Maximum Mash p-value cutoff in `[0.0, 1.0]`.
            mash_max_d: Maximum Mash distance cutoff in `[0.0, 1.0]`.
            mash_min_i: Minimum `mash_screen` identity cutoff in `[0.0, 1.0]`.
            mash_screen_w: Enable Mash screen winner-takes-all filtering (`-w`).
            mash_dist_i: Enable Mash dist per-sequence indexing (`-i`).
            blastn_min_i: Minimum `blastn` percent identity in `[0.0, 100.0]`.
            blastn_min_c: Minimum `blastn` percent query coverage in `[0.0, 100.0]`.
            tblastn_min_c: Minimum `tblastn` percent query coverage in `[0.0, 100.0]`.
            poll_interval: Seconds between polling checks while the server job is running.
            max_wait: Maximum seconds to wait before raising `TimeoutError`.

        Returns:
            Contiguous [`PlsdbHits`][baclib.client.plsdb.PlsdbHits] batch of search hits.

        Raises:
            ValueError: If `queries` is empty or any threshold lies outside its valid interval.
            TimeoutError: If the remote search job exceeds `max_wait` seconds.
            RuntimeError: If job submission or server execution fails.

        Examples:
            <!-- live-network -->
            ```python
            from baclib.client.plsdb import PlsdbClient, PlsdbSearchType
            from baclib.seq.models import Seqs

            query = Seqs.from_dict({b"contig1": b"ACGT" * 250})
            with PlsdbClient() as client:
                hits = client.search_seqs(query, search_type=PlsdbSearchType.MASH_SCREEN)
                assert len(hits) >= 0
            ```
        """
        mode = PlsdbSearchType(int(search_type))
        self._validate_unit_range("mash_max_v", mash_max_v, upper=1.0)
        self._validate_unit_range("mash_max_d", mash_max_d, upper=1.0)
        self._validate_unit_range("mash_min_i", mash_min_i, upper=1.0)
        self._validate_unit_range("blastn_min_i", blastn_min_i, upper=100.0)
        self._validate_unit_range("blastn_min_c", blastn_min_c, upper=100.0)
        self._validate_unit_range("tblastn_min_c", tblastn_min_c, upper=100.0)

        fasta_bytes, filename = self._serialize_queries(queries)
        form_fields = {
            "search_type": mode.to_api_str(),
            "mash_max_v": str(float(mash_max_v)),
            "mash_max_d": str(float(mash_max_d)),
            "mash_min_i": str(float(mash_min_i)),
            "mash_screen_w": str(bool(mash_screen_w)),
            "mash_dist_i": str(bool(mash_dist_i)),
            "blastn_min_i": str(float(blastn_min_i)),
            "blastn_min_c": str(float(blastn_min_c)),
            "tblastn_min_c": str(float(tblastn_min_c)),
        }
        body, ctype = self._encode_multipart(
            form_fields,
            file_field=("fasta_file", filename, fasta_bytes, "application/octet-stream"),
        )
        submitted = self.post_json("sequence", content=body, headers={"Content-Type": ctype})
        if not isinstance(submitted, Mapping):
            raise RuntimeError(f"Unexpected PLSDB POST /sequence response: {submitted!r}")
        label = str(submitted.get("label") or "").strip().lower()
        if label == "finished":
            return PlsdbHits.from_search_response(submitted, search_type=mode)
        if not (job_id := str(submitted.get("job_id") or "")):
            raise RuntimeError(f"PLSDB sequence search submission failed ({label!r}): {submitted!r}")

        prog = ProgressReporter.current()
        deadline = time.monotonic() + max(0.0, float(max_wait))
        while True:
            polled = self.get_json("sequence", params={"job_id": job_id})
            if not isinstance(polled, Mapping):
                raise RuntimeError(f"Unexpected PLSDB GET /sequence response: {polled!r}")
            p_label = str(polled.get("label") or "").strip().lower()
            if p_label == "finished":
                return PlsdbHits.from_search_response(polled, search_type=mode)
            if p_label in self._RUNNING_LABELS:
                self._wait_poll(
                    prog,
                    f"PLSDB {mode.to_api_str()} job {job_id}: {p_label}",
                    job_id,
                    poll_interval,
                    max_wait,
                    deadline,
                )
                continue
            err_msg = polled.get("error") or polled.get("msg") or polled
            raise RuntimeError(f"PLSDB sequence job {job_id} failed ({p_label!r}): {err_msg!r}")
