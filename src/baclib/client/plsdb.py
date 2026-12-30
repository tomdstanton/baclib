"""[PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) 2025 REST API client, plasmid models, and feature/search parsers.

Queries the PLSDB 2025 REST API for curated bacterial plasmid sequences (NZ_CP031107.1),
replicon incompatibility (Inc) types, MOB-suite relaxase/MPF/oriT/mobility predictions, plasmid
MLST (pMLST) profiles, coordinate-bearing [`Features`][baclib.seq.models.Features] (AMR, MOB,
BGC), and server-side Mash and BLAST similarity jobs.

Key capabilities:

- **Multi-endpoint metadata filtering**:
  [`PlsdbClient.filter_accessions`][baclib.client.plsdb.PlsdbClient.filter_accessions] queries
  the nuccore, biosample, and taxonomy filter endpoints concurrently and intersects the matching
  `NUCCORE_ACC` accession sets via [`BytesIndex`][baclib.hashing.BytesIndex].
- **Ragged plasmid metadata and annotations**:
  [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids] stores per-plasmid scalar metadata
  alongside ragged 0-based half-open [`Features`][baclib.seq.models.Features] and pairs
  zero-copy with [`Seqs`][baclib.seq.models.Seqs] via
  [`to_annotated_seqs`][baclib.client.plsdb.PlsdbPlasmids.to_annotated_seqs].
- **Asynchronous job polling**:
  [`PlsdbClient.fetch_seqs`][baclib.client.plsdb.PlsdbClient.fetch_seqs] and
  [`PlsdbClient.search_seqs`][baclib.client.plsdb.PlsdbClient.search_seqs] submit multipart
  [FASTA](https://en.wikipedia.org/wiki/FASTA_format) and search jobs and poll until completion.

No API key is required.

Examples:
    Parse PLSDB summary records and Mash search payloads offline:

    ```python
    from baclib.client.plsdb import PlsdbHits, PlsdbMobility, PlsdbPlasmids, PlsdbSearchType

    plasmids = PlsdbPlasmids.from_raw_dicts(
        [
            {
                "Metadata_annotations": {
                    "NUCCORE": {
                        "NUCCORE_ACC": "NZ_CP031107.1",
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
                    "NUCCORE_ACC": "NZ_CP031107.1",
                    "identity": 0.998,
                    "shared_hashes": 950,
                    "pvalue": 0.0,
                    "median_multiplicity": 1,
                }
            ],
            "table_result": [{"NUCCORE_ACC": "NZ_CP031107.1", "MOB__rep_type": "IncFII"}],
        }
    )
    assert hits[0].search_type == PlsdbSearchType.MASH_SCREEN
    assert hits[0].plasmid.rep_types == b"IncFII"
    ```

    Filter plasmid accessions and download plasmid records over the network:

    <!-- live-network -->
    ```python
    from baclib.client.plsdb import PlsdbClient, PlsdbSource
    from baclib.phylo.ranks import TaxonomicRank

    with PlsdbClient() as client:
        accs = client.filter_accessions(
            source=PlsdbSource.REFSEQ,
            circular=True,
            taxids=562,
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
from collections.abc import Iterable, Mapping
from enum import IntEnum
from typing import Any, ClassVar, Self
from urllib.error import HTTPError

import numpy as np

from baclib.client.base import Client
from baclib.hashing import BytesIndex, KeyedBase
from baclib.interval import Interval, Intervals, Strand
from baclib.io.fasta import FastaReader, FastaWriter
from baclib.phylo.ranks import TaxonomicRank
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.models import FeatureKey, Features, Qualifiers, Seqs
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class PlsdbSearchType(IntEnum):
    """Supported [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) 2025 similarity search backends stored in [`PlsdbHits.search_types`][baclib.client.plsdb.PlsdbHits]."""

    MASH_SCREEN = 0
    MASH_DIST = 1
    BLASTN = 2
    TBLASTN = 3

    def to_api_str(self) -> str:
        """Return the lowercase [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) API `search_type` form value."""
        return self.name.lower()

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> PlsdbSearchType:
        """Parse a [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) `search_type` token into `PlsdbSearchType`.

        Args:
            raw: Case-insensitive backend name (for example `"mash_screen"` or `"blastn"`).

        Returns:
            Matching [`PlsdbSearchType`][baclib.client.plsdb.PlsdbSearchType].

        Raises:
            ValueError: If `raw` is not a recognized PLSDB search backend.
        """
        norm = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw or "")).strip().upper()
        try:
            return cls[norm]
        except KeyError as exc:
            raise ValueError(f"Unsupported PLSDB search_type: {raw!r}") from exc


class PlsdbSource(IntEnum):
    """Primary nucleotide archive source recorded in [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) (`NUCCORE_Source`)."""

    UNKNOWN = 0
    REFSEQ = 1
    INSDC = 2

    def to_api_str(self) -> str:
        """Return the [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) `NUCCORE_Source` query parameter value (`""` for `UNKNOWN`)."""
        return ("", "RefSeq", "INSDC")[self]

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> PlsdbSource:
        """Parse a [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) `NUCCORE_Source` label into `PlsdbSource`.

        Args:
            raw: Case-insensitive archive label (for example `"refseq"` or `"insdc"`), or `None`.

        Returns:
            Matching [`PlsdbSource`][baclib.client.plsdb.PlsdbSource], or `PlsdbSource.UNKNOWN`.
        """
        norm = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw or "")).strip().lower()
        return {"refseq": cls.REFSEQ, "insd": cls.INSDC, "insdc": cls.INSDC}.get(norm, cls.UNKNOWN)


class PlsdbMobility(IntEnum):
    """MOB-suite predicted plasmid conjugative mobility class recorded in [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/)."""

    UNKNOWN = 0
    CONJUGATIVE = 1
    MOBILIZABLE = 2
    NON_MOBILIZABLE = 3

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> PlsdbMobility:
        """Parse a MOB-suite `predicted_mobility` label into `PlsdbMobility`.

        Args:
            raw: Mobility label (for example `"conjugative"` or `"non-mobilizable"`), or `None`.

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
    """Row view for a [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) plasmid record in [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids].

    Attributes:
        accession: INSDC or RefSeq nucleotide accession (for example NZ_CP031107.1).
        description: Record description line.
        seq_length: Plasmid length in base pairs.
        gc: Fractional GC content (NaN when absent).
        is_circular: Whether the replicon topology is circular.
        completeness: Completeness annotation (for example complete).
        source: Primary archive source as [`PlsdbSource`][baclib.client.plsdb.PlsdbSource].
        create_date: Record creation date.
        biosample: Linked BioSample accession.
        assembly: Linked genome assembly accession (GCA_/GCF_).
        taxid: NCBI Taxonomy numeric identifier (0 if absent).
        taxon_name: Taxon name reported in PLSDB.
        taxon_rank: Rank as [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank].
        location: Geographic location label from BioSample metadata.
        latitude: Geographic latitude in decimal degrees (NaN if absent).
        longitude: Geographic longitude in decimal degrees (NaN if absent).
        ecosystem_tags: BioSample ecosystem classification tags.
        disease: Associated Disease Ontology (DOID) term or identifier.
        rep_types: MOB-suite replicon incompatibility (Inc) type annotations.
        relaxase_types: MOB-suite relaxase family annotations (MOBF, MOBP, etc.).
        mpf_types: Mate-pair formation (MPF) system annotations.
        orit_types: Origin-of-transfer (oriT) type annotations.
        mobility: Predicted conjugative mobility as
            [`PlsdbMobility`][baclib.client.plsdb.PlsdbMobility].
        primary_cluster: MOB-suite primary cluster ID.
        secondary_cluster: MOB-suite secondary cluster ID.
        pmlst_scheme: Plasmid MLST scheme identifier.
        pmlst_alleles: Plasmid MLST allele call profile.
        amr_genes: Summary resistance-gene annotation symbols.
        bgc_types: Summary antiSMASH biosynthetic gene cluster type labels.
    """

    __slots__ = ()
    _batch: PlsdbPlasmids

    accession: Column[bytes] = Column("accessions", bytes)
    description: Column[bytes] = Column("descriptions", bytes)
    seq_length: Column[int] = Column("seq_lengths", int)
    gc: Column[float] = Column("gc_contents", float)
    is_circular: Column[bool] = Column("circular", bool)
    completeness: Column[bytes] = Column("completeness", bytes)
    source: Column[PlsdbSource] = Column("sources", PlsdbSource)
    create_date: Column[bytes] = Column("create_dates", bytes)
    biosample: Column[bytes] = Column("biosamples", bytes)
    assembly: Column[bytes] = Column("assemblies", bytes)
    taxid: Column[int] = Column("taxids", int)
    taxon_name: Column[bytes] = Column("taxon_names", bytes)
    taxon_rank: Column[TaxonomicRank] = Column("taxon_ranks", TaxonomicRank)
    location: Column[bytes] = Column("locations", bytes)
    latitude: Column[float] = Column("latitudes", float)
    longitude: Column[float] = Column("longitudes", float)
    ecosystem_tags: Column[bytes] = Column("ecosystem_tags", bytes)
    disease: Column[bytes] = Column("diseases", bytes)
    rep_types: Column[bytes] = Column("rep_types", bytes)
    relaxase_types: Column[bytes] = Column("relaxase_types", bytes)
    mpf_types: Column[bytes] = Column("mpf_types", bytes)
    orit_types: Column[bytes] = Column("orit_types", bytes)
    mobility: Column[PlsdbMobility] = Column("mobilities", PlsdbMobility)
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
        """Zero-copy slice of coordinate-bearing [`Features`][baclib.seq.models.Features] (AMR, MOB, BGC)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.features[off : off + int(self._batch.lengths[self._index])]


class PlsdbPlasmids(RaggedBatch[PlsdbPlasmid], KeyedBase):
    """Ragged columnar batch of [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) 2025 plasmids and coordinate features.

    Stores scalar metadata aligned 1-to-1 per plasmid alongside a flattened ragged
    [`Features`][baclib.seq.models.Features] tape indexed by `offsets` and `lengths`.

    Attributes:
        accessions: Nucleotide accessions (`NUCCORE_ACC`).
        descriptions: Plasmid descriptions.
        seq_lengths: Plasmid lengths in base pairs.
        gc_contents: Fractional GC contents.
        circular: Flags indicating circular plasmid topologies.
        completeness: Completeness labels.
        sources: [`PlsdbSource`][baclib.client.plsdb.PlsdbSource] codes.
        create_dates: Creation dates.
        biosamples: BioSample accessions.
        assemblies: Linked assembly accessions.
        taxids: NCBI Taxonomy IDs.
        taxon_names: Taxon names.
        taxon_ranks: [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank] codes.
        locations: Geographic location labels.
        latitudes: Decimal latitudes.
        longitudes: Decimal longitudes.
        ecosystem_tags: BioSample ecosystem tags.
        diseases: Disease Ontology (DOID) annotations.
        rep_types: Inc replicon types.
        relaxase_types: MOB relaxase families.
        mpf_types: MPF types.
        orit_types: Origin-of-transfer (oriT) types.
        mobilities: [`PlsdbMobility`][baclib.client.plsdb.PlsdbMobility] codes.
        primary_clusters: MOB-suite primary cluster IDs.
        secondary_clusters: MOB-suite secondary cluster IDs.
        pmlst_schemes: pMLST scheme names.
        pmlst_alleles: pMLST allele profiles.
        amr_genes: Summary AMR gene symbols.
        bgc_types: Summary BGC types.
        features: Flattened [`Features`][baclib.seq.models.Features] batch of AMR, MOB, and BGC
            coordinate annotations across all plasmids.
        offsets: Starting indices into `features` per plasmid.
        lengths: Feature counts per plasmid.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("features",)
    _key_field: ClassVar[str] = "accessions"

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
    def _parse_sequence_annotations(
        seq_ann: Any,
        f_keys: list[int],
        f_starts: list[int],
        f_ends: list[int],
        f_strands: list[int],
        f_qual_lens: list[int],
        q_keys: list[bytes],
        q_vals: list[bytes],
    ) -> int:
        if not isinstance(seq_ann, Mapping):
            return 0
        before = len(f_keys)

        def _append_feat(
            fkey: FeatureKey,
            raw_start: Any,
            raw_end: Any,
            strand: Strand,
            pairs: tuple[tuple[bytes, bytes], ...],
        ) -> None:
            s_val = Client.clean_int(raw_start, 0)
            e_val = Client.clean_int(raw_end, 0)
            if s_val <= 0 or e_val <= 0:
                return
            lo, hi = (s_val, e_val) if s_val <= e_val else (e_val, s_val)
            if strand is Strand.UNSTRANDED and s_val != e_val:
                strand = Strand.FORWARD if s_val < e_val else Strand.REVERSE
            q_count = 0
            for k, v in pairs:
                if v:
                    q_keys.append(k)
                    q_vals.append(v)
                    q_count += 1
            f_keys.append(int(fkey))
            f_starts.append(lo - 1)
            f_ends.append(hi)
            f_strands.append(int(strand))
            f_qual_lens.append(q_count)

        for amr in seq_ann.get("AMR") or ():
            if not isinstance(amr, Mapping):
                continue
            _append_feat(
                FeatureKey.CDS,
                amr.get("input_gene_start"),
                amr.get("input_gene_stop"),
                Strand.parse(amr.get("strand_orientation")),
                (
                    (b"source", Client.clean_bytes(amr.get("analysis_software_name") or b"amrfinderplus")),
                    (b"gene", Client.clean_bytes(amr.get("gene_symbol"))),
                    (b"product", Client.clean_bytes(amr.get("gene_name"))),
                    (b"drug_class", Client.clean_bytes(amr.get("drug_class"))),
                    (b"antimicrobial_agent", Client.clean_bytes(amr.get("antimicrobial_agent"))),
                    (b"identity", Client.clean_bytes(amr.get("sequence_identity"))),
                    (b"coverage", Client.clean_bytes(amr.get("coverage_percentage"))),
                ),
            )

        for mob in seq_ann.get("MOB_details") or ():
            if not isinstance(mob, Mapping):
                continue
            biomarker = Client.clean_bytes(mob.get("biomarker"))
            fkey = FeatureKey.REGULATORY if biomarker.lower() == b"orit" else FeatureKey.MOBILE_ELEMENT
            _append_feat(
                fkey,
                mob.get("sstart"),
                mob.get("send"),
                Strand.parse(mob.get("sstrand")),
                (
                    (b"source", b"mob_suite"),
                    (b"biomarker", biomarker),
                    (b"element", Client.clean_bytes(mob.get("element"))),
                    (b"mob_suite_id", Client.clean_bytes(mob.get("MOB_suite_ID"))),
                    (b"identity", Client.clean_bytes(mob.get("pident"))),
                    (b"coverage", Client.clean_bytes(mob.get("qcovhsp"))),
                    (b"evalue", Client.clean_bytes(mob.get("evalue"))),
                    (b"bitscore", Client.clean_bytes(mob.get("bitscore"))),
                ),
            )

        for bgc in seq_ann.get("BGC") or ():
            if not isinstance(bgc, Mapping):
                continue
            _append_feat(
                FeatureKey.BIOSYNTHETIC_GENE_CLUSTER,
                bgc.get("start"),
                bgc.get("end"),
                Strand.parse(bgc.get("strand")),
                (
                    (b"source", b"antismash"),
                    (b"bgc_type", Client.clean_bytes(bgc.get("bgc_type"))),
                    (b"completeness", Client.clean_bytes(bgc.get("completeness"))),
                    (b"gene_count", Client.clean_bytes(bgc.get("gene_count"))),
                ),
            )

        return len(f_keys) - before

    @staticmethod
    def _field(sec: Mapping[str, Any], prefix: str, key: str, *, is_flat: bool) -> Any:
        return sec.get(f"{prefix}__{key}" if is_flat else key)

    @classmethod
    def from_raw_dicts(cls, items: Iterable[Mapping[str, Any]]) -> Self:
        """Pack [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) summary payloads or search `table_result` dicts into `PlsdbPlasmids`.

        Handles both nested summary objects (with `Metadata_annotations` and
        `Sequence_annotations`) and flattened `PREFIX__field` rows from sequence search tables,
        accumulating feature and qualifier tapes in a single flat pass.

        Args:
            items: JSON mappings representing PLSDB plasmid records.

        Returns:
            [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids] batch.
        """
        rows: list[tuple[Any, ...]] = []
        feat_lens: list[int] = []
        f_keys: list[int] = []
        f_starts: list[int] = []
        f_ends: list[int] = []
        f_strands: list[int] = []
        f_qual_lens: list[int] = []
        q_keys: list[bytes] = []
        q_vals: list[bytes] = []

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
                seq_ann = raw.get("Sequence_annotations")
            else:
                nuc = bio = asm = tax = typ = raw
                is_flat = True
                seq_ann = None

            acc = Client.clean_bytes(nuc.get("NUCCORE_ACC"))
            if not acc:
                continue
            f = cls._field
            rows.append(
                (
                    acc,
                    Client.clean_bytes(nuc.get("NUCCORE_Description")),
                    Client.clean_int(nuc.get("Length")),
                    Client.clean_float(nuc.get("NUCCORE_GC")),
                    str(nuc.get("NUCCORE_Topology") or "").strip().lower() == "circular",
                    Client.clean_bytes(nuc.get("NUCCORE_Completeness")),
                    int(PlsdbSource.from_str(nuc.get("NUCCORE_Source"))),
                    Client.clean_bytes(nuc.get("NUCCORE_CreateDate")),
                    Client.clean_bytes(f(bio, "BIOSAMPLE", "BIOSAMPLE_ACC", is_flat=is_flat)),
                    Client.clean_bytes(f(asm, "ASSEMBLY", "ASSEMBLY_ACC", is_flat=is_flat)),
                    Client.clean_int(f(tax, "TAXONOMY", "TAXONOMY_UID", is_flat=is_flat)),
                    Client.clean_bytes(f(tax, "TAXONOMY", "TAXONOMY_taxon_name", is_flat=is_flat)),
                    int(TaxonomicRank.from_str(f(tax, "TAXONOMY", "TAXONOMY_taxon_rank", is_flat=is_flat))),
                    Client.clean_bytes(f(bio, "BIOSAMPLE", "LOCATION_name", is_flat=is_flat)),
                    Client.clean_float(f(bio, "BIOSAMPLE", "LOCATION_lat", is_flat=is_flat)),
                    Client.clean_float(f(bio, "BIOSAMPLE", "LOCATION_lng", is_flat=is_flat)),
                    Client.clean_bytes(f(bio, "BIOSAMPLE", "ECOSYSTEM_tags", is_flat=is_flat)),
                    Client.clean_bytes(
                        f(bio, "BIOSAMPLE", "DISEASE_ontid_name", is_flat=is_flat)
                        or f(bio, "BIOSAMPLE", "DISEASE_ontid", is_flat=is_flat)
                    ),
                    Client.clean_bytes(f(typ, "MOB", "rep_type", is_flat=is_flat)),
                    Client.clean_bytes(f(typ, "MOB", "relaxase_type", is_flat=is_flat)),
                    Client.clean_bytes(f(typ, "MOB", "mpf_type", is_flat=is_flat)),
                    Client.clean_bytes(f(typ, "MOB", "orit_type", is_flat=is_flat)),
                    int(PlsdbMobility.from_str(f(typ, "MOB", "predicted_mobility", is_flat=is_flat))),
                    Client.clean_bytes(f(typ, "MOB", "primary_cluster_id", is_flat=is_flat)),
                    Client.clean_bytes(f(typ, "MOB", "secondary_cluster_id", is_flat=is_flat)),
                    Client.clean_bytes(f(typ, "MOB", "PMLST_scheme", is_flat=is_flat)),
                    Client.clean_bytes(f(typ, "MOB", "PMLST_alleles", is_flat=is_flat)),
                    Client.clean_bytes(nuc.get("AMR_genes")),
                    Client.clean_bytes(nuc.get("BGC_types")),
                )
            )
            n_added = (
                cls._parse_sequence_annotations(
                    seq_ann, f_keys, f_starts, f_ends, f_strands, f_qual_lens, q_keys, q_vals
                )
                if seq_ann is not None
                else 0
            )
            feat_lens.append(n_added)

        if not rows:
            return cls.empty()

        if q_keys:
            qv_lens = np.fromiter((len(v) for v in q_vals), dtype=np.int32, count=len(q_vals))
            joined = b"".join(q_vals)
            quals = Qualifiers(
                keys=np.array(q_keys, dtype="S"),
                values=np.frombuffer(joined, dtype=np.uint8).copy() if joined else np.empty(0, dtype=np.uint8),
                offsets=Qualifiers.lengths_to_offsets(qv_lens),
                lengths=qv_lens,
            )
        else:
            quals = Qualifiers.empty()

        if f_keys:
            fq_lens = np.array(f_qual_lens, dtype=np.int32)
            features = Features(
                keys=np.array(f_keys, dtype=np.uint8),
                intervals=Intervals(
                    starts=np.array(f_starts, dtype=np.int32),
                    ends=np.array(f_ends, dtype=np.int32),
                    strands=np.array(f_strands, dtype=np.int8),
                ),
                qualifiers=quals,
                offsets=Features.lengths_to_offsets(fq_lens),
                lengths=fq_lens,
            )
        else:
            features = Features.empty()

        cols = tuple(zip(*rows, strict=True))
        lens_arr = np.array(feat_lens, dtype=np.int32)
        kwargs: dict[str, Any] = {
            fname: np.array(col, dtype="S" if cls._field_dtypes[fname].kind == "S" else cls._field_dtypes[fname])
            for fname, col in zip(cls._record_fields, cols, strict=True)
        }
        return cls(
            **kwargs,
            features=features,
            offsets=cls.lengths_to_offsets(lens_arr),
            lengths=lens_arr,
        )

    def to_annotated_seqs(self, seqs: Seqs) -> AnnotatedSeqs:
        """Pair `circular` topology and `features` zero-copy with matching `seqs`.

        Reorders `seqs` by accession via [`BytesIndex`][baclib.hashing.BytesIndex] when sequence
        IDs do not already match `self.accessions` positionally.

        Args:
            seqs: [`Seqs`][baclib.seq.models.Seqs] keyed by `NUCCORE_ACC` accession IDs.

        Returns:
            [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] aligned to `self.accessions`.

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
    """Row view for a [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) sequence search hit in [`PlsdbHits`][baclib.client.plsdb.PlsdbHits].

    Attributes:
        search_type: Backend producing this hit as
            [`PlsdbSearchType`][baclib.client.plsdb.PlsdbSearchType].
        query_id: Query sequence identifier.
        accession: Matched plasmid `NUCCORE_ACC`.
        identity: Fractional sequence identity from 0 to 1 (BLAST `pident` divided by 100).
        distance: Mash distance estimate (NaN for BLAST hits).
        query_coverage: Fractional overall query coverage from 0 to 1 (NaN for Mash hits).
        hsp_coverage: Fractional per-HSP query coverage from 0 to 1 (NaN for Mash hits).
        pvalue: Mash p-value or BLAST E-value.
        bitscore: BLAST alignment bitscore (NaN for Mash hits).
        shared_hashes: Count of shared MinHash sketches (0 for BLAST hits).
        sketch_size: Total MinHash sketch size reported for Mash hits (0 for BLAST hits).
        median_multiplicity: Median k-mer multiplicity for Mash screen hits.
        query_interval: 0-based half-open alignment [`Interval`][baclib.interval.Interval] on
            the query sequence.
        target_interval: 0-based half-open alignment [`Interval`][baclib.interval.Interval] on
            the target plasmid sequence.
        plasmid: Paired [`PlsdbPlasmid`][baclib.client.plsdb.PlsdbPlasmid] metadata view.
    """

    __slots__ = ()
    _batch: PlsdbHits

    search_type: Column[PlsdbSearchType] = Column("search_types", PlsdbSearchType)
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
    """Columnar batch of [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) sequence search hits paired 1-to-1 with `PlsdbPlasmids`.

    Unifies Mash and BLAST hits under a single schema with 0-based half-open alignment intervals
    and embedded plasmid metadata.

    Attributes:
        search_types: [`PlsdbSearchType`][baclib.client.plsdb.PlsdbSearchType] codes.
        query_ids: Query sequence identifiers.
        accessions: Matched plasmid `NUCCORE_ACC` accessions.
        identities: Fractional sequence identities from 0 to 1.
        distances: Mash distances (NaN for BLAST).
        query_coverages: Fractional query coverages (NaN for Mash).
        hsp_coverages: Fractional HSP coverages (NaN for Mash).
        pvalues: Mash p-values or BLAST E-values.
        bitscores: BLAST bitscores (NaN for Mash).
        shared_hashes: Shared sketch hash counts.
        sketch_sizes: Total sketch sizes.
        median_multiplicities: Median sketch multiplicities.
        query_intervals: [`Intervals`][baclib.interval.Intervals] of query hit coordinates.
        target_intervals: [`Intervals`][baclib.interval.Intervals] of target plasmid coordinates.
        plasmids: Embedded [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids] joined 1-to-1 by
            matched `NUCCORE_ACC`.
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
        s = Client.clean_int(raw_start, 0)
        e = Client.clean_int(raw_end, 0)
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
        """Parse a completed [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) 2025 sequence search JSON payload into `PlsdbHits`.

        Parses unique `table_result` rows once into [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids],
        joins each record in `result` via [`BytesIndex`][baclib.hashing.BytesIndex], and scales
        BLAST percentage identity and coverage fields into 0 to 1.

        Args:
            payload: Parsed JSON dictionary returned by the PLSDB sequence search endpoint.
            search_type: Explicit [`PlsdbSearchType`][baclib.client.plsdb.PlsdbSearchType]
                overriding `payload["params"]["search_type"]`.

        Returns:
            [`PlsdbHits`][baclib.client.plsdb.PlsdbHits] batch (empty when no hits are reported).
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
        sketch_sz = Client.clean_int(inner.get("sketch_size"), 0)

        meta_by_acc: dict[bytes, Mapping[str, Any]] = {}
        for row in inner.get("table_result") or ():
            if isinstance(row, Mapping) and (acc_b := Client.clean_bytes(row.get("NUCCORE_ACC"))):
                meta_by_acc[acc_b] = row

        raw_hits = inner.get("result")
        if not isinstance(raw_hits, list) or not raw_hits:
            return cls.empty()

        n_type = int(resolved_type)
        is_blast = resolved_type in (PlsdbSearchType.BLASTN, PlsdbSearchType.TBLASTN)
        nan = float("nan")
        unstranded = int(Strand.UNSTRANDED)
        rows: list[tuple[Any, ...]] = []
        missing_stubs: dict[bytes, Mapping[str, Any]] = {}

        for hit in raw_hits:
            if not isinstance(hit, Mapping):
                continue
            acc_b = Client.clean_bytes(hit.get("NUCCORE_ACC") or hit.get("ACC_NUCCORE"))
            if not acc_b:
                continue
            qid_b = Client.clean_bytes(hit.get("qseqid") or hit.get("query"))
            if is_blast:
                pident = Client.clean_float(hit.get("pident"))
                qcov = Client.clean_float(hit.get("qcov") if hit.get("qcov") is not None else hit.get("qcovs"))
                qcovhsp = Client.clean_float(hit.get("qcovhsp"))
                q_iv = cls._parse_blast_interval(hit.get("qstart"), hit.get("qend"))
                t_iv = cls._parse_blast_interval(hit.get("sstart"), hit.get("send"))
                metrics = (
                    pident / 100.0 if not math.isnan(pident) else nan,
                    nan,
                    qcov / 100.0 if not math.isnan(qcov) else nan,
                    qcovhsp / 100.0 if not math.isnan(qcovhsp) else nan,
                    Client.clean_float(hit.get("evalue")),
                    Client.clean_float(hit.get("bitscore")),
                    0,
                    0,
                    0,
                )
            else:
                q_iv = t_iv = (0, 0, unstranded)
                metrics = (
                    Client.clean_float(hit.get("identity")),
                    Client.clean_float(hit.get("distance")),
                    nan,
                    nan,
                    Client.clean_float(hit.get("pvalue")),
                    nan,
                    Client.clean_int(hit.get("shared_hashes")),
                    sketch_sz,
                    Client.clean_int(hit.get("median_multiplicity")),
                )
            rows.append((n_type, qid_b, acc_b, *metrics, *q_iv, *t_iv))
            if acc_b not in meta_by_acc and acc_b not in missing_stubs:
                missing_stubs[acc_b] = {"NUCCORE_ACC": acc_b}

        if not rows:
            return cls.empty()

        cols = tuple(zip(*rows, strict=True))
        scalar_names = cls._all_fields[:12]
        scalar_kw: dict[str, Any] = {
            fname: np.array(col, dtype="S" if cls._field_dtypes[fname].kind == "S" else cls._field_dtypes[fname])
            for fname, col in zip(scalar_names, cols[:12], strict=True)
        }
        unique_plasmids = PlsdbPlasmids.from_raw_dicts((*meta_by_acc.values(), *missing_stubs.values()))
        hit_accs: Types.BytesArray = scalar_kw["accessions"]
        plasmids = unique_plasmids[unique_plasmids.key_index().resolve_batch(hit_accs, label="PLSDB plasmid")]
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
            plasmids=plasmids,
        )


# PLSDB 2025 REST API Client -------------------------------------------------------------------------------------------
class PlsdbClient(Client):
    """Rate-limited HTTP/1.1 client for the [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) 2025 REST API.

    Supports concurrent multi-endpoint filtering, plasmid summary retrieval, asynchronous
    [FASTA](https://en.wikipedia.org/wiki/FASTA_format) archive polling, zero-copy
    `AnnotatedSeqs` assembly, and server-side Mash and BLAST similarity searches.

    Attributes:
        DEFAULT_BASE_URL: Default PLSDB 2025 REST API root URL.

    Examples:
        <!-- live-network -->
        ```python
        import numpy as np
        from baclib.client.plsdb import PlsdbClient

        with PlsdbClient() as client:
            plasmids = client.fetch_plasmids(np.array([b"NZ_CP031107.1"], dtype="S"))
            assert len(plasmids) == 1
        ```
    """

    DEFAULT_BASE_URL: ClassVar[str] = "https://ccb-microbe.cs.uni-saarland.de/plsdb2025/api"
    DEFAULT_USER_AGENT: ClassVar[str] = "baclib-plsdb-client/0.1"
    DEFAULT_TIMEOUT: ClassVar[float] = 60.0
    DEFAULT_MAX_CONCURRENCY: ClassVar[int] = 4
    DEFAULT_POLITE_DELAY: ClassVar[float] = 0.1
    DEFAULT_HEADERS: ClassVar[dict[str, str]] = {"Accept": "application/json"}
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

    def __init__(self, *, base_url: str | None = None, **kwargs: Any) -> None:
        super().__init__(base_url=base_url, **kwargs)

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
    def _wait_poll(job_id: str, poll_interval: float, max_wait: float, deadline: float) -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"PLSDB job {job_id} timed out after {max_wait:.1f}s.")
        time.sleep(min(max(0.0, float(poll_interval)), max(0.0, deadline - time.monotonic())))

    @staticmethod
    def _validate_unit_range(name: str, val: float, *, upper: float) -> None:
        if not (0.0 <= float(val) <= upper):
            raise ValueError(f"{name} must lie in [0, {upper}], got {val!r}.")

    async def _afetch_summary(self, acc: str) -> Mapping[str, Any] | None:
        try:
            data = await self.aget_json("summary", params={"NUCCORE_ACC": acc}, allow_404=True)
        except HTTPError as exc:
            if exc.code == 401:
                return None
            raise
        if isinstance(data, Mapping) and isinstance(data.get("Metadata_annotations"), Mapping):
            return data
        return None

    def _submit_fasta_job(self, uniq: Types.BytesArray) -> str:
        acc_csv = ";".join(bytes(tok).decode("utf-8", errors="ignore") for tok in uniq) + ";"
        body, ctype = self._encode_multipart({"fastas": acc_csv})
        submitted = self.post_json("fasta", content=body, headers={"Content-Type": ctype})
        if not isinstance(submitted, Mapping) or not (job_id := str(submitted.get("job_id") or "")):
            raise RuntimeError(f"Unexpected PLSDB POST /fasta response: {submitted!r}")
        return job_id

    def _poll_fasta_job(self, job_id: str, *, poll_interval: float, max_wait: float) -> Seqs:
        deadline = time.monotonic() + max(0.0, float(max_wait))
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
                    self._wait_poll(job_id, poll_interval, max_wait, deadline)
                    continue
                if isinstance(nf := status.get("notfound"), list) and nf:
                    missing = ", ".join(str(x) for x in nf)
                    raise KeyError(f"PLSDB accession not found: {missing}")
                raise RuntimeError(f"PLSDB FASTA job {job_id} failed with label {label!r}: {status!r}")
            return FastaReader.parse_bytes(raw)

    # 1. Filtering (/filter_nuccore, /filter_biosample, /filter_taxonomy) ----------------------------------------------
    def filter_accessions(
        self,
        *,
        source: PlsdbSource | None = None,
        circular: bool | None = None,
        has_identical: bool | None = None,
        amr_genes: Types.BytesArray | None = None,
        bgc_types: Types.BytesArray | None = None,
        biosample_uid: bytes | None = None,
        location: str | None = None,
        ecosystem_tags: Types.BytesArray | None = None,
        host_taxid: int | None = None,
        host_taxon_name: str | None = None,
        disease: str | None = None,
        taxids: Mapping[TaxonomicRank, int] | int | None = None,
        taxon_names: Mapping[TaxonomicRank, str] | str | None = None,
        taxon_rank: TaxonomicRank = TaxonomicRank.SPECIES,
    ) -> Types.BytesArray:
        """Filter [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) plasmids across nuccore, biosample, and taxonomy criteria.

        Queries the nuccore, biosample, and taxonomy filter endpoints concurrently for every
        populated filter group and intersects matching `NUCCORE_ACC` arrays via
        [`BytesIndex`][baclib.hashing.BytesIndex] while preserving first-endpoint deduplicated
        order.

        Args:
            source: Primary archive filter (`PlsdbSource.REFSEQ` or `PlsdbSource.INSDC`).
            circular: Restrict to circular (`True`) or linear (`False`) topology.
            has_identical: If `True`, require plasmids with identical sequence entries.
            amr_genes: 1D `BytesArray` of resistance-gene symbols joined as CSV for `AMR_genes`.
            bgc_types: 1D `BytesArray` of antiSMASH BGC type labels joined as CSV for `BGC_types`.
            biosample_uid: BioSample UID bytes filter (`BIOSAMPLE_UID`).
            location: Geographic location string filter (`LOCATION_name`).
            ecosystem_tags: 1D `BytesArray` of BioSample ecosystem tags (`ECOSYSTEM_tags`).
            host_taxid: Positive NCBI TaxID for BioSample ecosystem (`ECOSYSTEM_taxid`).
            host_taxon_name: Taxon name for BioSample ecosystem (`ECOSYSTEM_taxid_name`).
            disease: Disease Ontology identifier starting with `"DOID:"` (`DISEASE_ontid`) or
                ontology term name (`DISEASE_ontid_name`).
            taxids: Single positive NCBI TaxID (paired with `taxon_rank`) or mapping of
                `TaxonomicRank` to positive TaxIDs.
            taxon_names: Single taxon name (paired with `taxon_rank`) or mapping of
                `TaxonomicRank` to taxon names.
            taxon_rank: [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank] applied when `taxids`
                or `taxon_names` is scalar.

        Returns:
            [NumPy](https://numpy.org/) byte array of intersected `NUCCORE_ACC` accessions
            (`Types.EMPTY_BYTES` when any active filter yields zero matches).

        Raises:
            TypeError: If any filter argument does not match its expected type.
            ValueError: If no filter criteria are provided, an array filter contains empty tokens,
                a TaxID is non-positive, or a rank is unsupported.
        """
        nuccore_params: dict[str, str] = {}
        if source is not None:
            if not isinstance(source, PlsdbSource):
                raise TypeError(f"source must be a PlsdbSource or None, got {type(source).__name__}.")
            if source is not PlsdbSource.UNKNOWN:
                nuccore_params["NUCCORE_Source"] = source.to_api_str()
        if circular is not None:
            nuccore_params["NUCCORE_Topology"] = "circular" if circular else "linear"
        if has_identical is True:
            nuccore_params["NUCCORE_has_identical"] = "yes"
        if amr_genes is not None:
            clean_amr = self.require_bytes_array(amr_genes, label="PLSDB AMR gene")
            if len(clean_amr) > 0:
                nuccore_params["AMR_genes"] = ",".join(bytes(x).decode("utf-8", errors="ignore") for x in clean_amr)
        if bgc_types is not None:
            clean_bgc = self.require_bytes_array(bgc_types, label="PLSDB BGC type")
            if len(clean_bgc) > 0:
                nuccore_params["BGC_types"] = ",".join(bytes(x).decode("utf-8", errors="ignore") for x in clean_bgc)

        biosample_params: dict[str, str] = {}
        if biosample_uid is not None:
            if not isinstance(biosample_uid, (bytes, np.bytes_)):
                raise TypeError(f"biosample_uid must be bytes or None, got {type(biosample_uid).__name__}.")
            if bs_s := bytes(biosample_uid).decode("utf-8", errors="ignore").strip():
                biosample_params["BIOSAMPLE_UID"] = bs_s
        if location is not None:
            if not isinstance(location, str):
                raise TypeError(f"location must be str or None, got {type(location).__name__}.")
            if loc_s := location.strip():
                biosample_params["LOCATION_name"] = loc_s
        if ecosystem_tags is not None:
            clean_eco = self.require_bytes_array(ecosystem_tags, label="PLSDB ecosystem tag")
            if len(clean_eco) > 0:
                biosample_params["ECOSYSTEM_tags"] = ",".join(
                    bytes(x).decode("utf-8", errors="ignore") for x in clean_eco
                )
        if host_taxid is not None:
            if isinstance(host_taxid, bool) or not isinstance(host_taxid, (int, np.integer)):
                raise TypeError(f"host_taxid must be int or None, got {type(host_taxid).__name__}.")
            if int(host_taxid) <= 0:
                raise ValueError(f"host_taxid must be strictly positive, got {host_taxid!r}.")
            biosample_params["ECOSYSTEM_taxid"] = str(int(host_taxid))
        if host_taxon_name is not None:
            if not isinstance(host_taxon_name, str):
                raise TypeError(f"host_taxon_name must be str or None, got {type(host_taxon_name).__name__}.")
            if htn_s := host_taxon_name.strip():
                biosample_params["ECOSYSTEM_taxid_name"] = htn_s
        if disease is not None:
            if not isinstance(disease, str):
                raise TypeError(f"disease must be str or None, got {type(disease).__name__}.")
            if dis_s := disease.strip():
                key = "DISEASE_ontid" if dis_s.upper().startswith("DOID:") else "DISEASE_ontid_name"
                biosample_params[key] = dis_s

        tax_params: dict[str, str] = {}
        if taxids is not None:
            if isinstance(taxids, Mapping):
                tid_map: Mapping[TaxonomicRank, int] = taxids
            elif not isinstance(taxids, bool) and isinstance(taxids, (int, np.integer)):
                tid_map = {taxon_rank: int(taxids)}
            else:
                raise TypeError(
                    f"taxids must be int, Mapping[TaxonomicRank, int], or None, got {type(taxids).__name__}."
                )
            for rank, val in tid_map.items():
                if (prefix := self._TAXON_RANK_PARAM.get(rank)) is None:
                    supported = ", ".join(r.name for r in self._TAXON_RANK_PARAM)
                    raise ValueError(f"Unsupported PLSDB taxonomic rank {rank!r}; expected one of: {supported}.")
                if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
                    raise TypeError(f"taxids[{rank!r}] must be int, got {type(val).__name__}.")
                if int(val) <= 0:
                    raise ValueError(f"taxids[{rank!r}] must be strictly positive, got {val!r}.")
                tax_params[f"{prefix}_id"] = str(int(val))
        if taxon_names is not None:
            if isinstance(taxon_names, Mapping):
                tname_map: Mapping[TaxonomicRank, str] = taxon_names
            elif isinstance(taxon_names, str):
                tname_map = {taxon_rank: taxon_names}
            else:
                raise TypeError(
                    f"taxon_names must be str, Mapping[TaxonomicRank, str], or None, got {type(taxon_names).__name__}."
                )
            for rank, val in tname_map.items():
                if (prefix := self._TAXON_RANK_PARAM.get(rank)) is None:
                    supported = ", ".join(r.name for r in self._TAXON_RANK_PARAM)
                    raise ValueError(f"Unsupported PLSDB taxonomic rank {rank!r}; expected one of: {supported}.")
                if not isinstance(val, str):
                    raise TypeError(f"taxon_names[{rank!r}] must be str, got {type(val).__name__}.")
                if val_s := val.strip():
                    tax_params[prefix] = val_s

        calls: list[tuple[str, dict[str, str]]] = []
        if nuccore_params:
            calls.append(("filter_nuccore", nuccore_params))
        if biosample_params:
            calls.append(("filter_biosample", biosample_params))
        if tax_params:
            calls.append(("filter_taxonomy", tax_params))
        if not calls:
            raise ValueError("Provide at least one PLSDB filter criterion.")

        async def _fetch_filter(call: tuple[str, dict[str, str]]) -> Types.BytesArray:
            endpoint, params = call
            try:
                data = await self.aget_json(endpoint, params=params, allow_404=True)
            except HTTPError as exc:
                if exc.code == 401:
                    return Types.EMPTY_BYTES
                raise
            if not isinstance(data, Mapping) or not isinstance(raw_accs := data.get("NUCCORE_ACC"), list):
                return Types.EMPTY_BYTES
            cleaned = [b for x in raw_accs if (b := Client.clean_bytes(x))]
            return np.array(cleaned, dtype="S") if cleaned else Types.EMPTY_BYTES

        acc_arrays: list[Types.BytesArray] = self.map_concurrent(_fetch_filter, calls)
        if not acc_arrays or any(len(arr) == 0 for arr in acc_arrays):
            return Types.EMPTY_BYTES

        first = acc_arrays[0]
        if len(first) > 1:
            first_pos = BytesIndex.build(first).lookup_batch(first)
            result = first[first_pos == np.arange(len(first), dtype=np.int32)]
        else:
            result = first
        for other in acc_arrays[1:]:
            result = result[BytesIndex.build(other).lookup_batch(result) >= 0]
            if len(result) == 0:
                return Types.EMPTY_BYTES
        return result

    # 2. Plasmid Summaries (/summary) ----------------------------------------------------------------------------------
    def fetch_plasmids(self, accessions: Types.BytesArray) -> PlsdbPlasmids:
        """Concurrently fetch [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) plasmid metadata and coordinate annotations.

        Args:
            accessions: 1D `BytesArray` of `NUCCORE_ACC` accessions.

        Returns:
            [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids] batch aligned 1-to-1 with
            `accessions`.

        Raises:
            TypeError: If `accessions` is not a 1D `BytesArray`.
            ValueError: If `accessions` contains empty or whitespace-only tokens.
            KeyError: If any requested accession is not found.
        """
        uniq, inv = self.unique_bytes(accessions, label="PLSDB accession")
        if len(uniq) == 0:
            return PlsdbPlasmids.empty()
        acc_strs = [bytes(tok).decode("utf-8", errors="ignore") for tok in uniq]
        payloads: list[Mapping[str, Any] | None] = self.map_concurrent(self._afetch_summary, acc_strs)
        missing = [acc for acc, rec in zip(acc_strs, payloads, strict=True) if rec is None]
        if missing:
            raise KeyError(f"PLSDB accession not found: {', '.join(missing)}")
        plasmids = PlsdbPlasmids.from_raw_dicts(rec for rec in payloads if rec is not None)
        return self.scatter_keyed(plasmids, uniq, inv, label="PLSDB accession")

    # 3. FASTA Downloads (POST/GET /fasta) -----------------------------------------------------------------------------
    def fetch_seqs(
        self,
        plasmids: PlsdbPlasmids | Types.BytesArray,
        *,
        poll_interval: float = 2.0,
        max_wait: float = 300.0,
    ) -> Seqs:
        """Fetch [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) plasmid [FASTA](https://en.wikipedia.org/wiki/FASTA_format) sequences via asynchronous job polling.

        Submits a multipart accession list, polls until the FASTA archive is ready, parses the
        payload into `Seqs`, and scatters records 1-to-1 back to input order.

        Args:
            plasmids: Pre-fetched [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids] batch or
                1D `BytesArray` of `NUCCORE_ACC` accessions.
            poll_interval: Seconds to sleep between polling requests while the job runs.
            max_wait: Maximum total seconds to wait before raising `TimeoutError`.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch of plasmid nucleotide sequences aligned 1-to-1
            with `plasmids`.

        Raises:
            TypeError: If `plasmids` is neither `PlsdbPlasmids` nor a 1D `BytesArray`.
            ValueError: If `plasmids` contains empty tokens.
            KeyError: If any accession is reported in `notfound` or missing from the archive.
            TimeoutError: If the server job does not complete within `max_wait` seconds.
            RuntimeError: If the server returns an unexpected payload or terminal error state.
        """
        accs = plasmids.accessions if isinstance(plasmids, PlsdbPlasmids) else plasmids
        uniq, inv = self.unique_bytes(accs, label="PLSDB accession")
        if len(uniq) == 0:
            return Seqs.empty()
        job_id = self._submit_fasta_job(uniq)
        seqs = self._poll_fasta_job(job_id, poll_interval=poll_interval, max_wait=max_wait)
        return self.scatter_keyed(seqs, uniq, inv, label="PLSDB accession")

    # 4. Annotated Sequences (/summary + /fasta -> AnnotatedSeqs) ------------------------------------------------------
    def fetch_annotated_seqs(
        self,
        plasmids: PlsdbPlasmids | Types.BytesArray,
        *,
        poll_interval: float = 2.0,
        max_wait: float = 300.0,
    ) -> AnnotatedSeqs:
        """Fetch [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) plasmid sequences, circularity flags, and AMR/MOB/BGC features together.

        When given a pre-fetched [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids] batch,
        downloads only sequences with zero `/summary` calls. When given a 1D `BytesArray`, submits
        `POST /fasta` first so the server builds the archive while `/summary` JSONs fetch
        concurrently, then polls the FASTA job and aligns both batches 1-to-1.

        Args:
            plasmids: Pre-fetched [`PlsdbPlasmids`][baclib.client.plsdb.PlsdbPlasmids] batch or
                1D `BytesArray` of `NUCCORE_ACC` accessions.
            poll_interval: Polling interval in seconds for the FASTA archive job.
            max_wait: Maximum total polling wait in seconds for the FASTA archive job.

        Returns:
            [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] batch aligned 1-to-1 with
            `plasmids`.

        Raises:
            TypeError: If `plasmids` is neither `PlsdbPlasmids` nor a 1D `BytesArray`.
            ValueError: If `plasmids` contains empty tokens.
            KeyError: If any accession is missing from summary or FASTA responses.
            TimeoutError: If the FASTA archive job exceeds `max_wait` seconds.
            RuntimeError: If the server returns an unexpected payload or terminal error state.
        """
        if isinstance(plasmids, PlsdbPlasmids):
            if len(plasmids) == 0:
                return AnnotatedSeqs.empty()
            seqs = self.fetch_seqs(plasmids.accessions, poll_interval=poll_interval, max_wait=max_wait)
            return plasmids.to_annotated_seqs(seqs)

        uniq, inv = self.unique_bytes(plasmids, label="PLSDB accession")
        if len(uniq) == 0:
            return AnnotatedSeqs.empty()
        job_id = self._submit_fasta_job(uniq)
        acc_strs = [bytes(tok).decode("utf-8", errors="ignore") for tok in uniq]
        payloads: list[Mapping[str, Any] | None] = self.map_concurrent(self._afetch_summary, acc_strs)
        missing = [acc for acc, rec in zip(acc_strs, payloads, strict=True) if rec is None]
        if missing:
            raise KeyError(f"PLSDB accession not found: {', '.join(missing)}")
        parsed_plasmids = PlsdbPlasmids.from_raw_dicts(rec for rec in payloads if rec is not None)
        seqs = self._poll_fasta_job(job_id, poll_interval=poll_interval, max_wait=max_wait)
        aligned_plasmids = self.scatter_keyed(parsed_plasmids, uniq, inv, label="PLSDB accession")
        aligned_seqs = self.scatter_keyed(seqs, uniq, inv, label="PLSDB accession")
        return aligned_plasmids.to_annotated_seqs(aligned_seqs)

    # 5. Sequence Search (POST/GET /sequence) --------------------------------------------------------------------------
    def search_seqs(
        self,
        queries: Seqs[Any],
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
        """Run a server-side Mash or BLAST similarity search against [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) 2025.

        Uploads `queries` as multipart [FASTA](https://en.wikipedia.org/wiki/FASTA_format), polls
        until finished, and parses results into [`PlsdbHits`][baclib.client.plsdb.PlsdbHits]
        paired with matched plasmid metadata.

        Args:
            queries: Non-empty [`Seqs`][baclib.seq.models.Seqs] batch of query sequences.
            search_type: Similarity search backend.
            mash_max_v: Maximum Mash p-value cutoff (0 to 1).
            mash_max_d: Maximum Mash distance cutoff (0 to 1).
            mash_min_i: Minimum Mash screen identity cutoff (0 to 1).
            mash_screen_w: Enable Mash screen winner-takes-all filtering (`-w`).
            mash_dist_i: Enable Mash dist per-sequence indexing (`-i`).
            blastn_min_i: Minimum BLASTN percent identity (0 to 100).
            blastn_min_c: Minimum BLASTN percent query coverage (0 to 100).
            tblastn_min_c: Minimum TBLASTN percent query coverage (0 to 100).
            poll_interval: Seconds between polling checks while the server job is running.
            max_wait: Maximum seconds to wait before raising `TimeoutError`.

        Returns:
            [`PlsdbHits`][baclib.client.plsdb.PlsdbHits] batch of search hits.

        Raises:
            TypeError: If `queries` is not a [`Seqs`][baclib.seq.models.Seqs] batch.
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
        if not isinstance(queries, Seqs):
            raise TypeError(f"queries must be a Seqs batch, got {type(queries).__name__}.")
        if len(queries) == 0:
            raise ValueError("queries Seqs batch is empty.")
        mode = PlsdbSearchType(int(search_type))
        self._validate_unit_range("mash_max_v", mash_max_v, upper=1.0)
        self._validate_unit_range("mash_max_d", mash_max_d, upper=1.0)
        self._validate_unit_range("mash_min_i", mash_min_i, upper=1.0)
        self._validate_unit_range("blastn_min_i", blastn_min_i, upper=100.0)
        self._validate_unit_range("blastn_min_c", blastn_min_c, upper=100.0)
        self._validate_unit_range("tblastn_min_c", tblastn_min_c, upper=100.0)

        fasta_bytes = FastaWriter.to_bytes(queries)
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
            file_field=("fasta_file", "queries.fasta", fasta_bytes, "application/octet-stream"),
        )
        submitted = self.post_json("sequence", content=body, headers={"Content-Type": ctype})
        if not isinstance(submitted, Mapping):
            raise RuntimeError(f"Unexpected PLSDB POST /sequence response: {submitted!r}")
        label = str(submitted.get("label") or "").strip().lower()
        if label == "finished":
            return PlsdbHits.from_search_response(submitted, search_type=mode)
        if not (job_id := str(submitted.get("job_id") or "")):
            raise RuntimeError(f"PLSDB sequence search submission failed ({label!r}): {submitted!r}")

        deadline = time.monotonic() + max(0.0, float(max_wait))
        while True:
            polled = self.get_json("sequence", params={"job_id": job_id})
            if not isinstance(polled, Mapping):
                raise RuntimeError(f"Unexpected PLSDB GET /sequence response: {polled!r}")
            p_label = str(polled.get("label") or "").strip().lower()
            if p_label == "finished":
                return PlsdbHits.from_search_response(polled, search_type=mode)
            if p_label in self._RUNNING_LABELS:
                self._wait_poll(job_id, poll_interval, max_wait, deadline)
                continue
            err_msg = polled.get("error") or polled.get("msg") or polled
            raise RuntimeError(f"PLSDB sequence job {job_id} failed ({p_label!r}): {err_msg!r}")
