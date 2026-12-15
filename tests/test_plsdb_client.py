r"""Offline deterministic tests for `baclib.client.plsdb` (`PlsdbClient`, `PlsdbPlasmids`, `PlsdbHits`)."""

import gzip
import json
from typing import Any
from urllib.error import HTTPError

import numpy as np
import pytest

from baclib.client.plsdb import PlsdbClient, PlsdbHits, PlsdbMobility, PlsdbPlasmids, PlsdbSearchType, PlsdbSource
from baclib.interval import Strand
from baclib.phylo.ranks import TaxonomicRank
from baclib.seq.models import FeatureKey, Seq, Seqs


class MockPlsdbClient(PlsdbClient):
    """Deterministic offline `PlsdbClient` stubbing `request_bytes` against queued HTTP responses."""

    def __init__(self) -> None:
        super().__init__(polite_delay=0.0, max_concurrency=4, max_retries=1)
        self.calls: list[tuple[str, str, dict[str, Any], bytes]] = []
        self.get_routes: dict[tuple[str, tuple[tuple[str, str], ...]], list[bytes | Exception]] = {}
        self.post_routes: dict[str, list[bytes | Exception]] = {}

    def request_bytes(
        self,
        method: str | bytes,
        endpoint: str | bytes,
        *,
        allow_404: bool = False,
        decompress: bool = False,
        include_default_headers: bool = True,
        **kwargs: Any,
    ) -> bytes:
        del include_default_headers
        m_str = self._to_str(method).upper()
        ep = self._to_str(endpoint).strip("/")
        params = dict(kwargs.get("params") or {})
        raw_content = kwargs.get("content")
        body = bytes(raw_content) if raw_content is not None else b""
        self.calls.append((m_str, ep, params, body))

        if m_str == "POST":
            queue = self.post_routes.get(ep)
            if not queue:
                raise ValueError(f"Unstubbed POST route: {ep!r}")
            item = queue.pop(0) if len(queue) > 1 else queue[0]
        else:
            key = (ep, tuple(sorted((str(k), str(v)) for k, v in params.items())))
            queue = self.get_routes.get(key)
            if not queue:
                if allow_404:
                    return b""
                raise ValueError(f"Unstubbed GET route: {key!r}")
            item = queue.pop(0) if len(queue) > 1 else queue[0]

        if isinstance(item, Exception):
            if allow_404 and isinstance(item, HTTPError) and item.code == 404:
                return b""
            raise item
        return self._maybe_gunzip(item, decompress)


class TestPlsdbClient:
    @staticmethod
    def _sample_summary(acc: str = "NZ_CP031107.1", *, circular: bool = True) -> dict[str, Any]:
        return {
            "Metadata_annotations": {
                "NUCCORE": {
                    "NUCCORE_ACC": acc,
                    "NUCCORE_Description": "Plasmid pTEST1, complete sequence",
                    "Length": 203856,
                    "NUCCORE_GC": 0.4966,
                    "NUCCORE_Topology": "circular" if circular else "linear",
                    "NUCCORE_Completeness": "complete",
                    "NUCCORE_Source": "refseq" if acc.startswith("NZ_") else "insd",
                    "NUCCORE_CreateDate": "2018-07-26",
                    "AMR_genes": "iucA,iroN",
                    "BGC_types": "NI-siderophore",
                },
                "BIOSAMPLE": {
                    "BIOSAMPLE_ACC": "SAMN09662618",
                    "LOCATION_name": "China,Sichuan",
                    "LOCATION_lat": 30.5,
                    "LOCATION_lng": 102.5,
                    "ECOSYSTEM_tags": "fecal,host_associated",
                    "DISEASE_ontid": None,
                },
                "ASSEMBLY": {"ASSEMBLY_ACC": "GCF_003336405.1"},
                "TAXONOMY": {
                    "TAXONOMY_UID": 562,
                    "TAXONOMY_taxon_name": "Taxon_562",
                    "TAXONOMY_taxon_rank": "species",
                },
                "Typing": {
                    "rep_type": "IncFIA,IncFIB",
                    "relaxase_type": "MOBF",
                    "mpf_type": "MPF_F",
                    "orit_type": "MOBF",
                    "predicted_mobility": "conjugative",
                    "primary_cluster_id": "AA176",
                    "secondary_cluster_id": "AH853",
                    "PMLST_scheme": "IncF__RST",
                    "PMLST_alleles": "FIA(27),FIB(1)",
                },
            },
            "Sequence_annotations": {
                "AMR": [
                    {
                        "analysis_software_name": "amrfinderplus",
                        "gene_symbol": "iucA",
                        "gene_name": "aerobactin synthase IucA",
                        "input_gene_start": 11,
                        "input_gene_stop": 40,
                        "strand_orientation": "-",
                        "sequence_identity": 95.31,
                        "coverage_percentage": 100.0,
                    }
                ],
                "MOB_details": [
                    {
                        "MOB_suite_ID": "KU254581",
                        "element": "MOBF",
                        "sstart": 5,
                        "send": 20,
                        "sstrand": "plus",
                        "pident": 100.0,
                        "qcovhsp": 100.0,
                        "biomarker": "oriT",
                    },
                    {
                        "MOB_suite_ID": "AP001918",
                        "element": "IncFIC",
                        "sstart": 25,
                        "send": 45,
                        "sstrand": "minus",
                        "pident": 95.8,
                        "qcovhsp": 100.0,
                        "biomarker": "replicon",
                    },
                ],
                "BGC": [
                    {"start": 1, "end": 50, "strand": "1", "bgc_type": "NI-siderophore", "completeness": "Complete"}
                ],
            },
        }

    def test_enums_summary_parsing_features_and_roundtrips(self) -> None:
        assert PlsdbSearchType.from_str("blastn") is PlsdbSearchType.BLASTN
        assert PlsdbSearchType.TBLASTN.to_api_str() == "tblastn"
        assert PlsdbSource.from_str("insd") is PlsdbSource.INSDC
        assert PlsdbSource.REFSEQ.to_api_str() == "RefSeq"
        assert PlsdbMobility.from_str("non-mobilizable") is PlsdbMobility.NON_MOBILIZABLE

        batch = PlsdbPlasmids.from_raw_dicts(
            [self._sample_summary("NZ_CP031107.1"), self._sample_summary("CP006002.1", circular=False)]
        )
        assert len(batch) == 2
        p0 = batch[0]
        assert p0.accession == b"NZ_CP031107.1"
        assert p0.is_circular is True and batch[1].is_circular is False
        assert p0.source is PlsdbSource.REFSEQ and batch[1].source is PlsdbSource.INSDC
        assert p0.taxon_rank is TaxonomicRank.SPECIES and p0.taxid == 562
        assert p0.mobility is PlsdbMobility.CONJUGATIVE
        assert p0.rep_types == b"IncFIA,IncFIB"

        feats = p0.features
        assert len(feats) == 4
        assert [f.key for f in feats] == [
            FeatureKey.CDS,
            FeatureKey.REGULATORY,
            FeatureKey.MOBILE_ELEMENT,
            FeatureKey.BIOSYNTHETIC_GENE_CLUSTER,
        ]
        assert (feats[0].interval.start, feats[0].interval.end, feats[0].interval.strand) == (10, 40, Strand.REVERSE)
        assert feats[0].qualifiers[b"gene"].value.tobytes() == b"iucA"
        assert feats[1].qualifiers[b"biomarker"].value.tobytes() == b"oriT"

        assert PlsdbPlasmids.from_arrow(batch) == batch
        assert PlsdbPlasmids.from_bytes(batch.to_bytes()) == batch

        seqs = Seqs.from_parts([b"CP006002.1", b"NZ_CP031107.1"], [b"A" * 60, b"C" * 60])
        ann = batch.to_annotated_seqs(seqs)
        assert ann.seqs.ids.tolist() == [b"NZ_CP031107.1", b"CP006002.1"]
        assert ann.circular.tolist() == [True, False]
        assert len(ann[0].features) == 4

    def test_filter_accessions_cross_endpoint_intersection_and_validation(self) -> None:
        client = MockPlsdbClient()
        client.get_routes[
            (
                "filter_nuccore",
                (("AMR_genes", "iucA,iroN"), ("NUCCORE_Source", "RefSeq"), ("NUCCORE_Topology", "circular")),
            )
        ] = [json.dumps({"NUCCORE_ACC": ["NZ_A.1", "NZ_B.1", "NZ_C.1"]}).encode()]
        client.get_routes[
            (
                "filter_biosample",
                (("DISEASE_ontid", "DOID:13250"), ("ECOSYSTEM_tags", "fecal"), ("ECOSYSTEM_taxid", "9606")),
            )
        ] = [json.dumps({"NUCCORE_ACC": ["NZ_C.1", "NZ_A.1"]}).encode()]
        client.get_routes[("filter_taxonomy", (("TAXONOMY_species_id", "562"),))] = [
            json.dumps({"NUCCORE_ACC": ["NZ_B.1", "NZ_C.1"]}).encode()
        ]

        accs = client.filter_accessions(
            source=PlsdbSource.REFSEQ,
            circular=True,
            amr_genes=["iucA", "iroN"],
            ecosystem_tags="fecal",
            host_taxon=9606,
            disease="DOID:13250",
            taxon=562,
        )
        assert accs.tolist() == [b"NZ_C.1"]

        with pytest.raises(ValueError, match="at least one"):
            client.filter_accessions()
        with pytest.raises(ValueError, match="taxonomic rank"):
            client.filter_accessions(taxon="x", taxon_rank=TaxonomicRank.SEROVAR)

    def test_fetch_plasmids_seqs_and_annotated_seqs_polling(self) -> None:
        client = MockPlsdbClient()
        client.get_routes[("summary", (("NUCCORE_ACC", "NZ_CP031107.1"),))] = [
            json.dumps(self._sample_summary("NZ_CP031107.1")).encode()
        ]
        client.get_routes[("summary", (("NUCCORE_ACC", "BAD_ACC"),))] = [
            json.dumps({"searched": "BAD_ACC", "count": 0, "matches": 0}).encode()
        ]

        with pytest.raises(KeyError, match="BAD_ACC"):
            client.fetch_plasmids(["NZ_CP031107.1", "BAD_ACC"])
        found = client.fetch_plasmids(["NZ_CP031107.1", "BAD_ACC"], allow_missing=True)
        assert found.accessions.tolist() == [b"NZ_CP031107.1"]

        fasta_gz = gzip.compress(b">NZ_CP031107.1 mock plasmid\n" + b"ACGT" * 20 + b"\n")
        client.post_routes["fasta"] = [
            json.dumps({"job_id": "fasta__1"}).encode(),
            json.dumps({"job_id": "fasta__2"}).encode(),
        ]
        client.get_routes[("fasta", (("job_id", "fasta__1"),))] = [
            json.dumps({"label": "running"}).encode(),
            json.dumps({"label": "notfound", "notfound": ["BAD_ACC"]}).encode(),
        ]
        client.get_routes[("fasta", (("job_id", "fasta__2"),))] = [fasta_gz]

        seqs = client.fetch_seqs(["NZ_CP031107.1", "BAD_ACC"], allow_missing=True, poll_interval=0.0)
        assert seqs.ids.tolist() == [b"NZ_CP031107.1"] and len(seqs[0].seq) == 80

        client.post_routes["fasta"] = [json.dumps({"job_id": "fasta__3"}).encode()]
        client.get_routes[("fasta", (("job_id", "fasta__3"),))] = [fasta_gz]
        ann = client.fetch_annotated_seqs("NZ_CP031107.1", poll_interval=0.0)
        assert len(ann) == 1 and ann[0].is_circular is True and len(ann[0].features) == 4

    def test_search_seqs_blastn_and_mash_parsing_and_multipart(self) -> None:
        client = MockPlsdbClient()
        blast_payload = {
            "label": "finished",
            "results": {
                "params": {"search_type": "blastn"},
                "result": [
                    {
                        "qseqid": "q1",
                        "NUCCORE_ACC": "CP006002.1",
                        "qstart": 1,
                        "qend": 120,
                        "sstart": 500,
                        "send": 381,
                        "evalue": 1e-50,
                        "bitscore": 215.0,
                        "pident": 98.5,
                        "qcov": 100.0,
                        "qcovhsp": 95.0,
                    }
                ],
                "table_result": [
                    {
                        "NUCCORE_ACC": "CP006002.1",
                        "NUCCORE_Topology": "circular",
                        "Length": 78167,
                        "NUCCORE_GC": 0.459,
                        "NUCCORE_Source": "insd",
                        "TAXONOMY__TAXONOMY_UID": 340184,
                        "TAXONOMY__TAXONOMY_taxon_rank": "strain",
                        "MOB__rep_type": "IncFIA,IncFIC",
                    }
                ],
            },
        }
        client.post_routes["sequence"] = [json.dumps({"label": "started", "job_id": "seq__1"}).encode()]
        client.get_routes[("sequence", (("job_id", "seq__1"),))] = [
            json.dumps({"label": "running", "job_id": "seq__1"}).encode(),
            json.dumps(blast_payload).encode(),
        ]

        q_seq = Seq(id=b"q1", seq=np.frombuffer(b"ACGT" * 30, dtype=np.uint8))
        hits = client.search_seqs(q_seq, search_type=PlsdbSearchType.BLASTN, blastn_min_i=90.0, poll_interval=0.0)
        assert len(hits) == 1
        h0 = hits[0]
        assert h0.search_type is PlsdbSearchType.BLASTN and h0.query_id == b"q1" and h0.accession == b"CP006002.1"
        assert pytest.approx(h0.identity, abs=1e-4) == 0.985
        assert np.isnan(h0.distance) and pytest.approx(h0.hsp_coverage, abs=1e-4) == 0.95
        assert (h0.target_interval.start, h0.target_interval.end, h0.target_interval.strand) == (
            380,
            500,
            Strand.REVERSE,
        )
        assert h0.plasmid.is_circular is True and h0.plasmid.rep_types == b"IncFIA,IncFIC"
        assert PlsdbHits.from_arrow(hits) == hits and PlsdbHits.from_bytes(hits.to_bytes()) == hits

        post_body = next(body for m, ep, _, body in client.calls if m == "POST" and ep == "sequence")
        assert all(
            f in post_body
            for f in (b'name="search_type"', b'name="mash_max_v"', b'name="blastn_min_i"', b'name="fasta_file"')
        )

        mash_hits = PlsdbHits.from_search_response(
            {
                "label": "finished",
                "results": {
                    "params": {"search_type": "mash_dist"},
                    "sketch_size": 1000,
                    "result": [
                        {
                            "NUCCORE_ACC": "CP006002.1",
                            "query": "q1",
                            "distance": 0.002,
                            "pvalue": 0.0,
                            "shared_hashes": 950,
                        }
                    ],
                    "table_result": [{"NUCCORE_ACC": "CP006002.1", "Length": 78167, "NUCCORE_Topology": "circular"}],
                },
            }
        )
        assert mash_hits[0].search_type is PlsdbSearchType.MASH_DIST
        assert pytest.approx(mash_hits[0].distance, abs=1e-6) == 0.002
        assert mash_hits[0].shared_hashes == 950 and mash_hits[0].sketch_size == 1000
