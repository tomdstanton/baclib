"""Offline deterministic tests for unified signatures, batch inputs, and allow_missing across baclib.client."""

import io
import zipfile
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import pytest

from baclib.client.base import Client
from baclib.client.bigsdb import BIGSdbClient
from baclib.client.dsmz import StrainInfoClient
from baclib.client.kegg import KeggClient
from baclib.client.ncbi import NcbiDatasetsClient, NcbiNuccoreClient, NuccoreQuery
from baclib.client.prodoric import ProdoricCatalog, ProdoricClient
from baclib.client.uniprot import UniProtClient
from baclib.seq.models import Seqs


class TestClientUnification:
    """Verify consistent single-or-batch inputs, fetch_seqs, and KeyError allow_missing across clients."""

    @staticmethod
    def _zip_bytes(members: Mapping[str, bytes]) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for name, payload in members.items():
                zf.writestr(name, payload)
        return buf.getvalue()

    def test_base_client_normalizers_and_missing_guard(self) -> None:
        assert Client._normalize_tokens(" GCF_000005845.2 ") == ["GCF_000005845.2"]
        assert Client._normalize_tokens(np.bytes_(b"P0A7V0")) == ["P0A7V0"]
        arr = np.array([b"A", b"B", b"A", b""], dtype="S")
        assert Client._normalize_tokens(arr) == ["A", "B"]
        assert Client._normalize_tokens(arr, deduplicate=False) == ["A", "B", "A"]

        assert Client._normalize_int_ids(42) == [42]
        assert Client._normalize_int_ids(np.array([10, 0, -1, 10], dtype=np.int32), positive_only=True) == [10]
        assert Client._normalize_int_ids(np.array([5, 6], dtype=np.uint32)) == [5, 6]
        with pytest.raises(TypeError, match="bool"):
            Client._normalize_int_ids(True)
        with pytest.raises(TypeError, match="bool"):
            Client._normalize_int_ids([1, False])
        with pytest.raises(KeyError, match="MISSING_1"):
            Client._check_missing(["MISSING_1"], label="Demo", allow_missing=False)
        Client._check_missing(["MISSING_1"], label="Demo", allow_missing=True)

    def test_ncbi_datasets_batch_downloads_reports_and_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = NcbiDatasetsClient(polite_delay=0.0)
        assert not hasattr(client, "fetch_genome_seqs") and not hasattr(client, "fetch_protein_seqs")

        async def _fake_aget_json(endpoint: str, **_kw: Any) -> Any:
            if "GCF_000005845" in endpoint:
                return {"reports": [{"accession": "GCF_000005845.2", "organism": {"tax_id": 511145}}]}
            return {"reports": []}

        monkeypatch.setattr(client, "aget_json", _fake_aget_json)
        assert client.fetch_reports("GCF_000005845").accessions.tolist() == [b"GCF_000005845.2"]
        with pytest.raises(KeyError, match="GCF_999999999.1"):
            client.fetch_reports(["GCF_000005845.2", "GCF_999999999.1"])
        partial = client.fetch_reports(["GCF_000005845.2", "GCF_999999999.1"], allow_missing=True)
        assert partial.accessions.tolist() == [b"GCF_000005845.2"]

        monkeypatch.setattr(
            client,
            "get_json",
            lambda _ep, **_kw: {
                "reports": [{"accession": "GCF_000005845.2"}, {"accession": "GCF_000006945.2"}],
                "total_count": 2,
            },
        )
        assert len(client.search_by_taxon(511145, limit=1)) == 1
        assert len(client.search_by_taxon(511145, limit=0)) == 0

        z_multi_fa = self._zip_bytes(
            {
                "ncbi_dataset/data/GCF_000005845.2/GCF_000005845.2_genomic.fna": b">c1\nACGT\n",
                "ncbi_dataset/data/GCF_000006945.2/GCF_000006945.2_genomic.fna": b">c2\nTTAA\n",
            }
        )
        z_single_prot = self._zip_bytes({"ncbi_dataset/data/GCF_000005845.2/protein.faa": b">p1\nMKKT\n"})
        z_multi_gff = self._zip_bytes(
            {
                "ncbi_dataset/data/GCF_000005845.2/genomic.gff": (
                    b"##gff-version 3\nc1\t.\tCDS\t1\t9\t.\t+\t0\tID=g1\n##FASTA\n>c1\nACGTACGTA\n"
                ),
                "ncbi_dataset/data/GCF_000006945.2/genomic.gff": (
                    b"##gff-version 3\nc2\t.\tCDS\t1\t6\t.\t-\t0\tID=g2\n"
                ),
            }
        )
        z_gbff = self._zip_bytes(
            {
                "ncbi_dataset/data/GCF_000005845.2/genomic.gbff": (
                    b"LOCUS       c1                     4 bp    DNA     linear   BCT 01-JAN-2025\n"
                    b"ORIGIN\n        1 acgt\n//\n"
                )
            }
        )

        async def _fake_aget_bytes(endpoint: str, *, params: Mapping[str, str] | None = None, **_kw: Any) -> bytes:
            ann_t = (params or {}).get("include_annotation_type", "")
            if "GCF_999999999.1" in endpoint:
                return b""
            if ann_t == "GENOME_FASTA":
                return z_multi_fa if "," in endpoint else self._zip_bytes({"genomic.fna": b">c1\nACGT\n"})
            if ann_t == "PROT_FASTA":
                return z_single_prot
            if ann_t == "GENOME_GFF":
                return z_multi_gff
            if ann_t == "GENOME_GBFF":
                return z_gbff
            return b""

        monkeypatch.setattr(client, "aget_bytes", _fake_aget_bytes)
        seqs = client.fetch_seqs(np.array([b"GCF_000005845.2", b"GCF_000006945.2"], dtype="S"))
        assert seqs.ids.tolist() == [b"c1", b"c2"]
        assert client.fetch_seqs("GCF_000005845.2", seq_type="protein").ids.tolist() == [b"p1"]
        with pytest.raises(ValueError, match="seq_type"):
            client.fetch_seqs("GCF_000005845.2", seq_type=cast(Any, "invalid"))
        with pytest.raises(KeyError, match="GCF_999999999.1"):
            client.fetch_seqs(["GCF_000005845.2", "GCF_999999999.1"])
        assert client.fetch_seqs(["GCF_000005845.2", "GCF_999999999.1"], allow_missing=True).ids.tolist() == [b"c1"]

        feats = client.fetch_features(["GCF_000005845.2", "GCF_000006945.2"])
        assert len(feats) == 2
        ann = client.fetch_annotated_seqs("GCF_000005845.2")
        assert len(ann) == 1 and ann.seqs.ids.tolist() == [b"c1"]

    def test_ncbi_nuccore_batch_seqs_and_annotated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = NcbiNuccoreClient(max_concurrency=3, polite_delay=0.0)
        assert client.max_concurrency == 3

        fa_db = {
            "AB811596.1": b">AB811596.1 rec1\nACGTACGT\n",
            "NC_000913.3": b">NC_000913.3 rec2\nTTTTAAAA\n",
        }
        gb_db = {
            "AB811596.1": (
                b"LOCUS       AB811596.1             4 bp    DNA     linear   BCT 01-JAN-2025\n"
                b"ORIGIN\n        1 acgt\n//\n"
            ),
            "NC_000913.3": (
                b"LOCUS       NC_000913.3            4 bp    DNA     linear   BCT 01-JAN-2025\n"
                b"ORIGIN\n        1 ttaa\n//\n"
            ),
        }

        def _lookup(params: Mapping[str, str]) -> bytes:
            ids = params["id"].split(",")
            store = fa_db if params["rettype"] == "fasta" else gb_db
            if any(i not in store for i in ids):
                return b""
            return b"".join(store[i] for i in ids)

        async def _fake_aget_bytes(_ep: str, *, params: Mapping[str, str], **_kw: Any) -> bytes:
            return _lookup(params)

        monkeypatch.setattr(client, "aget_bytes", _fake_aget_bytes)
        monkeypatch.setattr(client, "get_bytes", lambda _ep, *, params, **_kw: _lookup(params))

        # Batch unsliced + semicolon syntax + missing guard
        batch_s = client.fetch_seqs("AB811596.1; NC_000913.3")
        assert batch_s.ids.tolist() == [b"AB811596.1", b"NC_000913.3"]
        with pytest.raises(KeyError, match="ZZ999999.1"):
            client.fetch_seqs(["AB811596.1", "ZZ999999.1"])
        assert client.fetch_seqs(["AB811596.1", "ZZ999999.1"], allow_missing=True).ids.tolist() == [b"AB811596.1"]

        # Mixed sliced + unsliced query list
        mixed = client.fetch_seqs([NuccoreQuery.parse("NC_000913.3:1-4"), "AB811596.1"])
        assert mixed.ids.tolist() == [b"NC_000913.3:1-4", b"AB811596.1"]

        # Multi-record annotated seqs
        ann = client.fetch_annotated_seqs(np.array([b"AB811596.1", b"NC_000913.3"], dtype="S"))
        assert ann.seqs.ids.tolist() == [b"AB811596.1", b"NC_000913.3"]
        with pytest.raises(KeyError, match="ZZ999999.1"):
            client.fetch_annotated_seqs(["AB811596.1", "ZZ999999.1"])
        assert len(client.fetch_annotated_seqs(["AB811596.1", "ZZ999999.1"], allow_missing=True)) == 1

    def test_uniprot_kegg_and_dsmz_unification(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # UniProt: fetch_seqs, search_seqs, stream_seqs, search_entries, fetch_entries
        up = UniProtClient(polite_delay=0.0)
        assert not hasattr(up, "fetch_sequences") and not hasattr(up, "stream_sequences") and not hasattr(up, "search")
        tsv = (
            b"Entry\tEntry Name\tReviewed\tProtein names\tGene Names\tOrganism\tOrganism (ID)\tLength\tFragment\tSequence\n"
            b"P0A7V0\tRS2_ECOLI\treviewed\tProtein uS2\trpsB\tTaxon 83333\t83333\t5\t\tMATVS\n"
        )
        fa = b">sp|P0A7V0|RS2_ECOLI Protein uS2\nMATVS\n"
        monkeypatch.setattr(
            up,
            "get_bytes",
            lambda _ep, *, params, **_kw: fa if params.get("format") == "fasta" else tsv,
        )
        assert up.search_entries("gene:rpsB", limit=1).accessions.tolist() == [b"P0A7V0"]
        assert up.search_seqs("gene:rpsB", limit=1).ids.tolist() == [b"sp|P0A7V0|RS2_ECOLI"]
        monkeypatch.setattr(up, "stream_reader", lambda *_a, **_kw: io.BytesIO(fa))
        assert [r.id for r in up.stream_seqs("gene:rpsB", limit=1)] == [b"sp|P0A7V0|RS2_ECOLI"]
        assert up.fetch_seqs("P0A7V0").ids.tolist() == [b"sp|P0A7V0|RS2_ECOLI"]
        with pytest.raises(KeyError, match="Q99999"):
            up.fetch_seqs(["P0A7V0", "Q99999"])
        assert len(up.fetch_seqs(["P0A7V0", "Q99999"], allow_missing=True)) == 1
        with pytest.raises(KeyError, match="Q99999"):
            up.fetch_entries(["P0A7V0", "Q99999"])
        assert len(up.fetch_entries(["P0A7V0", "Q99999"], allow_missing=True)) == 1

        # KEGG: fetch_seqs + allow_missing on fetch_entries & fetch_seqs
        kg = KeggClient(polite_delay=0.0)
        assert not hasattr(kg, "fetch_sequences")

        async def _fake_kegg_get(ep: str, **_kw: Any) -> bytes:
            if ep.endswith("/aaseq"):
                return b">eco:b0002 thrA\nMRVLK\n"
            return b"ENTRY       K02847                      KO\nNAME        waaL\n///\n"

        monkeypatch.setattr(kg, "aget_bytes", _fake_kegg_get)
        assert kg.fetch_seqs("eco:b0002").ids.tolist() == [b"eco:b0002"]
        with pytest.raises(KeyError, match="eco:b9999"):
            kg.fetch_seqs(["eco:b0002", "eco:b9999"])
        assert len(kg.fetch_seqs(["eco:b0002", "eco:b9999"], allow_missing=True)) == 1
        with pytest.raises(KeyError, match="K99999"):
            kg.fetch_entries(["K02847", "K99999"])
        assert kg.fetch_entries(["K02847", "K99999"], allow_missing=True).entry_ids.tolist() == [b"K02847"]

        # DSMZ StrainInfo: scalar int + allow_missing
        si = StrainInfoClient(polite_delay=0.0)

        async def _fake_si_json(_ep: str, **_kw: Any) -> Any:
            return [{"siID": 104, "taxon": {"name": "Taxon 562", "ncbi": 562}}]

        monkeypatch.setattr(si, "aget_json", _fake_si_json)
        assert si.fetch_passports(104).si_ids.tolist() == [104]
        with pytest.raises(KeyError, match="999"):
            si.fetch_passports([104, 999])
        assert si.fetch_passports([104, 999], allow_missing=True).si_ids.tolist() == [104]

    def test_prodoric_and_bigsdb_unification(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # PRODORIC: batch regulators + allow_missing
        pr = ProdoricClient(polite_delay=0.0)
        cat = ProdoricCatalog.from_raw_dicts(
            [{"accession": "MX000001", "regulator": "Fur"}, {"accession": "MX000002", "regulator": "Zur"}]
        )
        m_db = {
            "matrix/MX000001": {"accession": "MX000001", "A": [10, 0], "C": [0, 10]},
            "matrix/MX000002": {"accession": "MX000002", "A": [0, 10], "C": [10, 0]},
            "prodonet/MX000001": {"nodes": [{"id": "b1"}], "edges": []},
        }
        monkeypatch.setattr(pr, "get_json", lambda ep, **_kw: m_db.get(ep))
        assert pr.fetch_regulator_motifs(["Fur", "Zur"], catalog=cat).ids.tolist() == [b"MX000001", b"MX000002"]
        with pytest.raises(KeyError, match="MissingTF"):
            pr.fetch_regulator_motifs(["Fur", "MissingTF"], catalog=cat)
        assert pr.fetch_regulator_motifs(["Fur", "MissingTF"], catalog=cat, allow_missing=True).ids.tolist() == [
            b"MX000001"
        ]
        with pytest.raises(KeyError, match="MX000099"):
            pr.fetch_motifs(["MX000001", "MX000099"])
        with pytest.raises(KeyError, match="MX000099"):
            pr.fetch_regulons(["MX000001", "MX000099"])
        assert len(pr.fetch_regulons(["MX000001", "MX000099"], allow_missing=True)) == 1

        # BIGSdb: batch locus alleles, batch isolate contigs, scalar Seq cursor, allow_missing, no get_scheme_loci_names
        bg = BIGSdbClient(polite_delay=0.0)
        assert not hasattr(bg, "get_scheme_loci_names")
        json_db: dict[str, Any] = {
            "db/db1/loci/adk": {"id": "adk", "data_type": "DNA"},
            "db/db1/schemes/1/loci": {"loci": ["https://rest.pubmlst.org/db/db1/loci/adk"]},
            "db/db1/isolates/10": {"provenance": {"id": 10}},
        }
        fasta_db: dict[str, bytes] = {
            "db/db1/loci/adk/alleles_fasta": b">adk_1\nACGT\n",
            "db/db1/loci/fumC/alleles_fasta": b">fumC_1\nTTAA\n",
            "db/db1/isolates/10/contigs_fasta": b">c10\nACGT\n",
            "db/db1/isolates/20/contigs_fasta": b">c20\nGGGG\n",
        }
        monkeypatch.setattr(bg, "get_json", lambda ep, **_kw: json_db.get(ep))
        monkeypatch.setattr(bg, "get_bytes", lambda ep, **_kw: fasta_db.get(ep, b""))
        monkeypatch.setattr(
            bg,
            "post_json",
            lambda _ep, *, json: (
                {"exact_matches": {"adk": [{"allele_id": "1", "start": 1, "end": 4, "orientation": "forward"}]}}
                if ">q1\nACGT" in json["sequence"]
                else {}
            ),
        )

        assert bg.fetch_locus_alleles("db1", ["adk", "fumC"]).ids.tolist() == [b"adk_1", b"fumC_1"]
        with pytest.raises(KeyError, match="missing_loc"):
            bg.fetch_locus_alleles("db1", ["adk", "missing_loc"])
        assert bg.fetch_locus_alleles("db1", ["adk", "missing_loc"], allow_missing=True).ids.tolist() == [b"adk_1"]
        assert bg.fetch_isolate_contigs("db1", np.array([10, 20], dtype=np.int32)).ids.tolist() == [b"c10", b"c20"]
        with pytest.raises(KeyError, match="99"):
            bg.fetch_isolate_contigs("db1", [10, 99])
        assert bg.fetch_isolate_contigs("db1", [10, 99], allow_missing=True).ids.tolist() == [b"c10"]
        with pytest.raises(KeyError, match="bad"):
            bg.fetch_loci("db1", ["adk", "bad"])
        with pytest.raises(KeyError, match="99"):
            bg.fetch_isolates("db1", [10, 99])
        assert list(bg.fetch_scheme_alleles("db1", 1)) == [b"adk"]

        q_seqs = Seqs.from_parts([b"q1"], [b"ACGT"])
        hits = bg.query_sequence("db1", q_seqs[0])
        assert len(hits) == 1 and hits[0].locus == b"adk"
