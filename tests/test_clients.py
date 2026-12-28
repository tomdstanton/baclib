r"""Offline deterministic parser, batch-unification, and endpoint tests for `baclib.client` (KEGG, InterPro, DSMZ, PRODORIC, BIGSdb)."""

import gzip
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any, cast
from urllib.error import HTTPError

import numpy as np
import pytest

from baclib.client.base import Client
from baclib.client.bigsdb import BIGSdbClient
from baclib.client.dsmz import StrainInfoClient
from baclib.client.interpro import InterProClient, InterProDb, InterProEntries, InterProEntry, InterProType
from baclib.client.kegg import KeggClient, KeggEntries, KeggOrganisms, KeggPairs
from baclib.client.prodoric import ProdoricCatalog, ProdoricClient
from baclib.io.hmm import HmmWriter
from baclib.seq.align.hmm import HmmAligner, HmmProfiles
from baclib.seq.models import Seqs

type _StubFn = Callable[[Any, Mapping[Any, Any]], list[Any]]


def _ipr_item(acc: str, name: Any, db: str, short: str | None = None, **extra: Any) -> dict[str, Any]:
    go = [{"identifier": g} for g in extra.pop("go", ())]
    meta: dict[str, Any] = {
        "accession": acc,
        "name": name,
        "source_database": db,
        "type": "domain",
        "go_terms": go,
    } | extra
    return {"metadata": meta} | ({"extra_fields": {"short_name": short}} if short is not None else {})


class TestBaseClientAndStubContracts:
    def test_base_client_normalizers_map_batches_and_stub_hardening(self, stub_client: _StubFn) -> None:
        arr = np.array([b"A", b"B", b"A", b""], dtype="S")
        assert Client._normalize_tokens(" GCF_000005845.2 ") == ["GCF_000005845.2"]
        assert Client._normalize_tokens(np.bytes_(b"P0A7V0")) == ["P0A7V0"]
        assert Client._normalize_tokens(arr) == ["A", "B"]
        assert Client._normalize_tokens(arr, deduplicate=False) == ["A", "B", "A"]
        assert Client._normalize_int_ids(42) == [42]
        assert Client._normalize_int_ids(np.array([10, 0, -1, 10], dtype=np.int32), positive_only=True) == [10]
        assert Client._normalize_int_ids(np.array([5, 6], dtype=np.uint32)) == [5, 6]
        for bad in (True, [1, False]):
            with pytest.raises(TypeError, match="bool"):
                Client._normalize_int_ids(bad)
        with pytest.raises(KeyError, match="MISSING_1"):
            Client._check_missing(["MISSING_1"], label="Demo", allow_missing=False)
        Client._check_missing(["MISSING_1"], label="Demo", allow_missing=True)

        client = Client("https://example.org", polite_delay=0.0, max_concurrency=2)
        with pytest.raises(TypeError):
            cast(Any, KeggClient)("https://example.org")
        kg_cfg = KeggClient(
            base_url="https://kegg.example/", user_agent="custom-ua/2", headers={"X-Extra": "1"}, polite_delay=0.0
        )
        assert kg_cfg.base_url == "https://kegg.example" and kg_cfg.user_agent == "custom-ua/2"
        assert kg_cfg.headers["User-Agent"] == "custom-ua/2" and kg_cfg.headers["X-Extra"] == "1"
        assert client.map_batches([], 2, len) == []
        assert client.map_batches(["K01", "K02", "K03", "K04", "K05"], 2, list) == [
            ["K01", "K02"],
            ["K03", "K04"],
            ["K05"],
        ]

        calls = stub_client(
            client,
            {
                ("/items", "a=1&a=2&empty="): b"ok",
                ("/once", ""): deque([b"first"]),
                ("/gone", ""): 404,
            },
        )
        got = client.get_bytes(
            "items",
            params=[("a", "2"), ("empty", ""), ("a", "1")],
            headers={"X-Custom-Case": "PreserveMe"},
        )
        assert got == b"ok" and calls[0].headers["X-Custom-Case"] == "PreserveMe"
        assert client.get_bytes("once") == b"first"
        with pytest.raises(AssertionError, match="Exhausted stubbed response queue"):
            client.get_bytes("once")
        assert client.get_bytes("gone", allow_404=True) == b""
        with pytest.raises(HTTPError) as exc_info:
            client.get_bytes("gone", allow_404=False)
        assert exc_info.value.code == 404
        with pytest.raises(ValueError, match="Unstubbed route"):
            client.get_bytes("typo_path", allow_404=True)


class TestKeggAndInterProClients:
    def test_kegg_parsers_endpoints_and_fetch_pathways(self, stub_client: _StubFn) -> None:
        pairs = KeggPairs.from_tsv_bytes(b"ko:K02847\trn:R00200\nko:K00975\trn:R00299\n")
        assert len(pairs) == 2 and pairs[0].source == b"ko:K02847" and pairs[0].target == b"rn:R00200"

        brite = b"AProkaryotes\nBBacteria\nCPseudomonadota\nDGammaproteobacteria\nEeco K-12\n"
        orgs = KeggOrganisms.from_tsv_bytes(b"T00007\teco\tK-12 MG1655\n", brite_raw=brite)
        assert len(orgs) == 1 and orgs[0].org_code == b"eco" and b"Pseudomonadota" in orgs[0].phylogeny

        rxn_flat = (
            b"ENTRY       R00200                      Reaction\n"
            b"NAME        ATP:pyruvate 2-O-phosphotransferase\n"
            b"EQUATION    C00002 + C00022 <=> C00008 + C00074\n"
            b"RCLASS      RC00002  C00002_C00008\n"
            b"            RC00017  C00022_C00074\n"
            b"ORTHOLOGY   K00873  pyruvate kinase\n"
            b"///\n"
        )
        assert KeggEntries.from_flatfile_bytes([rxn_flat])[0].entry_id == b"R00200"
        lhs, rhs, directed = KeggClient._parse_reaction_equation_bytes(b"2 C00002 + C00022 => C00008 + C00074")
        assert directed is True and lhs == [(b"C00002", 2), (b"C00022", 1)] and rhs == [(b"C00008", 1), (b"C00074", 1)]

        kgml = (
            b'<pathway name="path:map00010" title="Glycolysis">'
            b'<entry id="1" name="cpd:C00022" type="compound"><graphics x="120" y="240"/></entry>'
            b'<entry id="2" name="cpd:C00074" type="compound"><graphics x="220" y="240"/></entry>'
            b'<entry id="3" name="ko:K00873" type="ortholog" reaction="rn:R00200"/>'
            b'<reaction id="3" name="rn:R00200" type="reversible">'
            b'<substrate id="1" name="cpd:C00022"/><product id="2" name="cpd:C00074"/>'
            b"</reaction></pathway>"
        )
        coords, rxns = KeggClient._parse_kgml_bytes(kgml)
        assert coords[b"C00022"] == (120.0, 240.0) and len(rxns) == 1 and rxns[0][0] == b"R00200"

        pw_flat = b"ENTRY       map00010                    Pathway\nNAME        Glycolysis\n///\n"
        mod_flat = (
            b"ENTRY       M00001                      Module\n"
            b"NAME        Core pyruvate module\n"
            b"DEFINITION  K00873\n"
            b"REACTION    R00200  C00022 -> C00074\n"
            b"///\n"
        )
        ko_flat = b"ENTRY       K02847                      KO\nNAME        waaL\n///\n"

        kg = KeggClient(polite_delay=0.0, max_concurrency=2)
        stub_client(
            kg,
            {
                ("/get/eco:b0002/aaseq", ""): b">eco:b0002 thrA\nMRVLK\n",
                ("/get/eco:b0002+eco:b9999/aaseq", ""): b">eco:b0002 thrA\nMRVLK\n",
                ("/get/K02847+K99999", ""): ko_flat,
                ("/get/map00010", ""): pw_flat,
                ("/get/map00010+M00001", ""): pw_flat + mod_flat,
                ("/get/rn00010/kgml", ""): 404,
                ("/get/ko00010/kgml", ""): kgml,
                ("/get/R00200", ""): rxn_flat,
            },
        )
        assert kg.fetch_seqs("eco:b0002").ids.tolist() == [b"eco:b0002"]
        assert len(kg.fetch_seqs(["eco:b0002", "eco:b9999"], allow_missing=True)) == 1
        assert kg.fetch_entries(["K02847", "K99999"], allow_missing=True).entry_ids.tolist() == [b"K02847"]
        with pytest.raises(KeyError, match="eco:b9999"):
            kg.fetch_seqs(["eco:b0002", "eco:b9999"])
        with pytest.raises(KeyError, match="K99999"):
            kg.fetch_entries(["K02847", "K99999"])

        pws_no_cof = kg.fetch_pathways(["map00010", "M00001"], include_cofactors=False)
        assert pws_no_cof.codes.tolist() == [b"map00010", b"M00001"]
        assert pws_no_cof[b"map00010"].name == b"Glycolysis"
        assert set(pws_no_cof.compound_codes.tolist()) == {b"C00022", b"C00074"}
        assert np.isclose(float(pws_no_cof.completeness([b"K00873"])[0]), 1.0)

        pws_with_cof = kg.fetch_pathways(["map00010"], include_cofactors=True)
        assert {b"C00002", b"C00008", b"C00022", b"C00074"}.issubset(set(pws_with_cof.compound_codes.tolist()))

    def test_interpro_routing_entries_hmms_and_pagination(self, stub_client: _StubFn) -> None:
        cases = (
            ("PF00593.26", InterProDb.PFAM, "PF00593"),
            ("TIGR01778.1", InterProDb.NCBIFAM, "TIGR01778"),
            ("NF012345.2", InterProDb.NCBIFAM, "NF012345"),
            ("PTHR42725.orig.30.pir", InterProDb.PANTHER, "PTHR42725"),
            ("PTHR42725:SF2.1", InterProDb.PANTHER, "PTHR42725:SF2"),
            ("IPR001045", InterProDb.INTERPRO, "IPR001045"),
            ("G3DSA:1.10.630.10", InterProDb.CATHGENE3D, "G3DSA:1.10.630.10"),
            ("pfam:PF00005.3", InterProDb.PFAM, "PF00005"),
        )
        for raw, db_enum, clean in cases:
            assert InterProEntries.parse_accession(raw) == (db_enum, clean)

        members = {
            "pfam": {"PF00593.26": "TonB"},
            "ncbifam": {"TIGR01778.1": "Sidero"},
            "prints": {"PR00385": "FP"},
        }
        ipr_doc = _ipr_item(
            "IPR001045",
            {"name": "TonB-like", "short": "TonB_rcpt"},
            "interpro",
            member_databases=members,
            go=["GO:0005506", "GO:0015343"],
        )
        pfam_doc = _ipr_item("PF00593", "TonB", "pfam", "TonB_dep_Rec", integrated="IPR001045", go=["GO:0015343"])
        entries = InterProEntries.from_raw_dicts([ipr_doc, pfam_doc])
        e0: InterProEntry = entries[0]
        assert len(entries) == 2 and e0.accession == b"IPR001045" and e0.short_name == b"TonB_rcpt"
        assert e0.source_db == InterProDb.INTERPRO and e0.entry_type == InterProType.DOMAIN
        assert tuple(e0.member_accessions.split(b";")) == (b"TIGR01778", b"PF00593", b"PR00385")
        assert tuple(e0.go_terms.split(b";")) == (b"GO:0005506", b"GO:0015343")
        assert entries[1].short_name == b"TonB_dep_Rec" and entries[1].integrated_ipr == b"IPR001045"
        assert len(entries.filter_source("pfam")) == 1 and len(entries.filter_type(InterProType.DOMAIN)) == 2
        assert len(entries.filter_go_term("GO:0005506")) == 1 and InterProEntries.from_arrow(entries) == entries

        seed_seqs = Seqs.from_parts(
            [b"TonB_sidero", b"TonB_dep_Rec", b"PTHR42725_SF2"],
            [b"MTKIVCTIGPKTESEEMLAKLGFDV", b"MVCTIGPKTESEEMLAKLGFDVRAA", b"MKKLGFDVRAATIGPKTESEEMLAK"],
        )
        base = HmmProfiles.from_seqs(seed_seqs)
        pf_h = base[1:2].replace(accessions=np.array([b"PF00593.26"], dtype="S"))
        nc_h = base[0:1].replace(accessions=np.array([b"TIGR01778.1"], dtype="S"))

        eb = "/interpro/api/entry"
        page1 = {"count": 2, "next": f"https://www.ebi.ac.uk{eb}/pfam?cursor=p2&page_size=1", "results": [pfam_doc]}
        page2 = {"count": 2, "next": None, "results": [_ipr_item("PF00005", "ABC", "pfam", "ABC_tran")]}
        client = InterProClient(polite_delay=0.0, max_concurrency=4, max_retries=1)
        stub_client(
            client,
            {
                (f"{eb}/interpro/IPR001045", ""): ipr_doc,
                (f"{eb}/pfam/PF00593", "annotation=hmm"): gzip.compress(HmmWriter.to_bytes(pf_h)),
                (f"{eb}/pfam/PF99999", "annotation=hmm"): 404,
                (f"{eb}/ncbifam/TIGR01778", "annotation=hmm"): gzip.compress(HmmWriter.to_bytes(nc_h)),
                (f"{eb}/panther/PTHR42725:SF2", "annotation=hmm"): gzip.compress(HmmWriter.to_bytes(base[2:3])),
                (f"{eb}/pfam", "page_size=1"): page1,
                (f"{eb}/pfam", "extra_fields=short_name&page_size=2"): page1,
                (f"{eb}/pfam", "cursor=p2&page_size=1"): page2,
                (f"{eb}/ncbifam", "extra_fields=short_name&go_term=GO:9999999&page_size=200"): b"",
            },
        )
        assert client.count_entries(source_db="pfam") == 2
        assert client.search_entries(source_db="pfam", limit=2).accessions.tolist() == [b"PF00593", b"PF00005"]
        assert len(client.search_entries(source_db="ncbifam", go_term="GO:9999999")) == 0

        panel = client.fetch_hmms(["IPR001045", "PF00593.26", "PTHR42725:SF2"])
        assert panel.accessions.tolist() == [b"TIGR01778", b"PF00593", b"PTHR42725:SF2"]
        assert panel.ids.tolist() == [b"TonB_sidero", b"TonB_dep_Rec", b"PTHR42725_SF2"]
        assert client.fetch_hmms(["IPR001045"], prefer_single=True).accessions.tolist() == [b"TIGR01778"]
        with pytest.raises(KeyError, match="PF99999"):
            client.fetch_hmms(["PF00593", "PF99999"])
        partial = client.fetch_hmms(["PF00593", "PF99999", "PR00385"], allow_missing=True)
        assert partial.accessions.tolist() == [b"PF00593"]
        assert len(HmmAligner()(panel, seed_seqs)) >= 3
        assert client.fetch_hmms("PF00593").accessions.tolist() == [b"PF00593"]
        assert client.fetch_entries("IPR001045").accessions.tolist() == [b"IPR001045"]


class TestDsmzProdoricAndBigsdbClients:
    def test_dsmz_prodoric_and_bigsdb_endpoints(self, stub_client: _StubFn) -> None:
        si = StrainInfoClient(polite_delay=0.0, max_concurrency=2)
        stub_client(
            si,
            {
                ("/v2/data/strain/max/104", ""): [{"siID": 104, "taxon": {"name": "Taxon 562", "ncbi": 562}}],
                ("/v2/data/strain/max/104,999", ""): [{"siID": 104, "taxon": {"name": "Taxon 562", "ncbi": 562}}],
            },
        )
        assert si.fetch_passports(104).si_ids.tolist() == [104]
        assert si.fetch_passports([104, 999], allow_missing=True).si_ids.tolist() == [104]
        with pytest.raises(KeyError, match="999"):
            si.fetch_passports([104, 999])

        assert ProdoricClient._format_matrix_accession("mx1") == "MX000001"
        assert ProdoricCatalog._normalize_accession_bytes("mx1") == b"MX000001"
        assert ProdoricCatalog._normalize_accession_bytes("7") == b"MX000007"

        m1 = {"accession": "mx1", "A": [10, 0], "C": [0, 10]}
        m2 = {"accession": "MX000002", "A": [0, 10], "C": [10, 0]}
        r1 = {"nodes": [{"id": "b1", "is_regulator": True}, {"id": "b2"}], "edges": [{"from": "b1", "to": "b2"}]}
        assert ProdoricClient.parse_motif_dicts(m1).ids.tolist() == [b"MX000001"]
        assert ProdoricClient.parse_regulon_dicts(("MX000001", r1)).network_ids.tolist() == [b"MX000001"]

        pr = ProdoricClient(polite_delay=0.0, max_concurrency=2)
        cat = ProdoricCatalog.from_raw_dicts(
            [
                {"accession": "mx1", "regulator": "Fur"},
                {"accession": "MX000002", "regulator": "Zur"},
            ]
        )
        stub_client(
            pr,
            {
                ("/api/matrix/MX000001", ""): m1,
                ("/api/matrix/MX000002", ""): m2,
                ("/api/matrix/MX000099", ""): 404,
                ("/api/prodonet/MX000001", ""): r1,
                ("/api/prodonet/MX000099", ""): 404,
            },
        )
        assert pr.fetch_motifs("mx1").ids.tolist() == [b"MX000001"]
        assert pr.fetch_regulator_motifs(["Fur", "Zur"], catalog=cat).ids.tolist() == [b"MX000001", b"MX000002"]
        assert pr.fetch_regulator_motifs(["Fur", "MissingTF"], catalog=cat, allow_missing=True).ids.tolist() == [
            b"MX000001"
        ]
        assert len(pr.fetch_regulons(["MX000001", "MX000099"], allow_missing=True)) == 1
        for pat, fn in (
            ("MissingTF", lambda: pr.fetch_regulator_motifs(["Fur", "MissingTF"], catalog=cat)),
            ("MX000099", lambda: pr.fetch_motifs(["mx1", "MX000099"])),
            ("MX000099", lambda: pr.fetch_regulons(["MX000001", "MX000099"])),
        ):
            with pytest.raises(KeyError, match=pat):
                fn()

        bg = BIGSdbClient(polite_delay=0.0, max_concurrency=2)
        p = "/db/db1"
        hit_json = {"exact_matches": {"adk": [{"allele_id": "1", "start": 1, "end": 4, "orientation": "forward"}]}}
        stub_client(
            bg,
            {
                (f"{p}/loci/adk", ""): {"id": "adk", "data_type": "DNA"},
                (f"{p}/loci/bad", ""): 404,
                (f"{p}/schemes/1/loci", ""): {"loci": [f"https://rest.pubmlst.org{p}/loci/adk"]},
                (f"{p}/isolates/10", ""): {"provenance": {"id": 10}},
                (f"{p}/isolates/99", ""): 404,
                (f"{p}/loci/adk/alleles_fasta", ""): b">adk_1\nACGT\n",
                (f"{p}/loci/fumC/alleles_fasta", ""): b">fumC_1\nTTAA\n",
                (f"{p}/loci/missing_loc/alleles_fasta", ""): 404,
                (f"{p}/isolates/10/contigs_fasta", ""): b">c10\nACGT\n",
                (f"{p}/isolates/20/contigs_fasta", ""): b">c20\nGGGG\n",
                (f"{p}/isolates/99/contigs_fasta", ""): 404,
                ("POST", f"{p}/sequence", ""): hit_json,
            },
        )
        assert bg.fetch_loci("db1", "adk").ids.tolist() == [b"adk"]
        assert list(bg.fetch_scheme_alleles("db1", 1)) == [b"adk"]
        assert bg.fetch_isolates("db1", 10).isolate_ids.tolist() == [10]
        assert bg.fetch_locus_alleles("db1", ["adk", "fumC"]).ids.tolist() == [b"adk_1", b"fumC_1"]
        assert bg.fetch_locus_alleles("db1", ["adk", "missing_loc"], allow_missing=True).ids.tolist() == [b"adk_1"]
        assert bg.fetch_isolate_contigs("db1", np.array([10, 20], dtype=np.int32)).ids.tolist() == [b"c10", b"c20"]
        assert bg.fetch_isolate_contigs("db1", [10, 99], allow_missing=True).ids.tolist() == [b"c10"]
        hits = bg.query_sequence("db1", Seqs.from_parts([b"q1"], [b"ACGT"])[0])
        assert len(hits) == 1 and hits[0].locus == b"adk"
        for pat, fn in (
            ("missing_loc", lambda: bg.fetch_locus_alleles("db1", ["adk", "missing_loc"])),
            ("99", lambda: bg.fetch_isolate_contigs("db1", [10, 99])),
            ("bad", lambda: bg.fetch_loci("db1", ["adk", "bad"])),
            ("99", lambda: bg.fetch_isolates("db1", [10, 99])),
        ):
            with pytest.raises(KeyError, match=pat):
                fn()
