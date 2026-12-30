r"""Offline deterministic parser, batch-contract, and endpoint tests for `baclib.client` (KEGG, InterPro, DSMZ, PRODORIC, BIGSdb)."""

import gzip
import json
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any, cast
from urllib.error import HTTPError

import numpy as np
import pytest

from baclib.client.base import Client
from baclib.client.bigsdb import BIGSdbClient, SchemeProfiles
from baclib.client.dsmz import StrainInfoClient
from baclib.client.interpro import InterProClient, InterProDb, InterProEntries, InterProEntry, InterProType
from baclib.client.kegg import KeggClient, KeggEntries, KeggOrganisms, KeggPairs
from baclib.client.prodoric import ProdoricCatalog, ProdoricClient, Regulons
from baclib.io.hmm import HmmWriter
from baclib.seq.align.hmm import HmmAligner, HmmProfiles
from baclib.seq.models import Seqs

type _StubFn = Callable[[Any, Mapping[Any, Any]], list[Any]]


def _b(vals: list[bytes]) -> np.ndarray[Any, np.dtype[np.bytes_]]:
    return np.array(vals, dtype="S")


def _ipr_item(acc: str, name: Any, db: str, short: str | None = None, **extra: Any) -> dict[str, Any]:
    go = [{"identifier": g} for g in extra.pop("go", ())]
    meta: dict[str, Any] = {"accession": acc, "name": name, "source_database": db, "type": "domain", "go_terms": go}
    return {"metadata": meta | extra} | ({"extra_fields": {"short_name": short}} if short is not None else {})


class TestBaseClientAndStubContracts:
    def test_base_client_batch_helpers_and_stub_hardening(self, stub_client: _StubFn) -> None:
        uniq_b, inv_b = Client.unique_bytes(_b([b"B", b"A", b"B"]), label="Demo")
        assert uniq_b.tolist() == [b"A", b"B"] and inv_b.tolist() == [1, 0, 1]
        uniq_i, inv_i = Client.unique_i32(np.array([20, 10, 20], dtype=np.int32), label="Demo")
        assert uniq_i.tolist() == [10, 20] and inv_i.tolist() == [1, 0, 1]
        for bad in ("A", [b"A"], np.array([[b"A"]], dtype="S")):
            with pytest.raises(TypeError, match="BytesArray"):
                Client.require_bytes_array(cast(Any, bad), label="Demo")
        with pytest.raises(ValueError, match="empty"):
            Client.require_bytes_array(_b([b"A", b"  "]), label="Demo")
        with pytest.raises(ValueError, match="positive"):
            Client.unique_i32(np.array([10, 0], dtype=np.int32), label="Demo")
        assert Client.clean_bytes("  not available  ", ignore_prefixes=(b"not available",)) == b""
        assert Client.clean_bytes("NA", ignore_values=frozenset({b"na"})) == b""

        seqs = Seqs.from_parts([b"A", b"B"], [b"ACGT", b"TTAA"])
        assert Client.scatter_keyed(seqs, uniq_b, inv_b, label="Demo").ids.tolist() == [b"B", b"A", b"B"]
        with pytest.raises(KeyError, match="MISSING"):
            Client.scatter_keyed(seqs, _b([b"A", b"MISSING"]), np.array([0, 1], dtype=np.int32), label="Demo")
        ids_i = np.array([10, 20], dtype=np.int32)
        assert Client.scatter_i32(seqs, ids_i, uniq_i, inv_i, label="Demo").ids.tolist() == [b"B", b"A", b"B"]
        with pytest.raises(KeyError, match="99"):
            Client.scatter_i32(
                seqs, ids_i, np.array([10, 99], dtype=np.int32), np.array([0, 1], np.int32), label="Demo"
            )

        client = Client("https://example.org", polite_delay=0.0, max_concurrency=2)
        with pytest.raises(TypeError):
            cast(Any, KeggClient)("https://example.org")
        kg_cfg = KeggClient(
            base_url="https://kegg.example/", user_agent="custom-ua/2", headers={"X-Extra": "1"}, polite_delay=0.0
        )
        assert kg_cfg.base_url == "https://kegg.example" and kg_cfg.headers["X-Extra"] == "1"
        assert client.map_batches(_b([b"K1", b"K2", b"K3"]), 2, len) == [2, 1]

        calls = stub_client(
            client, {("/items", "a=1&a=2&empty="): b"ok", ("/once", ""): deque([b"first"]), ("/gone", ""): 404}
        )
        got = client.get_bytes(
            "items", params=[("a", "2"), ("empty", ""), ("a", "1")], headers={"X-Custom-Case": "PreserveMe"}
        )
        assert got == b"ok" and calls[0].headers["X-Custom-Case"] == "PreserveMe"
        assert client.get_bytes("once") == b"first"
        with pytest.raises(AssertionError, match="Exhausted"):
            client.get_bytes("once")
        assert client.get_bytes("gone", allow_404=True) == b""
        with pytest.raises(HTTPError) as exc_info:
            client.get_bytes("gone", allow_404=False)
        assert exc_info.value.code == 404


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
            b"RCLASS      RC00002  C00002_C00008\n            RC00017  C00022_C00074\n"
            b"ORTHOLOGY   K00873  pyruvate kinase\n///\n"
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
        pw_flat = b"ENTRY       map00010                    Pathway\nNAME        Glycolysis\n///\n"
        mod_flat = (
            b"ENTRY       M00001                      Module\nNAME        Core pyruvate module\n"
            b"DEFINITION  K00873\nREACTION    R00200  C00022 -> C00074\n///\n"
        )
        ko_flat = b"ENTRY       K02847                      KO\nNAME        waaL\n///\n"

        kg = KeggClient(polite_delay=0.0, max_concurrency=2)
        stub_client(
            kg,
            {
                ("/list/pathway/eco", ""): b"path:eco00010\tGlycolysis\n",
                ("/list/K02847", ""): b"ko:K02847\twaaL\n",
                ("/conv/ncbi-geneid/eco", ""): b"eco:b0002\tncbi-geneid:945803\n",
                ("/conv/ncbi-geneid/eco:b0002", ""): b"eco:b0002\tncbi-geneid:945803\n",
                ("/link/pathway/ko", ""): b"ko:K02847\tpath:map00540\n",
                ("/link/pathway/ko:K02847", ""): b"ko:K02847\tpath:map00540\n",
                ("/get/eco:b0002/aaseq", ""): b">eco:b0002 thrA\nMRVLK\n",
                ("/get/eco:b0002+eco:b9999/aaseq", ""): b">eco:b0002 thrA\nMRVLK\n",
                ("/get/ko:K02847", ""): ko_flat,
                ("/get/K02847+K99999", ""): ko_flat,
                ("/get/map00010", ""): pw_flat,
                ("/get/M00001+map00010", ""): pw_flat + mod_flat,
                ("/get/rn00010/kgml", ""): 404,
                ("/get/ko00010/kgml", ""): kgml,
                ("/get/R00200", ""): rxn_flat,
            },
        )
        assert kg.list_database(b"pathway", org=b"eco")[0].source == b"path:eco00010"
        assert kg.list_entries(_b([b"K02847"]))[0].source == b"ko:K02847"
        assert kg.conv_database(b"ncbi-geneid", b"eco")[0].target == b"ncbi-geneid:945803"
        assert kg.conv(b"ncbi-geneid", _b([b"eco:b0002"]))[0].target == b"ncbi-geneid:945803"
        assert kg.link_database(b"pathway", b"ko")[0].target == b"path:map00540"
        assert kg.link(b"pathway", _b([b"ko:K02847"]))[0].target == b"path:map00540"
        assert kg.fetch_seqs(_b([b"eco:b0002", b"eco:b0002"])).ids.tolist() == [b"eco:b0002", b"eco:b0002"]
        assert kg.fetch_entries(_b([b"ko:K02847", b"ko:K02847"])).entry_ids.tolist() == [b"K02847", b"K02847"]
        with pytest.raises(KeyError):
            kg.fetch_seqs(_b([b"eco:b0002", b"eco:b9999"]))
        with pytest.raises(KeyError):
            kg.fetch_entries(_b([b"K02847", b"K99999"]))

        pws_no_cof = kg.fetch_pathways(_b([b"map00010", b"M00001", b"map00010"]), include_cofactors=False)
        assert pws_no_cof.codes.tolist() == [b"map00010", b"M00001", b"map00010"]
        assert pws_no_cof[b"map00010"].name == b"Glycolysis"
        assert set(pws_no_cof.compound_codes.tolist()) == {b"C00022", b"C00074"}
        assert np.isclose(float(pws_no_cof.completeness([b"K00873"])[0]), 1.0)
        pws_with_cof = kg.fetch_pathways(_b([b"map00010"]), include_cofactors=True)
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
            ("cd00001", InterProDb.CDD, "cd00001"),
            ("MF_00001", InterProDb.HAMAP, "MF_00001"),
        )
        for raw, db_enum, clean in cases:
            assert InterProEntries.parse_accession(raw) == (db_enum, clean)

        members = {"pfam": {"PF00593.26": "TonB"}, "ncbifam": {"TIGR01778.1": "Sidero"}, "prints": {"PR00385": "FP"}}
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
        assert e0.accession == b"IPR001045" and e0.source_db == InterProDb.INTERPRO
        assert len(entries.filter_source(InterProDb.PFAM)) == 1
        assert len(entries.filter_type(InterProType.DOMAIN)) == 2
        assert len(entries.filter_go_term(b"GO:0005506")) == 1 and InterProEntries.from_arrow(entries) == entries

        seed_seqs = Seqs.from_parts(
            [b"TonB_sidero", b"TonB_dep_Rec", b"PTHR42725_SF2"],
            [b"MTKIVCTIGPKTESEEMLAKLGFDV", b"MVCTIGPKTESEEMLAKLGFDVRAA", b"MKKLGFDVRAATIGPKTESEEMLAK"],
        )
        base = HmmProfiles.from_seqs(seed_seqs)
        pf_h = base[1:2].replace(accessions=_b([b"PF00593.26"]))
        nc_h = base[0:1].replace(accessions=_b([b"TIGR01778.1"]))

        eb = "/interpro/api/entry"
        page1 = {"count": 2, "next": f"https://www.ebi.ac.uk{eb}/pfam?cursor=p2&page_size=1", "results": [pfam_doc]}
        page2 = {"count": 2, "next": None, "results": [_ipr_item("PF00005", "ABC", "pfam", "ABC_tran")]}
        client = InterProClient(polite_delay=0.0, max_concurrency=4, max_retries=1)
        calls = stub_client(
            client,
            {
                (f"{eb}/interpro/IPR001045", ""): ipr_doc,
                (f"{eb}/pfam/PF00593", "annotation=hmm"): gzip.compress(HmmWriter.to_bytes(pf_h)),
                (f"{eb}/pfam/PF99999", "annotation=hmm"): 404,
                (f"{eb}/ncbifam/TIGR01778", "annotation=hmm"): gzip.compress(HmmWriter.to_bytes(nc_h)),
                (f"{eb}/panther/PTHR42725:SF2", "annotation=hmm"): gzip.compress(HmmWriter.to_bytes(base[2:3])),
                (f"{eb}/pfam", "extra_fields=short_name&page_size=2"): page1,
                (f"{eb}/pfam", "cursor=p2&page_size=1"): page2,
                (f"{eb}/ncbifam", "extra_fields=short_name&go_term=GO:9999999&page_size=200"): b"",
            },
        )
        assert client.search_entries(source_db=InterProDb.PFAM, limit=2).accessions.tolist() == [b"PF00593", b"PF00005"]
        assert len(client.search_entries(source_db=InterProDb.NCBIFAM, go_term=b"GO:9999999")) == 0

        fetched = client.fetch_entries(_b([b"IPR001045", b"IPR001045"]))
        assert fetched.accessions.tolist() == [b"IPR001045", b"IPR001045"]

        # Passing pre-fetched InterProEntries expands umbrella members with ZERO extra entry/interpro HTTP calls
        meta_before = sum(1 for c in calls if c.path.endswith("/interpro/IPR001045"))
        panel_from_batch = client.fetch_hmms(fetched[:1])
        assert sum(1 for c in calls if c.path.endswith("/interpro/IPR001045")) == meta_before
        assert panel_from_batch.accessions.tolist() == [b"TIGR01778", b"PF00593"]

        panel = client.fetch_hmms(_b([b"IPR001045", b"PF00593.26", b"PTHR42725:SF2"]))
        assert set(panel.accessions.tolist()) == {b"TIGR01778", b"PF00593", b"PTHR42725:SF2"}
        assert client.fetch_hmms(_b([b"IPR001045"]), prefer_single=True).accessions.tolist() == [b"TIGR01778"]
        assert len(HmmAligner()(panel, seed_seqs)) >= 3
        with pytest.raises(KeyError, match="PF99999"):
            client.fetch_hmms(_b([b"PF00593", b"PF99999"]))


class TestDsmzProdoricAndBigsdbClients:
    def test_dsmz_prodoric_and_bigsdb_endpoints(self, stub_client: _StubFn) -> None:
        si = StrainInfoClient(polite_delay=0.0, max_concurrency=2)
        stub_client(
            si,
            {
                ("/v2/search/strain/cc_no/DSM%2030083", ""): [104],
                ("/v2/data/strain/max/104", ""): [{"siID": 104, "taxon": {"name": "Taxon 562", "ncbi": 562}}],
                ("/v2/data/strain/max/104,999", ""): [{"siID": 104, "taxon": {"name": "Taxon 562", "ncbi": 562}}],
            },
        )
        assert si.search_by_cc_no(_b([b"DSM 30083"])).tolist() == [104]
        assert si.fetch_passports(np.array([104, 104], dtype=np.int32)).si_ids.tolist() == [104, 104]
        with pytest.raises(ValueError, match="positive"):
            si.fetch_passports(np.array([0], dtype=np.int32))
        with pytest.raises(KeyError, match="999"):
            si.fetch_passports(np.array([104, 999], dtype=np.int32))

        m1 = {"accession": "MX000001", "A": [10, 0], "C": [0, 10]}
        m2 = {"accession": "MX000002", "A": [0, 10], "C": [10, 0]}
        r1 = {"nodes": [{"id": "b1", "is_regulator": True}, {"id": "b2"}], "edges": [{"from": "b1", "to": "b2"}]}
        regs_offline = Regulons.from_raw_dicts([(b"MX000001", r1)])
        assert regs_offline[b"MX000001"].network_id == b"MX000001"

        pr = ProdoricClient(polite_delay=0.0, max_concurrency=2)
        cat = ProdoricCatalog.from_raw_dicts(
            [{"accession": "MX000001", "regulator": "Fur"}, {"accession": "MX000002", "regulator": "Zur"}]
        )
        assert cat.filter_regulators(_b([b"fur"])).accessions.tolist() == [b"MX000001"]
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
        assert pr.fetch_motifs(_b([b"MX000001", b"MX000001"])).ids.tolist() == [b"MX000001", b"MX000001"]
        assert pr.fetch_motifs(cat).ids.tolist() == [b"MX000001", b"MX000002"]
        assert pr.fetch_regulator_motifs(_b([b"Fur", b"Zur"]), catalog=cat).ids.tolist() == [b"MX000001", b"MX000002"]
        assert pr.fetch_regulons(_b([b"MX000001", b"MX000001"])).network_ids.tolist() == [b"MX000001", b"MX000001"]
        for fn in (
            lambda: pr.fetch_regulator_motifs(_b([b"Fur", b"MissingTF"]), catalog=cat),
            lambda: pr.fetch_motifs(_b([b"MX000001", b"MX000099"])),
            lambda: pr.fetch_regulons(_b([b"MX000001", b"MX000099"])),
        ):
            with pytest.raises(KeyError):
                fn()

        bg = BIGSdbClient(polite_delay=0.0, max_concurrency=2)
        p = "/db/db1"
        hit_json = {"exact_matches": {"adk": [{"allele_id": "1", "start": 1, "end": 4, "orientation": "forward"}]}}

        def _desig_cb(call: Any) -> dict[str, Any]:
            d = json.loads(call.body)["designations"]
            return (
                {"fields": {"ST": "10", "clonal_complex": "ST10"}}
                if d["adk"][0]["allele"] == "10"
                else {"fields": {"ST": "131", "clonal_complex": "ST131"}}
            )

        stub_client(
            bg,
            {
                (f"{p}/loci/adk", ""): {"id": "adk", "data_type": "DNA"},
                (f"{p}/loci/bad", ""): 404,
                (f"{p}/isolates/10", ""): {"provenance": {"id": 10}},
                (f"{p}/isolates/99", ""): 404,
                (f"{p}/loci/adk/alleles_fasta", ""): b">adk_1\nACGT\n",
                (f"{p}/loci/fumC/alleles_fasta", ""): b">fumC_1\nTTAA\n",
                (f"{p}/isolates/10/contigs_fasta", ""): b">c10\nACGT\n",
                (f"{p}/isolates/20/contigs_fasta", ""): b">c20\nGGGG\n",
                ("POST", f"{p}/sequence", ""): hit_json,
                ("POST", f"{p}/schemes/1/designations", ""): _desig_cb,
            },
        )
        profs = SchemeProfiles.from_tsv_bytes(b"ST\tadk\tfumC\tclonal_complex\n10\t10\t11\tST10\n131\t53\t40\tST131\n")
        assert profs.loci.tolist() == [b"adk", b"fumC"] and profs[b"131"].alleles.tolist() == [b"53", b"40"]
        assert bg.fetch_loci(b"db1", _b([b"adk", b"adk"])).ids.tolist() == [b"adk", b"adk"]
        assert bg.fetch_isolates(b"db1", np.array([10, 10], dtype=np.int32)).isolate_ids.tolist() == [10, 10]
        assert bg.fetch_locus_alleles(b"db1", _b([b"adk", b"fumC"])).ids.tolist() == [b"adk_1", b"fumC_1"]
        contigs = bg.fetch_isolate_contigs(b"db1", np.array([10, 20], dtype=np.int32))
        assert contigs.ids.tolist() == [b"10|c10", b"20|c20"]
        q_seqs = Seqs.from_parts([b"q1"], [b"ACGT"])
        assert bg.query_sequence(b"db1", q_seqs)[0].locus == b"adk"
        with pytest.raises(TypeError, match="Seqs"):
            bg.query_sequence(b"db1", cast(Any, q_seqs[0]))
        resolved = bg.query_profiles(b"db1", 1, profs)
        assert resolved.profile_ids.tolist() == [b"10", b"131"] and resolved.field_keys.tolist() == [b"clonal_complex"]
        with pytest.raises(KeyError):
            bg.fetch_loci(b"db1", _b([b"adk", b"bad"]))
        with pytest.raises(KeyError):
            bg.fetch_isolates(b"db1", np.array([10, 99], dtype=np.int32))
