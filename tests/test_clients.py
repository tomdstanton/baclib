r"""Offline deterministic parser and container tests for `baclib.client` (`InterPro`, `KEGG`, `NCBI`, `UniProt`)."""

import gzip
import json
from collections.abc import Mapping
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from baclib.client.bigsdb import BIGSdbClient
from baclib.client.interpro import InterProClient, InterProDb, InterProEntries, InterProEntry, InterProType
from baclib.client.kegg import KeggClient, KeggEntries, KeggOrganisms, KeggPairs
from baclib.client.ncbi import AssemblyLevel
from baclib.client.pathogenwatch import PathogenwatchCollectionBundle, PathogenwatchCollections
from baclib.client.prodoric import ProdoricClient
from baclib.client.uniprot import UniProtClient, UniProtEntries, UniProtEntry
from baclib.io.hmm import HmmWriter
from baclib.seq.align.hmm import HmmAligner, HmmProfiles
from baclib.seq.models import Seq, Seqs


class MockInterProClient(InterProClient):
    """Deterministic offline `InterProClient` stubbing `get_bytes` against in-memory JSON and gzipped `.hmm` routes."""

    def __init__(self, routes: Mapping[tuple[str, str], bytes]) -> None:
        super().__init__(polite_delay=0.0, max_concurrency=4, max_retries=1)
        self._routes = dict(routes)

    def get_bytes(
        self,
        endpoint: str | bytes,
        *,
        allow_404: bool = False,
        decompress: bool = False,
        **kwargs: Any,
    ) -> bytes:
        ep_str = self._to_str(endpoint)
        full_url = ep_str if ep_str.startswith(("http://", "https://")) else f"{self.base_url}/{ep_str.lstrip('/')}"
        parsed = urlsplit(full_url)
        qmap = {k: v[-1] for k, v in parse_qs(parsed.query).items() if v}
        params = kwargs.get("params")
        if isinstance(params, Mapping):
            for k, v in params.items():
                qmap[self._to_str(k)] = self._to_str(v)
        norm_q = "&".join(f"{k}={qmap[k]}" for k in sorted(qmap))
        path = parsed.path.rstrip("/")
        raw = self._routes.get((path, norm_q))
        if raw is None:
            if allow_404:
                return b""
            raise ValueError(f"Unstubbed route: {(path, norm_q)!r}")
        return self._maybe_gunzip(raw, decompress)


class TestClientOfflineParsers:
    def test_kegg_tsv_flatfile_reaction_and_kgml_parsers(self) -> None:
        pairs = KeggPairs.from_tsv_bytes(b"ko:K02847\trn:R00200\nko:K00975\trn:R00299\n")
        assert len(pairs) == 2
        assert pairs[0].source == b"ko:K02847" and pairs[0].target == b"rn:R00200"

        orgs = KeggOrganisms.from_tsv_bytes(
            b"T00007\teco\tK-12 MG1655\n",
            brite_raw=b"AProkaryotes\nBBacteria\nCPseudomonadota\nDGammaproteobacteria\nEeco K-12\n",
        )
        assert len(orgs) == 1 and orgs[0].org_code == b"eco"
        assert b"Pseudomonadota" in orgs[0].phylogeny

        flatfile = (
            b"ENTRY       R00200                      Reaction\n"
            b"NAME        ATP:pyruvate 2-O-phosphotransferase\n"
            b"EQUATION    C00002 + C00022 <=> C00008 + C00074\n"
            b"RCLASS      RC00002  C00002_C00008\n"
            b"            RC00017  C00022_C00074\n"
            b"ORTHOLOGY   K00873  pyruvate kinase\n"
            b"///\n"
        )
        entries = KeggEntries.from_flatfile_bytes([flatfile])
        assert len(entries) == 1 and entries[0].entry_id == b"R00200"

        lhs, rhs, directed = KeggClient._parse_reaction_equation_bytes(b"2 C00002 + C00022 => C00008 + C00074")
        assert directed is True
        assert lhs == [(b"C00002", 2), (b"C00022", 1)]
        assert rhs == [(b"C00008", 1), (b"C00074", 1)]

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
        assert coords[b"C00022"] == (120.0, 240.0)
        assert len(rxns) == 1 and rxns[0][0] == b"R00200"

    def test_ncbi_assembly_level_and_uniprot_entries(self) -> None:
        assert AssemblyLevel.from_str("Complete Genome") == AssemblyLevel.COMPLETE_GENOME
        assert AssemblyLevel.COMPLETE_GENOME.to_api_str() == "complete_genome"

        e1 = UniProtEntry(
            accession=b"P0A796", id=b"KPYK1_ECOLI", length=470, reviewed=True, seq=b"MKKTKIVCTIGPKTESEEML"
        )
        batch = UniProtEntries.from_list([e1])
        assert len(batch) == 1
        assert batch[0].accession == b"P0A796" and batch[0].reviewed is True

        pw_bundle = PathogenwatchCollectionBundle(
            uuid=b"col-uuid-1",
            name=b"Test Collection",
            collections=PathogenwatchCollections.empty(),
            details_json=b'{"id":"col_1"}',
            records_json=b"[]",
        )
        assert PathogenwatchCollectionBundle.from_bytes(pw_bundle.to_bytes()) == pw_bundle

    def test_interpro_accession_routing_and_soa_entries(self) -> None:
        assert InterProEntries.parse_accession("PF00593.26") == (InterProDb.PFAM, "PF00593")
        assert InterProEntries.parse_accession("TIGR01778.1") == (InterProDb.NCBIFAM, "TIGR01778")
        assert InterProEntries.parse_accession("NF012345.2") == (InterProDb.NCBIFAM, "NF012345")
        assert InterProEntries.parse_accession("PTHR42725.orig.30.pir") == (InterProDb.PANTHER, "PTHR42725")
        assert InterProEntries.parse_accession("PTHR42725:SF2.1") == (InterProDb.PANTHER, "PTHR42725:SF2")
        assert InterProEntries.parse_accession("IPR001045") == (InterProDb.INTERPRO, "IPR001045")
        assert InterProEntries.parse_accession("G3DSA:1.10.630.10") == (InterProDb.CATHGENE3D, "G3DSA:1.10.630.10")
        assert InterProEntries.parse_accession("pfam:PF00005.3") == (InterProDb.PFAM, "PF00005")

        raw_items = [
            {
                "metadata": {
                    "accession": "IPR001045",
                    "name": {"name": "TonB-dependent receptor-like", "short": "TonB_rcpt"},
                    "source_database": "interpro",
                    "type": "domain",
                    "integrated": None,
                    "member_databases": {
                        "pfam": {"PF00593.26": "TonB dependent receptor"},
                        "ncbifam": {"TIGR01778.1": "TonB-dependent siderophore receptor"},
                        "prints": {"PR00385": "Fingerprint"},
                    },
                    "go_terms": [
                        {"identifier": "GO:0005506"},
                        {"identifier": "GO:0015343"},
                    ],
                }
            },
            {
                "metadata": {
                    "accession": "PF00593",
                    "name": "TonB dependent receptor",
                    "source_database": "pfam",
                    "type": "domain",
                    "integrated": "IPR001045",
                    "member_databases": None,
                    "go_terms": [{"identifier": "GO:0015343"}],
                },
                "extra_fields": {"short_name": "TonB_dep_Rec"},
            },
        ]
        entries = InterProEntries.from_raw_dicts(raw_items)
        assert len(entries) == 2
        e0: InterProEntry = entries[0]
        assert e0.accession == b"IPR001045"
        assert e0.short_name == b"TonB_rcpt"
        assert e0.source_db == InterProDb.INTERPRO
        assert e0.entry_type == InterProType.DOMAIN
        assert tuple(e0.member_accessions.split(b";")) == (b"TIGR01778", b"PF00593", b"PR00385")
        assert tuple(e0.go_terms.split(b";")) == (b"GO:0005506", b"GO:0015343")

        assert entries[1].short_name == b"TonB_dep_Rec"
        assert entries[1].integrated_ipr == b"IPR001045"
        assert len(entries.filter_source("pfam")) == 1
        assert len(entries.filter_type(InterProType.DOMAIN)) == 2
        assert len(entries.filter_go_term("GO:0005506")) == 1

        rt = InterProEntries.from_arrow(entries)
        assert rt == entries

    def test_interpro_client_curated_hmms_ipr_expansion_and_pagination(self) -> None:
        seed_seqs = Seqs.from_list(
            [
                Seq(id=b"TonB_sidero", seq=np.frombuffer(b"MTKIVCTIGPKTESEEMLAKLGFDV", dtype=np.uint8)),
                Seq(id=b"TonB_dep_Rec", seq=np.frombuffer(b"MVCTIGPKTESEEMLAKLGFDVRAA", dtype=np.uint8)),
                Seq(id=b"PTHR42725_SF2", seq=np.frombuffer(b"MKKLGFDVRAATIGPKTESEEMLAK", dtype=np.uint8)),
            ]
        )
        base_hmms = HmmProfiles.from_seqs(seed_seqs)

        # Build realistic HMMER3 payloads: versioned ACC on Pfam/NCBIfam, omitted ACC on PANTHER
        pfam_hmm = base_hmms[1:2]
        pfam_hmm = HmmProfiles(
            ids=pfam_hmm.ids,
            accessions=np.array([b"PF00593.26"], dtype="S"),
            match_emissions=pfam_hmm.match_emissions,
            transitions=pfam_hmm.transitions,
            entry_transitions=pfam_hmm.entry_transitions,
            stats=pfam_hmm.stats,
            offsets=pfam_hmm.offsets,
            lengths=pfam_hmm.lengths,
        )
        ncbi_hmm = base_hmms[0:1]
        ncbi_hmm = HmmProfiles(
            ids=ncbi_hmm.ids,
            accessions=np.array([b"TIGR01778.1"], dtype="S"),
            match_emissions=ncbi_hmm.match_emissions,
            transitions=ncbi_hmm.transitions,
            entry_transitions=ncbi_hmm.entry_transitions,
            stats=ncbi_hmm.stats,
            offsets=ncbi_hmm.offsets,
            lengths=ncbi_hmm.lengths,
        )
        pthr_hmm = base_hmms[2:3]  # accessions == b"" (omitted ACC line, typical of PANTHER)

        ipr_json = json.dumps(
            {
                "metadata": {
                    "accession": "IPR001045",
                    "name": {"name": "TonB receptor", "short": "TonB_rcpt"},
                    "source_database": "interpro",
                    "type": "domain",
                    "member_databases": {
                        "pfam": {"PF00593": "TonB dependent receptor"},
                        "ncbifam": {"TIGR01778": "TonB siderophore receptor"},
                        "prints": {"PR00385": "Non-HMM fingerprint"},
                    },
                    "go_terms": [{"identifier": "GO:0015343"}],
                }
            }
        ).encode("utf-8")

        page1 = json.dumps(
            {
                "count": 2,
                "next": "https://www.ebi.ac.uk/interpro/api/entry/pfam?cursor=p2&page_size=1",
                "results": [
                    {
                        "metadata": {
                            "accession": "PF00593",
                            "name": "TonB receptor",
                            "source_database": "pfam",
                            "type": "domain",
                        },
                        "extra_fields": {"short_name": "TonB_dep_Rec"},
                    }
                ],
            }
        ).encode("utf-8")
        page2 = json.dumps(
            {
                "count": 2,
                "next": None,
                "results": [
                    {
                        "metadata": {
                            "accession": "PF00005",
                            "name": "ABC transporter",
                            "source_database": "pfam",
                            "type": "domain",
                        },
                        "extra_fields": {"short_name": "ABC_tran"},
                    }
                ],
            }
        ).encode("utf-8")

        routes: dict[tuple[str, str], bytes] = {
            ("/interpro/api/entry/interpro/IPR001045", ""): ipr_json,
            ("/interpro/api/entry/pfam/PF00593", "annotation=hmm"): gzip.compress(HmmWriter.to_bytes(pfam_hmm)),
            ("/interpro/api/entry/ncbifam/TIGR01778", "annotation=hmm"): gzip.compress(HmmWriter.to_bytes(ncbi_hmm)),
            ("/interpro/api/entry/panther/PTHR42725:SF2", "annotation=hmm"): gzip.compress(
                HmmWriter.to_bytes(pthr_hmm)
            ),
            ("/interpro/api/entry/pfam", "page_size=1"): page1,
            ("/interpro/api/entry/pfam", "extra_fields=short_name&page_size=2"): page1,
            ("/interpro/api/entry/pfam", "cursor=p2&page_size=1"): page2,
            (
                "/interpro/api/entry/ncbifam",
                "extra_fields=short_name&go_term=GO:9999999&page_size=200",
            ): b"",  # HTTP 204
        }
        client = MockInterProClient(routes)

        assert client.count_entries(source_db="pfam") == 2
        searched = client.search_entries(source_db="pfam", limit=2)
        assert searched.accessions.tolist() == [b"PF00593", b"PF00005"]
        assert len(client.search_entries(source_db="ncbifam", go_term="GO:9999999")) == 0

        # IPR expansion: default prefer_single=False returns NCBIfam + Pfam + explicit PANTHER (deduplicated & canonicalized)
        panel = client.fetch_hmms(["IPR001045", "PF00593.26", "PTHR42725:SF2"])
        assert panel.accessions.tolist() == [b"TIGR01778", b"PF00593", b"PTHR42725:SF2"]
        assert panel.ids.tolist() == [b"TonB_sidero", b"TonB_dep_Rec", b"PTHR42725_SF2"]

        # prefer_single=True selects only highest-priority source ('ncbifam') per IPR
        dedup_panel = client.fetch_hmms(["IPR001045"], prefer_single=True)
        assert dedup_panel.accessions.tolist() == [b"TIGR01778"]

        # Strict allow_missing=False vs lenient allow_missing=True
        with pytest.raises(ValueError, match="PF99999"):
            client.fetch_hmms(["PF00593", "PF99999"])
        partial = client.fetch_hmms(["PF00593", "PF99999", "PR00385"], allow_missing=True)
        assert partial.accessions.tolist() == [b"PF00593"]

        # End-to-end compatibility with HmmAligner & scalar-ID Batch returns
        hits = HmmAligner().search(panel, seed_seqs)
        assert len(hits) >= 3
        assert client.fetch_hmms("PF00593").accessions.tolist() == [b"PF00593"]
        assert client.fetch_entries("IPR001045").accessions.tolist() == [b"IPR001045"]

    def test_batch_only_client_endpoints_offline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        motifs = ProdoricClient.parse_motif_dicts({"accession": "MX000001", "A": [10, 0], "C": [0, 10]})
        assert len(motifs) == 1 and motifs.ids.tolist() == [b"MX000001"]
        regs = ProdoricClient.parse_regulon_dicts(
            (
                "MX000001",
                {
                    "nodes": [{"id": "b0001", "is_regulator": True}, {"id": "b0002"}],
                    "edges": [{"from": "b0001", "to": "b0002"}],
                },
            )
        )
        assert len(regs) == 1 and regs.network_ids.tolist() == [b"MX000001"]

        up = UniProtClient(polite_delay=0.0)
        tsv = b"Entry\tEntry Name\tProtein names\tGene Names\tOrganism\tOrganism (ID)\tLength\tReviewed\tFragment\tSequence\nP0A796\tKPYK1\tPyruvate kinase\tpykF\tEcoli\t83333\t470\treviewed\t\tMKKTK\n"
        monkeypatch.setattr(up, "get_bytes", lambda *_a, **_k: tsv)
        entries = up.fetch_entries("P0A796")
        assert len(entries) == 1 and entries.accessions.tolist() == [b"P0A796"]

        bg = BIGSdbClient(polite_delay=0.0)
        monkeypatch.setattr(
            bg,
            "get_json",
            lambda ep, **_k: {"id": "abcZ", "data_type": "DNA"} if "/loci/" in ep else {"provenance": {"id": 42}},
        )
        assert bg.fetch_loci("pubmlst_neisseria_seqdef", "abcZ").ids.tolist() == [b"abcZ"]
        assert bg.fetch_isolates("pubmlst_neisseria_isolates", 42).isolate_ids.tolist() == [42]
