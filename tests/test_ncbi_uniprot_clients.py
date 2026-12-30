r"""Offline deterministic tests for NCBI (`NcbiDatasetsClient`, `NcbiNuccoreClient`) and UniProt (`UniProtClient`)."""

import io
import json
import zipfile
from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
import pytest

from baclib.client.ncbi import (
    AssemblyLevel,
    AssemblyStatus,
    NcbiDatasetsClient,
    NcbiNuccoreClient,
    TaxonomyCheck,
)
from baclib.client.uniprot import UniProtClient, UniProtEntries, UniProtEntry
from baclib.interval import Intervals, Strand
from baclib.io.fasta import FastaReader
from baclib.seq.annotated import AnnotatedSeqs

type _StubFn = Callable[[Any, Mapping[Any, Any]], list[Any]]


def _b(vals: list[bytes]) -> np.ndarray[Any, np.dtype[np.bytes_]]:
    return np.array(vals, dtype="S")


def _zip_bytes(members: Mapping[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, payload in members.items():
            zf.writestr(name, payload)
    return buf.getvalue()


def _gb(acc: str, seq: str, *, include_origin: bool = True) -> bytes:
    body = f"ORIGIN\n        1 {seq}\n//\n" if include_origin else "//\n"
    return f"LOCUS       {acc:<11} {len(seq):>11} bp    DNA     linear   BCT 01-JAN-2025\n{body}".encode()


class TestNcbiClients:
    def test_ncbi_datasets_post_batching_and_validation(self, stub_client: _StubFn) -> None:
        assert AssemblyLevel.from_str("Complete Genome") == AssemblyLevel.COMPLETE_GENOME
        assert AssemblyLevel.COMPLETE_GENOME.to_api_str() == "complete_genome"

        ds = NcbiDatasetsClient(polite_delay=0.0, max_concurrency=2, user_agent="ncbi-ua/1", headers={"X-Team": "bio"})
        assert ds.user_agent == "ncbi-ua/1" and ds.headers["X-Team"] == "bio"
        with pytest.raises(TypeError):
            cast(Any, UniProtClient)("https://example.org")

        g1, g2, g_bad = "GCF_000005845.2", "GCF_000006945.2", "GCF_999999999.1"
        base, d = "/datasets/v2", "ncbi_dataset/data"
        gff1 = b"##gff-version 3\nc1\t.\tCDS\t1\t9\t.\t+\t0\tID=g1\n##FASTA\n>c1\nACGTACGTA\n"
        gff2 = b"##gff-version 3\nc2\t.\tCDS\t1\t6\t.\t-\t0\tID=g2\n"
        rep_g1 = {"accession": g1, "paired_accession": "GCA_000005845.2", "organism": {"tax_id": 511145}}
        rep_g2 = {
            "accession": g2,
            "assembly_info": {
                "assembly_status": "suppressed",
                "sequencing_tech": "Illumina HiSeq",
                "atypical": {"is_atypical": True, "warnings": ["many frameshifted proteins", "low gene count"]},
            },
            "assembly_stats": {"contig_n50": 125000},
            "checkm_info": {"completeness": 98.5, "contamination": 1.25},
            "average_nucleotide_identity": {"taxonomy_check_status": "Failed"},
        }

        def _report_cb(call: Any) -> dict[str, Any]:
            body = json.loads(call.body)
            if "accessions" in body:
                accs = set(body["accessions"])
                out = []
                if accs & {g1, "GCF_000005845", "GCA_000005845.2"}:
                    out.append(rep_g1)
                if g2 in accs:
                    out.append(rep_g2)
                return {"reports": out}
            filters = body.get("filters", {})
            if filters.get("assembly_source") == "refseq" and filters.get("exclude_atypical"):
                return {"reports": [rep_g2]}
            if body.get("page_token") == "p2":
                return {"reports": [rep_g2]}
            return {"reports": [rep_g1], "next_page_token": "p2"}

        def _download_cb(call: Any) -> Any:
            body = json.loads(call.body)
            accs = body["accessions"]
            ann = body["include_annotation_type"][0]
            if g_bad in accs:
                return _zip_bytes({f"{d}/{g1}/genomic.fna": b">c1\nACGT\n"}) if g1 in accs else 404
            if ann == "GENOME_FASTA":
                return _zip_bytes({f"{d}/{a}/genomic.fna": f">c_{i}\nACGT\n".encode() for i, a in enumerate(accs)})
            if ann == "PROT_FASTA":
                return _zip_bytes({f"{d}/{g1}/protein.faa": b">p1\nMKKT\n"})
            if ann == "GENOME_GFF":
                return _zip_bytes({f"{d}/{g1}/genomic.gff": gff1, f"{d}/{g2}/genomic.gff": gff2})
            return _zip_bytes({f"{d}/{g1}/genomic.gbff": _gb("c1", "acgt")})

        calls = stub_client(
            ds,
            {
                ("POST", f"{base}/genome/dataset_report", ""): _report_cb,
                ("POST", f"{base}/genome/download", ""): _download_cb,
            },
        )
        # Paired GCA + unversioned GCF + duplicate 1-to-1 scatter
        reps = ds.fetch_reports(_b([b"GCA_000005845.2", b"GCF_000005845", b"GCA_000005845.2"]))
        assert reps.accessions.tolist() == [g1.encode()] * 3
        assert reps[0].assembly_status == AssemblyStatus.UNKNOWN and reps[0].taxonomy_check == TaxonomyCheck.UNKNOWN
        assert np.isnan(reps[0].checkm_completeness) and not reps[0].is_atypical and reps[0].contig_n50 == 0

        # Multi-taxon POST search with pagination, limit, and QC filter decoding
        t_all = ds.search_by_taxon(np.array([511145, 99287], dtype=np.int32))
        assert t_all.accessions.tolist() == [g1.encode(), g2.encode()]
        assert len(ds.search_by_taxon(_b([b"511145"]), limit=1)) == 1
        assert len(ds.search_by_taxon(np.array([511145], dtype=np.int32), limit=0)) == 0
        qc = ds.search_by_taxon(
            np.array([511145], dtype=np.int32),
            source="refseq",
            exclude_atypical=True,
            assembly_levels=[AssemblyLevel.COMPLETE_GENOME],
        )[0]
        assert qc.assembly_status == AssemblyStatus.SUPPRESSED and qc.taxonomy_check == TaxonomyCheck.FAILED
        assert (qc.checkm_completeness, qc.checkm_contamination) == pytest.approx((98.5, 1.25))
        assert qc.is_atypical and qc.atypical_warnings == b"many frameshifted proteins; low gene count"
        assert qc.contig_n50 == 125000 and qc.sequencing_tech == b"Illumina HiSeq"
        assert any(json.loads(c.body).get("filters", {}).get("assembly_level") == ["complete_genome"] for c in calls)

        # Accepts both AssemblyReports and BytesArray; single-FFI parse across multi-accession ZIP
        assert len(ds.fetch_seqs(t_all)) == 2
        assert ds.fetch_seqs(_b([g1.encode()]), seq_type="protein").ids.tolist() == [b"p1"]
        assert len(ds.fetch_features(_b([g1.encode(), g2.encode()]))) == 2
        ann = ds.fetch_annotated_seqs(reps[:1])
        assert isinstance(ann, AnnotatedSeqs) and ann.seqs.ids.tolist() == [b"c1"]

        with pytest.raises(ValueError, match="source"):
            ds.search_by_taxon(np.array([511145], dtype=np.int32), source=cast(Any, "ena"))
        with pytest.raises(TypeError, match="taxon"):
            ds.search_by_taxon(cast(Any, 511145))
        with pytest.raises(KeyError, match=g_bad):
            ds.fetch_reports(_b([g1.encode(), g_bad.encode()]))
        with pytest.raises(ValueError, match="seq_type"):
            ds.fetch_seqs(_b([g1.encode()]), seq_type=cast(Any, "invalid"))
        with pytest.raises(KeyError, match=g_bad):
            ds.fetch_seqs(_b([g1.encode(), g_bad.encode()]))

    def test_nuccore_intervals_wgs_hydration_and_api_key_forwarding(self, stub_client: _StubFn) -> None:
        nc = NcbiNuccoreClient(api_key="test-ncbi-key", max_concurrency=3, polite_delay=0.0)
        a1, a2, a_bad = "AB811596.1", "NC_000913.3", "ZZ999999.1"
        a1b, a2b, a_bad_b = a1.encode(), a2.encode(), a_bad.encode()
        ep, key_q = "/entrez/eutils/efetch.fcgi", "api_key=test-ncbi-key&db=nuccore"
        calls = stub_client(
            nc,
            {
                (ep, f"{key_q}&id={a1},{a2}&retmode=text&rettype=fasta"): (
                    b">AB811596.1 rec1\nACGTACGT\n>NC_000913.3 rec2\nTTTTAAAA\n"
                ),
                (ep, f"{key_q}&id={a1},{a_bad}&retmode=text&rettype=fasta"): b">AB811596.1 rec1\nACGTACGT\n",
                (ep, f"{key_q}&id=AB811596&retmode=text&rettype=fasta"): b">AB811596.1 rec1\nACGT\n",
                (ep, f"{key_q}&id={a2}&retmode=text&rettype=fasta&seq_start=1&seq_stop=4&strand=2"): (
                    b">NC_000913.3:c4-1\nAAAA\n"
                ),
                (ep, f"{key_q}&id={a1}&retmode=text&rettype=fasta&seq_start=1&seq_stop=4&strand=1"): (
                    b">AB811596.1:1-4\nACGT\n"
                ),
                (ep, f"{key_q}&id={a1},{a2}&retmode=text&rettype=gbwithparts"): (
                    _gb("AB811596", "acgt", include_origin=False) + _gb("NC_000913", "ttaa")
                ),
                (ep, f"{key_q}&id={a1},{a_bad}&retmode=text&rettype=gbwithparts"): _gb("AB811596", "acgt"),
                (ep, f"{key_q}&id={a2}&retmode=text&rettype=gbwithparts&seq_start=1&seq_stop=4&strand=2"): (
                    _gb("NC_000913", "aaaa")
                ),
            },
        )
        # Unsliced duplicate 1-to-1 scatter
        seqs = nc.fetch_seqs(_b([a2b, a1b, a2b]))
        assert seqs.ids.tolist() == [a2b, a1b, a2b]

        # 0-based half-open Intervals slicing + reverse strand
        ivs = Intervals(
            starts=np.array([0, 0, 0], dtype=np.int32),
            ends=np.array([4, 4, 4], dtype=np.int32),
            strands=np.array([Strand.REVERSE, Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
        )
        sliced = nc.fetch_seqs(_b([a2b, a1b, a2b]), intervals=ivs)
        assert [sliced[i].seq.tobytes() for i in range(3)] == [b"AAAA", b"ACGT", b"AAAA"]

        # Batched gbwithparts with WGS empty-ORIGIN FASTA hydration + 1-to-1 scatter
        ann = nc.fetch_annotated_seqs(_b([a2b, a1b, a2b]))
        assert isinstance(ann, AnnotatedSeqs) and len(ann) == 3
        assert [ann.seqs[i].seq.tobytes() for i in range(3)] == [b"TTAA", b"ACGT", b"TTAA"]
        ann_sl = nc.fetch_annotated_seqs(_b([a2b]), intervals=ivs[:1])
        assert ann_sl.seqs[0].seq.tobytes() == b"AAAA"
        assert all("api_key=test-ncbi-key" in c.query for c in calls)

        with pytest.raises(ValueError, match="intervals"):
            nc.fetch_seqs(_b([a1b]), intervals=ivs)
        with pytest.raises(KeyError, match=a_bad):
            nc.fetch_seqs(_b([a1b, a_bad_b]))
        with pytest.raises(KeyError, match=a_bad):
            nc.fetch_annotated_seqs(_b([a1b, a_bad_b]))


class TestUniProtClient:
    def test_uniprot_search_fetch_streaming_and_batching(
        self,
        monkeypatch: pytest.MonkeyPatch,
        stub_client: _StubFn,
    ) -> None:
        up_b = UniProtEntries.from_list([UniProtEntry(b"P0A796", b"KPYK1_ECOLI", length=470, reviewed=True, seq=b"MK")])
        assert len(up_b) == 1 and up_b[0].accession == b"P0A796" and up_b[0].reviewed is True

        up = UniProtClient(polite_delay=0.0, max_concurrency=2)
        tsv_hdr = (
            b"Entry\tEntry Name\tReviewed\tProtein names\tGene Names\tOrganism\t"
            b"Organism (ID)\tLength\tFragment\tSequence\n"
        )
        tsv_one = tsv_hdr + b"P0A7V0\tRS2_ECOLI\treviewed\tProtein uS2\trpsB\tTaxon 83333\t83333\t5\t\tMATVS\n"
        fa_one = b">sp|P0A7V0|RS2_ECOLI Protein uS2\nMATVS\n"
        fields = UniProtClient.DEFAULT_TSV_FIELDS["uniprotkb"]

        calls = stub_client(
            up,
            {
                ("/uniprotkb/search", f"fields={fields}&format=tsv&query=(gene:rpsB) AND fragment:false&size=1"): (
                    tsv_one
                ),
                ("/uniprotkb/search", "format=fasta&query=(gene:rpsB) AND fragment:false&size=1"): fa_one,
                ("/uniprotkb/search", "compressed=true&format=fasta&query=accession:(P0A7V0)&size=500"): fa_one,
                (
                    "/uniprotkb/search",
                    f"compressed=true&fields={fields}&format=tsv&query=accession:(P0A7V0)&size=500",
                ): tsv_one,
                ("/uniprotkb/search", "compressed=true&format=fasta&query=accession:(P0A7V0 OR Q99999)&size=500"): (
                    fa_one
                ),
                (
                    "/uniprotkb/search",
                    f"compressed=true&fields={fields}&format=tsv&query=accession:(P0A7V0 OR Q99999)&size=500",
                ): tsv_one,
            },
        )
        assert up.search_entries("gene:rpsB", limit=1).accessions.tolist() == [b"P0A7V0"]
        assert up.search_seqs("gene:rpsB", limit=1).ids.tolist() == [b"sp|P0A7V0|RS2_ECOLI"]

        # Grouped fetch normalizes sp|ACC|NAME -> ACC and scatters duplicates 1-to-1
        entries = up.fetch_entries(_b([b"P0A7V0", b"P0A7V0"]))
        assert entries.accessions.tolist() == [b"P0A7V0", b"P0A7V0"]
        assert up.fetch_seqs(_b([b"P0A7V0", b"P0A7V0"])).ids.tolist() == [b"P0A7V0", b"P0A7V0"]

        # Passing UniProtEntries directly returns embedded sequences with zero HTTP calls
        n_before = len(calls)
        assert up.fetch_seqs(entries).ids.tolist() == [b"P0A7V0", b"P0A7V0"] and len(calls) == n_before

        with pytest.raises(KeyError, match="Q99999"):
            up.fetch_seqs(_b([b"P0A7V0", b"Q99999"]))
        with pytest.raises(KeyError, match="Q99999"):
            up.fetch_entries(_b([b"P0A7V0", b"Q99999"]))
        with pytest.raises(TypeError, match="BytesArray"):
            up.fetch_entries(cast(Any, "P0A7V0"))

        # limit > 500 switches both search_seqs and search_entries to /stream via stream_reader
        stream_calls: list[tuple[str, Mapping[str, str]]] = []
        tsv_505 = tsv_hdr + b"".join(
            f"P{i:05d}\tID_{i}\treviewed\tProt {i}\tg{i}\tTaxon 83333\t83333\t5\t\tMATVS\n".encode() for i in range(505)
        )
        fa_505 = b"".join(f">sp|P{i:05d}|ID_{i}\nMATVS\n".encode() for i in range(505))

        def _fake_stream(_method: str, endpoint: str, *, params: Mapping[str, str], **_kw: Any) -> io.BytesIO:
            stream_calls.append((endpoint, dict(params)))
            return io.BytesIO(fa_505 if params.get("format") == "fasta" else tsv_505)

        monkeypatch.setattr(up, "stream_reader", _fake_stream)
        with up.stream_seqs("gene:rpsB") as reader:
            assert isinstance(reader, FastaReader)
            assert [len(b) for b in reader.iter_batches(batch_size=250)] == [250, 250, 5]
        assert len(up.search_seqs("gene:rpsB", limit=501)) == 501
        assert stream_calls[-1][0] == "uniprotkb/stream" and "size" not in stream_calls[-1][1]
        assert len(up.search_entries("gene:rpsB", limit=501)) == 501

        # Default batch_size=200 partitions 205 unique accessions into 2 grouped chunks
        seen_q: list[str] = []

        async def _fake_aget_bytes(_ep: str, *, params: Mapping[str, str], **_kw: Any) -> bytes:
            q = params["query"]
            seen_q.append(q)
            accs = q.split(":(", 1)[1].rstrip(")").split(" OR ")
            rows = b"".join(
                f"{acc}\t{acc}_EC\treviewed\tProt\tg\tTaxon 83333\t83333\t5\t\tMATVS\n".encode() for acc in accs
            )
            return tsv_hdr + rows

        monkeypatch.setattr(up, "aget_bytes", _fake_aget_bytes)
        accs_205 = _b([f"P{i:05d}".encode() for i in range(205)])
        fetched_205 = up.fetch_entries(accs_205)
        assert len(seen_q) == 2 and len(fetched_205) == 205
        assert fetched_205[0].accession == b"P00000" and fetched_205[204].accession == b"P00204"
