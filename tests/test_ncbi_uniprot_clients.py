r"""Offline deterministic tests for NCBI (`NcbiDatasetsClient`, `NcbiNuccoreClient`) and UniProt (`UniProtClient`)."""

import io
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
    NuccoreQuery,
    TaxonomyCheck,
)
from baclib.client.uniprot import UniProtClient, UniProtEntries, UniProtEntry
from baclib.interval import Strand
from baclib.io.fasta import FastaReader
from baclib.seq.annotated import AnnotatedSeqs

type _StubFn = Callable[[Any, Mapping[Any, Any]], list[Any]]


def _zip_bytes(members: Mapping[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, payload in members.items():
            zf.writestr(name, payload)
    return buf.getvalue()


def _gb(acc: str, seq: str) -> bytes:
    return (
        f"LOCUS       {acc:<11} {len(seq):>11} bp    DNA     linear   BCT 01-JAN-2025\nORIGIN\n        1 {seq}\n//\n"
    ).encode()


class TestNcbiClients:
    def test_ncbi_datasets_batch_downloads_and_validation(self, stub_client: _StubFn) -> None:
        assert AssemblyLevel.from_str("Complete Genome") == AssemblyLevel.COMPLETE_GENOME
        assert AssemblyLevel.COMPLETE_GENOME.to_api_str() == "complete_genome"

        ds = NcbiDatasetsClient(polite_delay=0.0, max_concurrency=2, user_agent="ncbi-ua/1", headers={"X-Team": "bio"})
        assert ds.user_agent == "ncbi-ua/1" and ds.headers["X-Team"] == "bio"
        with pytest.raises(TypeError):
            cast(Any, UniProtClient)("https://example.org")
        g1, g2, g_bad = "GCF_000005845.2", "GCF_000006945.2", "GCF_999999999.1"
        base = "/datasets/v2"
        d = "ncbi_dataset/data"
        gff1 = b"##gff-version 3\nc1\t.\tCDS\t1\t9\t.\t+\t0\tID=g1\n##FASTA\n>c1\nACGTACGTA\n"
        gff2 = b"##gff-version 3\nc2\t.\tCDS\t1\t6\t.\t-\t0\tID=g2\n"
        qc_report = {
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

        stub_client(
            ds,
            {
                (f"{base}/genome/accession/GCF_000005845/dataset_report", "page_size=1"): {
                    "reports": [{"accession": g1, "organism": {"tax_id": 511145}}]
                },
                (f"{base}/genome/accession/{g1},{g_bad}/dataset_report", "page_size=2"): {
                    "reports": [{"accession": g1, "organism": {"tax_id": 511145}}]
                },
                (f"{base}/genome/taxon/511145/dataset_report", "page_size=1000"): {
                    "reports": [{"accession": g1}, {"accession": g2}],
                    "total_count": 2,
                },
                (
                    f"{base}/genome/taxon/511145/dataset_report",
                    "filters.assembly_source=refseq&filters.exclude_atypical=true&page_size=1000",
                ): {"reports": [qc_report]},
                (f"{base}/genome/accession/{g1},{g2}/download", "include_annotation_type=GENOME_FASTA"): _zip_bytes(
                    {f"{d}/{g1}/genomic.fna": b">c1\nACGT\n", f"{d}/{g2}/genomic.fna": b">c2\nTTAA\n"}
                ),
                (f"{base}/genome/accession/{g1}/download", "include_annotation_type=GENOME_FASTA"): _zip_bytes(
                    {"genomic.fna": b">c1\nACGT\n"}
                ),
                (f"{base}/genome/accession/{g1},{g_bad}/download", "include_annotation_type=GENOME_FASTA"): 404,
                (f"{base}/genome/accession/{g_bad}/download", "include_annotation_type=GENOME_FASTA"): 404,
                (f"{base}/genome/accession/{g1}/download", "include_annotation_type=PROT_FASTA"): _zip_bytes(
                    {f"{d}/{g1}/protein.faa": b">p1\nMKKT\n"}
                ),
                (f"{base}/genome/accession/{g1},{g2}/download", "include_annotation_type=GENOME_GFF"): _zip_bytes(
                    {f"{d}/{g1}/genomic.gff": gff1, f"{d}/{g2}/genomic.gff": gff2}
                ),
                (f"{base}/genome/accession/{g1}/download", "include_annotation_type=GENOME_GBFF"): _zip_bytes(
                    {f"{d}/{g1}/genomic.gbff": _gb("c1", "acgt")}
                ),
            },
        )
        assert ds.fetch_reports("GCF_000005845").accessions.tolist() == [g1.encode()]
        assert ds.fetch_reports([g1, g_bad], allow_missing=True).accessions.tolist() == [g1.encode()]
        assert len(ds.search_by_taxon(511145, limit=1)) == 1
        assert len(ds.search_by_taxon(511145, limit=0)) == 0
        g1_rep = ds.fetch_reports("GCF_000005845")[0]
        assert g1_rep.assembly_status == AssemblyStatus.UNKNOWN and g1_rep.taxonomy_check == TaxonomyCheck.UNKNOWN
        assert np.isnan(g1_rep.checkm_completeness) and not g1_rep.is_atypical and g1_rep.contig_n50 == 0
        qc = ds.search_by_taxon(511145, source="refseq", exclude_atypical=True)[0]
        assert qc.assembly_status == AssemblyStatus.SUPPRESSED and qc.taxonomy_check == TaxonomyCheck.FAILED
        assert (qc.checkm_completeness, qc.checkm_contamination) == pytest.approx((98.5, 1.25))
        assert qc.is_atypical and qc.atypical_warnings == b"many frameshifted proteins; low gene count"
        assert qc.contig_n50 == 125000 and qc.sequencing_tech == b"Illumina HiSeq"
        with pytest.raises(ValueError, match="source"):
            ds.search_by_taxon(511145, source=cast(Any, "ena"))
        assert ds.fetch_seqs(np.array([g1.encode(), g2.encode()], dtype="S")).ids.tolist() == [b"c1", b"c2"]
        assert ds.fetch_seqs(g1, seq_type="protein").ids.tolist() == [b"p1"]
        assert ds.fetch_seqs([g1, g_bad], allow_missing=True).ids.tolist() == [b"c1"]
        assert len(ds.fetch_features([g1, g2])) == 2
        ann = ds.fetch_annotated_seqs(g1)
        assert isinstance(ann, AnnotatedSeqs) and ann.seqs.ids.tolist() == [b"c1"]

        with pytest.raises(KeyError, match=g_bad):
            ds.fetch_reports([g1, g_bad])
        with pytest.raises(ValueError, match="seq_type"):
            ds.fetch_seqs(g1, seq_type=cast(Any, "invalid"))
        with pytest.raises(KeyError, match=g_bad):
            ds.fetch_seqs([g1, g_bad])

    def test_nuccore_query_reverse_canonical_spec_and_api_key_forwarding(self, stub_client: _StubFn) -> None:
        q_rev_unsliced = NuccoreQuery(accession="NC_000913.3", strand=Strand.REVERSE)
        assert q_rev_unsliced.canonical_spec == "NC_000913.3(-)"
        q_rev_c = NuccoreQuery.parse("NC_000913.3:c1000..2500")
        assert q_rev_c.strand == Strand.REVERSE and q_rev_c.canonical_spec == "NC_000913.3:1000-2500(-)"
        q_rev_desc = NuccoreQuery.parse("NC_000913.3:2500-1000")
        assert q_rev_desc.strand == Strand.REVERSE and q_rev_desc.canonical_spec == "NC_000913.3:1000-2500(-)"

        nc = NcbiNuccoreClient(api_key="test-ncbi-key", max_concurrency=3, polite_delay=0.0)
        a1, a2, a_bad = "AB811596.1", "NC_000913.3", "ZZ999999.1"
        a1b, a2b = a1.encode(), a2.encode()
        ep = "/entrez/eutils/efetch.fcgi"
        key_q = "api_key=test-ncbi-key&db=nuccore"
        calls = stub_client(
            nc,
            {
                (ep, f"{key_q}&id={a1},{a2}&retmode=text&rettype=fasta"): (
                    b">AB811596.1 rec1\nACGTACGT\n>NC_000913.3 rec2\nTTTTAAAA\n"
                ),
                (ep, f"{key_q}&id={a1},{a_bad}&retmode=text&rettype=fasta"): 404,
                (ep, f"{key_q}&id={a1}&retmode=text&rettype=fasta"): b">AB811596.1 rec1\nACGTACGT\n",
                (ep, f"{key_q}&id={a_bad}&retmode=text&rettype=fasta"): 404,
                (ep, f"{key_q}&id={a2}&retmode=text&rettype=fasta&seq_start=1&seq_stop=4&strand=2"): (
                    b">NC_000913.3:c4-1\nAAAA\n"
                ),
                (ep, f"{key_q}&id={a1}&retmode=text&rettype=gbwithparts"): _gb(a1, "acgt"),
                (ep, f"{key_q}&id={a2}&retmode=text&rettype=gbwithparts"): _gb(a2, "ttaa"),
                (ep, f"{key_q}&id={a_bad}&retmode=text&rettype=gbwithparts"): 404,
            },
        )
        assert nc.max_concurrency == 3
        assert nc.fetch_seqs(f"{a1}; {a2}").ids.tolist() == [a1b, a2b]
        assert nc.fetch_seqs([a1, a_bad], allow_missing=True).ids.tolist() == [a1b]

        rev_sliced = nc.fetch_seqs([NuccoreQuery.parse(f"{a2}:c1-4"), a1])
        assert rev_sliced.ids.tolist() == [f"{a2}:1-4(-)".encode(), a1b]

        ann = nc.fetch_annotated_seqs(np.array([a1b, a2b], dtype="S"))
        assert isinstance(ann, AnnotatedSeqs) and ann.seqs.ids.tolist() == [a1b, a2b]
        assert len(nc.fetch_annotated_seqs([a1, a_bad], allow_missing=True)) == 1
        assert all("api_key=test-ncbi-key" in c.query for c in calls)

        with pytest.raises(KeyError, match=a_bad):
            nc.fetch_seqs([a1, a_bad])
        with pytest.raises(KeyError, match=a_bad):
            nc.fetch_annotated_seqs([a1, a_bad])


class TestUniProtClient:
    def test_uniprot_search_fetch_streaming_over_500_and_map_batches(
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
        uid = [b"sp|P0A7V0|RS2_ECOLI"]
        fields = UniProtClient.DEFAULT_TSV_FIELDS["uniprotkb"]

        stub_client(
            up,
            {
                ("/uniprotkb/search", f"fields={fields}&format=tsv&query=(gene:rpsB) AND fragment:false&size=1"): (
                    tsv_one
                ),
                ("/uniprotkb/search", "format=fasta&query=(gene:rpsB) AND fragment:false&size=1"): fa_one,
                ("/uniprotkb/search", "format=fasta&query=accession:P0A7V0&size=1"): fa_one,
                ("/uniprotkb/search", f"fields={fields}&format=tsv&query=accession:P0A7V0&size=1"): tsv_one,
                ("/uniprotkb/search", "format=fasta&query=accession:P0A7V0 OR accession:Q99999&size=2"): fa_one,
                (
                    "/uniprotkb/search",
                    f"fields={fields}&format=tsv&query=accession:P0A7V0 OR accession:Q99999&size=2",
                ): tsv_one,
            },
        )
        assert up.search_entries("gene:rpsB", limit=1).accessions.tolist() == [b"P0A7V0"]
        assert up.search_seqs("gene:rpsB", limit=1).ids.tolist() == uid
        assert up.fetch_seqs("P0A7V0").ids.tolist() == uid
        assert up.fetch_entries("P0A7V0").accessions.tolist() == [b"P0A7V0"]
        assert len(up.fetch_seqs(["P0A7V0", "Q99999"], allow_missing=True)) == 1
        assert len(up.fetch_entries(["P0A7V0", "Q99999"], allow_missing=True)) == 1
        with pytest.raises(KeyError, match="Q99999"):
            up.fetch_seqs(["P0A7V0", "Q99999"])
        with pytest.raises(KeyError, match="Q99999"):
            up.fetch_entries(["P0A7V0", "Q99999"])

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
            assert reader.load(limit=1).ids.tolist() == [b"sp|P00000|ID_0"]
        with up.stream_seqs("gene:rpsB") as reader:
            assert [len(b) for b in reader.iter_batches(batch_size=250)] == [250, 250, 5]

        streamed_seqs = up.search_seqs("gene:rpsB", limit=501)
        assert len(streamed_seqs) == 501
        assert stream_calls[-1][0] == "uniprotkb/stream" and "size" not in stream_calls[-1][1]

        streamed_entries = up.search_entries("gene:rpsB", limit=501)
        assert len(streamed_entries) == 501
        assert stream_calls[-1][0] == "uniprotkb/stream" and "size" not in stream_calls[-1][1]

        # map_batches partitions >100 accessions across 100-item chunks preserving order
        accs_105 = [f"P{i:05d}" for i in range(105)]
        chunk_sizes = up.map_batches(accs_105, 100, len)
        assert chunk_sizes == [100, 5]

        seen_batch_queries: list[str] = []

        def _fake_batch_bytes(_ep: str, *, params: Mapping[str, str], **_kw: Any) -> bytes:
            q = params["query"]
            seen_batch_queries.append(q)
            accs = [tok.split(":", 1)[1] for tok in q.split(" OR ")]
            rows = b"".join(
                f"{acc}\t{acc}_EC\treviewed\tProt\tg\tTaxon 83333\t83333\t5\t\tMATVS\n".encode() for acc in accs
            )
            return tsv_hdr + rows

        monkeypatch.setattr(up, "get_bytes", _fake_batch_bytes)
        fetched_105 = up.fetch_entries(accs_105)
        assert len(seen_batch_queries) == 2 and len(fetched_105) == 105
        assert fetched_105[0].accession == b"P00000" and fetched_105[104].accession == b"P00104"
