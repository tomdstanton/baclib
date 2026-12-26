r"""Tests for two-level CSR `BaczWriter[Graphs]` / `BatchStore[Graphs]` and stateful streaming `BioIO` / `BaseReader` APIs."""

from pathlib import Path

import numpy as np

from baclib.client.prodoric import RegulonEdge, Regulons
from baclib.graph.matching import SparseFAQ
from baclib.graph.models import Graphs
from baclib.graph.pathway import MetaboliteNode, Pathways, ReactionCatalog, ReactionEdge
from baclib.graph.walks import Walks
from baclib.interval import Intervals
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczWriter
from baclib.io.bed import BedReader
from baclib.io.fasta import FastaReader
from baclib.io.fastq import FastqReader
from baclib.io.genbank import GenBankReader
from baclib.io.gff import GffReader
from baclib.io.newick import NewickReader
from baclib.io.store import BatchStore
from baclib.io.zstd import SeekableZstdFile
from baclib.phylo.models import PhyloTrees
from baclib.seq.align.cigar import Cigars
from baclib.seq.assembly import Assemblies
from baclib.seq.gene import GeneFinder
from baclib.seq.genome import Genomes
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.orf import Orfs
from baclib.seq.reads import Reads
from baclib.types import Types


def _make_sample_genomes(n: int, *, with_features: bool = False) -> Genomes:
    parts: list[Genomes] = []
    for i in range(n):
        k = (i % 4) + 2
        starts = np.arange(k, dtype=np.int32) * 400 + 50
        ends = starts + 300
        strands = np.where((np.arange(k) + i) % 2 == 0, 1, -1).astype(np.int8)
        ivs = Intervals(starts=starts, ends=ends, strands=strands)
        seqs = Seqs.from_parts(
            [f"g{i}_{j}".encode() for j in range(k)], [b"ATG" + b"GCT" * (98 + j) + b"TAA" for j in range(k)]
        )
        orfs = Orfs(intervals=ivs, seqs=seqs)
        if with_features:
            feats = Features.from_list(
                [
                    Feature(FeatureKey.CDS, ivs[j], Qualifiers.from_mapping({b"ID": f"f{i}_{j}".encode()}))
                    for j in range(k)
                ]
            )
            g = Genomes.from_features(
                feats,
                names=[f"p_{i:02d}".encode()],
                ids=[10 + j for j in range(k)],
                contig_lengths=[k * 400 + 200],
                circular=True,
            )
        else:
            g = orfs.to_genomes(
                names=[f"p_{i:02d}".encode()],
                ids=[10 + j for j in range(k)],
                contig_lengths=[k * 400 + 200],
                circular=(i % 2 == 0),
                per_contig=True,
            )
        parts.append(g)
    return Genomes.concat(parts)


def test_batch_writer_and_store_graphs_and_genomes(tmp_path: Path) -> None:
    empty_g = Graphs(
        Types.EMPTY_U32, np.zeros(2, dtype=np.uint32), Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.EMPTY_U32
    )
    iso_g = Graphs.from_coo(3, [], [], node_types=[1, 2, 3])
    rand_g = Graphs.random(8, n_nodes=(3, 7), p=0.4, directed=True, rng=11)
    all_g = Graphs.concat([empty_g, iso_g, rand_g])

    g_path = tmp_path / "graphs.bacz"
    with BaczWriter(g_path, Graphs, row_group_size=3, frame_size=1024) as bw:
        bw.write(all_g[:4])
        bw.write(all_g[4:])  # lazy slice with non-zero node_offsets[0]
        bw.write(Graphs.empty())

    assert Graphs.load(g_path) == all_g
    with BatchStore.open(g_path, Graphs) as store:
        assert store.n_row_groups == 4
        assert len(store) == len(all_g)
        assert store[0] == all_g[0]
        assert store[1] == all_g[1]
        assert store[2:9] == all_g[2:9]
        assert store[1:10:3] == all_g[1:10:3]
        fancy = [8, 0, 8, 1, -1, 4]
        assert store[fancy] == all_g[fancy]
        np.testing.assert_array_equal(store.read_column("node_offsets"), all_g.node_offsets.astype(np.int64))
        np.testing.assert_array_equal(store.read_column("edge_targets"), all_g.active_edge_targets)
        assert Graphs.concat(store.iter_batches(3)) == all_g

    # Genomes with empty features (Orfs.to_genomes) AND populated features + keyed lookup + Genomes.save()
    g_orf = _make_sample_genomes(9, with_features=False)
    g_feat = _make_sample_genomes(6, with_features=True)
    orf_path = tmp_path / "genomes_orf.bacz"
    with BaczWriter(orf_path, Genomes, row_group_size=4, frame_size=1024) as bw:
        bw.write(g_orf[:3])
        bw.write(g_orf[3:7])
        bw.write(g_orf[7:])
    with BatchStore.open(orf_path, Genomes) as gs:
        assert gs.n_row_groups == 3
        assert len(gs) == 9
        assert b"p_04" in gs and b"missing" not in gs
        assert gs[b"p_04"] == g_orf[4]
        assert gs[[b"p_07", b"p_01", b"p_07"]] == g_orf[[7, 1, 7]]
        assert gs[2:8] == g_orf[2:8]
        assert gs[[8, 1, 8, 0]] == g_orf[[8, 1, 8, 0]]
        mask = g_orf.circular
        assert gs[mask] == g_orf[mask]
        np.testing.assert_array_equal(gs.read_column("names"), g_orf.names)
        np.testing.assert_array_equal(gs.read_column("node_offsets"), g_orf.node_offsets.astype(np.int64))
        np.testing.assert_array_equal(gs.read_column("edge_targets"), g_orf.active_edge_targets)
        assert gs.to_batch() == g_orf

    # Genomes.save() emits seekable MODE_BATCH directly openable by BatchStore.open()
    save_path = tmp_path / "genomes_feat.bacz"
    g_feat.save(save_path)
    with BatchStore.open(save_path, Genomes) as fs:
        assert fs[b"p_03"] == g_feat[3]
        assert fs[[5, 0, 2]] == g_feat[[5, 0, 2]]
        assert fs.to_batch() == g_feat


def test_batch_store_all_graph_subclasses(tmp_path: Path) -> None:
    # 1. Assemblies (contigs + edge_cigars + paths/path_offsets + Arrow round-trip)
    a1 = Assemblies.from_parts(
        Seqs.from_parts([b"c1", b"c2"], [b"ACGT" * 8, b"TGCA" * 6]),
        sources=np.array([0], dtype=np.int32),
        targets=np.array([1], dtype=np.int32),
        cigars=Cigars.from_exact_matches(np.array([10], dtype=np.int32)),
        paths=Walks(
            ids=np.array([b"path1"], dtype="|S8"),
            nodes=np.array([0, 1], dtype=np.int32),
            strands=np.array([1, 1], dtype=np.int8),
            offsets=np.array([0], dtype=np.int32),
            lengths=np.array([2], dtype=np.int32),
        ),
    )
    a2 = Assemblies.from_parts(Seqs.from_parts([b"c3"], [b"GGCC" * 5]))
    asm = Assemblies.concat([a1, a2, a1])
    assert Assemblies.from_arrow(asm) == asm
    with BatchStore.from_batch(tmp_path / "asm.bacz", asm, row_group_size=2, frame_size=1024) as a_st:
        assert a_st[0] == asm[0]
        assert a_st[1] == asm[1]
        assert a_st[[2, 1, 0, 2]] == asm[[2, 1, 0, 2]]
        assert a_st.to_batch() == asm

    # 2. Pathways (2D coords_2d + shared compound_codes & ReactionCatalog)
    rxns = ReactionCatalog(
        reaction_codes=np.array([b"R00001"], dtype="|S8"),
        catalyst_codes=np.array([b"K00001"], dtype="|S8"),
        reaction_complex_indptr=np.array([0, 1], dtype=np.uint32),
        complex_subunit_indptr=np.array([0, 1], dtype=np.uint32),
        subunit_ids=np.array([0], dtype=np.uint32),
    )
    pws = Pathways(
        node_types=np.array([MetaboliteNode.MOL_ID.encode(0), MetaboliteNode.MOL_ID.encode(1)], dtype=np.uint32),
        node_offsets=np.array([0, 2, 2], dtype=np.uint32),
        edge_indptr=np.array([0, 1, 1], dtype=np.uint32),
        edge_targets=np.array([1], dtype=np.uint32),
        edge_types=np.array([ReactionEdge.DIRECTED.encode(1)], dtype=np.uint32),
        coords_2d=np.array([[1.0, 2.0], [3.5, 4.5]], dtype=np.float32),
        codes=np.array([b"map00010", b"map00020"], dtype="|S8"),
        names=np.array([b"Glycolysis", b"TCA"], dtype="|S12"),
        compound_codes=np.array([b"C00031", b"C00022"], dtype="|S8"),
        reactions=rxns,
    )
    with BatchStore.from_batch(tmp_path / "pws.bacz", pws, row_group_size=1, frame_size=1024) as p_st:
        assert p_st[b"map00010"] == pws[0]
        assert p_st[[1, 0]] == pws[[1, 0]]
        assert p_st.to_batch() == pws

    # 3. PhyloTrees, Regulons (node-level |S columns), and QuotientGraphs
    trees = NewickReader.parse_bytes(b"(A:0.1,B:0.2);\n((C:0.3,D:0.4):0.5,E:0.6);\n(X:0.2,Y:0.3);\n")
    with BatchStore.from_batch(tmp_path / "trees.bacz", trees, row_group_size=2, frame_size=1024) as t_st:
        assert t_st[[2, 0, 1]] == trees[[2, 0, 1]]
        assert t_st.to_batch() == trees

    regs = Regulons(
        node_types=np.array([1, 2, 3], dtype=np.uint32),
        node_offsets=np.array([0, 2, 3], dtype=np.uint32),
        edge_indptr=np.array([0, 1, 1, 1], dtype=np.uint32),
        edge_targets=np.array([1], dtype=np.uint32),
        edge_types=np.array([RegulonEdge.DIRECTED.encode(1)], dtype=np.uint32),
        network_ids=np.array([b"net_a", b"net_b"], dtype="|S8"),
        locus_tags=np.array([b"b0001", b"b0002", b"b0003"], dtype="|S8"),
        gene_names=np.array([b"dnaA", b"dnaN", b"recF"], dtype="|S8"),
        matrix_ids=np.array([b"MX001", b"MX002", b"MX003"], dtype="|S8"),
    )
    with BatchStore.from_batch(tmp_path / "regs.bacz", regs, row_group_size=1, frame_size=1024) as r_st:
        assert r_st[b"net_b"] == regs[1]
        assert r_st[[1, 0, 1]] == regs[[1, 0, 1]]
        assert r_st.to_batch() == regs

    q_graphs = Graphs.random(4, n_nodes=5, p=0.4, rng=7).quotient()
    with BatchStore.from_batch(tmp_path / "quot.bacz", q_graphs) as q_st:
        assert q_st.to_batch() == q_graphs


def test_end_to_end_streaming_fasta_to_genomes_store_and_faq(tmp_path: Path) -> None:
    rng = np.random.default_rng(31)
    bases = np.frombuffer(b"ACGT", dtype=np.uint8)
    # Build 10 synthetic plasmids with real ORF-like codon stretches (start ATG ... stop TAA).
    ids = [f"plasmid_{i:02d}".encode() for i in range(10)]
    codons = [b"GCT", b"GCC", b"CTG", b"AAA", b"GAT", b"GAA", b"TTT", b"GGC"]
    body = b"".join(codons[int(c)] for c in rng.integers(0, len(codons), size=200))
    orf_seq = b"ATG" + body + b"TAA"
    seqs_list = [
        bases[rng.integers(0, 4, size=120)].tobytes()
        + orf_seq
        + bases[rng.integers(0, 4, size=120)].tobytes()
        + orf_seq
        for _ in range(10)
    ]
    plasmids = Seqs.from_parts(ids, seqs_list)
    fna_zst = tmp_path / "plasmids.fna.zst"
    BioIO.write(fna_zst, plasmids)

    # Verify BioIO.open_stream preserves indexed SeekableZstdFile mode (not single-threaded fallback).
    with BioIO.open_stream(fna_zst) as st:
        assert isinstance(st._raw, SeekableZstdFile)
        assert st._raw.is_seekable_zstd

    store_path = tmp_path / "plasmids.bacz"
    finder = GeneFinder(meta=True)
    with BaczWriter(store_path, Genomes, row_group_size=4, frame_size=1024) as writer:
        for batch in BioIO.iter_batches(fna_zst, Seqs, batch_size=3):
            genomes = finder(batch, circular=True).to_genomes(batch, circular=True, per_contig=True)
            writer.write(genomes)

    with BatchStore.open(store_path, Genomes) as store:
        assert len(store) == 10
        assert store.n_row_groups == 3
        sub = store[[b"plasmid_02", b"plasmid_08"]]
        assert len(sub) == 2
        res = SparseFAQ(node_weight=1.0, edge_weight=1.0).match_pairs(sub, node_mask=0)
        assert len(res) == 1


def test_stateful_streaming_readers_load_limit_iter_batches_and_bom(tmp_path: Path) -> None:
    # 1. FASTA: leading spaces + UTF-8 BOM, small chunk_size, repeated load(limit=3), and BytesIO from_bytes
    seqs = Seqs.from_parts([f"s{i:02d}".encode() for i in range(11)], [b"ACGT" * (5 + i) for i in range(11)])
    fa_raw = b"\xef\xbb\xbf   " + BioIO.to_bytes(seqs, fmt="fasta")
    fa_path = tmp_path / "bom_spaces.fna"
    fa_path.write_bytes(fa_raw)

    assert FastaReader.parse_bytes(fa_raw) == seqs
    with FastaReader.from_file(fa_path, chunk_size=64) as rdr:
        chunks: list[Seqs] = []
        while len(b := rdr.load(limit=3)) > 0:
            chunks.append(b)
        assert Seqs.concat(chunks) == seqs
    with FastaReader.from_bytes(fa_raw, chunk_size=64) as rdr:
        assert Seqs.concat(rdr.iter_batches(batch_size=4)) == seqs
    assert Seqs.concat(BioIO.iter_batches(fa_raw, Seqs, batch_size=3)) == seqs

    # 2. FASTQ: repeated load(limit=3) and iter_batches on small chunk_size file and from_bytes
    reads = Reads.from_parts(
        [f"r{i:02d}".encode() for i in range(11)],
        [b"ACGTTGCA" * (3 + (i % 4)) for i in range(11)],
        [b"I" * (8 * (3 + (i % 4))) for i in range(11)],
        phred_offset=33,
    )
    fq_raw = BioIO.to_bytes(reads, fmt="fastq")
    fq_path = tmp_path / "reads.fq"
    fq_path.write_bytes(fq_raw)
    with FastqReader.from_file(fq_path, chunk_size=96) as rdr:
        fq_chunks: list[Reads] = []
        while len(b := rdr.load(limit=3)) > 0:
            fq_chunks.append(b)
        assert Reads.concat(fq_chunks) == reads
    with FastqReader.from_bytes(fq_raw, chunk_size=96) as rdr:
        assert Reads.concat(rdr.iter_batches(batch_size=4)) == reads

    # 3. GFF features, BED, GenBank, and Newick repeated load(limit=...) on from_bytes (BytesIO)
    gff_raw = b"##gff-version 3\n" + b"".join(
        f"c1\tsrc\tCDS\t{1 + i * 100}\t{90 + i * 100}\t.\t+\t0\tID=g{i}\n".encode() for i in range(8)
    )
    with GffReader.from_bytes(gff_raw, chunk_size=64) as rdr:
        f_parts: list[Features] = []
        while len(fb := rdr.load_features(limit=3)) > 0:
            f_parts.append(fb)
        assert Features.concat(f_parts) == GffReader.parse_features(gff_raw)
    assert Features.concat(BioIO.iter_batches(gff_raw, Features, batch_size=3)) == GffReader.parse_features(gff_raw)

    bed_raw = b"".join(f"c1\t{i * 50}\t{i * 50 + 40}\tfeat_{i}\t0\t+\n".encode() for i in range(7))
    with BedReader.from_bytes(bed_raw, chunk_size=48) as rdr:
        b_parts: list[Features] = []
        while len(bb := rdr.load(limit=3)) > 0:
            b_parts.append(bb)
        assert Features.concat(b_parts) == BedReader.parse_bytes(bed_raw)

    gbk_rec = (
        b"LOCUS       seq_%d                 12 bp    DNA     linear   BCT 01-JAN-2026\n"
        b"FEATURES             Location/Qualifiers\n"
        b"     CDS             1..12\n"
        b'                     /locus_tag="g_%d"\n'
        b"ORIGIN\n        1 atggctgcttaa\n//\n"
    )
    gbk_raw = b"".join(gbk_rec % (i, i) for i in range(5))
    with GenBankReader.from_bytes(gbk_raw, chunk_size=96) as rdr:
        gb_parts = []
        while len(gb := rdr.load(limit=2)) > 0:
            gb_parts.append(gb)
        assert sum(len(x) for x in gb_parts) == 5

    nwk_raw = b"".join(f"(A{i}:0.1,B{i}:0.2);\n".encode() for i in range(5))
    with NewickReader.from_bytes(nwk_raw) as rdr:
        nw_parts = []
        while len(nb := rdr.load(limit=2)) > 0:
            nw_parts.append(nb)
        assert PhyloTrees.concat(nw_parts) == NewickReader.parse_bytes(nwk_raw)
