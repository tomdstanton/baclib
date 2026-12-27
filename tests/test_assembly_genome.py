r"""Tests for `Assemblies`, CSR graph primitives, `Genomes` schema/roundtrips, and cross-contig projection."""

from pathlib import Path

import numpy as np
import pytest

from baclib.graph.models import Edge, Graphs
from baclib.interval import Interval, Intervals, Strand
from baclib.io.auto import BioIO
from baclib.io.gfa import GfaReader, GfaWriter
from baclib.seq.alphabet import Alphabet
from baclib.seq.annotated import AnnotatedSeq, AnnotatedSeqs
from baclib.seq.assembly import Assemblies, Assembly, ContigEdge, ContigNode
from baclib.seq.gene import GeneFinder, Genes
from baclib.seq.genome import GeneEdge, Genomes, IntergenicOrientation
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.orf import OrfFinder, Orfs

_CODONS = np.frombuffer(b"GCTGCCCTGATCGTTGACGATGAAAAAAAGTTCTACAACACCGGCCGTTCCCAGCCGGTG", dtype="S3")
_IG = np.frombuffer(b"AAATTTCCGG", dtype=np.uint8)


def _feat(s: int, e: int, label: bytes, st: Strand = Strand.FORWARD, key: FeatureKey = FeatureKey.CDS) -> Feature:
    return Feature(key, Interval(s, e, st), Qualifiers.from_mapping({b"ID": label}))


def _mini_plasmid(n_operons: int = 2, *, seed: int = 3) -> bytes:
    rng, comp = np.random.default_rng(seed), Alphabet.DNA.complement_lut
    parts = [_IG[rng.integers(0, 10, size=60)].tobytes()]
    for i in range(n_operons):
        cf, cr = _CODONS[rng.integers(0, 20, size=240)].tobytes(), _CODONS[rng.integers(0, 20, size=210)].tobytes()
        fwd = b"TTTTAAGGAGGTAAAAAA" + (b"ATG", b"GTG", b"TTG")[i % 3] + cf + b"TAA"
        rev = comp[np.frombuffer(b"TTTTAAGGAGGTAAAAAAATG" + cr + b"TGA", dtype=np.uint8)[::-1]].tobytes()
        parts += [fwd, _IG[rng.integers(0, 10, size=57)].tobytes(), rev, _IG[rng.integers(0, 10, size=63)].tobytes()]
    return b"".join(parts)


def test_assemblies_gfa_bioio_filter_edges_gc_and_arrow_roundtrip() -> None:
    gfa_raw = (
        b"H\tVN:Z:1.0\n"
        b"S\tc1\t" + b"A" * 120 + b"\tdp:f:18.0\n"
        b"S\tc2\t" + b"C" * 100 + b"\tdp:f:19.0\n"
        b"L\tc1\t+\tc2\t-\t25M\nP\tscaf_1\tc1+,c2-\t*\n"
    )
    assemblies = BioIO.read_assemblies(gfa_raw)
    assert len(assemblies) == 1
    asm: Assembly = assemblies[0]
    assert len(asm.contigs) == 2 and asm.contigs.ids.tolist() == [b"c1", b"c2"]
    assert asm.contig_lengths.tolist() == [120, 100] and len(asm.paths) == 1 and asm.paths[0].id == b"scaf_1"
    assert int(ContigNode.COVERAGE.extract(int(asm.node_types[0]))) == 18
    assert any(
        not bool(ContigEdge.SRC_REV.extract(et)) and bool(ContigEdge.TGT_REV.extract(et))
        for et in assemblies.active_edge_types.tolist()
    )
    assert GfaReader.parse_bytes(GfaWriter.to_bytes(assemblies)).contigs == assemblies.contigs
    assert Assemblies.from_arrow(assemblies).contigs == assemblies.contigs

    fna_raw = b">u1\nACGTACGTACGT\n>u2\nTTTTGGGGCCCC\n"
    fna_asm = BioIO.read_assemblies(fna_raw)
    assert len(fna_asm) == 1 and len(fna_asm[0].contigs) == 2
    fna_split = BioIO.read_assemblies(fna_raw, per_record=True)
    assert len(fna_split) == 2 and len(fna_split[1].contigs) == 1

    circ_asm = Assemblies.from_seqs(Seqs.from_parts([b"plasmid"], [b"ATG" + b"GCT" * 30 + b"TAA"]), circular=True)
    assert circ_asm.is_circular_nodes.tolist() == [True]

    # gc_contents + filter_edges pruning chimeric link & updating branch status
    gfa_gc = (
        b"H\tVN:Z:1.0\n"
        b"S\tc0\t" + b"GCGC" * 25 + b"\tdp:f:50.0\n"
        b"S\tc1\t" + b"GCAT" * 25 + b"\tdp:f:48.0\n"
        b"S\tc2\t" + b"ATAT" * 25 + b"\tdp:f:5.0\n"
        b"L\tc0\t+\tc1\t+\t20M\nL\tc0\t+\tc2\t+\t15M\n"
    )
    asm_gc = GfaReader.parse_bytes(gfa_gc)
    np.testing.assert_allclose(asm_gc.gc_contents, np.array([1.0, 0.5, 0.0], dtype=np.float32))
    assert ContigNode(int(asm_gc.active_node_types[0])).is_branch is True and len(asm_gc.edge_cigars) == 4
    pruned = asm_gc.filter_edges((asm_gc.edge_sources != 2) & (asm_gc.active_edge_targets != 2))
    assert pruned.total_nnz == 2 and len(pruned.edge_cigars) == 2
    assert pruned.edge_cigars.query_lengths.tolist() == [20, 20]
    assert ContigNode(int(pruned.active_node_types[0])).is_branch is False


def test_direct_overlap_and_negative_gap_projection() -> None:
    # c0 (200 bp) --55M--> c1 (200 bp): m_A=20, m_B=45 => gap=+10 (frame_delta=1)
    gfa = b"H\tVN:Z:1.0\nS\tc0\t" + b"A" * 200 + b"\nS\tc1\t" + b"G" * 200 + b"\nL\tc0\t+\tc1\t+\t55M\n"
    asm = GfaReader.parse_bytes(gfa)
    genomes = asm.to_genomes(Features.from_list([_feat(20, 180, b"iucA"), _feat(45, 190, b"iucB")]), [0, 1])
    g = genomes[0]
    assert g.num_nodes == 2 and int(genomes.edge_lengths[0]) == 1 and g.nnz == 2 and g.contig_indices.tolist() == [0, 1]

    sense_batch = genomes.sense_edges()
    assert sense_batch[0].nnz == 1 and sense_batch[0].edge_targets.tolist() == [1]
    assert sense_batch.edge_gaps.tolist() == [10] and sense_batch.edge_frame_deltas.tolist() == [1]
    assert sense_batch.is_cross_contig_edges.tolist() == [True]

    # -4 bp stop-start overlap straddling 55M unitig overlap (m_A=20, m_B=31 => 20 + 31 - 55 = -4)
    ov_batch = asm.to_genomes(
        Features.from_list([_feat(20, 180, b"iucA"), _feat(31, 190, b"iucB")]), [0, 1]
    ).sense_edges()
    assert ov_batch.edge_gaps.tolist() == [-4] and ov_batch.edge_frame_deltas.tolist() == [(-4) % 3]
    assert GeneEdge(0, 1, gap=-4).is_overlap is True


def test_inverted_contig_projection_and_sense_walk() -> None:
    # c0+ -> c1- (20M): 5'->3' sense walk is Fur_box -> iucA -> iucB -> iucC (gap across break = 20 + 30 - 20 = 30)
    gfa = b"H\tVN:Z:1.0\nS\tc0\t" + b"A" * 300 + b"\nS\tc1\t" + b"T" * 400 + b"\nL\tc0\t+\tc1\t-\t20M\n"
    asm = GfaReader.parse_bytes(gfa)
    feats = Features.from_list(
        [
            _feat(195, 370, b"iucB", Strand.REVERSE),
            _feat(80, 280, b"iucA"),
            _feat(20, 180, b"iucC", Strand.REVERSE),
            _feat(40, 59, b"Fur_box", key=FeatureKey.REGULATORY),
        ]
    )
    genomes = asm.to_genomes(feats, [1, 0, 1, 0])
    g = genomes[0]
    assert [bytes(g.features[i].qualifiers[0].value) for i in range(4)] == [b"Fur_box", b"iucA", b"iucC", b"iucB"]
    assert all(o == int(IntergenicOrientation.CODIRECTIONAL) for o in genomes.edge_orientations.tolist())

    sense_batch = genomes.sense_edges()
    sense = sense_batch[0]
    sense_pairs = {
        (u, int(sense.edge_targets[k])): int(sense_batch.edge_gaps[k])
        for u in range(4)
        for k in range(int(sense.edge_indptr[u]), int(sense.edge_indptr[u + 1]))
    }
    assert sense_pairs == {(0, 1): 21, (1, 3): 30, (3, 2): 15}

    n_comp_joined, comp_joined = genomes.connected_components()
    assert n_comp_joined.tolist() == [1] and len(set(comp_joined.tolist())) == 1
    assert genomes.intra_contig_edges().connected_components()[0].tolist() == [2]


def test_zero_feature_repeat_bridge_contraction_and_nested_envelope() -> None:
    # c0 (300) --55M--> r_empty (120, 0 features) --55M--> c2 (300): gap = 20 + (120 - 55) + 30 - 55 = 60
    gfa = (
        b"H\tVN:Z:1.0\nS\tc0\t" + b"A" * 300 + b"\nS\tr_empty\t" + b"C" * 120 + b"\nS\tc2\t" + b"G" * 300 + b"\n"
        b"L\tc0\t+\tr_empty\t+\t55M\nL\tr_empty\t+\tc2\t+\t55M\n"
    )
    asm = GfaReader.parse_bytes(gfa)
    feats = Features.from_list(
        [_feat(20, 280, b"g0"), _feat(100, 119, b"m_in", Strand.REVERSE, FeatureKey.REGULATORY), _feat(30, 250, b"g1")]
    )
    genomes = asm.to_genomes(feats, [0, 0, 2], max_bridge_bp=500)
    assert genomes[0].num_nodes == 3

    sense_batch = genomes.sense_edges()
    s0, e0 = int(sense_batch[0].edge_indptr[0]), int(sense_batch[0].edge_indptr[1])
    assert sense_batch[0].edge_targets[s0:e0].tolist() == [2] and sense_batch.edge_gaps[s0:e0].tolist() == [60]
    assert not np.any(asm.to_genomes(feats, [0, 0, 2], max_bridge_bp=40).is_cross_contig_edges)

    assert Genomes.from_arrow(genomes) == genomes
    stamped = genomes.with_ids([10, 20, 30])
    assert stamped.ids.tolist() == [10, 20, 30] and len(stamped.features) == 3
    q = stamped.quotient()
    assert len(q) == 1 and q.total_nodes == 3


def test_graphs_add_edges_and_genomes_split_bridging() -> None:
    g = Graphs.from_coo(3, [0], [1], [Edge.WEIGHT.encode(2) | Edge.DIRECTED.encode(1)])
    g2 = g.add_edges([1], [2], [Edge.WEIGHT.encode(5)], expand_undirected=True)
    pairs = list(zip(g2.edge_sources.tolist(), g2.active_edge_targets.tolist(), strict=True))
    assert g2.total_nnz == 3 and (1, 2) in pairs and (2, 1) in pairs

    # Unlinked 2-contig split ORF bridged via Genomes.add_edges + Genomes.with_split_nodes
    feats = Features.from_list([_feat(50, 200, b"pvd_a"), _feat(0, 180, b"pvd_b")])
    gen = Genomes.from_features(feats, key=None, contig_indices=[0, 1], contig_lengths=[200, 200])
    assert gen.total_nnz == 0
    e_fwd = GeneEdge(0, 1, orientation=IntergenicOrientation.CODIRECTIONAL, gap=0, is_cross_contig=True).edge_type
    e_rev = GeneEdge(1, 0, src_3p=False, tgt_3p=True, gap=0, is_cross_contig=True).edge_type
    bridged = gen.add_edges([0, 1], [1, 0], [e_fwd, e_rev]).with_split_nodes([0, 1])
    assert bridged.is_split.tolist() == [True, True] and bridged.is_cross_contig_edges.tolist() == [True, True]
    assert bridged.connected_components()[0].tolist() == [1]


def test_orfs_to_genomes_schema_zero_orf_translate_and_roundtrips(tmp_path: Path) -> None:
    p1, p2, p3 = _mini_plasmid(2, seed=3), b"ACGTACGTACGT", _mini_plasmid(2, seed=5)
    contigs = Seqs.from_parts([b"plasmid_1", b"plasmid_empty", b"plasmid_3"], [p1, p2, p3])
    circ = [True, True, False]
    genes = GeneFinder(meta=True)(contigs, circular=circ)
    g = genes.to_genomes(contigs, circular=circ, per_contig=True)

    assert len(g) == 3 and len(g.features) == 0 and g.total_nodes == len(genes)
    assert len(g.intervals) == g.total_nodes and len(g.seqs) == g.total_nodes
    assert list(g.names) == [b"plasmid_1", b"plasmid_empty", b"plasmid_3"]
    assert list(g.lengths_bp) == [len(p1), len(p2), len(p3)] and list(g.circular) == circ
    assert g[0].name == b"plasmid_1" and g[0].length_bp == len(p1) and g[0].is_circular is True
    assert g[1].num_nodes == 0 and g[1].name == b"plasmid_empty" and g[1].length_bp == len(p2) and g[1].is_circular
    assert not g[2].is_circular and len(g[2].intervals) == g[2].num_nodes and len(g[2].seqs) == g[2].num_nodes

    g_zero = Genes.empty().to_genomes(contigs, circular=circ, per_contig=True)
    assert len(g_zero) == 3 and g_zero.total_nodes == 0 and list(g_zero.names) == list(g.names)
    assert list(g_zero.lengths_bp) == list(g.lengths_bp) and list(g_zero.circular) == circ

    # Genomes.translate matches Genes.translate (including GTG/TTG -> M)
    g_prots, ref_prots = g.translate(), genes.translate()
    ref_map = {genes[i].seq.seq.tobytes(): ref_prots[i].seq.tobytes() for i in range(len(genes))}
    assert len(g_prots) == g.total_nodes
    assert all(g_prots[i].seq.tobytes() == ref_map[g.seqs[i].seq.tobytes()] for i in range(len(g_prots)))

    g_id = g.with_ids(np.arange(1, g.total_nodes + 1, dtype=np.uint32))
    assert g_id.intervals == g.intervals and g_id.seqs == g.seqs and np.array_equal(g_id.names, g.names)
    assert np.array_equal(g_id.lengths_bp, g.lengths_bp) and np.array_equal(g_id.circular, g.circular)

    keep = np.zeros(g.total_nodes, dtype=np.bool_)
    keep[::2] = True
    sub = g_id.subgraph(keep)
    assert len(sub.intervals) == sub.total_nodes and len(sub.seqs) == sub.total_nodes
    assert np.array_equal(sub.names, g_id.names)

    sense = g_id.sense_edges()
    assert sense.intervals == g_id.intervals and sense.seqs == g_id.seqs

    sl = g_id[1:3]
    assert len(sl) == 2 and sl[0].name == b"plasmid_empty" and sl[1].name == b"plasmid_3"
    assert len(sl.active_intervals) == sl.total_nodes and len(sl.active_seqs) == sl.total_nodes
    assert Genomes.concat([g_id[:1], g_id[1:]]) == g_id

    assert Genomes.from_arrow(g_id) == g_id
    rt_sl_arrow = Genomes.from_arrow(sl)
    assert rt_sl_arrow == sl and len(rt_sl_arrow.node_types) == sl.total_nodes

    bacz_path = tmp_path / "plasmids.bacz"
    g_id.save(bacz_path)
    assert Genomes.load(bacz_path) == g_id
    rt_sl_bacz = Genomes.from_bytes(sl.to_bytes())
    assert rt_sl_bacz == sl and len(rt_sl_bacz.node_types) == sl.total_nodes


def test_origin_spanning_circular_synteny_and_to_genomes_unification() -> None:
    # L = 1000: [150, 450) (+) and [800, 1100) (+) -> gap +50 across origin, +350 intra; [800, 1160) -> -10 overlap
    empty_seqs = Seqs.from_parts([b"g0", b"g1"], [b"", b""])
    starts, strands = np.array([150, 800], dtype=np.int32), np.array([1, 1], dtype=np.int8)
    g_gap = Orfs(Intervals(starts, np.array([450, 1100], dtype=np.int32), strands), empty_seqs).to_genomes(
        circular=True, contig_lengths=[1000], expand_twins=False
    )
    assert 50 in g_gap.edge_gaps and 350 in g_gap.edge_gaps
    g_ov = Orfs(Intervals(starts, np.array([450, 1160], dtype=np.int32), strands), empty_seqs).to_genomes(
        circular=True, contig_lengths=[1000], expand_twins=False
    )
    assert -10 in g_ov.edge_gaps

    # AnnotatedSeqs.to_genomes & Assemblies.to_genomes(Orfs) unification
    cds_a, cds_b = b"ATG" + b"GCT" * 32 + b"TAA", b"ATG" + b"CTG" * 32 + b"TAG"
    s0, s1 = b"AAAA" + cds_a + b"ACGTACGTAC", b"ACGTACGTAC" + cds_b + b"TTTT"
    s_pair = Seqs.from_parts([b"ctgA", b"ctgB"], [s0 + s1, b"ACGTACGT"])
    f0 = Features.from_list([Feature(FeatureKey.CDS, Interval(4, 184, Strand.FORWARD), Qualifiers.empty())])
    ga = AnnotatedSeqs.from_parts(s_pair, [f0, Features.empty()], circular=[True, False]).to_genomes()
    assert len(ga) == 2 and ga[0].name == b"ctgA" and ga[1].name == b"ctgB"
    assert ga[0].length_bp == len(s0) + len(s1) and ga[1].length_bp == 8
    assert ga[0].is_circular is True and ga[1].is_circular is False
    assert len(ga.seqs) == 1 and len(ga.intervals) == 1 and len(ga[0].seqs[0]) == 180

    gfa = b"H\tVN:Z:1.0\nS\ts0\t" + s0 + b"\nS\ts1\t" + s1 + b"\nL\ts0\t+\ts1\t+\t10M\n"
    asm = GfaReader.parse_bytes(gfa)
    orfs = OrfFinder(min_length=90, include_partial=False, both_strands=False)(asm.contigs)
    genomes = asm.to_genomes(orfs)
    assert genomes.total_nodes == 2 and np.any(genomes.is_cross_contig_edges)
    assert len(genomes.features) == 0 and len(genomes.seqs) == len(orfs) and len(genomes.intervals) == len(orfs)

    g_single = Assemblies.from_seqs(Seqs.from_parts([b"asm_c0"], [s0])).to_genomes(orfs[:1])
    assert len(g_single) == 1 and g_single[0].name == b"asm_c0" and g_single[0].length_bp == len(s0)

    ann = AnnotatedSeq(asm.contigs[0], orfs[:1].to_features(), is_circular=True).to_batch()
    assert len(Assemblies.from_annotated(ann).to_genomes(ann)) == 1 and ContigEdge.WEIGHT.mask > 0

    # Assemblies expand_twins=False IS_TIP handling (c0+ -> c1- -> c2+, plus isolated c3 and circular) + negative guards
    ctgs = Seqs.from_parts([b"c0", b"c1", b"c2", b"c3"], [b"A" * 60, b"C" * 60, b"G" * 60, b"T" * 60])
    no_twin = Assemblies.from_parts(
        ctgs,
        sources=np.array([0, 1], dtype=np.int32),
        targets=np.array([1, 2], dtype=np.int32),
        src_revs=np.array([0, 1], dtype=np.uint8),
        tgt_revs=np.array([1, 0], dtype=np.uint8),
        expand_twins=False,
    )
    assert ContigNode.IS_TIP.extract_array(no_twin.node_types).tolist() == [1, 0, 1, 0]
    circ_nt = Assemblies.from_seqs(ctgs[:1], circular=True, expand_twins=False)
    assert ContigNode.IS_CYCLE.extract_array(circ_nt.node_types).tolist() == [1]
    assert ContigNode.IS_TIP.extract_array(circ_nt.node_types).tolist() == [0]

    with pytest.raises(IndexError, match="sources"):
        Assemblies.from_parts(ctgs, sources=np.array([-1], dtype=np.int32), targets=np.array([0], dtype=np.int32))
    with pytest.raises(IndexError, match="targets"):
        Assemblies.from_parts(ctgs, sources=np.array([0], dtype=np.int32), targets=np.array([-1], dtype=np.int32))
    with pytest.raises(ValueError, match="non-negative"):
        ContigEdge(-1, 0)
    with pytest.raises(ValueError, match="non-negative"):
        ContigEdge(0, -1)
    with pytest.raises(IndexError, match="contig_indices"):
        no_twin.to_genomes(Features.from_list([_feat(0, 10, b"g0")]), contig_indices=[-1])
