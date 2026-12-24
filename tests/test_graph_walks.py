"""Tests for sparse Tarjan SCC, bounded Dijkstra shortest paths, `Walks`, and `GraphWalker` engines."""

from pathlib import Path

import numpy as np
import pytest

from baclib.graph.models import Edge, Graphs
from baclib.graph.walks import (
    EulerianWalker,
    NonBranchingWalker,
    PostmanWalker,
    SafeWalker,
    Walk,
    Walks,
)
from baclib.interval import Interval, Strand
from baclib.io.gfa import GfaReader, GfaWriter
from baclib.math.sparse import CSRMatrix
from baclib.seq.assembly import Assemblies
from baclib.seq.genome import Genomes
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.types import Types


def test_strongly_connected_components_csr_and_graphs() -> None:
    # Condensed DAG: cycle (0 <-> 1) -> cycle (2 <-> 3) -> sink 4, plus weak edge 4 -> 0 (w=0.2)
    rows = [0, 1, 1, 2, 3, 3, 4]
    cols = [1, 0, 2, 3, 2, 4, 0]
    vals = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2]
    mat = CSRMatrix.from_coo(5, 5, rows, cols, vals)

    lbl_all, n_all = mat.strongly_connected_components(min_weight=0.0)
    assert n_all == 1 and np.all(lbl_all == 0)

    lbl, n_scc = mat.strongly_connected_components(min_weight=0.5)
    assert n_scc == 3
    assert lbl[0] == lbl[1] and lbl[2] == lbl[3]
    assert lbl[0] < lbl[2] < lbl[4]

    # Empty, singleton, and non-square validation
    e_lbl, e_n = CSRMatrix.empty(0, 0).strongly_connected_components()
    assert e_n == 0 and len(e_lbl) == 0
    s_lbl, s_n = CSRMatrix.empty(1, 1).strongly_connected_components()
    assert s_n == 1 and s_lbl.tolist() == [0]
    with pytest.raises(ValueError, match="square"):
        CSRMatrix.empty(2, 3).strongly_connected_components()

    # Multi-graph batch including reverse-indexed edge 1 -> 0 (min label not at start vertex)
    g0 = Graphs.from_coo(2, [1], [0], directed=True)
    g1 = Graphs.from_coo(3, [0, 1, 1], [1, 0, 2], directed=True)
    g2 = Graphs(Types.EMPTY_U32, np.zeros(2, dtype=np.uint32), Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.EMPTY_U32)
    batch = Graphs.concat([g0, g1, g2])
    n_c, l_lbl = batch.strongly_connected_components()
    assert n_c.tolist() == [2, 2, 0]
    # Graph 0: 1 -> 0 implies l_lbl[1] < l_lbl[0]
    assert l_lbl[0] == 1 and l_lbl[1] == 0
    # Graph 1: 0 <-> 1 -> 2 implies l_lbl[2]==l_lbl[3]==0 and l_lbl[4]==1
    assert l_lbl[2] == 0 and l_lbl[3] == 0 and l_lbl[4] == 1


def test_shortest_paths_csr_and_graphs() -> None:
    # 0 -> 1 (1.0), 0 -> 2 (5.0), 1 -> 2 (2.0), 2 -> 3 (1.0), 4 -> 3 (4.0)
    mat = CSRMatrix.from_coo(5, 5, [0, 0, 1, 2, 4], [1, 2, 2, 3, 3], [1.0, 5.0, 2.0, 1.0, 4.0])
    dist, pred, roots = mat.shortest_paths(0)
    assert dist.tolist() == [0.0, 1.0, 3.0, 4.0, float("inf")]
    assert pred.tolist() == [-1, 0, 1, 2, -1]
    assert roots.tolist() == [0, 0, 0, 0, -1]

    # Multi-source deterministic tie-breaking (both 0 and 4 reach 3 at dist 4.0 -> smaller root 0 wins)
    d2, _, r2 = mat.shortest_paths([4, 0])
    assert d2[3] == 4.0 and r2[3] == 0

    # max_cost and max_hops cutoffs + unweighted BFS
    d_c, _, _ = mat.shortest_paths(0, max_cost=3.0)
    assert d_c[2] == 3.0 and np.isinf(d_c[3])
    d_h, _, _ = mat.shortest_paths(0, max_hops=1)
    assert d_h[2] == 5.0 and np.isinf(d_h[3])
    d_u, p_u, _ = mat.shortest_paths(0, unweighted=True)
    assert d_u.tolist() == [0.0, 1.0, 1.0, 2.0, float("inf")] and p_u[2] == 0

    # Negative weights, NaN weights, invalid hops, and non-square errors
    neg = CSRMatrix.from_coo(2, 2, [0], [1], [-1.0])
    with pytest.raises(ValueError, match="non-negative"):
        neg.shortest_paths(0)
    nan_m = CSRMatrix.from_coo(2, 2, [0], [1], [float("nan")])
    with pytest.raises(ValueError, match="non-negative"):
        nan_m.shortest_paths(0)
    with pytest.raises(ValueError, match="square"):
        CSRMatrix.empty(2, 3).shortest_paths(0)
    with pytest.raises(ValueError, match="max_hops"):
        mat.shortest_paths(0, max_hops=-1)

    # Graphs.shortest_paths honors Edge.WEIGHT and unweighted BFS
    dir_b = Edge.DIRECTED.encode(1)
    et_g = Edge.WEIGHT.pack_array(np.array([1, 6, 2, 3], dtype=np.uint32)) | dir_b
    g = Graphs.from_coo(4, [0, 0, 1, 2], [1, 2, 2, 3], et_g, directed=True)
    gd, gp, gr = g.shortest_paths(0)
    assert gd.tolist() == [0.0, 1.0, 3.0, 6.0] and gp.tolist() == [-1, 0, 1, 2] and gr.tolist() == [0, 0, 0, 0]
    gu, _, _ = g.shortest_paths(0, use_weights=False)
    assert gu.tolist() == [0.0, 1.0, 1.0, 2.0]


def test_walks_container_roundtrip_gfa_and_streaming(tmp_path: Path) -> None:
    w0 = Walk(b"w0", [0, 1, 2])
    w1 = Walk(b"cyc1", [3, 4], [1, -1], graph_index=1, is_circular=True)
    assert w0.strands.tolist() == [1, 1, 1] and w0.is_circular is False and w0.graph_index == 0
    assert w1.strands.tolist() == [1, -1] and w1.is_circular is True and w1.graph_index == 1

    batch = Walks.from_list([w0, w1])
    assert batch[b"cyc1"].nodes.tolist() == [3, 4] and batch[b"w0"].id == b"w0"
    assert Walks.from_arrow(batch) == batch
    bacz_path = tmp_path / "walks.bacz"
    batch.save(bacz_path)
    assert Walks.load(bacz_path) == batch

    # GFA P and W round-trip into Walks
    gfa = b"H\tVN:Z:1.1\nS\ts1\tACGTAC\nS\ts2\tCGTACG\nL\ts1\t+\ts2\t+\t0M\nP\tp_kl1\ts1+,s2-\t*\n"
    asm = GfaReader.parse_bytes(gfa)
    assert isinstance(asm.paths, Walks) and len(asm.paths) == 1
    assert asm.paths[b"p_kl1"].nodes.tolist() == [0, 1] and asm.paths[b"p_kl1"].strands.tolist() == [1, -1]
    rt_w = GfaReader.parse_bytes(GfaWriter.to_bytes(asm, write_walks=True))
    assert rt_w.paths[0].nodes.tolist() == [0, 1] and rt_w.paths[0].strands.tolist() == [1, -1]

    # Streamed GraphWalker shifts graph_indices automatically to match full batch execution
    g0 = Graphs.from_coo(3, [0, 1], [1, 2], directed=True)
    g1 = Graphs.from_coo(3, [0, 1, 2], [1, 2, 0], directed=True)
    walker = NonBranchingWalker()
    full = walker(Graphs.concat([g0, g1]))
    streamed = Walks.concat(walker.stream([g0, g1]))
    assert streamed.graph_indices.tolist() == full.graph_indices.tolist() == [0, 1]
    assert streamed.is_circular.tolist() == [False, True]
    assert [w.nodes.tolist() for w in streamed] == [w.nodes.tolist() for w in full]


def test_non_branching_and_safe_walkers() -> None:
    # 1. NonBranchingWalker: chain, isolated cycle, and Y-to-V junction
    chain = Graphs.from_coo(4, [0, 1, 2], [1, 2, 3], directed=True)
    nb_c = NonBranchingWalker()(chain)
    assert len(nb_c) == 1 and nb_c[0].nodes.tolist() == [0, 1, 2, 3] and nb_c[0].is_circular is False

    cyc = Graphs.from_coo(3, [0, 1, 2], [1, 2, 0], directed=True)
    nb_cyc = NonBranchingWalker()(cyc)
    assert len(nb_cyc) == 1 and nb_cyc[0].nodes.tolist() == [0, 1, 2] and nb_cyc[0].is_circular is True

    yv = Graphs.from_coo(6, [0, 1, 2, 3, 3], [2, 2, 3, 4, 5], directed=True)
    nb_yv = NonBranchingWalker()(yv)
    assert sorted(w.nodes.tolist() for w in nb_yv) == [[0], [1], [2, 3], [4], [5]]

    # 2. SafeWalker: non-univocal Hydrostructure safe walk across join at 1 & split at 2
    hydro = Graphs.from_coo(6, [0, 4, 1, 2, 2, 3, 5], [1, 1, 2, 3, 5, 4, 0], directed=True)
    nb_h = NonBranchingWalker()(hydro)
    safe_h = SafeWalker(cover="edges")(hydro)
    assert max(len(w) for w in safe_h) > max(len(w) for w in nb_h)
    safe_lists = sorted(w.nodes.tolist() for w in safe_h)
    assert [2, 3, 4, 1, 2, 5, 0, 1, 2] in safe_lists
    assert [2, 5, 0, 1, 2, 3, 4, 1, 2] in safe_lists

    # 3. SafeWalker on X-repeat refuses false chimeric joins (0 -> 2 -> 3 or 0 -> 2 -> 4)
    x_rep = Graphs.from_coo(5, [0, 1, 2, 2], [2, 2, 3, 4], directed=True)
    for cover_mode in ("edges", "nodes"):
        sw = SafeWalker(cover=cover_mode, close_tips=True)(x_rep)
        walk_lists = sorted(w.nodes.tolist() for w in sw)
        assert walk_lists == [[0, 2], [1, 2], [2, 3], [2, 4]]
        assert not any(len(w) >= 3 for w in walk_lists)

    # 4. SafeWalker close_tips=False vs True on DAG diamond with source/sink tips
    dag_d = Graphs.from_coo(4, [0, 1, 2, 1], [1, 2, 3, 3], directed=True)
    sw_closed = SafeWalker(cover="edges", close_tips=True)(dag_d)
    sw_open = SafeWalker(cover="edges", close_tips=False)(dag_d)
    assert sorted(w.nodes.tolist() for w in sw_closed) == [[0, 1, 2, 3], [0, 1, 3]]
    assert sorted(w.nodes.tolist() for w in sw_open) == [[0, 1, 2, 3], [0, 1, 3]]


def test_eulerian_and_postman_walkers() -> None:
    # 1. Figure-8 balanced Eulerian graph under default cover="edges" -> 1 closed tour of 4 edges
    fig8 = Graphs.from_coo(3, [0, 1, 0, 2], [1, 0, 2, 0], directed=True)
    eul_fig8 = EulerianWalker()(fig8)
    assert len(eul_fig8) == 1 and eul_fig8[0].is_circular is True and len(eul_fig8[0]) == 4
    nd = eul_fig8[0].nodes.tolist()
    edges_covered = sorted((nd[i], nd[(i + 1) % 4]) for i in range(4))
    assert edges_covered == [(0, 1), (0, 2), (1, 0), (2, 0)]

    # 2. De Bruijn X-repeat under cover="nodes": Eulertig (3 disjoint walks) vs Postman/Matchtig (2 walks)
    x_rep = Graphs.from_coo(5, [0, 1, 2, 2], [2, 2, 3, 4], directed=True)
    eul_n = EulerianWalker(cover="nodes")(x_rep)
    assert len(eul_n) == 3
    covered_nodes = sorted(int(v) for w in eul_n for v in w.nodes)
    assert covered_nodes == [0, 1, 2, 3, 4]

    cheap_nw = np.array([5, 5, 1, 5, 5], dtype=np.int32)
    pm_cheap = PostmanWalker(cover="nodes", break_cost=3)(x_rep, node_weights=cheap_nw)
    assert len(pm_cheap) == 2
    cost_eul = int(sum(cheap_nw[w.nodes].sum() for w in eul_n)) + 3 * len(eul_n)
    cost_pm = int(sum(cheap_nw[w.nodes].sum() for w in pm_cheap)) + 3 * len(pm_cheap)
    assert cost_pm < cost_eul

    heavy_nw = np.array([5, 5, 4, 5, 5], dtype=np.int32)
    pm_heavy = PostmanWalker(cover="nodes", break_cost=3)(x_rep, node_weights=heavy_nw)
    assert len(pm_heavy) == 3  # repeat cost 4 >= break_cost 3 -> do not duplicate

    # 3. Non-biclique graph (0->2, 0->3, 1->3; missing 1->2): cover="nodes" must never invent edge (1, 2)
    non_bi = Graphs.from_coo(4, [0, 0, 1], [2, 3, 3], directed=True)
    valid_edges = {(0, 2), (0, 3), (1, 3)}
    for w_res in (EulerianWalker(cover="nodes")(non_bi), PostmanWalker(cover="nodes", break_cost=3)(non_bi)):
        seen = sorted(int(v) for w in w_res for v in w.nodes)
        assert set(seen) == {0, 1, 2, 3}
        for w in w_res:
            ns = w.nodes.tolist()
            for a, b in zip(ns, ns[1:], strict=False):
                assert (a, b) in valid_edges

    # 4. Weighted cover="edges" PostmanWalker bridging cheap edge vs breaking expensive edge
    # (0 -> 2, 1 -> 2, 2 -> 3, 3 -> 4, 3 -> 5) where middle edge (2 -> 3) has weight 1 vs 10
    dir_b = Edge.DIRECTED.encode(1)
    et_c = Edge.WEIGHT.pack_array(np.array([5, 5, 1, 5, 5], dtype=np.uint32)) | dir_b
    w_cheap = Graphs.from_coo(6, [0, 1, 2, 3, 3], [2, 2, 3, 4, 5], et_c, directed=True)
    eul_e = EulerianWalker(cover="edges")(w_cheap)
    pm_e = PostmanWalker(cover="edges", break_cost=3, use_weights=True)(w_cheap)
    assert len(eul_e) == 3 and len(pm_e) == 2

    et_h = Edge.WEIGHT.pack_array(np.array([5, 5, 10, 5, 5], dtype=np.uint32)) | dir_b
    w_heavy = Graphs.from_coo(6, [0, 1, 2, 3, 3], [2, 2, 3, 4, 5], et_h, directed=True)
    pm_eh = PostmanWalker(cover="edges", break_cost=3, use_weights=True)(w_heavy)
    assert len(pm_eh) == 3


def test_bidirected_assemblies_and_genomes_walks() -> None:
    # 1. Circular plasmid + linear hairpin on Assemblies (including expand_twins=False symmetry)
    plasmid = Assemblies.from_seqs(Seqs.from_parts([b"p_oc1"], [b"ACGT" * 25]), circular=True)
    nb_p = NonBranchingWalker()(plasmid)
    assert len(nb_p) == 1 and nb_p[0].nodes.tolist() == [0] and nb_p[0].is_circular is True

    # Bidirected hairpin: s0+ -> s1+ -> s1- -> s0- (non-branching must not duplicate s1 into one walk)
    ctgs = Seqs.from_parts([b"s0", b"s1"], [b"A" * 40, b"C" * 40])
    hairpin = Assemblies.from_parts(
        ctgs,
        sources=np.array([0, 1], dtype=np.int32),
        targets=np.array([1, 1], dtype=np.int32),
        src_revs=np.array([0, 0], dtype=np.uint8),
        tgt_revs=np.array([0, 1], dtype=np.uint8),
        expand_twins=False,
    )
    nb_hp = NonBranchingWalker(deduplicate_twins=True)(hairpin)
    assert len(nb_hp) == 1 and nb_hp[0].nodes.tolist() == [0, 1] and nb_hp[0].strands.tolist() == [1, 1]

    # Bidirected X-repeat assembly: (0+, 1+) -> 2+ -> (3+, 4+)
    x_ctgs = Seqs.from_parts(
        [b"u0", b"u1", b"u2", b"u3", b"u4"], [b"A" * 50, b"C" * 50, b"G" * 35, b"T" * 50, b"A" * 50]
    )
    x_asm = Assemblies.from_parts(
        x_ctgs,
        sources=np.array([0, 1, 2, 2], dtype=np.int32),
        targets=np.array([2, 2, 3, 4], dtype=np.int32),
    )
    eul_asm = EulerianWalker(cover="nodes")(x_asm)
    pm_asm = PostmanWalker(cover="nodes", break_cost=10)(
        x_asm, node_weights=np.array([20, 20, 5, 20, 20], dtype=np.int32)
    )
    assert len(eul_asm) == 3 and len(pm_asm) == 2

    # 2. Genomes bidirected synteny graph with CODIRECTIONAL, CONVERGENT, and DIVERGENT gene poles
    feats = Features.from_list(
        [
            Feature(FeatureKey.CDS, Interval(10, 100, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"galF"})),
            Feature(FeatureKey.CDS, Interval(120, 220, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"wzy"})),
            Feature(FeatureKey.CDS, Interval(240, 340, Strand.REVERSE), Qualifiers.from_mapping({b"gene": b"rmlA"})),
            Feature(FeatureKey.CDS, Interval(360, 460, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"ugd"})),
        ]
    )
    genomes = Genomes.from_features(feats, names=[b"KL1_locus"], contig_lengths=[500], circular=False)
    gw = NonBranchingWalker()(genomes)
    assert len(gw) == 1
    assert gw[0].nodes.tolist() == [0, 1, 2, 3]
    assert gw[0].strands.tolist() == [1, 1, -1, 1]
    assert gw[0].is_circular is False
