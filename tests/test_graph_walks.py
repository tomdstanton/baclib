"""Tests for sparse Tarjan SCC, bounded Dijkstra shortest paths, `Walks`, and `GraphWalker` engines."""

from pathlib import Path
from typing import Any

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
    mat = CSRMatrix.from_coo(5, 5, [0, 1, 1, 2, 3, 3, 4], [1, 0, 2, 3, 2, 4, 0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2])

    lbl_all, n_all = mat.strongly_connected_components(min_weight=0.0)
    assert n_all == 1 and np.all(lbl_all == 0)

    lbl, n_scc = mat.strongly_connected_components(min_weight=0.5)
    assert n_scc == 3 and lbl[0] == lbl[1] and lbl[2] == lbl[3] and lbl[0] < lbl[2] < lbl[4]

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
    n_c, l_lbl = Graphs.concat([g0, g1, g2]).strongly_connected_components()
    assert n_c.tolist() == [2, 2, 0]
    assert l_lbl[0] == 1 and l_lbl[1] == 0
    assert l_lbl[2] == 0 and l_lbl[3] == 0 and l_lbl[4] == 1


def test_shortest_paths_csr_and_graphs() -> None:
    # 0 -> 1 (1.0), 0 -> 2 (5.0), 1 -> 2 (2.0), 2 -> 3 (1.0), 4 -> 3 (4.0)
    mat = CSRMatrix.from_coo(5, 5, [0, 0, 1, 2, 4], [1, 2, 2, 3, 3], [1.0, 5.0, 2.0, 1.0, 4.0])
    dist, pred, roots = mat.shortest_paths(0)
    assert dist.tolist() == [0.0, 1.0, 3.0, 4.0, float("inf")]
    assert pred.tolist() == [-1, 0, 1, 2, -1] and roots.tolist() == [0, 0, 0, 0, -1]

    # Multi-source deterministic tie-breaking (both 0 and 4 reach 3 at dist 4.0 -> smaller root 0 wins)
    d2, _, r2 = mat.shortest_paths([4, 0])
    assert d2[3] == 4.0 and r2[3] == 0

    d_c, _, _ = mat.shortest_paths(0, max_cost=3.0)
    assert d_c[2] == 3.0 and np.isinf(d_c[3])
    d_h, _, _ = mat.shortest_paths(0, max_hops=1)
    assert d_h[2] == 5.0 and np.isinf(d_h[3])
    d_u, p_u, _ = mat.shortest_paths(0, weighted=False)
    assert d_u.tolist() == [0.0, 1.0, 1.0, 2.0, float("inf")] and p_u[2] == 0

    err_cases: tuple[tuple[CSRMatrix, dict[str, Any], str], ...] = (
        (CSRMatrix.from_coo(2, 2, [0], [1], [-1.0]), {}, "non-negative"),
        (CSRMatrix.from_coo(2, 2, [0], [1], [float("nan")]), {}, "non-negative"),
        (CSRMatrix.empty(2, 3), {}, "square"),
        (mat, {"max_hops": -1}, "max_hops"),
    )
    for bad_m, kwargs, pat in err_cases:
        with pytest.raises(ValueError, match=pat):
            bad_m.shortest_paths(0, **kwargs)

    # Graphs.shortest_paths honors Edge.WEIGHT and unweighted BFS
    dir_b = Edge.DIRECTED.encode(1)
    et_g = Edge.WEIGHT.pack_array(np.array([1, 6, 2, 3], dtype=np.uint32)) | dir_b
    g = Graphs.from_coo(4, [0, 0, 1, 2], [1, 2, 2, 3], et_g, directed=True)
    gd, gp, gr = g.shortest_paths(0)
    assert g[0].n_nodes == 4
    assert gd.tolist() == [0.0, 1.0, 3.0, 6.0] and gp.tolist() == [-1, 0, 1, 2] and gr.tolist() == [0, 0, 0, 0]
    assert g.shortest_paths(0, weighted=False)[0].tolist() == [0.0, 1.0, 1.0, 2.0]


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
    chain = Graphs.from_coo(4, [0, 1, 2], [1, 2, 3], directed=True)
    nb_c = NonBranchingWalker()(chain)
    assert len(nb_c) == 1 and nb_c[0].nodes.tolist() == [0, 1, 2, 3] and nb_c[0].is_circular is False

    cyc = Graphs.from_coo(3, [0, 1, 2], [1, 2, 0], directed=True)
    nb_cyc = NonBranchingWalker()(cyc)
    assert len(nb_cyc) == 1 and nb_cyc[0].nodes.tolist() == [0, 1, 2] and nb_cyc[0].is_circular is True

    yv = Graphs.from_coo(6, [0, 1, 2, 3, 3], [2, 2, 3, 4, 5], directed=True)
    assert sorted(w.nodes.tolist() for w in NonBranchingWalker()(yv)) == [[0], [1], [2, 3], [4], [5]]

    # SafeWalker: non-univocal Hydrostructure safe walk across join at 1 & split at 2
    hydro = Graphs.from_coo(6, [0, 4, 1, 2, 2, 3, 5], [1, 1, 2, 3, 5, 4, 0], directed=True)
    nb_h, safe_h = NonBranchingWalker()(hydro), SafeWalker(cover="edges")(hydro)
    assert max(len(w) for w in safe_h) > max(len(w) for w in nb_h)
    safe_lists = sorted(w.nodes.tolist() for w in safe_h)
    assert [2, 3, 4, 1, 2, 5, 0, 1, 2] in safe_lists and [2, 5, 0, 1, 2, 3, 4, 1, 2] in safe_lists

    # SafeWalker on X-repeat refuses false chimeric joins (0 -> 2 -> 3 or 0 -> 2 -> 4)
    x_rep = Graphs.from_coo(5, [0, 1, 2, 2], [2, 2, 3, 4], directed=True)
    for cover_mode in ("edges", "nodes"):
        walk_lists = sorted(w.nodes.tolist() for w in SafeWalker(cover=cover_mode, close_tips=True)(x_rep))
        assert walk_lists == [[0, 2], [1, 2], [2, 3], [2, 4]] and not any(len(w) >= 3 for w in walk_lists)

    dag_d = Graphs.from_coo(4, [0, 1, 2, 1], [1, 2, 3, 3], directed=True)
    assert sorted(w.nodes.tolist() for w in SafeWalker(cover="edges", close_tips=True)(dag_d)) == [
        [0, 1, 2, 3],
        [0, 1, 3],
    ]
    assert sorted(w.nodes.tolist() for w in SafeWalker(cover="edges", close_tips=False)(dag_d)) == [
        [0, 1, 2, 3],
        [0, 1, 3],
    ]


def test_eulerian_and_postman_walkers() -> None:
    fig8 = Graphs.from_coo(3, [0, 1, 0, 2], [1, 0, 2, 0], directed=True)
    eul_fig8 = EulerianWalker()(fig8)
    assert len(eul_fig8) == 1 and eul_fig8[0].is_circular is True and len(eul_fig8[0]) == 4
    nd = eul_fig8[0].nodes.tolist()
    assert sorted((nd[i], nd[(i + 1) % 4]) for i in range(4)) == [(0, 1), (0, 2), (1, 0), (2, 0)]

    # De Bruijn X-repeat under cover="nodes": Eulertig (3 disjoint walks) vs Postman/Matchtig (2 walks)
    x_rep = Graphs.from_coo(5, [0, 1, 2, 2], [2, 2, 3, 4], directed=True)
    eul_n = EulerianWalker(cover="nodes")(x_rep)
    assert len(eul_n) == 3 and sorted(int(v) for w in eul_n for v in w.nodes) == [0, 1, 2, 3, 4]

    cheap_nw = np.array([5, 5, 1, 5, 5], dtype=np.int32)
    pm_cheap = PostmanWalker(cover="nodes", break_cost=3)(x_rep, node_weights=cheap_nw)
    assert len(pm_cheap) == 2
    assert int(sum(cheap_nw[w.nodes].sum() for w in pm_cheap)) + 3 * len(pm_cheap) < int(
        sum(cheap_nw[w.nodes].sum() for w in eul_n)
    ) + 3 * len(eul_n)
    assert (
        len(PostmanWalker(cover="nodes", break_cost=3)(x_rep, node_weights=np.array([5, 5, 4, 5, 5], dtype=np.int32)))
        == 3
    )

    # Non-biclique graph (0->2, 0->3, 1->3; missing 1->2): cover="nodes" must never invent edge (1, 2)
    non_bi = Graphs.from_coo(4, [0, 0, 1], [2, 3, 3], directed=True)
    valid_edges = {(0, 2), (0, 3), (1, 3)}
    for w_res in (EulerianWalker(cover="nodes")(non_bi), PostmanWalker(cover="nodes", break_cost=3)(non_bi)):
        assert {int(v) for w in w_res for v in w.nodes} == {0, 1, 2, 3}
        for w in w_res:
            ns = w.nodes.tolist()
            assert all((a, b) in valid_edges for a, b in zip(ns, ns[1:], strict=False))

    # Weighted cover="edges" PostmanWalker bridging cheap edge vs breaking expensive edge
    dir_b = Edge.DIRECTED.encode(1)
    w_cheap = Graphs.from_coo(
        6,
        [0, 1, 2, 3, 3],
        [2, 2, 3, 4, 5],
        Edge.WEIGHT.pack_array(np.array([5, 5, 1, 5, 5], dtype=np.uint32)) | dir_b,
        directed=True,
    )
    assert (
        len(EulerianWalker(cover="edges")(w_cheap)) == 3
        and len(PostmanWalker(cover="edges", break_cost=3, weighted=True)(w_cheap)) == 2
    )
    w_heavy = Graphs.from_coo(
        6,
        [0, 1, 2, 3, 3],
        [2, 2, 3, 4, 5],
        Edge.WEIGHT.pack_array(np.array([5, 5, 10, 5, 5], dtype=np.uint32)) | dir_b,
        directed=True,
    )
    assert len(PostmanWalker(cover="edges", break_cost=3, weighted=True)(w_heavy)) == 3


def test_bidirected_assemblies_and_genomes_walks() -> None:
    plasmid = Assemblies.from_seqs(Seqs.from_parts([b"p_oc1"], [b"ACGT" * 25]), circular=True)
    nb_p = NonBranchingWalker()(plasmid)
    assert len(nb_p) == 1 and nb_p[0].nodes.tolist() == [0] and nb_p[0].is_circular is True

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

    x_ctgs = Seqs.from_parts(
        [b"u0", b"u1", b"u2", b"u3", b"u4"], [b"A" * 50, b"C" * 50, b"G" * 35, b"T" * 50, b"A" * 50]
    )
    x_asm = Assemblies.from_parts(
        x_ctgs, sources=np.array([0, 1, 2, 2], dtype=np.int32), targets=np.array([2, 2, 3, 4], dtype=np.int32)
    )
    assert len(EulerianWalker(cover="nodes")(x_asm)) == 3
    assert (
        len(
            PostmanWalker(cover="nodes", break_cost=10)(
                x_asm, node_weights=np.array([20, 20, 5, 20, 20], dtype=np.int32)
            )
        )
        == 2
    )

    feats = Features.from_list(
        [
            Feature(FeatureKey.CDS, Interval(10, 100, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"galF"})),
            Feature(FeatureKey.CDS, Interval(120, 220, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"wzy"})),
            Feature(FeatureKey.CDS, Interval(240, 340, Strand.REVERSE), Qualifiers.from_mapping({b"gene": b"rmlA"})),
            Feature(FeatureKey.CDS, Interval(360, 460, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"ugd"})),
        ]
    )
    gw = NonBranchingWalker()(Genomes.from_features(feats, names=[b"KL1_locus"], contig_lengths=[500], circular=False))
    assert (
        len(gw) == 1
        and gw[0].nodes.tolist() == [0, 1, 2, 3]
        and gw[0].strands.tolist() == [1, 1, -1, 1]
        and gw[0].is_circular is False
    )
