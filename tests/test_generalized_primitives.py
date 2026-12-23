r"""Tests for generalized primitives: sparse matching, multi-domain HMMs, and CSR graph operations."""

from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from baclib.graph.models import Edge, Graphs
from baclib.interval import Interval, Strand
from baclib.io.gfa import GfaReader
from baclib.io.hmm import HmmWriter
from baclib.math.sparse import CSRMatrix
from baclib.seq.align.hmm import Domain, Domains, HmmAligner, HmmProfile, HmmProfiles
from baclib.seq.assembly import ContigNode
from baclib.seq.genome import GeneEdge, Genomes, IntergenicOrientation
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.struct import Struct


class TestSparseMaxWeightMatching:
    r"""Verify exact Dijkstra + Johnson-potential `CSRMatrix.max_weight_matching` against brute-force oracles."""

    @staticmethod
    def _brute_force_matching(dense: np.ndarray, *, max_cardinality: bool) -> tuple[int, float]:
        nr, nc = dense.shape
        best_card = 0
        best_w = 0.0 if not max_cardinality else -np.inf
        max_k = min(nr, nc)
        for k in range(0, max_k + 1):
            for r_comb in combinations(range(nr), k):
                for c_perm in permutations(range(nc), k):
                    ok = True
                    w_sum = 0.0
                    for r, c in zip(r_comb, c_perm, strict=True):
                        val = float(dense[r, c])
                        if not np.isfinite(val) or (not max_cardinality and val <= 0.0):
                            ok = False
                            break
                        w_sum += val
                    if not ok:
                        continue
                    if max_cardinality:
                        if k > best_card or (k == best_card and w_sum > best_w + 1e-12):
                            best_card, best_w = k, w_sum
                    elif w_sum > best_w + 1e-12:
                        best_card, best_w = k, w_sum
        return best_card, (0.0 if best_card == 0 else best_w)

    def test_empty_and_greedy_bump_counterexample(self) -> None:
        empty = CSRMatrix.empty(4, 3)
        r, c, w = empty.max_weight_matching()
        assert len(r) == 0 and len(c) == 0 and w == 0.0

        # 2x1 counterexample: (0, 0)=1.0 must yield to (1, 0)=100.0
        m21 = CSRMatrix.from_coo(
            2,
            1,
            np.array([0, 1], dtype=np.int32),
            np.array([0, 0], dtype=np.int32),
            np.array([1.0, 100.0], dtype=np.float64),
        )
        for mc in (False, True):
            rows, cols, tot = m21.max_weight_matching(max_cardinality=mc)
            assert rows.tolist() == [1]
            assert cols.tolist() == [0]
            assert np.isclose(tot, 100.0)

    def test_rectangular_and_negative_edges_vs_bruteforce(self) -> None:
        rng = np.random.default_rng(42)
        for shape in ((4, 6), (6, 4), (5, 5)):
            nr, nc = shape
            mask = rng.random((nr, nc)) < 0.55
            weights = rng.uniform(-8.0, 15.0, size=(nr, nc))
            dense = np.where(mask, weights, np.nan)
            rr, cc = np.nonzero(mask)
            csr = CSRMatrix.from_coo(nr, nc, rr.astype(np.int32), cc.astype(np.int32), weights[rr, cc])

            for mc in (False, True):
                rows, cols, tot = csr.max_weight_matching(max_cardinality=mc)
                assert len(rows) == len(cols)
                assert len(set(rows.tolist())) == len(rows)
                assert len(set(cols.tolist())) == len(cols)
                assert np.all(np.diff(rows) > 0)
                exp_card, exp_w = self._brute_force_matching(dense, max_cardinality=mc)
                if mc:
                    assert len(rows) == exp_card
                assert np.isclose(tot, exp_w, atol=1e-9)


class TestMultiDomainHmmAndCutoffs:
    r"""Verify multi-domain `HmmAligner.search`, short-profile seeding, `HmmProfiles.Cutoff`, and `Domains`."""

    @staticmethod
    def _peaked_profile(seq_bytes: bytes, prf_id: bytes, *, ga: tuple[float, float] | None = None) -> HmmProfile:
        aa_order = b"ACDEFGHIKLMNPQRSTVWY"
        m = len(seq_bytes)
        em = np.full((m, 20), 0.005, dtype=np.float32)
        for i, b in enumerate(seq_bytes):
            idx = aa_order.index(bytes([b]))
            em[i, idx] = 0.905
        return HmmProfile(
            prf_id,
            em,
            gathering=ga,
            trusted=(45.0, 40.0) if ga is not None else None,
            noise=(12.0, 10.0) if ga is not None else None,
        )

    def test_multidomain_repeats_short_profile_and_domains_container(self, tmp_path: Path) -> None:
        # 64-aa PCP-like domain (< 85 aa) + 52-aa standalone MbtH-like domain (< 85 aa) + weaker decoy
        dom_seq = b"GLDSIRAVELAAALEEEFGVSVPDDDLFFELGGHSLAAVRLLSRIRKELGVELPLRLLFEAPTI"
        mbth_seq = b"STNPFDDENGVYVLVNDEGQHSLWPAFADVPAGWTVVFGEDTREACLAYIEE"
        decoy_seq = b"GLDSIRAVELAAALEEEFGVSVPDDDLFFELGGHSLAAVRLLSRIRKELGVEAAAAAAAAAAAA"

        p_dom = self._peaked_profile(dom_seq, b"PF00550", ga=(25.0, 20.0))
        p_mbth = self._peaked_profile(mbth_seq, b"PF03621", ga=(25.0, 20.0))
        p_decoy = self._peaked_profile(decoy_seq, b"DECOY_PCP", ga=None)
        hmms = HmmProfiles.from_list([p_dom, p_mbth, p_decoy])

        linker = b"GGGGSSSSAAAATTTTGGGGSSSSAAAA"
        tandem_4x = linker + (dom_seq + linker) * 4
        standalone_mbth = b"AA" + mbth_seq + b"GG"
        targets = Seqs.from_parts([b"nrps_4mod", b"mbth_orf", b"empty_ctrl"], [tandem_4x, standalone_mbth, linker * 2])

        aligner = HmmAligner(max_evalue=1e-2, min_bit_score=10.0)
        hits_multi = aligner.search(hmms, targets, multi_domain=True)
        dom_hits_t0 = hits_multi[(hits_multi.query_indices == 0) & (hits_multi.target_indices == 0)]
        assert len(dom_hits_t0) == 4
        mbth_hits_t1 = hits_multi[(hits_multi.query_indices == 1) & (hits_multi.target_indices == 1)]
        assert len(mbth_hits_t1) == 1

        # Single-domain mode returns at most 1 hit per `(query, target)`
        hits_single = aligner.search(hmms, targets, multi_domain=False)
        assert int(np.sum((hits_single.query_indices == 0) & (hits_single.target_indices == 0))) == 1

        # Cutoff filtering (`GA`/`TC`/`NC` + fallback_bits on NaN-cutoff decoy)
        ga_hits = hits_multi.filter_cutoffs(hmms, "ga", domain=True, fallback_bits=9999.0)
        assert not np.any(ga_hits.query_indices == 2)
        assert int(np.sum((ga_hits.query_indices == 0) & (ga_hits.target_indices == 0))) == 4

        # Non-overlapping per-target architecture packing (`Domains`) suppresses weaker overlapping decoy
        domains = hits_multi.to_domains(len(targets), max_overlap=18)
        assert len(domains) == 3
        d0: Domain = domains[0]
        assert len(d0) == 4
        assert d0.query_indices.tolist() == [0, 0, 0, 0]
        assert np.all(d0.target_intervals.starts[1:] >= d0.target_intervals.ends[:-1])
        assert len(d0.query_intervals) == 4
        assert domains[1].query_indices.tolist() == [1]
        assert len(domains[2]) == 0

        # Arrow and `.save()` / `Struct.load()` round-trips
        assert Domains.from_arrow(domains) == domains
        out_path = tmp_path / "domains.baclib"
        domains.save(out_path)
        assert Struct.load(out_path) == domains

        # Pfam-style trailing semicolon (`GA 25.00 20.00;`) round-trip via `HmmWriter.to_bytes` / `from_p7hmm`
        p7_bytes = HmmWriter.to_bytes(hmms)
        assert b"GA    25.00 20.00;" in p7_bytes
        parsed_hmms = HmmProfiles.from_p7hmm(p7_bytes)
        assert len(parsed_hmms) == 3
        np.testing.assert_allclose(parsed_hmms.stats[:2, 2:4], hmms.stats[:2, 2:4], rtol=1e-4)

        # 3,264-aa megasynthase search recovers exact domain alignment, envelope, and score
        flank = b"ARNDCEQGHILKMFPSTWYV" * 80  # 1,600 aa flanks -> ~3,264 aa megasynthase
        mega_single = Seqs.from_parts([b"mega"], [flank + dom_seq + flank])
        h_full = aligner.search(p_dom.to_batch(), mega_single)
        assert len(h_full) == 1
        assert int(h_full.envelope_intervals.starts[0]) <= int(h_full.target_intervals.starts[0])
        assert int(h_full.envelope_intervals.ends[0]) >= int(h_full.target_intervals.ends[0])
        assert float(h_full.seq_bit_scores[0]) >= float(h_full.bit_scores[0]) - 0.5


class TestCsrGraphAssemblyGenomePrimitives:
    r"""Verify `Assemblies.gc_contents`, `Assemblies.filter_edges`, `Graphs.add_edges`, and `Genomes.with_split_nodes`."""

    def test_assemblies_filter_edges_and_gc_contents(self) -> None:
        gfa = (
            b"H\tVN:Z:1.0\n"
            b"S\tc0\t" + b"GCGC" * 25 + b"\tdp:f:50.0\n"
            b"S\tc1\t" + b"GCAT" * 25 + b"\tdp:f:48.0\n"
            b"S\tc2\t" + b"ATAT" * 25 + b"\tdp:f:5.0\n"
            b"L\tc0\t+\tc1\t+\t20M\n"
            b"L\tc0\t+\tc2\t+\t15M\n"
        )
        asm = GfaReader.parse_bytes(gfa)
        np.testing.assert_allclose(asm.gc_contents, np.array([1.0, 0.5, 0.0], dtype=np.float32))
        assert ContigNode(int(asm.active_node_types[0])).is_branch is True
        assert len(asm.edge_cigars) == 4

        # Prune chimeric c0 <-> c2 links (node 2)
        keep_mask = (asm.edge_sources != 2) & (asm.active_edge_targets != 2)
        pruned = asm.filter_edges(keep_mask)
        assert pruned.total_nnz == 2
        assert len(pruned.edge_cigars) == 2
        assert pruned.edge_cigars.query_lengths.tolist() == [20, 20]
        assert ContigNode(int(pruned.active_node_types[0])).is_branch is False

    def test_graphs_add_edges_and_genomes_split_bridging(self) -> None:
        g = Graphs.from_coo(3, [0], [1], [Edge.WEIGHT.encode(2) | Edge.DIRECTED.encode(1)])
        g2 = g.add_edges([1], [2], [Edge.WEIGHT.encode(5)], expand_undirected=True)
        assert g2.total_nnz == 3
        assert (1, 2) in zip(g2.edge_sources.tolist(), g2.active_edge_targets.tolist(), strict=True)
        assert (2, 1) in zip(g2.edge_sources.tolist(), g2.active_edge_targets.tolist(), strict=True)

        # Unlinked 2-contig split ORF bridged via `Genomes.add_edges` + `Genomes.with_split_nodes`
        feats = Features.from_list(
            [
                Feature(FeatureKey.CDS, Interval(50, 200, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"pvd_a"})),
                Feature(FeatureKey.CDS, Interval(0, 180, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"pvd_b"})),
            ]
        )
        gen = Genomes.from_features(feats, key=None, contig_indices=[0, 1], contig_lengths=[200, 200])
        assert gen.total_nnz == 0
        e_fwd = int(GeneEdge(0, 1, orientation=IntergenicOrientation.CODIRECTIONAL, gap=0, is_cross_contig=True)) & (
            (1 << 32) - 1
        )
        e_rev = int(GeneEdge(1, 0, src_3p=False, tgt_3p=True, gap=0, is_cross_contig=True)) & ((1 << 32) - 1)
        bridged = gen.add_edges([0, 1], [1, 0], [e_fwd, e_rev]).with_split_nodes([0, 1])
        assert bridged.is_split.tolist() == [True, True]
        assert bridged.is_cross_contig_edges.tolist() == [True, True]
        n_comp, _ = bridged.connected_components()
        assert n_comp.tolist() == [1]
