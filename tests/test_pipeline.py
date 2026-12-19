r"""Tests for `Pipeline`, `ChainPipeline`, `BoundTool`, declarative auto-sequential pipelines, and out-of-core `.bacz` streaming."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from baclib.io.store import BatchStore
from baclib.math.clustering import Clusters
from baclib.phylo.inference import NeighborJoining
from baclib.phylo.models import DistanceMatrices, PhyloTrees
from baclib.pipeline import BoundTool, ChainPipeline, Pipeline, Tool
from baclib.seq.align.anchors import AnchorFinder
from baclib.seq.align.chaining import Chainer, Chains
from baclib.seq.align.hmm import HmmAligner, HmmHits, HmmProfiles
from baclib.seq.align.motif import MotifScanner
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.clustering import AlignerClusterer, SeederClusterer, SeqClusterer, SketcherClusterer
from baclib.seq.gene import GeneFinder
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.kmers.sketches import FracMinHashSketcher, SketchDistancer
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.orf import OrfFinder, Orfs, Translator


class _SeedChainDeclPipeline(Pipeline):
    r"""Declarative sequential pipeline whose `input_type`, `output_type`, and `__call__` derive from tool fields."""

    seeder: MinimizerSeeder = MinimizerSeeder(k=9, w=2)
    finder: AnchorFinder = AnchorFinder(k=9, mode="all")
    chainer: Chainer = Chainer(min_cnt=1, min_score=1)


def _make_orf_contigs() -> Seqs[Any]:
    # 6 short synthetic DNA contigs containing clear bacterial ORFs (ATG...TAA)
    orf_a = b"ATGAAAGCTTTCGGTCGCGAAGTTGCTCTGAAACTGATTGATCCGGTTCGTAAAGAATAA"
    orf_b = b"ATGGATGCTCGCTACAAACCGTTTGACGAAATTCTGAATCAGTGGGTCAAACGTTTCTGA"
    pad = b"CCCCCCC"
    return Seqs.from_parts(
        [b"c0", b"c1", b"c2", b"c3", b"c4", b"c5"],
        [
            pad + orf_a + pad,
            pad + orf_b + pad + orf_a + pad,
            b"CCCCCCCCCCCCCCC",
            pad + orf_a + pad + orf_b + pad,
            pad + orf_b + pad,
            pad + orf_a + pad,
        ],
    )


def _make_divergent_dna(n: int = 4, length: int = 600) -> Seqs[Any]:
    rng = np.random.default_rng(7)
    bases = np.frombuffer(b"ACGT", dtype=np.uint8)
    root = rng.integers(0, 4, size=length)
    parts: list[bytes] = []
    for i in range(n):
        mut = root.copy()
        n_mut = 10 + i * 25
        pos = rng.choice(length, size=n_mut, replace=False)
        mut[pos] = (mut[pos] + 1) % 4
        parts.append(bases[mut].tobytes())
    return Seqs.from_parts([f"g{i}".encode() for i in range(n)], parts)


class TestPipelineArchitecture:
    def test_chain_pipeline_composition_flattening_and_bacz_roundtrip(self, tmp_path: Path) -> None:
        s = MinimizerSeeder(k=9, w=2)
        f = AnchorFinder(k=9, mode="all")
        c = Chainer(min_cnt=1, min_score=1)

        pipe = (s | f) | c
        assert isinstance(pipe, ChainPipeline) and isinstance(pipe, Pipeline) and isinstance(pipe, Tool)
        assert len(pipe.steps) == 3 and pipe.tools == (s, f, c)
        assert pipe.in_type is Seqs and pipe.out_type is Chains
        assert Pipeline.chain(s, f, c) == pipe

        seqs = _make_orf_contigs()
        chains = pipe(seqs)
        assert isinstance(chains, Chains) and len(chains) > 0

        p_path = tmp_path / "seed_chain.bacz"
        pipe.save(p_path)
        restored = Pipeline.load(p_path)
        assert restored == pipe
        assert restored(seqs) == chains

    def test_sketch_to_phylo_and_orf_to_hmm_pipelines(self, tmp_path: Path) -> None:
        dna = _make_divergent_dna(n=4, length=600)
        phylo_pipe = FracMinHashSketcher(k=11, scaled=1) | SketchDistancer(k=11) | NeighborJoining()
        assert phylo_pipe.in_type is Seqs and phylo_pipe.out_type is PhyloTrees
        trees = phylo_pipe(dna)
        assert isinstance(trees, PhyloTrees) and len(trees) == 1

        sparse_dist = (FracMinHashSketcher(k=11, scaled=1) | SketchDistancer(k=11, max_distance=0.5))(dna)
        assert isinstance(sparse_dist, DistanceMatrices) and len(sparse_dist) == 1

        contigs = _make_orf_contigs()
        assert Translator().init_met is True
        ttg_pipe = OrfFinder(min_length=15, include_partial=False) | Translator()
        assert ttg_pipe(Seqs.from_parts([b"c1"], [b"TTGGCTGAAGGCTAA"]))[0].seq.tobytes() == b"MAEG"
        prots = Translator()(OrfFinder(min_length=30)(contigs))
        hmms = HmmProfiles.from_seqs(prots[:2])
        bound_hmm = HmmAligner(max_evalue=10.0).bind_queries(hmms)
        assert isinstance(bound_hmm, BoundTool)
        assert bound_hmm.in_type is Seqs and bound_hmm.out_type is HmmHits

        hmm_pipe = OrfFinder(min_length=30) | Translator() | bound_hmm
        assert hmm_pipe.in_type is Seqs and hmm_pipe.out_type is HmmHits
        hits = hmm_pipe(contigs)
        assert isinstance(hits, HmmHits) and len(hits) > 0

        # Single .bacz artifact embeds the entire pipeline + HmmProfiles database!
        model_path = tmp_path / "orf_hmm_model.bacz"
        hmm_pipe.save(model_path)
        loaded = Pipeline.load(model_path)
        assert loaded == hmm_pipe
        assert loaded(contigs) == hits

    def test_declarative_sequential_and_branching_pipelines(self) -> None:
        assert _SeedChainDeclPipeline.input_type is Seqs
        assert _SeedChainDeclPipeline.output_type is Chains
        decl = _SeedChainDeclPipeline()
        assert len(decl.tools) == 3
        seqs = _make_orf_contigs()
        assert decl(seqs) == (decl.seeder | decl.finder | decl.chainer)(seqs)
        assert _SeedChainDeclPipeline.from_bytes(decl.to_bytes()) == decl

        # Branching SeqClusterer hierarchy inherits Pipeline[Seqs, Clusters]
        assert issubclass(SeqClusterer, Pipeline)
        assert SeqClusterer.input_type is Seqs and SeqClusterer.output_type is Clusters
        sc = SeederClusterer()
        sk = SketcherClusterer()
        al = AlignerClusterer(seeder=MinimizerSeeder(k=9, w=2), chainer=Chainer())
        assert len(sc.tools) == 2 and len(sk.tools) == 2 and len(al.tools) == 4
        assert AlignerClusterer.from_bytes(al.to_bytes()) == al

        # Negative validation checks
        with pytest.raises(TypeError, match="Cannot pipe"):
            _ = OrfFinder() | Chainer()
        with pytest.raises(TypeError, match="binary"):
            _ = MinimizerSeeder() | PairwiseAligner()
        with pytest.raises(TypeError, match="binary"):
            _ = PairwiseAligner() | Chainer()
        with pytest.raises(TypeError, match="Incompatible sequential Pipeline"):

            class _BadSeqPipe(Pipeline):
                a: OrfFinder = OrfFinder()
                b: Chainer = Chainer()

        with pytest.raises(TypeError, match="optional"):

            class _BadOptPipe(Pipeline):
                a: OrfFinder | None = OrfFinder()

    def test_bound_tool_validation_and_roundtrip(self) -> None:
        seqs = _make_orf_contigs()
        bound_pa = PairwiseAligner().bind_queries(seqs[:2])
        assert bound_pa.in_type is Seqs and bound_pa.out_type is PairwiseAligner.output_type
        assert BoundTool.from_bytes(bound_pa.to_bytes()) == bound_pa

        motifs = Motifs.from_seqs(Seqs.from_parts([b"m0"], [b"ATGAAAGCT"]))
        bound_ms = MotifScanner(pvalue=0.1).bind_targets(motifs)
        assert bound_ms.in_type is Seqs and len(bound_ms(seqs)) > 0

        with pytest.raises(TypeError, match="cannot be bound"):
            OrfFinder().bind_queries(seqs)
        with pytest.raises(TypeError, match="expects Motifs"):
            MotifScanner().bind_targets(seqs)

    def test_out_of_core_stream_and_to_store_index_shifting(self, tmp_path: Path) -> None:
        contigs = _make_orf_contigs()
        c_store_path = tmp_path / "contigs.bacz"
        BatchStore.from_batch(c_store_path, contigs, row_group_size=2).close()

        # 1. Unary 1-to-Many OrfFinder global contig_indices shift
        orf_finder = OrfFinder(min_length=30)
        expected_orfs = orf_finder(contigs)
        with BatchStore.open(c_store_path) as src_store:
            out_orfs_store = orf_finder.to_store(src_store, tmp_path / "orfs.bacz", row_group_size=3)
            with out_orfs_store:
                got_orfs = out_orfs_store.to_batch()
        assert isinstance(got_orfs, Orfs)
        assert np.array_equal(got_orfs.contig_indices, expected_orfs.contig_indices)
        assert got_orfs.intervals == expected_orfs.intervals
        assert got_orfs.seqs.lengths.tolist() == expected_orfs.seqs.lengths.tolist()

        # 2. Multi-stage Seqs -> Seeds -> Bound Anchors -> Chainer (query_indices shifted once, never double-shifted!)
        seeder = MinimizerSeeder(k=9, w=2)
        db_seeds = seeder(contigs[:2])
        chain_pipe = seeder | AnchorFinder(k=9, mode="all").bind_targets(db_seeds) | Chainer(min_cnt=1, min_score=1)
        expected_chains = chain_pipe(contigs)
        with BatchStore.open(c_store_path) as src_store:
            with chain_pipe.to_store(src_store, tmp_path / "chains.bacz", row_group_size=2) as ch_store:
                got_chains = ch_store.to_batch()
        assert got_chains == expected_chains

        # 3. Multi-stage 1-to-Many OrfFinder -> Translator -> Bound HmmAligner (target_indices track global ORF index!)
        hmms = HmmProfiles.from_seqs(Translator()(expected_orfs)[:2])
        hmm_pipe = (
            orf_finder | Translator() | HmmAligner(max_evalue=10.0, db_size=len(expected_orfs)).bind_queries(hmms)
        )
        expected_hits = hmm_pipe(contigs)
        with BatchStore.open(c_store_path) as src_store:
            with hmm_pipe.to_store(src_store, tmp_path / "hits.bacz", row_group_size=2) as h_store:
                got_hits = h_store.to_batch()
        exp_ord = np.lexsort(
            (expected_hits.target_intervals.starts, expected_hits.target_indices, expected_hits.query_indices)
        )
        got_ord = np.lexsort((got_hits.target_intervals.starts, got_hits.target_indices, got_hits.query_indices))
        got_s, exp_s = got_hits[got_ord], expected_hits[exp_ord]
        assert got_s.replace(c_evalues=exp_s.c_evalues) == exp_s
        assert bool(np.all(got_s.c_evalues <= exp_s.c_evalues))

        # 4. Streamable multi-matrix NeighborJoining across DistanceMatrices Row Groups
        u_dist = np.array([[0.0, 0.2, 0.9], [0.2, 0.0, 0.9], [0.9, 0.9, 0.0]], dtype=np.float64)
        a_dist = np.array([[0.0, 0.4, 0.7], [0.4, 0.0, 0.6], [0.7, 0.6, 0.0]], dtype=np.float64)
        dms = DistanceMatrices.from_dense([u_dist, a_dist, u_dist], taxon_ids=[1, 2, 3])
        dm_path = tmp_path / "dms.bacz"
        BatchStore.from_batch(dm_path, dms, row_group_size=1).close()
        nj = NeighborJoining(root_midpoint=True)
        with BatchStore.open(dm_path) as dm_store:
            with nj.to_store(dm_store, tmp_path / "trees.bacz", row_group_size=2) as t_store:
                assert t_store.to_batch() == nj(dms)

        # 5. Streamable guards reject non-streamable all-vs-all tools & single-genome GeneFinder without writing dest
        blocked_out = tmp_path / "blocked.bacz"
        for non_stream in (SeederClusterer(), SketchDistancer(), GeneFinder(meta=False), AnchorFinder()):
            assert not non_stream.is_streamable
            with pytest.raises(TypeError, match="not streamable"):
                non_stream.to_store([contigs], blocked_out)
        assert not blocked_out.exists()
        assert GeneFinder(meta=True).is_streamable
