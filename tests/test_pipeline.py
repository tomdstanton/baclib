r"""Tests for `Tool[In, Out]` contracts, `Pipeline`, `ChainPipeline`, `BoundTool`, declarative pipelines, and out-of-core streaming."""

from abc import ABC
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from baclib.coloring import EquivalenceClasses
from baclib.graph.clustering import GreedyCoverClusterer, LeidenClusterer, MarkovClusterer
from baclib.graph.matching import GraphMatchings, SparseFAQ
from baclib.graph.models import Graphs
from baclib.interval import Intervals
from baclib.io.store import BatchStore
from baclib.math.clustering import Clusters
from baclib.phylo.inference import UPGMA, NeighborJoining, RobinsonFoulds, SupportAnnotator
from baclib.phylo.models import DistanceMatrices, PhyloTrees
from baclib.pipeline import BoundTool, ChainPipeline, Pipeline, Tool
from baclib.seq.align.anchors import AnchorFinder, Anchors
from baclib.seq.align.chaining import Chainer, Chains
from baclib.seq.align.hmm import HmmAligner, HmmHits, HmmProfiles
from baclib.seq.align.motif import MotifHits, MotifScanner
from baclib.seq.align.pairwise import PairwiseAligner, PairwiseAlignments, PairwiseSearcher
from baclib.seq.align.profile import ProfileAligner, ProfileSearcher
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.assembly import Assemblies
from baclib.seq.clustering import AlignerClusterer, SeederClusterer, SeqClusterer, SketcherClusterer
from baclib.seq.gene import GeneFinder, Genes
from baclib.seq.genome import Genomes
from baclib.seq.kmers.seeds import (
    ColoredSeeds,
    MinimizerSeeder,
    ProfileSeeder,
    Pseudoaligner,
    RandstrobeSeeder,
    Seeds,
    SyncmerSeeder,
)
from baclib.seq.kmers.sketches import (
    ColoredSketches,
    FracMinHashSketcher,
    MinHashSketcher,
    SketchDistancer,
    Sketches,
)
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.orf import OrfFinder, Orfs, Translator
from baclib.struct import Batch, RaggedBatch

_ALL_TOOLS: tuple[tuple[type[Tool[Any, Any]], Any, type[Batch[Any]]], ...] = (
    (OrfFinder, Seqs | AnnotatedSeqs | Assemblies, Orfs),
    (Translator, Seqs | Orfs | AnnotatedSeqs | Genomes, Seqs),
    (GeneFinder, Seqs | AnnotatedSeqs | Assemblies, Genes),
    (MinimizerSeeder, Seqs, Seeds),
    (SyncmerSeeder, Seqs, Seeds),
    (RandstrobeSeeder, Seqs, Seeds),
    (ProfileSeeder, Motifs, Seeds),
    (FracMinHashSketcher, Seqs, Sketches),
    (MinHashSketcher, Seqs, Sketches),
    (SketchDistancer, Sketches, DistanceMatrices),
    (Pseudoaligner, tuple[Seeds | Sketches, ColoredSeeds | ColoredSketches], EquivalenceClasses),
    (SeederClusterer, Seqs, Clusters),
    (SketcherClusterer, Seqs, Clusters),
    (AlignerClusterer, Seqs, Clusters),
    (LeidenClusterer, Graphs, Clusters),
    (MarkovClusterer, Graphs, Clusters),
    (GreedyCoverClusterer, Graphs, Clusters),
    (AnchorFinder, Seeds | tuple[Seeds, Seeds], Anchors),
    (Chainer, Anchors, Chains),
    (PairwiseAligner, tuple[Seqs, Seqs], PairwiseAlignments),
    (PairwiseSearcher, tuple[Seqs, Seqs], PairwiseAlignments),
    (ProfileAligner, tuple[Motifs, Seqs], PairwiseAlignments),
    (ProfileSearcher, tuple[Seqs | Motifs, Seqs], PairwiseAlignments),
    (HmmAligner, tuple[HmmProfiles | Seqs | Motifs, Seqs], HmmHits),
    (MotifScanner, tuple[Motifs, Seqs], MotifHits),
    (SparseFAQ, Graphs | tuple[Graphs, Graphs], GraphMatchings),
    (UPGMA, DistanceMatrices, PhyloTrees),
    (NeighborJoining, DistanceMatrices, PhyloTrees),
    (RobinsonFoulds, PhyloTrees, DistanceMatrices),
    (SupportAnnotator, tuple[PhyloTrees, PhyloTrees], PhyloTrees),
)


class _SeedChainDeclPipeline(Pipeline):
    seeder: MinimizerSeeder = MinimizerSeeder(k=9, w=2)
    finder: AnchorFinder = AnchorFinder(k=9, mode="all")
    chainer: Chainer = Chainer(min_cnt=1, min_score=1)


def _make_orf_contigs() -> Seqs[Any]:
    orf_a = b"ATGAAAGCTTTCGGTCGCGAAGTTGCTCTGAAACTGATTGATCCGGTTCGTAAAGAATAA"
    orf_b = b"ATGGATGCTCGCTACAAACCGTTTGACGAAATTCTGAATCAGTGGGTCAAACGTTTCTGA"
    pad = b"CCCCCCC"
    return Seqs.from_parts(
        [b"c0", b"c1", b"c2", b"c3", b"c4", b"c5"],
        [
            pad + orf_a + pad,
            pad + orf_b + pad + orf_a + pad,
            b"C" * 15,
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
        pos = rng.choice(length, size=10 + i * 25, replace=False)
        mut[pos] = (mut[pos] + 1) % 4
        parts.append(bases[mut].tobytes())
    return Seqs.from_parts([f"g{i}".encode() for i in range(n)], parts)


class TestToolContract:
    @pytest.mark.parametrize(("tool_cls", "expected_in", "expected_out"), _ALL_TOOLS)
    def test_builtin_tools_inherit_tool_and_bind_io_types(
        self, tool_cls: type[Tool[Any, Any]], expected_in: Any, expected_out: type[Batch[Any]]
    ) -> None:
        assert issubclass(tool_cls, Tool) and not hasattr(Tool, "_call_bound")
        assert tool_cls.input_type == expected_in and tool_cls.output_type is expected_out
        inst = tool_cls()
        assert inst.input_type == expected_in and inst.output_type is expected_out
        assert isinstance(inst.output_type.empty(), expected_out)

    def test_kw_only_subclassing_replace_and_type_guards(self) -> None:
        with pytest.raises(TypeError):
            GeneFinder(True)  # ty:ignore[too-many-positional-arguments]
        with pytest.raises(TypeError):
            OrfFinder(90)  # ty:ignore[too-many-positional-arguments]

        tuned = GeneFinder(meta=True, min_gene=120).replace(min_gene=150, closed=True)
        assert tuned.meta is True and tuned.min_gene == 150 and tuned.closed is True
        assert GeneFinder.from_bytes(tuned.to_bytes()) == tuned

        class CustomBaseTool(Tool[Intervals, Intervals], ABC):
            scale: int = 2

        class CustomChildTool(CustomBaseTool):
            offset: int

            def __call__(self, x: Intervals) -> Intervals:
                return Intervals(x.starts * self.scale + self.offset, x.ends * self.scale + self.offset, x.strands)

        assert CustomChildTool.input_type is Intervals and CustomChildTool.output_type is Intervals
        with pytest.raises(TypeError):
            CustomChildTool(10)  # ty:ignore[missing-argument, too-many-positional-arguments]
        out = CustomChildTool(offset=5)(
            Intervals(np.array([1], np.int32), np.array([4], np.int32), np.array([1], np.int8))
        )
        assert out.starts.tolist() == [7] and out.ends.tolist() == [13]

        class MissingCallTool(Tool[Intervals, Intervals]):
            pass

        with pytest.raises(TypeError, match="abstract"):
            MissingCallTool()  # ty:ignore[abstract-class-instantiation]

        with pytest.raises(TypeError, match="output_type"):

            class UnboundOutTool(Tool[Intervals, Batch[Any]]):
                def __call__(self, x: Intervals) -> Batch[Any]:
                    return x

        with pytest.raises(TypeError, match="output_type"):

            class RaggedOutTool(Tool[Intervals, RaggedBatch[Any]]):
                def __call__(self, x: Intervals) -> RaggedBatch[Any]:
                    return Clusters.empty()

        with pytest.raises(TypeError, match="input_type"):

            class NonBatchInTool(Tool[np.ndarray[Any, Any], Intervals]):
                def __call__(self, x: np.ndarray[Any, Any]) -> Intervals:
                    return Intervals.empty()

        with pytest.raises(TypeError, match="input_type"):

            class PrimitiveInTool(Tool[int, Intervals]):
                def __call__(self, x: int) -> Intervals:
                    return Intervals.empty()

        with pytest.raises(TypeError, match="output_type"):

            class UnparameterizedTool(Tool):
                def __call__(self, x: Intervals) -> Intervals:
                    return x


class TestPipelineArchitecture:
    def test_chain_pipeline_composition_flattening_and_bacz_roundtrip(self, tmp_path: Path) -> None:
        s, f, c = MinimizerSeeder(k=9, w=2), AnchorFinder(k=9, mode="all"), Chainer(min_cnt=1, min_score=1)
        pipe = (s | f) | c
        assert isinstance(pipe, ChainPipeline) and isinstance(pipe, Pipeline) and isinstance(pipe, Tool)
        assert len(pipe.steps) == 3 and pipe.tools == (s, f, c)
        assert pipe.input_type is Seqs and pipe.output_type is Chains and Pipeline.chain(s, f, c) == pipe

        seqs = _make_orf_contigs()
        chains = pipe(seqs)
        assert isinstance(chains, Chains) and len(chains) > 0

        p_path = tmp_path / "seed_chain.bacz"
        pipe.save(p_path)
        restored = Pipeline.load(p_path)
        assert restored == pipe and restored(seqs) == chains

    def test_sketch_to_phylo_and_orf_to_hmm_pipelines(self, tmp_path: Path) -> None:
        dna = _make_divergent_dna(n=4, length=600)
        phylo_pipe = FracMinHashSketcher(k=11, scaled=1) | SketchDistancer(k=11) | NeighborJoining()
        assert phylo_pipe.input_type is Seqs and phylo_pipe.output_type is PhyloTrees
        trees = phylo_pipe(dna)
        assert isinstance(trees, PhyloTrees) and len(trees) == 1

        sparse_dist = (FracMinHashSketcher(k=11, scaled=1) | SketchDistancer(k=11, max_distance=0.5))(dna)
        assert isinstance(sparse_dist, DistanceMatrices) and len(sparse_dist) == 1

        contigs = _make_orf_contigs()
        assert Translator().init_met is True
        ttg_pipe = OrfFinder(min_length=15, include_partial=False) | Translator()
        assert ttg_pipe(Seqs.from_parts([b"c1"], [b"TTGGCTGAAGGCTAA"]))[0].seq.tobytes() == b"MAEG"
        prots = Translator()(OrfFinder(min_length=30)(contigs))
        bound_hmm = HmmAligner(max_evalue=10.0).bind_queries(HmmProfiles.from_seqs(prots[:2]))
        assert isinstance(bound_hmm, BoundTool) and bound_hmm.input_type is Seqs and bound_hmm.output_type is HmmHits

        hmm_pipe = OrfFinder(min_length=30) | Translator() | bound_hmm
        hits = hmm_pipe(contigs)
        assert isinstance(hits, HmmHits) and len(hits) > 0

        model_path = tmp_path / "orf_hmm_model.bacz"
        hmm_pipe.save(model_path)
        loaded = Pipeline.load(model_path)
        assert loaded == hmm_pipe and loaded(contigs) == hits

    def test_declarative_branching_and_bound_tool_validation(self) -> None:
        assert _SeedChainDeclPipeline.input_type is Seqs and _SeedChainDeclPipeline.output_type is Chains
        decl = _SeedChainDeclPipeline()
        seqs = _make_orf_contigs()
        assert len(decl.tools) == 3 and decl(seqs) == (decl.seeder | decl.finder | decl.chainer)(seqs)
        assert _SeedChainDeclPipeline.from_bytes(decl.to_bytes()) == decl

        assert (
            issubclass(SeqClusterer, Pipeline)
            and SeqClusterer.input_type is Seqs
            and SeqClusterer.output_type is Clusters
        )
        al = AlignerClusterer(seeder=MinimizerSeeder(k=9, w=2), chainer=Chainer())
        assert len(SeederClusterer().tools) == 2 and len(SketcherClusterer().tools) == 2 and len(al.tools) == 4
        assert AlignerClusterer.from_bytes(al.to_bytes()) == al

        bound_pa = PairwiseAligner().bind_queries(seqs[:2])
        assert bound_pa.input_type is Seqs and bound_pa.output_type is PairwiseAligner.output_type
        assert BoundTool.from_bytes(bound_pa.to_bytes()) == bound_pa
        motifs = Motifs.from_seqs(Seqs.from_parts([b"m0"], [b"ATGAAAGCT"]))
        assert len(MotifScanner(max_pvalue=0.1).bind_queries(motifs)(seqs)) > 0

        with pytest.raises(TypeError, match="Cannot pipe"):
            _ = OrfFinder() | Chainer()
        with pytest.raises(TypeError, match="binary"):
            _ = MinimizerSeeder() | PairwiseAligner()
        with pytest.raises(TypeError, match="binary"):
            _ = PairwiseAligner() | Chainer()
        with pytest.raises(TypeError, match="cannot be bound"):
            OrfFinder().bind_queries(seqs)
        with pytest.raises(TypeError, match="expects Motifs"):
            MotifScanner().bind_queries(seqs)
        with pytest.raises(TypeError, match="Incompatible sequential Pipeline"):

            class _BadSeqPipe(Pipeline):
                a: OrfFinder = OrfFinder()
                b: Chainer = Chainer()

        with pytest.raises(TypeError, match="optional"):

            class _BadOptPipe(Pipeline):
                a: OrfFinder | None = OrfFinder()

    def test_out_of_core_stream_and_to_store_index_shifting(self, tmp_path: Path) -> None:
        contigs = _make_orf_contigs()
        orf_finder = OrfFinder(min_length=30)
        expected_orfs = orf_finder(contigs)
        seeder = MinimizerSeeder(k=9, w=2)
        chain_pipe = (
            seeder | AnchorFinder(k=9, mode="all").bind_targets(seeder(contigs[:2])) | Chainer(min_cnt=1, min_score=1)
        )
        expected_chains = chain_pipe(contigs)
        hmms = HmmProfiles.from_seqs(Translator()(expected_orfs)[:2])
        hmm_pipe = (
            orf_finder | Translator() | HmmAligner(max_evalue=10.0, db_size=len(expected_orfs)).bind_queries(hmms)
        )
        expected_hits = hmm_pipe(contigs)

        with BatchStore.from_batch(tmp_path / "contigs.bacz", contigs, row_group_size=2) as src_store:
            with orf_finder.to_store(src_store, tmp_path / "orfs.bacz", row_group_size=3) as out_orfs_store:
                got_orfs = out_orfs_store.to_batch()
            with chain_pipe.to_store(src_store, tmp_path / "chains.bacz", row_group_size=2) as ch_store:
                assert ch_store.to_batch() == expected_chains
            with hmm_pipe.to_store(src_store, tmp_path / "hits.bacz", row_group_size=2) as h_store:
                got_hits = h_store.to_batch()

        assert isinstance(got_orfs, Orfs) and np.array_equal(got_orfs.contig_indices, expected_orfs.contig_indices)
        assert got_orfs.intervals == expected_orfs.intervals
        assert got_orfs.seqs.lengths.tolist() == expected_orfs.seqs.lengths.tolist()

        exp_ord = np.lexsort(
            (expected_hits.target_intervals.starts, expected_hits.target_indices, expected_hits.query_indices)
        )
        got_ord = np.lexsort((got_hits.target_intervals.starts, got_hits.target_indices, got_hits.query_indices))
        got_s, exp_s = got_hits[got_ord], expected_hits[exp_ord]
        assert got_s.replace(c_evalues=exp_s.c_evalues) == exp_s and bool(np.all(got_s.c_evalues <= exp_s.c_evalues))

        u_dist = np.array([[0.0, 0.2, 0.9], [0.2, 0.0, 0.9], [0.9, 0.9, 0.0]], dtype=np.float64)
        a_dist = np.array([[0.0, 0.4, 0.7], [0.4, 0.0, 0.6], [0.7, 0.6, 0.0]], dtype=np.float64)
        dms = DistanceMatrices.from_dense([u_dist, a_dist, u_dist], taxon_ids=[1, 2, 3])
        nj = NeighborJoining(root_midpoint=True)
        with BatchStore.from_batch(tmp_path / "dms.bacz", dms, row_group_size=1) as dm_store:
            with nj.to_store(dm_store, tmp_path / "trees.bacz", row_group_size=2) as t_store:
                assert t_store.to_batch() == nj(dms)

        blocked_out = tmp_path / "blocked.bacz"
        for non_stream in (SeederClusterer(), SketchDistancer(), GeneFinder(meta=False), AnchorFinder()):
            assert not non_stream.is_streamable
            with pytest.raises(TypeError, match="not streamable"):
                non_stream.to_store([contigs], blocked_out)
        assert not blocked_out.exists() and GeneFinder(meta=True).is_streamable
