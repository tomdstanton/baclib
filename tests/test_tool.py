r"""Unit tests for `Tool[In, Out]` callable engine contracts, `input_type`/`output_type`, `kw_only=True`, and `.bacz` round-trips."""

from abc import ABC
from typing import Any

import numpy as np
import pytest

from baclib.graph.clustering import GreedyCoverClusterer, LeidenClusterer, MarkovClusterer
from baclib.graph.matching import GraphMatchings, SparseFAQ
from baclib.graph.models import Graphs
from baclib.interval import Intervals
from baclib.math.clustering import Clusters
from baclib.phylo.inference import UPGMA, NeighborJoining, RobinsonFoulds, SupportAnnotator
from baclib.phylo.models import DistanceMatrices, PhyloTrees
from baclib.pipeline import Tool
from baclib.seq.align.anchors import AnchorFinder, Anchors
from baclib.seq.align.chaining import Chainer, Chains
from baclib.seq.align.hmm import HmmAligner, HmmHits, HmmProfiles
from baclib.seq.align.motif import MotifHits, MotifScanner
from baclib.seq.align.pairwise import PairwiseAligner, PairwiseAlignments
from baclib.seq.align.profile import ProfileAligner
from baclib.seq.clustering import AlignerClusterer, SeederClusterer, SketcherClusterer
from baclib.seq.gene import GeneFinder, Genes
from baclib.seq.kmers.seeds import MinimizerSeeder, ProfileSeeder, RandstrobeSeeder, Seeds, SyncmerSeeder
from baclib.seq.kmers.sketches import FracMinHashSketcher, MinHashSketcher, SketchDistancer, Sketches
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.orf import OrfFinder, Orfs, Translator
from baclib.struct import Batch, RaggedBatch

_ALL_TOOLS: tuple[tuple[type[Tool[Any, Any]], Any, type[Batch[Any]]], ...] = (
    (OrfFinder, Seqs, Orfs),
    (Translator, Seqs | Orfs, Seqs),
    (GeneFinder, Seqs, Genes),
    (MinimizerSeeder, Seqs, Seeds),
    (SyncmerSeeder, Seqs, Seeds),
    (RandstrobeSeeder, Seqs, Seeds),
    (ProfileSeeder, Motifs, Seeds),
    (FracMinHashSketcher, Seqs, Sketches),
    (MinHashSketcher, Seqs, Sketches),
    (SketchDistancer, Sketches, DistanceMatrices),
    (SeederClusterer, Seqs, Clusters),
    (SketcherClusterer, Seqs, Clusters),
    (AlignerClusterer, Seqs, Clusters),
    (LeidenClusterer, Graphs, Clusters),
    (MarkovClusterer, Graphs, Clusters),
    (GreedyCoverClusterer, Graphs, Clusters),
    (AnchorFinder, Seeds | tuple[Seeds, Seeds], Anchors),
    (Chainer, Anchors, Chains),
    (PairwiseAligner, tuple[Seqs, Seqs], PairwiseAlignments),
    (ProfileAligner, tuple[Motifs, Seqs], PairwiseAlignments),
    (HmmAligner, tuple[HmmProfiles, Seqs], HmmHits),
    (MotifScanner, tuple[Seqs, Motifs], MotifHits),
    (SparseFAQ, Graphs | tuple[Graphs, Graphs], GraphMatchings),
    (UPGMA, DistanceMatrices, PhyloTrees),
    (NeighborJoining, DistanceMatrices, PhyloTrees),
    (RobinsonFoulds, PhyloTrees, DistanceMatrices),
    (SupportAnnotator, tuple[PhyloTrees, PhyloTrees], PhyloTrees),
)


class TestToolContract:
    @pytest.mark.parametrize(("tool_cls", "expected_in", "expected_out"), _ALL_TOOLS)
    def test_builtin_tools_inherit_tool_and_bind_io_types(
        self, tool_cls: type[Tool[Any, Any]], expected_in: Any, expected_out: type[Batch[Any]]
    ) -> None:
        assert issubclass(tool_cls, Tool)
        assert tool_cls.input_type == expected_in
        assert tool_cls.output_type is expected_out
        inst = tool_cls()
        assert inst.in_type == expected_in
        assert inst.out_type is expected_out
        assert isinstance(inst.out_type.empty(), expected_out)

    def test_kw_only_default_and_subclass_required_field(self) -> None:
        with pytest.raises(TypeError):
            GeneFinder(True)  # ty:ignore[too-many-positional-arguments]

        with pytest.raises(TypeError):
            OrfFinder(90)  # ty:ignore[too-many-positional-arguments]

        class CustomBaseTool(Tool[Intervals, Intervals], ABC):
            scale: int = 2

        class CustomChildTool(CustomBaseTool):
            offset: int

            def __call__(self, x: Intervals) -> Intervals:
                return Intervals(
                    starts=x.starts * self.scale + self.offset,
                    ends=x.ends * self.scale + self.offset,
                    strands=x.strands,
                )

        assert CustomChildTool.input_type is Intervals
        assert CustomChildTool.output_type is Intervals
        with pytest.raises(TypeError):
            CustomChildTool(10)  # ty:ignore[missing-argument, too-many-positional-arguments]
        tool = CustomChildTool(offset=5)
        assert tool.scale == 2 and tool.offset == 5
        iv = Intervals(starts=[1], ends=[4], strands=[1])
        out = tool(iv)
        assert list(out.starts) == [7] and list(out.ends) == [13]

    def test_replace_and_bacz_config_roundtrip(self) -> None:
        finder = GeneFinder(meta=True, min_gene=120)
        tuned = finder.replace(min_gene=150, closed=True)
        assert tuned.meta is True and tuned.min_gene == 150 and tuned.closed is True
        raw = tuned.to_bytes()
        restored = GeneFinder.from_bytes(raw)
        assert restored == tuned

        leiden = LeidenClusterer(resolution=0.75, seed=99)
        assert LeidenClusterer.from_bytes(leiden.to_bytes()) == leiden

    def test_enforces_call_and_concrete_batch_io_types(self) -> None:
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
