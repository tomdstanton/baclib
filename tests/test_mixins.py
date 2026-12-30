r"""Tests for orthogonal zero-slot mixins (`LocusBase`, `KeyedBase`, `PairHitsBase`, `PairMatchBase`, `MappedBase`, `AlignedBase`)."""

from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from baclib.client.bigsdb import AlleleHit, AlleleHits, SchemeProfiles
from baclib.client.kegg import KeggEntries, KeggEntry, KeggOrganism, KeggOrganisms
from baclib.client.ncbi import AssemblyReports
from baclib.client.pathogenwatch import PathogenwatchCollection, PathogenwatchCollections
from baclib.client.plsdb import PlsdbPlasmids
from baclib.client.prodoric import Regulons
from baclib.client.uniprot import UniProtEntries, UniProtEntry
from baclib.graph.matching import GraphMatching, GraphMatchings
from baclib.graph.pathway import Pathway, Pathways
from baclib.graph.walks import Walk, Walks
from baclib.hashing import KeyedBase
from baclib.interval import Interval, Intervals, LocusBase, Strand
from baclib.io.store import BatchStore
from baclib.math.sparse import PairHitsBase
from baclib.seq.align.anchors import Anchors
from baclib.seq.align.base import AlignedBase, MappedBase, PairMatchBase
from baclib.seq.align.chaining import Chain, Chains
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.hmm import HmmHit, HmmHits
from baclib.seq.align.mapper import Breakpoint, Breakpoints
from baclib.seq.align.motif import MotifHit, MotifHits
from baclib.seq.align.pairwise import PairwiseAligner, PairwiseAlignment, PairwiseAlignments
from baclib.seq.align.pileup import Indel, Indels, IntervalCoverage, IntervalCoverages, Pileups
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assemblies
from baclib.seq.gene import Genes
from baclib.seq.genome import Genomes
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.orf import Orfs
from baclib.seq.reads.models import Reads
from baclib.seq.variants import Variant, Variants
from baclib.struct import Batch, Column, View
from baclib.suffix import SuffixArray
from baclib.types import Types


class _LocusRow(View["_LocusTable"]):
    __slots__ = ()
    _batch: _LocusTable
    name: Column[bytes] = Column("names", bytes)
    score: Column[int] = Column("scores", int)


class _LocusTable(Batch[_LocusRow], KeyedBase):
    _key_field: ClassVar[str] = "names"
    names: Types.BytesArray
    scores: Types.Int32Array


def test_locus_base_multi_contig_overlaps_filter_and_extraction() -> None:
    seqs = Seqs.from_parts(
        [b"NC_000913_c0", b"NC_000913_c1"],
        [b"AAAAATGCCCGGGTTTTAGAAAA", b"CCCCATGGGGAAATAGCCCC"],
    )
    genes = Genes(
        intervals=Intervals(
            starts=np.array([4, 4], dtype=np.int32),
            ends=np.array([19, 16], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
        ),
        seqs=Seqs.from_parts([b"dnaA", b"recA"], [b"ATGCCCGGGTTTTAG", b"CTATTTCCCCAT"]),
        contig_indices=np.array([0, 1], dtype=np.uint32),
        scores=np.array([25.0, -2.0], dtype=np.float32),
        translation_tables=np.array([11, 11], dtype=np.uint8),
    )
    variants = Variants.from_list(
        [
            Variant(0, 6, b"G", b"A", qual=40.0),
            Variant(0, 21, b"A", b"T", qual=35.0),
            Variant(1, 10, b"A", b"G", qual=50.0),
            Variant(1, 18, b"C", b"G", qual=30.0),
        ]
    )
    assert isinstance(genes, LocusBase) and isinstance(variants, LocusBase)
    assert genes.starts.tolist() == [4, 4] and genes.ends.tolist() == [19, 16]
    assert genes.strands.tolist() == [int(Strand.FORWARD), int(Strand.REVERSE)]
    assert genes[:1].intervals == Intervals(np.array([4], np.int32), np.array([19], np.int32), np.array([1], np.int8))

    v_idx, g_idx = variants.overlaps(genes)
    assert v_idx.tolist() == [0, 2] and g_idx.tolist() == [0, 1]
    assert variants.overlapping(genes).positions.tolist() == [6, 10]
    assert variants.overlapping(genes, invert=True).positions.tolist() == [21, 18]

    feats = Features.from_list(
        [
            Feature(FeatureKey.CDS, Interval(4, 19, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"dnaA"})),
            Feature(FeatureKey.CDS, Interval(0, 3, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"igr"})),
        ]
    )
    assert isinstance(feats, LocusBase)
    with pytest.raises(ValueError, match="seq_ids_self/seq_ids_other"):
        feats.overlaps(genes)
    fa, ga = feats.overlaps(genes, seq_ids_self=np.array([0, 0], dtype=np.int32))
    assert fa.tolist() == [0] and ga.tolist() == [0]

    extracted = genes.extract_sequences(seqs, new_ids=[b"g0", b"g1"])
    assert bytes(extracted[b"g0"].seq) == b"ATGCCCGGGTTTTAG"
    assert bytes(extracted[b"g1"].seq) == b"CTATTTCCCCAT"
    reads = Reads.from_parts([b"r0"], [seqs[0].seq.tobytes()], [b"I" * 23], phred_offset=33)
    sub_reads = feats.extract_sequences(reads)
    assert isinstance(sub_reads, Reads) and bytes(sub_reads[0].seq) == b"ATGCCCGGGTTTTAG"
    assert len(sub_reads[0].qual) == 15


def test_locus_base_synthesized_indels_breakpoints_scheduling_and_assembly() -> None:
    fwd, rev = Strand.FORWARD, Strand.REVERSE
    orfs = Orfs(intervals=Intervals.unstranded([10, 50], [40, 80]), contig_indices=np.array([0, 1], np.uint32))
    indels = Indels.from_list([Indel(0, 20, 0, b"AT", 4, 3), Indel(0, 45, 2, b"", 2, 2), Indel(1, 60, 0, b"G", 5, 5)])
    assert indels.overlapping(orfs).positions.tolist() == [20, 60]
    assert indels.overlapping(orfs, invert=True).positions.tolist() == [45] and indels.lengths.tolist() == [2, 0, 1]

    bps = Breakpoints.from_list(
        [Breakpoint(0, 25, 3, 0, 1, 20.0, 4.0, 0.2), Breakpoint(0, 90, 0, 4, 0, 18.0, 3.5, 0.2)]
    )
    assert bps.overlapping(orfs).positions.tolist() == [25]

    mhits = MotifHits.from_list(
        [
            MotifHit(0, 0, Interval(20, 32, fwd), score=-1.5, pvalue=1e-3, qvalue=1e-2),
            MotifHit(0, 0, Interval(20, 32, rev), score=-2.5, pvalue=2e-3, qvalue=2e-2),
            MotifHit(0, 1, Interval(60, 72, fwd), score=-0.5, pvalue=5e-4, qvalue=5e-3),
        ]
    )
    assert len(mhits.select_non_overlapping(strand_aware=False)) == 2
    assert len(mhits.select_non_overlapping(strand_aware=True)) == 3

    covs = IntervalCoverages.from_list([IntervalCoverage(0, Interval(10, 40, fwd), 15.0, 1.0, 10.0)])
    ahits = AlleleHits.from_list([AlleleHit(b"wzy", b"1", 99.5, 30, b"c0", Interval(10, 40, fwd))])
    assert covs.overlapping(orfs).mean_depths.tolist() == [15.0]
    assert ahits.overlapping(orfs, seq_ids_self=np.array([0], dtype=np.int32)).allele_ids.tolist() == [b"1"]

    asm = Assemblies.from_parts(
        Seqs.from_parts([b"c0", b"c1"], [b"A" * 100, b"G" * 100]),
        sources=np.array([0], dtype=np.int32),
        targets=np.array([1], dtype=np.int32),
        cigars=Cigars.from_exact_matches([15]),
    )
    two_hits = MotifHits.from_list(
        [MotifHit(0, 0, Interval(10, 30, fwd), score=12.0), MotifHit(1, 0, Interval(20, 40, fwd), score=14.0)]
    )
    g_from_motifs = asm.to_genomes(two_hits)
    assert len(g_from_motifs) == 1 and g_from_motifs.total_nodes == 2


def test_keyed_base_archetypes_custom_key_and_batch_store(tmp_path: Path) -> None:
    tbl = _LocusTable(np.array([b"KL1", b"KL2", b"KL3"], "S3"), np.array([10, 20, 30], np.int32))
    assert isinstance(tbl, KeyedBase) and b"KL2" in tbl and b"KL9" not in tbl and tbl.index(b"KL3") == 2
    assert tbl[[b"KL3", b"KL1"]].scores.tolist() == [30, 10]
    assert tbl.drop(b"KL2").names.tolist() == [b"KL1", b"KL3"]
    assert tbl.drop([b"KL1", b"KL9"], missing_ok=True).names.tolist() == [b"KL2", b"KL3"]
    with pytest.raises(KeyError):
        tbl.drop(b"KL9")
    inc = _LocusTable(np.array([b"KL2", b"KL4", b"KL2"], "S3"), np.array([21, 40, 22], np.int32))
    merged = tbl.upsert(inc)
    assert merged.names.tolist() == [b"KL1", b"KL2", b"KL3", b"KL4"]
    assert merged.scores.tolist() == [10, 22, 30, 40]
    row1 = _LocusTable(np.array([b"KL1"], "S3"), np.array([99], np.int32))[0]
    assert merged.upsert(row1).scores.tolist() == [99, 22, 30, 40]
    with pytest.raises(TypeError, match="byte-key indexing"):
        _ = Intervals.unstranded([0, 10], [5, 20])[b"KL1"]

    s_up = Seqs.from_parts([b"wzy", b"wzx"], [b"AAAA", b"CCCC"]).upsert(
        Seqs.from_parts([b"wzx", b"galF"], [b"GGGGGG", b"TTTT"])
    )
    assert s_up.ids.tolist() == [b"wzy", b"wzx", b"galF"]
    assert [s_up[i].seq.tobytes() for i in range(3)] == [b"AAAA", b"GGGGGG", b"TTTT"]
    assert s_up.drop([b"wzy", b"galF"]).ids.tolist() == [b"wzx"]
    paths = Walks.from_list([Walk(b"chr1", [0, 1], [1, -1]), Walk(b"p1", [2], [1])])
    assert isinstance(paths, KeyedBase) and paths[b"p1"].nodes.tolist() == [2]

    f1 = Features.from_list([Feature(FeatureKey.CDS, Interval(0, 9, Strand.FORWARD), Qualifiers.empty())])
    g_specs = (
        (b"KL1", b"g1", b"ATGAAATAA"),
        (b"KL2", b"g2", b"ATGCCCTAA"),
        (b"KL1", b"g1n", b"ATGGGGTAA"),
        (b"KL3", b"g3", b"ATGTTTTAA"),
    )
    g_parts = [
        Genomes.from_features(f1, seqs=Seqs.from_parts([cid], [seq]), contig_lengths=[9]).replace(
            names=np.array([nm], "S3")
        )
        for nm, cid, seq in g_specs
    ]
    cohort = Genomes.concat(g_parts[:2]).upsert(Genomes.concat(g_parts[2:]))
    assert cohort.names.tolist() == [b"KL1", b"KL2", b"KL3"]
    assert cohort[b"KL1"].seqs[0].seq.tobytes() == b"ATGGGGTAA"
    assert cohort.drop(b"KL2").names.tolist() == [b"KL1", b"KL3"]
    pw = Pathways.concat(
        [
            Pathway([], [], code=b"map00010", name=b"Glycolysis").to_batch(),
            Pathway([], [], code=b"map00020", name=b"TCA").to_batch(),
        ]
    )
    assert isinstance(pw, KeyedBase) and pw[b"map00020"].name == b"TCA"

    reports = AssemblyReports.from_raw_dicts(
        [
            {"accession": "GCF_000005845.2", "organism": {"tax_id": 511145, "organism_name": "Taxon 511145"}},
            {"accession": "GCF_000006945.2", "organism": {"tax_id": 99287, "organism_name": "Taxon 99287"}},
        ]
    )
    assert isinstance(reports, KeyedBase) and reports[b"GCF_000006945.2"].ncbi_taxid == 99287
    with BatchStore.from_batch(tmp_path / "reports.bacz", reports) as rep_store:
        assert b"GCF_000005845.2" in rep_store
        assert rep_store[b"GCF_000006945.2"] == reports[b"GCF_000006945.2"]
        assert rep_store[[b"GCF_000006945.2", b"GCF_000005845.2"]] == reports[[1, 0]]

    plasmids = PlsdbPlasmids.from_raw_dicts(
        [
            {"Metadata_annotations": {"NUCCORE": {"NUCCORE_ACC": "NZ_CP031107.1", "Length": 10000}}},
            {"Metadata_annotations": {"NUCCORE": {"NUCCORE_ACC": "CP006002.1", "Length": 20000}}},
        ]
    )
    assert isinstance(plasmids, KeyedBase) and plasmids[b"CP006002.1"].seq_length == 20000
    with BatchStore.from_batch(tmp_path / "plasmids.bacz", plasmids) as p_store:
        assert b"NZ_CP031107.1" in p_store and p_store[b"CP006002.1"] == plasmids[1]

    up = UniProtEntries.from_list(
        [
            UniProtEntry(
                b"P0ABB0", b"ATPA_ECOLI", b"ATP synthase", b"atpA", b"NC_000913", 511145, 5, True, False, b"MQLNS"
            ),
            UniProtEntry(b"P0A7G6", b"RECA_ECOLI", b"RecA", b"recA", b"NC_000913", 511145, 5, True, False, b"MAIDE"),
        ]
    )
    assert up[b"P0A7G6"].gene_names == b"recA"
    with BatchStore.from_batch(tmp_path / "uniprot.bacz", up) as up_store:
        assert up_store[b"P0A7G6"] == up[b"P0A7G6"]

    pw_col = PathogenwatchCollections.from_list(
        [
            PathogenwatchCollection(
                b"uuid_01", b"SL39", b"", 10, 573, b"Taxon 573", b"me", b"PUBLIC", False, False, b"2026-01-01"
            )
        ]
    )
    k_org = KeggOrganisms.from_list([KeggOrganism(b"T00007", b"eco", b"K-12", b"Prokaryotes")])
    k_ent = KeggEntries.from_list([KeggEntry(b"K02847", b"KO", b"waaL", b"O-antigen ligase", b"", b"", b"", b"", b"")])
    sp = SchemeProfiles.from_tsv_bytes(b"ST\tadk\n10\t1\n")
    rg = Regulons.from_raw_dicts([(b"MX000001", {"nodes": [{"id": "b1"}], "edges": []})])
    assert (
        pw_col[b"uuid_01"].name == b"SL39"
        and k_org[b"eco"].t_number == b"T00007"
        and k_ent[b"K02847"].names == b"waaL"
        and isinstance(sp, KeyedBase)
        and sp[b"10"].alleles.tolist() == [b"1"]
        and isinstance(rg, KeyedBase)
        and rg[b"MX000001"].network_id == b"MX000001"
    )


def test_pair_hits_pair_match_mapped_and_aligned_mixins() -> None:
    gm = GraphMatchings.concat(
        [
            GraphMatching(
                [0, 1], [0, 1], score=4.0, edge_score=2.0, node_score=2.0, query_index=0, target_index=0
            ).to_batch(),
            GraphMatching(
                [0, 1], [1, 0], score=9.0, edge_score=5.0, node_score=4.0, query_index=0, target_index=1
            ).to_batch(),
            GraphMatching(
                [0], [0], score=3.0, edge_score=1.0, node_score=2.0, query_index=1, target_index=0
            ).to_batch(),
        ]
    )
    assert isinstance(gm, PairHitsBase) and GraphMatchings._input_index_fields == ("query_indices", "target_indices")
    assert gm.top_hits().target_indices.tolist() == [1, 0]
    assert gm.top_hits(min_score=5.0).target_indices.tolist() == [1]
    csr_gm = gm.to_csr(metric="edge_score")
    assert csr_gm.shape == (2, 2) and float(csr_gm.to_dense()[0, 1]) == 5.0

    refs = Seqs.from_parts([b"r0", b"r1"], [b"ACGTACGTACGT", b"TTTTACGTACGTACGT"])
    sa = SuffixArray.from_u8(refs, both_strands=True, complement_lut=Alphabet.DNA.complement_lut)
    em = sa.mems(Seqs.from_parts([b"q0"], [b"ACGTACGTACGT"]), min_length=8)
    assert isinstance(em, PairHitsBase) and len(em.top_hits()) == 1 and em.to_csr(1, 2).nnz >= 1

    anc = Anchors(
        query_indices=np.array([0, 0, 1], dtype=np.uint32),
        target_indices=np.array([0, 1, 1], dtype=np.uint32),
        scores=np.array([5, 12, 8], dtype=np.uint32),
        offsets=np.array([0, -4, 0], dtype=np.int32),
        q_pos=np.array([0, 0, 2], dtype=np.int32),
        t_pos=np.array([0, 4, 2], dtype=np.int32),
        spans=np.array([10, 10, 8], dtype=np.uint16),
        strands=np.array([1, 1, -1], dtype=np.int8),
    )
    assert isinstance(anc, PairMatchBase) and isinstance(anc, PairHitsBase)
    assert anc.top_hits().target_indices.tolist() == [1, 1]
    assert anc.strands.tolist() == [1, 1, -1]
    assert anc.query_intervals.ends.tolist() == [10, 10, 10] and anc.target_intervals.starts.tolist() == [0, 4, 2]
    assert float(anc.to_csr(2, 2).to_dense()[0, 1]) == 12.0
    sym_csr = anc.to_csr(2, 2, symmetric=True)
    assert float(sym_csr.to_dense()[1, 0]) == 12.0

    q = Seqs.from_parts([b"q0", b"q1"], [b"ACGTACGTACGT", b"TTTTACGTACGTACGT"])
    mq, mt = anc.extract_sequences(q, refs)
    assert mq.ids.tolist() == [b"q0", b"q0", b"q1"] and mt.ids.tolist() == [b"r0", b"r1", b"r1"]
    cov = anc.interval_coverage(refs)
    assert len(cov) == 2 and float(cov.breadths[0]) > 0.5

    iv12 = Interval(0, 12, Strand.FORWARD)
    iv4_16 = Interval(4, 16, Strand.FORWARD)
    chains = Chains.from_list(
        [
            Chain(0, 0, 100, iv12, iv12, True, [0], [0], [12], mapq=60),
            Chain(0, 1, 40, iv12, iv4_16, False, [0], [4], [12], mapq=10),
        ]
    )
    assert isinstance(chains, MappedBase) and len(chains.primary()) == 1 and len(chains.filter_mapq(30)) == 1

    alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, emit_cigar=True)(
        q, refs, query_indices=[0, 1], target_indices=[0, 1]
    )
    assert isinstance(alns, AlignedBase) and alns.has_cigars
    assert not hasattr(alns, "pileup") and not hasattr(alns, "left_normalize")
    np.testing.assert_allclose(alns.fidents, np.array([1.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(alns.edit_distances, np.array([0, 0], dtype=np.int32))
    pile = Pileups.from_alignments(q, refs, alns)
    assert len(pile) == 2 and int(pile[0].counts_fwd.sum()) == 12

    mixed = PairwiseAlignments.from_list(
        [
            PairwiseAlignment(0, 0, 16, 8, 1, 1, Interval(0, 10, Strand.FORWARD), Interval(0, 10, Strand.FORWARD)),
            PairwiseAlignment(0, 1, 0, 0, 0, 0, Interval(0, 0, Strand.FORWARD), Interval(0, 0, Strand.FORWARD)),
        ]
    )
    np.testing.assert_allclose(mixed.fidents, np.array([0.8, 0.0], dtype=np.float32))
    assert np.all((mixed.fidents >= 0.0) & (mixed.fidents <= 1.0))
    np.testing.assert_array_equal(mixed.edit_distances, np.array([2, 0], dtype=np.int32))
    hh = HmmHits.from_list([HmmHit(0, 0, 22.0, 1e-6, 1e-5, iv12, iv12, seq_bitscore=30.0)])
    assert isinstance(hh, AlignedBase) and hh[0].bitscore == 22.0 and hh[0].seq_bitscore == 30.0

    loci = Orfs(intervals=Intervals.unstranded([0, 4], [12, 16]), contig_indices=np.array([0, 1], dtype=np.uint32))
    locus_cov = alns.interval_coverage(refs, loci, weighted=True)
    assert locus_cov.target_indices.tolist() == [0, 1] and np.allclose(locus_cov.breadths, [1.0, 1.0])
