"""Tests for orthogonal zero-slot mixins (`LocusBase`, `KeyedBase`, `PairHitsBase`, `PairMatchBase`)."""

from pathlib import Path

import numpy as np
import pytest

from baclib.client.bigsdb import AlleleHit, AlleleHits
from baclib.client.kegg import KeggEntries, KeggEntry, KeggOrganism, KeggOrganisms
from baclib.client.pathogenwatch import PathogenwatchCollection, PathogenwatchCollections
from baclib.client.uniprot import UniProtEntries, UniProtEntry
from baclib.graph.matching import GraphMatching, GraphMatchings
from baclib.graph.pathway import Pathway, Pathways
from baclib.hashing import KeyedBase
from baclib.interval import Interval, Intervals, LocusBase, Strand
from baclib.io.store import BatchStore
from baclib.math.sparse import PairHitsBase
from baclib.seq.align.anchors import Anchors
from baclib.seq.align.base import PairMatchBase
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.hmm import HmmProfiles
from baclib.seq.align.mapper import Breakpoint, Breakpoints
from baclib.seq.align.motif import MotifHit, MotifHits
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.pileup import Indel, Indels, IntervalCoverage, IntervalCoverages
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assemblies, ContigPath, ContigPaths
from baclib.seq.codons import CodonDeltas
from baclib.seq.gene import Genes
from baclib.seq.genome import Genomes
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.motifs import Motifs, Profiles
from baclib.seq.orf import Orfs
from baclib.seq.reads import Reads
from baclib.seq.variants import Variant, Variants
from baclib.suffix import SuffixArray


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
            Variant(0, 6, b"G", b"A", qual=40.0),  # inside gene 0 on contig 0
            Variant(0, 21, b"A", b"T", qual=35.0),  # intergenic on contig 0
            Variant(1, 10, b"A", b"G", qual=50.0),  # inside gene 1 on contig 1
            Variant(1, 18, b"C", b"G", qual=30.0),  # intergenic on contig 1
        ]
    )
    assert isinstance(genes, LocusBase) and isinstance(variants, LocusBase)
    assert genes.starts.tolist() == [4, 4] and genes.ends.tolist() == [19, 16]
    assert genes.strands.tolist() == [int(Strand.FORWARD), int(Strand.REVERSE)]

    # Cross-contig overlaps must match strictly within matching contigs
    v_idx, g_idx = variants.overlaps(genes)
    assert v_idx.tolist() == [0, 2] and g_idx.tolist() == [0, 1]
    assert variants.overlapping(genes).positions.tolist() == [6, 10]
    assert variants.overlapping(genes, invert=True).positions.tolist() == [21, 18]

    # Unindexed Features intersected against multi-contig Genes requires explicit seq_ids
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

    # extract_sequences works on both Seqs and Reads (preserving Phred qualities)
    extracted = genes.extract_sequences(seqs, new_ids=[b"g0", b"g1"])
    assert bytes(extracted[b"g0"].seq) == b"ATGCCCGGGTTTTAG"
    assert bytes(extracted[b"g1"].seq) == b"CTATTTCCCCAT"
    reads = Reads.from_parts([b"r0"], [b"AAAAATGCCCGGGTTTTAGAAAA"], [b"IIIIIIIIIIIIIIIIIIIIIII"], phred_offset=33)
    sub_reads = feats.extract_sequences(reads)
    assert isinstance(sub_reads, Reads) and bytes(sub_reads[0].seq) == b"ATGCCCGGGTTTTAG"
    assert len(sub_reads[0].qual) == 15


def test_locus_base_synthesized_indels_breakpoints_scheduling_and_assembly() -> None:
    genes = Orfs(
        intervals=Intervals.unstranded([10, 50], [40, 80]),
        contig_indices=np.array([0, 1], dtype=np.uint32),
    )
    # Pure insertion (ref_length == 0) at pos 20 must overlap gene [10, 40) via [20, 21)
    indels = Indels.from_list(
        [
            Indel(target_index=0, pos=20, ref_length=0, alt_allele=b"AT", count_fwd=4, count_rev=3),
            Indel(target_index=0, pos=45, ref_length=2, alt_allele=b"", count_fwd=2, count_rev=2),
            Indel(target_index=1, pos=60, ref_length=0, alt_allele=b"G", count_fwd=5, count_rev=5),
        ]
    )
    assert isinstance(indels, LocusBase)
    assert indels.overlapping(genes).positions.tolist() == [20, 60]
    assert indels.overlapping(genes, invert=True).positions.tolist() == [45]
    # RaggedBatch.lengths (alt byte counts) stays intact alongside LocusBase
    assert indels.lengths.tolist() == [2, 0, 1]

    bps = Breakpoints.from_list(
        [
            Breakpoint(0, 25, 3, 0, 1, 20.0, 4.0, 0.2),
            Breakpoint(0, 90, 0, 4, 0, 18.0, 3.5, 0.2),
        ]
    )
    assert isinstance(bps, LocusBase)
    assert bps.overlapping(genes).positions.tolist() == [25]

    # MotifHits inherits LocusBase.select_non_overlapping (including negative log-odds score shifting)
    mhits = MotifHits.from_list(
        [
            MotifHit(0, 0, Interval(20, 32, Strand.FORWARD), score=-1.5, pvalue=1e-3, qvalue=1e-2),
            MotifHit(0, 0, Interval(20, 32, Strand.REVERSE), score=-2.5, pvalue=2e-3, qvalue=2e-2),
            MotifHit(0, 1, Interval(60, 72, Strand.FORWARD), score=-0.5, pvalue=5e-4, qvalue=5e-3),
        ]
    )
    assert isinstance(mhits, LocusBase)
    assert len(mhits.select_non_overlapping(strand_aware=False)) == 2
    assert len(mhits.select_non_overlapping(strand_aware=True)) == 3

    covs = IntervalCoverages.from_list([IntervalCoverage(0, Interval(10, 40, Strand.FORWARD), 15.0, 1.0, 10.0)])
    ahits = AlleleHits.from_list([AlleleHit(b"wzy", b"1", 99.5, 30, b"c0", Interval(10, 40, Strand.FORWARD))])
    assert isinstance(covs, LocusBase) and isinstance(ahits, LocusBase)
    assert covs.overlapping(genes).mean_depths.tolist() == [15.0]
    assert ahits.overlapping(genes, seq_ids_self=np.array([0], dtype=np.int32)).allele_ids.tolist() == [b"1"]

    # Assemblies.to_genomes accepts any indexed LocusBase (e.g. MotifHits)
    ctgs = Seqs.from_parts([b"c0", b"c1"], [b"A" * 100, b"G" * 100])
    asm = Assemblies.from_parts(
        ctgs,
        sources=np.array([0], dtype=np.int32),
        targets=np.array([1], dtype=np.int32),
        cigars=Cigars.from_exact_matches(np.array([15], dtype=np.int32)),
    )
    two_ctg_hits = MotifHits.from_list(
        [
            MotifHit(0, 0, Interval(10, 30, Strand.FORWARD), score=12.0),
            MotifHit(1, 0, Interval(20, 40, Strand.FORWARD), score=14.0),
        ]
    )
    g_from_motifs = asm.to_genomes(two_ctg_hits)
    assert len(g_from_motifs) == 1 and g_from_motifs.total_nodes == 2


def test_keyed_base_across_core_graph_client_and_store(tmp_path: Path) -> None:
    seqs = Seqs.from_parts([b"dnaA", b"recA", b"wzy"], [b"ATGCCC", b"ATGGGG", b"ATGTTT"])
    assert isinstance(seqs, KeyedBase) and b"recA" in seqs and b"missing" not in seqs
    assert seqs.index(b"wzy") == 2 and bytes(seqs[b"dnaA"].seq) == b"ATGCCC"
    assert seqs[[b"wzy", b"dnaA"]].ids.tolist() == [b"wzy", b"dnaA"]

    # Non-keyed Batch must reject byte keys with TypeError
    ivs = Intervals.unstranded([0, 10], [5, 20])
    with pytest.raises(TypeError, match="byte-key indexing"):
        _ = ivs[b"dnaA"]

    # Motifs, Profiles, HmmProfiles, CodonDeltas, ContigPaths, Genomes, Pathways
    motifs = Motifs.from_probs(
        np.array([b"EcoRI", b"BamHI"], dtype="|S6"),
        np.full((6, 4), 0.25, dtype=np.float32),
        offsets=np.array([0, 3], dtype=np.int32),
        lengths=np.array([3, 3], dtype=np.int32),
        alphabet=Alphabet.DNA,
    )
    assert isinstance(motifs, KeyedBase) and b"EcoRI" in motifs and motifs[b"BamHI"].id == b"BamHI"
    profs = Profiles.from_motifs(motifs)
    assert isinstance(profs, KeyedBase) and profs.index(b"EcoRI") == 0

    hmms = HmmProfiles.from_seqs(Seqs.from_parts([b"PF00005", b"PF00593"], [b"ACDEFGHIK", b"MNPQRSTVW"]))
    assert isinstance(hmms, KeyedBase) and hmms[b"PF00593"].id == b"PF00593"

    cd = CodonDeltas.from_seqs(Seqs.from_parts([b"a0", b"a1"], [b"ATGGCTGAATAA", b"ATGGCAGAATAA"]))
    assert isinstance(cd, KeyedBase) and b"a1" in cd and cd.index(b"a1") == 1

    paths = ContigPaths.from_list([ContigPath(b"chr1", [0, 1], [1, -1]), ContigPath(b"p1", [2], [1])])
    assert isinstance(paths, KeyedBase) and paths[b"p1"].nodes.tolist() == [2]

    feats = Features.from_list(
        [Feature(FeatureKey.CDS, Interval(0, 30, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"dnaA"}))]
    )
    genomes = Genomes.from_features(feats, names=[b"NC_000913.3"], contig_lengths=[100])
    assert isinstance(genomes, KeyedBase) and b"NC_000913.3" in genomes and genomes.index(b"NC_000913.3") == 0

    pw = Pathways.concat(
        [
            Pathway([], [], code=b"map00010", name=b"Glycolysis").to_batch(),
            Pathway([], [], code=b"map00020", name=b"TCA").to_batch(),
        ]
    )
    assert isinstance(pw, KeyedBase) and pw[b"map00020"].name == b"TCA"

    # Client batches with custom _key_field + BatchStore out-of-core byte-key lookup
    up = UniProtEntries.from_list(
        [
            UniProtEntry(
                b"P0ABB0", b"ATPA_ECOLI", b"ATP synthase", b"atpA", b"NC_000913", 511145, 5, True, False, b"MQLNS"
            ),
            UniProtEntry(b"P0A7G6", b"RECA_ECOLI", b"RecA", b"recA", b"NC_000913", 511145, 5, True, False, b"MAIDE"),
        ]
    )
    assert isinstance(up, KeyedBase) and up[b"P0A7G6"].gene_names == b"recA"
    with BatchStore.from_batch(tmp_path / "uniprot.bacz", up) as up_store:
        assert b"P0A7G6" in up_store and up_store[b"P0A7G6"] == up[b"P0A7G6"]
        assert up_store[[b"P0A7G6", b"P0ABB0"]] == up[[1, 0]]

    pw_col = PathogenwatchCollections.from_list(
        [
            PathogenwatchCollection(
                b"uuid_01", b"SL39", b"", 10, 573, b"Kpn", b"me", b"PUBLIC", False, False, b"2026-01-01"
            )
        ]
    )
    k_org = KeggOrganisms.from_list([KeggOrganism(b"T00007", b"eco", b"K-12", b"Prokaryotes")])
    k_ent = KeggEntries.from_list([KeggEntry(b"K02847", b"KO", b"waaL", b"O-antigen ligase", b"", b"", b"", b"", b"")])
    assert pw_col[b"uuid_01"].name == b"SL39"
    assert k_org[b"eco"].t_number == b"T00007"
    assert k_ent[b"K02847"].names == b"waaL"


def test_pair_hits_and_pair_match_mixins() -> None:
    # GraphMatchings: PairHitsBase (.top_hits, .to_csr, inherited _input_index_fields)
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
    assert isinstance(gm, PairHitsBase)
    assert GraphMatchings._input_index_fields == ("query_indices", "target_indices")
    assert gm.top_hits().target_indices.tolist() == [1, 0]
    assert gm.top_hits(min_score=5.0).target_indices.tolist() == [1]
    csr_gm = gm.to_csr(metric="edge_score")
    assert csr_gm.shape == (2, 2) and float(csr_gm.to_dense()[0, 1]) == 5.0

    # ExactMatches: PairHitsBase (.scores, .top_hits, .to_csr, _input_index_fields)
    refs = Seqs.from_parts([b"r0", b"r1"], [b"ACGTACGTACGT", b"TTTTACGTACGTACGT"])
    sa = SuffixArray.from_u8(refs, both_strands=True, complement_lut=Alphabet.DNA.complement_lut)
    em = sa.mems(Seqs.from_parts([b"q0"], [b"ACGTACGTACGT"]), min_length=8)
    assert isinstance(em, PairHitsBase) and em._input_index_fields == ("query_indices", "target_indices")
    assert len(em.top_hits()) == 1 and em.to_csr(1, 2).nnz >= 1

    # Anchors: PairMatchBase (.query_intervals, .target_intervals, .to_csr, .extract_sequences, .interval_coverage)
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
    assert anc.query_intervals.ends.tolist() == [10, 10, 10]
    assert anc.target_intervals.starts.tolist() == [0, 4, 2]
    assert float(anc.to_csr(2, 2).to_dense()[0, 1]) == 12.0
    cov = anc.interval_coverage(refs)
    assert len(cov) == 2 and float(cov.breadths[0]) > 0.5

    # PairMatchBase.interval_coverage accepts LocusBase directly (auto-wiring locus_seq_indices)
    q = Seqs.from_parts([b"q0", b"q1"], [b"ACGTACGTACGT", b"TTTTACGTACGTACGT"])
    alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, emit_cigar=True)(
        q, refs, query_indices=[0, 1], target_indices=[0, 1]
    )
    loci = Orfs(
        intervals=Intervals.unstranded([0, 4], [12, 16]),
        contig_indices=np.array([0, 1], dtype=np.uint32),
    )
    locus_cov = alns.interval_coverage(refs, loci)
    assert locus_cov.target_indices.tolist() == [0, 1] and np.allclose(locus_cov.breadths, [1.0, 1.0])
