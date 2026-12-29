r"""Tests for weighted `Pileups`, left-normalized `Indels`, prokaryotic `Variants.from_alignments`, phasing, and `csq`."""

from typing import Any, cast

import numpy as np
import pytest

from baclib.interval import Interval, Intervals, Strand
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.pairwise import PairwiseAligner, PairwiseAlignments
from baclib.seq.align.pileup import ConsensusCaller, Indel, Indels, Pileup, Pileups
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.reads.models import Reads
from baclib.seq.variants import ConsequenceKind, Variant, Variants


def _uniform_reads(seqs: list[bytes], *, qual: int = 35, prefix: str = "r") -> Reads:
    return Reads.from_seqs(
        Seqs.from_parts([f"{prefix}{i}".encode() for i in range(len(seqs))], seqs), default_qual=qual
    )


def _exact_alns(reads: Seqs[Any], t_starts: list[int], t_ends: list[int]) -> PairwiseAlignments:
    n = len(reads)
    q_lens = reads.lengths.astype(np.int32)
    q_ivs = Intervals(np.zeros(n, dtype=np.int32), q_lens, np.ones(n, dtype=np.int8))
    t_ivs = Intervals(np.array(t_starts, dtype=np.int32), np.array(t_ends, dtype=np.int32), np.ones(n, dtype=np.int8))
    return PairwiseAlignments(
        query_indices=np.arange(n, dtype=np.uint32),
        target_indices=np.zeros(n, dtype=np.uint32),
        scores=(q_lens * 2).astype(np.int32),
        matches=q_lens,
        mismatches=np.zeros(n, dtype=np.int32),
        gaps=np.zeros(n, dtype=np.int32),
        mapq=np.full(n, 255, dtype=np.uint8),
        query_intervals=q_ivs,
        target_intervals=t_ivs,
        cigars=Cigars.parse([f"{int(ln)}M".encode() for ln in q_lens]),
    )


def test_pileup_depths_consensus_and_variant_extraction() -> None:
    ref = b"ACGTACGTACGTACGTACGTAAAACCCCGGGGTTTTACGTACGTACGT"
    alt_read = ref[:10] + b"T" + ref[11:20] + b"AAA" + ref[24:]
    alt_rc = Seqs.from_parts([b"r"], [alt_read]).reverse_complement()[0].seq.tobytes()

    targets = Seqs.from_parts([b"ref_0"], [ref])
    reads = _uniform_reads([alt_read, alt_read, alt_rc, alt_read], qual=40)
    aligner = PairwiseAligner(
        matrix=SubstitutionMatrix.DNA, gap_open=4, gap_extend=2, mode="wfa", emit_cigar=True, both_strands=True
    )
    alns = aligner(reads, targets, query_indices=[0, 1, 2, 3], target_indices=[0, 0, 0, 0])

    pileups = Pileups.from_alignments(reads, targets, alns)
    assert len(pileups) == 1 and len(pileups.indels) == 1 and pileups.indels[0].pos == 20
    assert bool(pileups.indels.is_deletion[0]) and int(pileups.indels.counts[0]) == 4

    cov = pileups.interval_coverage(
        Intervals(np.array([0], dtype=np.int32), np.array([15], dtype=np.int32), np.array([1], dtype=np.int8))
    )
    assert float(cov.mean_depths[0]) >= 3.5 and float(cov.breadths[0]) == 1.0 and float(cov.min_depths[0]) == 4.0

    aln_cov = alns.interval_coverage(targets)
    assert len(aln_cov) == 1 and float(aln_cov.breadths[0]) == 1.0 and float(aln_cov.mean_depths[0]) >= 3.5

    cons = ConsensusCaller(min_depth=2)(pileups, targets)
    assert cons[0].seq.tobytes() == alt_read

    variants = Variants.from_alignments(reads, targets, alns, min_alt_count=2, phasing="micro")
    assert len(variants) == 2 and Variants.from_arrow(variants) == variants
    assert variants.is_snp.tolist() == [True, False] and variants.is_indel.tolist() == [False, True]
    assert variants.haplotype_ids.tolist() == [0, 0] and float(variants.qualities[0]) > 50.0
    snp, indel = variants[0], variants[1]
    assert snp.pos == 10 and bytes(snp.ref_allele.values) == b"G" and bytes(snp.alt_allele.values) == b"T"
    assert indel.pos == 20 and bytes(indel.ref_allele.values) == b"A" and len(indel.alt_allele) == 0


def test_weighted_pileup_and_mapq_zero_shared_gene() -> None:
    ref = b"ACGTACGTGCGTACGTACGTACGT"
    r_a, r_t = ref[:8] + b"A" + ref[9:], ref[:8] + b"T" + ref[9:]
    targets = Seqs.from_parts([b"KL1_rmlA"], [ref])
    reads = _uniform_reads([r_t] * 20 + [r_a] * 20, qual=35)
    alns = _exact_alns(reads, [0] * 40, [len(ref)] * 40)
    weights = np.array([0.15] * 20 + [0.85] * 20, dtype=np.float32)

    pile = Pileups.from_alignments(reads, targets, alns.replace(mapq=np.zeros(40, dtype=np.uint8)), weights=weights)
    a_col, t_col = int(Alphabet.DNA.kmer_lut[ord("A")]), int(Alphabet.DNA.kmer_lut[ord("T")])
    assert int(pile[0].counts_fwd[8, t_col]) == 3 and int(pile[0].counts_fwd[8, a_col]) == 17
    assert int(pile[0].qual_sums[8, t_col]) == 105 and int(pile[0].qual_sums[8, a_col]) == 595
    assert ConsensusCaller(min_depth=3)(pile, targets)[0].seq[8] == ord("A")

    vs_both = Variants.from_alignments(
        reads, targets, alns, weights=weights, mode="continuous", min_alt_count=2.5, min_qual=10.0, phasing="none"
    )
    assert len(vs_both) == 2
    by_alt = {bytes(v.alt_allele.values): v for v in vs_both}
    assert abs(by_alt[b"A"].frequency - 0.85) < 1e-3 and by_alt[b"A"].alt_depth == 17
    assert abs(by_alt[b"T"].frequency - 0.15) < 1e-3 and by_alt[b"T"].alt_depth == 3

    vs_maj = Variants.from_alignments(
        reads, targets, alns, weights=weights, mode="continuous", min_alt_count=4.0, min_qual=10.0, phasing="none"
    )
    assert len(vs_maj) == 1 and bytes(vs_maj[0].alt_allele.values) == b"A"


def test_paired_end_overlap_dedup_discordance_and_insert_gap() -> None:
    ref = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
    targets = Seqs.from_parts([b"KL2_wzy"], [ref])

    # 1. Overlapping concordant mates at pos 25 (C -> T) count once with boosted quality
    r1_ov, r2_ov = ref[:25] + b"T" + ref[26:35], ref[20:25] + b"T" + ref[26:55]
    reads_ov = _uniform_reads([r1_ov, r2_ov], qual=30, prefix="m")
    alns_ov = _exact_alns(reads_ov, [0, 20], [35, 55])
    v_pair = Variants.from_alignments(reads_ov, targets, alns_ov, pair_ids=[7, 7], min_alt_count=1)
    v_single = Variants.from_alignments(reads_ov[:1], targets, alns_ov[:1], min_alt_count=1)
    assert len(v_pair) == 1 and int(v_pair.depths[0]) == 1 and int(v_pair.alt_depths[0]) == 1
    assert float(v_pair.qualities[0]) > float(v_single.qualities[0])

    # 2. Discordant overlap: Q=15 alt on R1 vs Q=40 ref on R2 drops the false alt
    reads_disc = Reads.from_parts(
        [b"d1", b"d2"],
        [r1_ov, ref[20:55]],
        [bytes([33 + 15]) * len(r1_ov), bytes([33 + 40]) * len(r2_ov)],
        phred_offset=33,
    )
    assert len(Variants.from_alignments(reads_disc, targets, alns_ov, pair_ids=[9, 9], min_alt_count=1)) == 0

    # 3. Unsequenced inner insert gap [20, 40) of pair_id=11 does not inflate depth at pos 30
    gap_alt = ref[20:30] + b"A" + ref[31:40]
    reads_gap = _uniform_reads([ref[0:20], ref[40:60], gap_alt, gap_alt], qual=35, prefix="g")
    alns_gap = _exact_alns(reads_gap, [0, 40, 20, 20], [20, 60, 40, 40])
    v_gap = Variants.from_alignments(reads_gap, targets, alns_gap, pair_ids=[11, 11, -1, -1], min_alt_count=2)
    assert len(v_gap) == 1 and int(v_gap.positions[0]) == 30
    assert int(v_gap.depths[0]) == 2 and int(v_gap.alt_depths[0]) == 2


def test_prokaryotic_haploid_vs_continuous_qual_scoring() -> None:
    ref = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGT"
    alt = ref[:12] + b"G" + ref[13:]
    targets = Seqs.from_parts([b"NC_000913.3"], [ref])

    reads_mix = _uniform_reads([alt] * 15 + [ref] * 85, qual=35, prefix="m")
    alns_mix = _exact_alns(reads_mix, [0] * 100, [len(ref)] * 100)
    v_hap = Variants.from_alignments(reads_mix, targets, alns_mix, mode="haploid", min_qual=0.0)
    v_hap_filt = Variants.from_alignments(reads_mix, targets, alns_mix, mode="haploid", min_qual=20.0)
    v_cont = Variants.from_alignments(reads_mix, targets, alns_mix, mode="continuous", min_qual=20.0)
    assert len(v_hap) == 1 and float(v_hap.qualities[0]) == 0.0 and len(v_hap_filt) == 0
    assert len(v_cont) == 1 and float(v_cont.qualities[0]) > 100.0 and abs(float(v_cont.frequencies[0]) - 0.15) < 1e-3

    # High-depth sequencing error noise (2/402 at Q=15 -> AF=0.005 < eps/3) scores QUAL == 0.0
    reads_err = _uniform_reads([alt] * 2 + [ref] * 400, qual=15, prefix="e")
    alns_err = _exact_alns(reads_err, [0] * 402, [len(ref)] * 402)
    assert len(Variants.from_alignments(reads_err, targets, alns_err, mode="continuous", min_qual=1.0)) == 0


def test_micro_haplotype_phasing_and_csq_in_mixtures() -> None:
    # CDS [4, 22): ATG GCT GAA TTT AAA TAA -> M A E F K *; pos 10 G->C (Q), pos 12 A->T (D), both (H)
    contig = b"GGGGATGGCTGAATTTAAATAACCCC"
    targets = Seqs.from_parts([b"wbaP_locus"], [contig])
    feat = Feature(FeatureKey.CDS, Interval(4, 22, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"wbaP"}))
    ann = AnnotatedSeqs.from_parts(targets, [Features.from_list([feat])], circular=False)

    r_v1 = contig[:10] + b"C" + contig[11:]
    r_v2 = contig[:12] + b"T" + contig[13:]
    r_both = contig[:10] + b"C" + contig[11:12] + b"T" + contig[13:]
    r_edge = r_v1[:11]

    # Case A: Cis 25% minor strain + truncated edge read covering only pos 10
    reads_cis = _uniform_reads([contig] * 15 + [r_both] * 5 + [r_edge], qual=35, prefix="c")
    alns_cis = _exact_alns(reads_cis, [0] * 21, [len(contig)] * 20 + [len(r_edge)])
    v_cis = Variants.from_alignments(reads_cis, targets, alns_cis, mode="continuous", min_qual=10.0, phasing="micro")
    assert len(v_cis) == 2 and v_cis.haplotype_ids.tolist() == [0, 0]
    assert [bytes(p.seq) for p in v_cis.mutated_proteins(ann)[1]] == [b"MAHFK"]

    v_none = Variants.from_alignments(reads_cis, targets, alns_cis, mode="continuous", min_qual=10.0, phasing="none")
    assert v_none.haplotype_ids.tolist() == [-1, -1]
    v_aln = Variants.from_alignments(
        reads_cis[:17], targets, alns_cis[:17], mode="continuous", min_qual=0.0, phasing="alignment"
    )
    assert set(v_aln.haplotype_ids.tolist()) == {15, 16}

    # Case B: Trans strains (60% {10}, 40% {12}) stay unphased (no fake MAHFK chimera)
    reads_trans = _uniform_reads([r_v1] * 6 + [r_v2] * 4, qual=35, prefix="t")
    alns_trans = _exact_alns(reads_trans, [0] * 10, [len(contig)] * 10)
    v_trans = Variants.from_alignments(
        reads_trans, targets, alns_trans, mode="continuous", min_qual=10.0, phasing="micro"
    )
    assert v_trans.haplotype_ids.tolist() == [-1, -1]
    assert {bytes(p.seq) for p in v_trans.mutated_proteins(ann)[1]} == {b"MAQFK", b"MADFK"}

    # Case C: Shared allele ({10} at 60%, {10, 12} at 40%) splits across two haplotype IDs
    reads_ov = _uniform_reads([r_v1] * 6 + [r_both] * 4, qual=35, prefix="o")
    alns_ov = _exact_alns(reads_ov, [0] * 10, [len(contig)] * 10)
    v_sh = Variants.from_alignments(reads_ov, targets, alns_ov, mode="continuous", min_qual=10.0, phasing="micro")
    assert len(v_sh) == 3 and len(set(v_sh.haplotype_ids.tolist())) == 2
    assert {bytes(p.seq) for p in v_sh.mutated_proteins(ann)[1]} == {b"MAQFK", b"MAHFK"}

    with pytest.raises(ValueError, match="Unsupported mode"):
        Variants.from_alignments(reads_ov, targets, alns_ov, mode=cast(Any, "diploid"))


def test_compound_csq_synonymous_missense_and_frameshift() -> None:
    cds = b"ATGGCTGCTAAAGCTTAA"
    contig = b"GGGG" + cds + b"CCCC"
    feat = Feature(
        FeatureKey.CDS, Interval(4, 4 + len(cds), Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"K02847"})
    )
    ann = AnnotatedSeqs.from_parts(Seqs.from_parts([b"c0"], [contig]), [Features.from_list([feat])])

    csq_syn = Variants.from_list([Variant(0, 9, b"T", b"C")]).csq(ann)
    assert len(csq_syn) == 1 and bool(csq_syn.is_synonymous[0]) and not bool(csq_syn.is_lof[0])

    csq_mis, mut_p = Variants.from_list([Variant(0, 11, b"C", b"A")]).mutated_proteins(ann)
    assert bool(csq_mis.is_missense[0]) and mut_p[0].seq.tobytes() == b"MADKA"

    csq_fs = Variants.from_list([Variant(0, 13, b"A", b"")]).csq(ann)
    assert (
        bool(csq_fs.is_frameshift[0]) and bool(csq_fs.is_lof[0]) and bool(csq_fs[0].kind & ConsequenceKind.FRAMESHIFT)
    )


def test_paired_weighted_indels_and_circular_iupac_csq() -> None:
    # 1. Paired overlapping R1/R2 deletion reconciled once per template & scaled by weights
    ref = b"ACGTACGTAAAACCCCGGGGTTTTACGTACGT"
    del_r = ref[:12] + ref[14:]  # 2-bp CC deletion at pos 12
    targets = Seqs.from_parts([b"KL1_wzy"], [ref])
    reads = _uniform_reads([del_r] * 8, qual=35, prefix="p")
    alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, gap_open=4, gap_extend=2, mode="wfa", emit_cigar=True)(
        reads, targets, query_indices=list(range(8)), target_indices=[0] * 8
    )
    pids, wts = [0, 0, 1, 1, 2, 2, 3, 3], np.full(8, 0.5, dtype=np.float32)
    pile = Pileups.from_alignments(reads, targets, alns, pair_ids=pids, weights=wts)
    vs = Variants.from_alignments(reads, targets, alns, pair_ids=pids, weights=wts, min_alt_count=1.5)
    assert len(pile.indels) == 1 and int(pile.indels.counts[0]) == 2
    assert len(vs) == 1 and int(vs.alt_depths[0]) == 2 and bool(vs.is_indel[0])

    # 2. Circular origin-wrapping CDS with /codon_start=2 and a 5-symbol complementable Alphabet
    circ = b"GAATAA" + b"CCCCCC" + b"ATGGCT"
    feat = Feature(
        FeatureKey.CDS,
        Interval(11, 24, Strand.FORWARD),
        Qualifiers.from_mapping({b"protein_id": b"WP_CIRC", b"codon_start": b"2"}),
    )
    ann = AnnotatedSeqs.from_parts(Seqs.from_parts([b"p01"], [circ]), [Features.from_list([feat])], circular=True)
    dna5 = Alphabet(np.frombuffer(b"ACGTN", dtype=np.uint8), np.frombuffer(b"TGCAN", dtype=np.uint8))
    csq, prots = Variants.from_list([Variant(0, 0, b"G", b"C")]).mutated_proteins(ann, alphabet=dna5)
    assert len(csq) == 1 and bool(csq.is_missense[0])
    assert prots.ids.tolist() == [b"WP_CIRC"] and bytes(prots[0].seq) == b"MAQ"


def test_min_fident_filtering_validation_and_partial_cds_start_lost_guard() -> None:
    ref = b"ACGTACGTACGTACGTACGTAAAACCCCGGGGTTTTACGT"
    hi_read = ref[:10] + b"T" + ref[11:]  # 39/40 = 0.975 fident
    lo_buf = bytearray(ref)
    for pos in (4, 8, 16, 20, 24, 28):
        lo_buf[pos] = ord("C") if lo_buf[pos] != ord("C") else ord("G")
    lo_read = bytes(lo_buf)  # 34/40 = 0.85 fident

    targets = Seqs.from_parts([b"ref_fid"], [ref])
    reads = _uniform_reads([hi_read] * 3 + [lo_read] * 3, qual=40, prefix="f")
    alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, gap_open=4, gap_extend=2, mode="wfa", emit_cigar=True)(
        reads, targets, query_indices=list(range(6)), target_indices=[0] * 6
    )
    assert np.all((alns.fidents >= 0.0) & (alns.fidents <= 1.0))
    assert float(alns.fidents[0]) == pytest.approx(39.0 / 40.0, abs=1e-4)
    assert float(alns.fidents[3]) == pytest.approx(34.0 / 40.0, abs=1e-4)

    assert int(Pileups.from_alignments(reads, targets, alns, min_fident=0.0).depths[10]) == 6
    assert int(Pileups.from_alignments(reads, targets, alns, min_fident=0.92).depths[10]) == 3

    v_all = Variants.from_alignments(
        reads, targets, alns, min_fident=0.0, min_alt_count=2, mode="continuous", phasing="none"
    )
    v_hi = Variants.from_alignments(
        reads, targets, alns, min_fident=0.92, min_alt_count=2, mode="continuous", phasing="none"
    )
    assert len(v_all) > 1 and v_hi.positions.tolist() == [10]

    for bad_f in (-0.1, 1.01, 50.0):
        with pytest.raises(ValueError, match="min_fident"):
            Pileups.from_alignments(reads, targets, alns, min_fident=bad_f)
        with pytest.raises(ValueError, match="min_fident"):
            Variants.from_alignments(reads, targets, alns, min_fident=bad_f)

    # CSQ_START_LOST guard: 5'-partial CDS lacking a wild-type start codon must not emit START_LOST
    partial_cds = b"GCTGCTAAATAA"  # A A K * (no start codon)
    complete_cds = b"ATGGCTAAATAA"  # M A K * (ATG start codon)
    ann_part = AnnotatedSeqs.from_parts(
        Seqs.from_parts([b"c_p"], [b"GGGG" + partial_cds + b"CCCC"]),
        [
            Features.from_list(
                [Feature(FeatureKey.CDS, Interval(4, 16, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"p1"}))]
            )
        ],
    )
    csq_part = Variants.from_list([Variant(0, 4, b"G", b"C")]).csq(ann_part)
    assert len(csq_part) == 1 and bool(csq_part.is_missense[0])
    assert not bool(csq_part[0].kind & ConsequenceKind.START_LOST) and not bool(csq_part.is_lof[0])

    ann_full = AnnotatedSeqs.from_parts(
        Seqs.from_parts([b"c_f"], [b"GGGG" + complete_cds + b"CCCC"]),
        [
            Features.from_list(
                [Feature(FeatureKey.CDS, Interval(4, 16, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"f1"}))]
            )
        ],
    )
    csq_lost = Variants.from_list([Variant(0, 5, b"T", b"C")]).csq(ann_full)  # ATG -> ACG
    assert len(csq_lost) == 1 and bool(csq_lost[0].kind & ConsequenceKind.START_LOST) and bool(csq_lost.is_lof[0])


def test_consensus_caller_modes_and_stutter_plurality() -> None:
    cf = np.array([[0, 8, 0, 0], [8, 0, 0, 0], [8, 0, 0, 0], [0, 0, 0, 8]], dtype=np.uint32)
    cr = np.zeros_like(cf)
    # 9x -1bp, 3x -2bp, 7x unchanged ref out of 19 spanning reads (stutter plurality), plus a +2bp insertion at pos 3
    ind = Indels.from_list(
        [
            Indel(0, pos=1, ref_length=1, alt_allele=b"", count_fwd=9, qual_sum=270),
            Indel(0, pos=1, ref_length=2, alt_allele=b"", count_fwd=3, qual_sum=90),
            Indel(0, pos=3, ref_length=0, alt_allele=b"GG", count_fwd=11, qual_sum=330),
        ]
    )
    p0 = Pileup(cf, cr, qual_sums=cf * 30, span_depths=np.full(4, 19, dtype=np.uint32), indels=ind).to_batch()
    # Target 1: exact 50/50 tie (4x -1bp vs 4x ref out of 8) must keep reference
    ind_tie = Indels.from_list([Indel(0, pos=1, ref_length=1, alt_allele=b"", count_fwd=4, qual_sum=120)])
    p1 = Pileup(cf, cr, qual_sums=cf * 30, span_depths=np.full(4, 8, dtype=np.uint32), indels=ind_tie).to_batch()
    pile = Pileups.concat([p0, p1])
    refs = Seqs.from_parts([b"p_iso", b"p_tie"], [b"AAAA", b"AAAA"])

    both = ConsensusCaller(min_depth=3, min_indel_depth=4)(pile, refs)
    assert both[0].seq.tobytes() == b"CAGGT" and both[1].seq.tobytes() == b"CAAT"
    assert (
        ConsensusCaller(min_depth=3, substitutions=False, indels=True, min_indel_depth=4)(pile, refs)[0].seq.tobytes()
        == b"AAGGA"
    )
    assert ConsensusCaller(min_depth=3, substitutions=True, indels=False)(pile, refs)[0].seq.tobytes() == b"CAAT"
    # min_indel_fraction=0.5 blocks 9/19 stutter deletion while keeping 11/19 insertion
    assert (
        ConsensusCaller(min_depth=3, min_indel_depth=4, min_indel_fraction=0.5)(pile, refs)[0].seq.tobytes()
        == b"CAAGGT"
    )
    # Bound target and sliced pileup/target round-trip
    assert ConsensusCaller(min_depth=3).bind_targets(refs[1:])(pile[1:])[0].seq.tobytes() == b"CAAT"
    with pytest.raises(ValueError, match="min_indel_fraction"):
        ConsensusCaller(min_indel_fraction=1.5)
