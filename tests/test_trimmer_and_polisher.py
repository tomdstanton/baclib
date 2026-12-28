"""Tests for `ReadTrimmer`, `Variants.apply`, and iterative `Polisher` pipelines."""

from typing import Any

import numpy as np
import pytest

from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, WalkSpeller
from baclib.seq.models import Seqs
from baclib.seq.orf import OrfFinder, Translator
from baclib.seq.reads.models import PairOrientation, ReadChemistry, Reads
from baclib.seq.reads.qc import ReadTrimmer
from baclib.seq.variants import Polisher, Variant, Variants


def _tile_reads(template: bytes, read_len: int, step: int, *, qual: int = 35) -> Reads:
    frags = [template[pos : pos + read_len] for pos in range(0, max(len(template) - read_len + 1, 1), step)]
    frags.extend((template[:read_len], template[-read_len:]))
    raw = Seqs.from_parts([f"r{i}".encode() for i in range(len(frags))], frags)
    mixed = Seqs.concat([raw[::2], raw[1::2].reverse_complement()])
    return Reads.from_seqs(mixed, default_qual=qual)


def test_read_trimmer_modes_artifacts_and_zero_copy() -> None:
    # 1. Zero-copy identity fast path when all reads pass unmodified
    clean = Reads.from_seqs(Seqs.from_parts([b"c0", b"c1"], [b"ACGTACGTACGT", b"TGCATGCATGCA"]), default_qual=40)
    assert ReadTrimmer(mode="mott", trim_qual=20.0)(clean) is clean and len(ReadTrimmer()(Reads.empty())) == 0

    # 2. Mott trimming retains exact boundary Q == trim_qual (Phred 20) and strips degraded tails
    q20 = np.full(12, 20, dtype=np.uint8)
    q_degraded = np.array([5, 5, 5, 35, 35, 35, 35, 35, 35, 4, 4, 4], dtype=np.uint8)
    q_all_low = np.full(12, 5, dtype=np.uint8)
    mott_reads = Reads.from_parts([b"exact20", b"tails", b"drop"], [b"ACGTACGTACGT"] * 3, [q20, q_degraded, q_all_low])
    mott_out = ReadTrimmer(mode="mott", trim_qual=20.0, min_length=4)(mott_reads)
    assert mott_out.ids.tolist() == [b"exact20", b"tails"]
    assert bytes(mott_out[0].seq) == b"ACGTACGTACGT" and bytes(mott_out[1].seq) == b"TACGTA"

    # 3. Sliding-window ("window") and per-base ("tails") modes with cut_front/cut_tail control
    win_r = Reads.from_parts(
        [b"w0"], [b"ATGCTAGCTAGC"], [np.array([5, 5, 30, 30, 30, 30, 30, 30, 10, 5, 5, 5], dtype=np.uint8)]
    )
    assert (
        bytes(ReadTrimmer(mode="window", trim_qual=20.0, window_size=4, cut_front=True, cut_tail=True)(win_r)[0].seq)
        == b"GCTAGC"
    )
    assert bytes(ReadTrimmer(mode="tails", trim_qual=20.0, cut_front=False, cut_tail=True)(win_r)[0].seq) == b"ATGCTAGC"

    # 4. Fixed crops, leading/trailing N, and 2-color poly-G tail (with 1 dark-cycle mismatch)
    art = Reads.from_seqs(
        Seqs.from_parts(
            [b"g_pure", b"g_noisy", b"n_crop"], [b"CCACGTACGTGGGGGGGGGG", b"CCACGTACGTGGGGGGGTGG", b"CCNNACGTACGTNNTT"]
        ),
        default_qual=35,
    )
    art_out = ReadTrimmer(mode="none", crop_front=2, crop_tail=0, poly_g_min_len=10, trim_n=True, max_crop_length=18)(
        art
    )
    assert [bytes(art_out[i].seq) for i in range(3)] == [b"ACGTACGT", b"ACGTACGT", b"ACGTACGTNNTT"]

    # 5. expected_errors, min_mean_qual, max_length, max_n_count, paired keep_orphans, and .stream()
    r1 = Reads.from_seqs(
        Seqs.from_parts([b"p0/1", b"p1/1", b"p2/1"], [b"ACGTACGTACGT", b"ACGTACGTACGT", b"ACGTNNNCGTAC"]),
        default_qual=40,
    )
    r2 = Reads.from_parts(
        [b"p0/2", b"p1/2", b"p2/2"],
        [b"TGCATGCATGCA"] * 3,
        [b"IIIIIIIIIIII", b"############", b"IIIIIIIIIIII"],
        phred_offset=33,
    )
    ees = r2.expected_errors()
    assert ees[1] > ees[0] and float(r2.mean_quals()[0]) > float(r2.mean_quals()[1])
    assert ReadTrimmer(mode="none", min_mean_qual=25.0)(r2).ids.tolist() == [b"p0/2", b"p2/2"]

    pe = Reads.from_paired(r1, r2, orientation=PairOrientation.FR, chemistry=ReadChemistry.ILLUMINA, run_name=b"lane1")
    t_orph = ReadTrimmer(mode="mott", trim_qual=20.0, min_length=8, max_length=12, max_n_count=1, keep_orphans=True)
    res_orph = t_orph(pe)
    assert res_orph.n_pairs == 1 and res_orph.unpaired.ids.tolist() == [b"p1", b"p2"]
    assert all(not r.is_paired for r in res_orph.unpaired)

    res_strict = ReadTrimmer(mode="mott", trim_qual=20.0, min_length=8, max_n_count=1, keep_orphans=False)(pe)
    assert len(res_strict) == 2 and res_strict.n_pairs == 1 and res_strict.ids.tolist() == [b"p0", b"p0"]
    assert Reads.concat(t_orph.stream([pe[:2], pe[2:4], pe[4:]])) == res_orph

    bad_cases: tuple[dict[str, Any], ...] = (
        {"mode": "bad"},
        {"trim_qual": -1.0},
        {"window_size": 0},
        {"crop_front": -1},
        {"max_crop_length": 0},
        {"poly_g_min_len": -1},
        {"min_length": 0},
        {"min_length": 10, "max_length": 5},
        {"min_mean_qual": -1.0},
        {"max_expected_errors": -0.5},
        {"max_n_count": -1},
    )
    for bad_kw in bad_cases:
        with pytest.raises(ValueError):
            ReadTrimmer(**bad_kw)


def test_variants_apply_indels_conflicts_haplotypes_and_errors() -> None:
    targets = Seqs.from_parts([b"KL1", b"KL2"], [b"ATGAAACCCGGGTTT", b"CCGGTTAACC"])

    # 1. Mixed SNP, pure insertion, simultaneous insertion+SNP at pos 6, VCF deletion, and untouched target
    vs = Variants.from_list(
        [
            Variant(0, 3, b"A", b"G"),
            Variant(0, 6, b"", b"TT"),
            Variant(0, 6, b"C", b"A"),
            Variant(0, 9, b"GGG", b"G"),
            Variant(0, 12, b"TT", b""),
        ]
    )
    out = vs.apply(targets)
    assert (
        out.ids.tolist() == [b"KL1", b"KL2"]
        and bytes(out[0].seq) == b"ATGGAATTACCGT"
        and bytes(out[1].seq) == b"CCGGTTAACC"
    )

    # 2. Greedy conflict resolution ranked by (frequency, qual, alt_depth) descending
    competing = Variants.from_list(
        [
            Variant(0, 3, b"AAA", b"TTT", frequency=0.35, qual=90.0),
            Variant(0, 4, b"A", b"G", frequency=0.80, qual=50.0),
            Variant(0, 6, b"", b"GG", frequency=0.25, qual=95.0),
            Variant(0, 6, b"", b"CC", frequency=0.75, qual=40.0),
            Variant(0, 9, b"GGG", b"", frequency=0.90, qual=60.0),
            Variant(0, 10, b"", b"AA", frequency=0.40, qual=80.0),
        ]
    )
    assert bytes(competing.apply(targets)[0].seq) == b"ATGAGACCCCCTTT"

    # 3. Haplotype-specific reconstruction & min_qual / min_af filters
    phased = Variants.from_list(
        [
            Variant(1, 0, b"C", b"A", frequency=0.5, qual=60.0, haplotype_id=0),
            Variant(1, 0, b"C", b"T", frequency=0.5, qual=60.0, haplotype_id=1),
            Variant(1, 8, b"C", b"G", frequency=0.5, qual=10.0, haplotype_id=0),
        ]
    )
    assert bytes(phased.apply(targets, haplotype_id=0, min_qual=20.0)[1].seq) == b"ACGGTTAACC"
    assert bytes(phased.apply(targets, haplotype_id=1)[1].seq) == b"TCGGTTAACC"
    assert np.shares_memory(phased.apply(targets, min_af=0.99).seqs, targets.seqs)

    # 4. Validation errors: out-of-bounds seq_index, out-of-bounds span, verify_ref mismatch
    with pytest.raises(IndexError):
        Variants.from_list([Variant(5, 0, b"A", b"G")]).apply(targets)
    with pytest.raises(ValueError, match="out of bounds"):
        Variants.from_list([Variant(1, 9, b"CCC", b"A")]).apply(targets)
    with pytest.raises(ValueError, match="reference allele"):
        Variants.from_list([Variant(0, 0, b"G", b"T")]).apply(targets, verify_ref=True)
    assert bytes(Variants.from_list([Variant(0, 0, b"G", b"T")]).apply(targets, verify_ref=False)[0].seq[:3]) == b"TTG"


def test_polisher_multi_round_deconvolve_and_chained_pipeline() -> None:
    rng = np.random.default_rng(77)
    sense = np.frombuffer(b"GCTGCCCTGATCGTTGACGATGAAAAAAAGTTCTACAACACCGGCCGTTCCCAGCCGGTG", dtype="S3")
    cds = b"ATG" + sense[rng.integers(0, len(sense), size=78)].tobytes() + b"TAA"
    flanks = Seqs.random(Alphabet.DNA, n_seqs=2, length=149, seed=78)
    truth = b"T" + bytes(flanks[0].seq[:146]) + b"TAA" + cds + bytes(flanks[1].seq) + b"A"
    rc_truth = bytes(Seqs.from_parts([b"t"], [truth]).reverse_complement()[0].seq)

    # Corrupt draft with 2 SNPs, a 1-bp frameshift insertion inside the CDS, and a 2-bp deletion downstream
    snp1 = b"C" if truth[90:91] != b"C" else b"G"
    snp2 = b"A" if truth[220:221] != b"A" else b"T"
    corrupted = truth[:90] + snp1 + truth[91:220] + snp2 + truth[221:260] + b"A" + truth[260:430] + truth[432:]
    draft = Seqs.from_parts([b"KL1_draft"], [corrupted])
    reads = _tile_reads(truth, read_len=120, step=15, qual=35)

    # Verify draft CDS is broken before polishing, then 100% restored after Polisher
    orf_pipe = OrfFinder(min_length=90, include_partial=False) | Translator(to_stop=True, init_met=True)
    expected_prot = bytes(Translator(to_stop=True, init_met=True)(Seqs.from_parts([b"c"], [cds]))[0].seq)
    assert expected_prot not in {bytes(p.seq) for p in orf_pipe(draft)}

    polisher = Polisher(rounds=2, min_qual=15.0, min_alt_count=2.0, min_af=0.5)
    polished = polisher(reads, draft)
    assert bytes(polished[0].seq) == truth and expected_prot in {bytes(p.seq) for p in orf_pipe(polished)}

    # Shared-flank mixture polishing with deconvolve=True (galF flank shared by KL1 and KL2)
    galf = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=120, seed=79)[0].seq)
    t1, t2 = (bytes(s.seq) for s in Seqs.random(Alphabet.DNA, n_seqs=2, length=180, seed=80))
    kl1, kl2 = galf + t1, galf + t2
    kl2_draft = kl2[:200] + (b"G" if kl2[200:201] != b"G" else b"C") + kl2[201:]
    r_kl1 = _tile_reads(kl1, read_len=100, step=20, qual=35)
    mix_reads = Reads.concat([r_kl1, r_kl1, _tile_reads(kl2, read_len=100, step=25, qual=35)])
    mix_pol = Polisher(rounds=2, deconvolve=True, min_qual=15.0, min_alt_count=2.0)(
        mix_reads, Seqs.from_parts([b"KL1", b"KL2"], [kl1, kl2_draft])
    )
    assert bytes(mix_pol[0].seq) == kl1 and bytes(mix_pol[1].seq) == kl2

    # End-to-end 4-stage | pipeline: ReadTrimmer | Assembler | WalkSpeller | Polisher.bind_queries(clean)
    raw_reads = Reads.from_seqs(
        Seqs.from_parts(reads.ids, [bytes(r.seq) + b"GGGGGGGGGG" for r in reads]), default_qual=35
    )
    trimmer = ReadTrimmer(mode="mott", trim_qual=20.0, poly_g_min_len=10, min_length=60)
    pipe = trimmer | Assembler(k=21, min_count=2) | WalkSpeller() | polisher.bind_queries(trimmer(raw_reads))
    final_tigs = pipe(raw_reads)
    assert len(final_tigs) == 1 and bytes(final_tigs[0].seq) in (truth, rc_truth)

    with pytest.raises(ValueError, match="emit_cigar"):
        Polisher(indexer=MapIndexer(), mapper=ReadMapper(aligner=None))
