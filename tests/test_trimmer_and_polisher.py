"""Tests for `ReadTrimmer`, `Variants.apply`, and iterative `Polisher` pipelines."""

from typing import Any

import numpy as np
import pytest

from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.assembly import Assembler, WalkSpeller
from baclib.seq.models import Seqs
from baclib.seq.orf import OrfFinder, Translator
from baclib.seq.reads import PairOrientation, ReadChemistry, Reads, ReadTrimmer
from baclib.seq.variants import Polisher, Variant, Variants

_COMP = bytes.maketrans(b"ACGTacgt", b"TGCAtgca")


def _rc(seq: bytes) -> bytes:
    return seq.translate(_COMP)[::-1]


def _rand_dna(rng: np.random.Generator, n: int) -> bytes:
    return np.frombuffer(b"ACGT", dtype=np.uint8)[rng.integers(0, 4, size=n)].tobytes()


def _tile_reads(template: bytes, read_len: int, step: int, *, qual: int = 35) -> Reads:
    q = np.full(read_len, qual, dtype=np.uint8)
    seqs: list[bytes] = []
    quals: list[np.ndarray] = []
    ids: list[bytes] = []
    for idx, pos in enumerate(range(0, max(len(template) - read_len + 1, 1), step)):
        frag = template[pos : pos + read_len]
        seqs.append(_rc(frag) if (idx % 2 == 1) else frag)
        quals.append(q)
        ids.append(f"r{idx}".encode())
    for tag, frag in ((b"end_l", template[:read_len]), (b"end_r", template[-read_len:])):
        seqs.append(frag)
        quals.append(q)
        ids.append(tag)
    return Reads.from_parts(ids, seqs, quals)


def test_read_trimmer_modes_artifacts_and_zero_copy() -> None:
    # 1. Zero-copy identity fast path when all reads pass unmodified
    clean = Reads.from_parts([b"c0", b"c1"], [b"ACGTACGTACGT", b"TGCATGCATGCA"], [b"IIIIIIIIIIII"] * 2, phred_offset=33)
    assert ReadTrimmer(mode="mott", trim_qual=20.0)(clean) is clean
    assert len(ReadTrimmer()(Reads.empty())) == 0

    # 2. Mott trimming retains exact boundary Q == trim_qual (Phred 20 = '5') and strips degraded tails
    q20 = np.full(12, 20, dtype=np.uint8)
    q_degraded = np.array([5, 5, 5, 35, 35, 35, 35, 35, 35, 4, 4, 4], dtype=np.uint8)
    q_all_low = np.full(12, 5, dtype=np.uint8)
    mott_reads = Reads.from_parts([b"exact20", b"tails", b"drop"], [b"ACGTACGTACGT"] * 3, [q20, q_degraded, q_all_low])
    mott_out = ReadTrimmer(mode="mott", trim_qual=20.0, min_length=4)(mott_reads)
    assert mott_out.ids.tolist() == [b"exact20", b"tails"]
    assert bytes(mott_out[0].seq) == b"ACGTACGTACGT"
    assert bytes(mott_out[1].seq) == b"TACGTA"

    # 3. Sliding-window ("window") and per-base ("tails") modes with cut_front/cut_tail control
    win_q = np.array([5, 5, 30, 30, 30, 30, 30, 30, 10, 5, 5, 5], dtype=np.uint8)
    win_r = Reads.from_parts([b"w0"], [b"ATGCTAGCTAGC"], [win_q])
    out_w = ReadTrimmer(mode="window", trim_qual=20.0, window_size=4, cut_front=True, cut_tail=True)(win_r)
    assert bytes(out_w[0].seq) == b"GCTAGC"
    out_tail_only = ReadTrimmer(mode="tails", trim_qual=20.0, cut_front=False, cut_tail=True)(win_r)
    assert bytes(out_tail_only[0].seq) == b"ATGCTAGC"

    # 4. Fixed crops, leading/trailing N, and 2-color poly-G tail (with 1 dark-cycle mismatch)
    art = Reads.from_parts(
        [b"g_pure", b"g_noisy", b"n_crop"],
        [b"CCACGTACGTGGGGGGGGGG", b"CCACGTACGTGGGGGGGTGG", b"CCNNACGTACGTNNTT"],
        [np.full(20, 35, dtype=np.uint8), np.full(20, 35, dtype=np.uint8), np.full(16, 35, dtype=np.uint8)],
    )
    art_out = ReadTrimmer(
        mode="none",
        crop_front=2,
        crop_tail=0,
        poly_g_min_len=10,
        trim_n=True,
        max_crop_length=18,
    )(art)
    assert bytes(art_out[0].seq) == b"ACGTACGT"
    assert bytes(art_out[1].seq) == b"ACGTACGT"
    assert bytes(art_out[2].seq) == b"ACGTACGTNNTT"

    # 5. Post-trim max_length, max_n_count, paired keep_orphans, and out-of-core .stream()
    r1 = Reads.from_parts(
        [b"p0/1", b"p1/1", b"p2/1"],
        [b"ACGTACGTACGT", b"ACGTACGTACGT", b"ACGTNNNCGTAC"],
        [b"IIIIIIIIIIII", b"IIIIIIIIIIII", b"IIIIIIIIIIII"],
        phred_offset=33,
    )
    r2 = Reads.from_parts(
        [b"p0/2", b"p1/2", b"p2/2"],
        [b"TGCATGCATGCA", b"TGCATGCATGCA", b"TGCATGCATGCA"],
        [b"IIIIIIIIIIII", b"############", b"IIIIIIIIIIII"],
        phred_offset=33,
    )
    pe = Reads.from_paired(r1, r2, orientation=PairOrientation.FR, chemistry=ReadChemistry.ILLUMINA, run_name=b"lane1")
    t_orph = ReadTrimmer(mode="mott", trim_qual=20.0, min_length=8, max_length=12, max_n_count=1, keep_orphans=True)
    res_orph = t_orph(pe)
    assert res_orph.n_pairs == 1 and res_orph.unpaired.ids.tolist() == [b"p1", b"p2"]
    assert all(not r.is_paired for r in res_orph.unpaired)

    res_strict = ReadTrimmer(mode="mott", trim_qual=20.0, min_length=8, max_n_count=1, keep_orphans=False)(pe)
    assert len(res_strict) == 2 and res_strict.n_pairs == 1 and res_strict.ids.tolist() == [b"p0", b"p0"]

    streamed = Reads.concat(t_orph.stream([pe[:2], pe[2:4], pe[4:]]))
    assert streamed == res_orph

    for bad in (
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
    ):
        bad_kw: dict[str, Any] = bad
        with pytest.raises(ValueError):
            ReadTrimmer(**bad_kw)


def test_variants_apply_indels_conflicts_haplotypes_and_errors() -> None:
    targets = Seqs.from_parts([b"KL1", b"KL2"], [b"ATGAAACCCGGGTTT", b"CCGGTTAACC"])

    # 1. Mixed SNP, pure insertion, simultaneous insertion+SNP at pos 6, VCF deletion, and untouched target
    vs = Variants.from_list(
        [
            Variant(0, 3, b"A", b"G"),
            Variant(0, 6, b"", b"TT"),  # pure insertion immediately before pos 6
            Variant(0, 6, b"C", b"A"),  # simultaneous SNP at pos 6 (does NOT conflict with (6, 0))
            Variant(0, 9, b"GGG", b"G"),  # VCF-anchored 2-bp deletion
            Variant(0, 12, b"TT", b""),  # pure 2-bp deletion
        ]
    )
    out = vs.apply(targets)
    assert out.ids.tolist() == [b"KL1", b"KL2"]
    assert bytes(out[0].seq) == b"ATGGAATTACCGT"
    assert bytes(out[1].seq) == b"CCGGTTAACC"

    # 2. Greedy conflict resolution ranked by (frequency, qual, alt_depth) descending
    competing = Variants.from_list(
        [
            Variant(0, 3, b"AAA", b"TTT", frequency=0.35, qual=90.0),
            Variant(0, 4, b"A", b"G", frequency=0.80, qual=50.0),  # highest AF wins over [3, 6) span
            Variant(0, 6, b"", b"GG", frequency=0.25, qual=95.0),
            Variant(0, 6, b"", b"CC", frequency=0.75, qual=40.0),  # competing insertion at pos 6 -> higher AF wins
            Variant(0, 9, b"GGG", b"", frequency=0.90, qual=60.0),  # deletion [9, 12) wins over interior ins at 10
            Variant(0, 10, b"", b"AA", frequency=0.40, qual=80.0),  # interior to [9, 12) -> skipped
        ]
    )
    resolved = competing.apply(targets)
    assert bytes(resolved[0].seq) == b"ATGAGACCCCCTTT"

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
    assert phased.apply(targets, min_af=0.99).seqs.ctypes.data == targets.seqs.ctypes.data  # zero-copy no-op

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
    sense = b"GCT GCC GCA GCG CGT CGC AAT AAC GAT GAC CAA CAG GAA GAG GGT GGC ATT ATC CTG CTC AAA AAG TTC CCG".split()
    cds = b"ATG" + b"".join(sense[int(i)] for i in rng.integers(0, len(sense), size=78)) + b"TAA"
    truth = b"T" + _rand_dna(rng, 146) + b"TAA" + cds + _rand_dna(rng, 149) + b"A"

    # Corrupt draft with 2 SNPs, a 1-bp frameshift insertion inside the CDS, and a 2-bp deletion downstream
    snp1 = b"C" if truth[90:91] != b"C" else b"G"
    snp2 = b"A" if truth[220:221] != b"A" else b"T"
    corrupted = (
        truth[:90]
        + snp1
        + truth[91:220]
        + snp2
        + truth[221:260]
        + b"A"  # 1-bp frameshift insertion inside CDS
        + truth[260:430]
        + truth[432:]  # 2-bp deletion
    )
    draft = Seqs.from_parts([b"KL1_draft"], [corrupted])
    reads = _tile_reads(truth, read_len=120, step=15, qual=35)

    # Verify draft CDS is broken before polishing, then 100% restored after Polisher
    expected_prot = bytes(Translator(to_stop=True, init_met=True)(Seqs.from_parts([b"c"], [cds]))[0].seq)
    draft_prots = {
        bytes(p.seq)
        for p in (OrfFinder(min_length=90, include_partial=False) | Translator(to_stop=True, init_met=True))(draft)
    }
    assert expected_prot not in draft_prots

    polisher = Polisher(rounds=2, min_qual=15.0, min_alt_count=2.0, min_af=0.5)
    polished = polisher(reads, draft)
    assert bytes(polished[0].seq) == truth
    pol_prots = {
        bytes(p.seq)
        for p in (OrfFinder(min_length=90, include_partial=False) | Translator(to_stop=True, init_met=True))(polished)
    }
    assert expected_prot in pol_prots

    # Shared-flank mixture polishing with deconvolve=True (galF flank shared by KL1 and KL2)
    galf = _rand_dna(rng, 120)
    kl1 = galf + _rand_dna(rng, 180)
    kl2 = galf + _rand_dna(rng, 180)
    kl2_alt = b"G" if kl2[200:201] != b"G" else b"C"
    kl2_draft = kl2[:200] + kl2_alt + kl2[201:]
    mix_reads = Reads.concat(
        [
            _tile_reads(kl1, read_len=100, step=20, qual=35),
            _tile_reads(kl1, read_len=100, step=20, qual=35),
            _tile_reads(kl2, read_len=100, step=25, qual=35),
        ]
    )
    mix_pol = Polisher(rounds=2, deconvolve=True, min_qual=15.0, min_alt_count=2.0)(
        mix_reads, Seqs.from_parts([b"KL1", b"KL2"], [kl1, kl2_draft])
    )
    assert bytes(mix_pol[0].seq) == kl1 and bytes(mix_pol[1].seq) == kl2

    # End-to-end 4-stage | pipeline: ReadTrimmer | Assembler | WalkSpeller | Polisher.bind_queries(clean)
    # Append 2-color poly-G tails onto raw reads; trimmer strips them before assembly + polishing
    raw_seqs = [bytes(r.seq) + b"GGGGGGGGGG" for r in reads]
    raw_quals = [np.concatenate((r.qual, np.full(10, 35, dtype=np.uint8))) for r in reads]
    raw_reads = Reads.from_parts(reads.ids, raw_seqs, raw_quals)
    trimmer = ReadTrimmer(mode="mott", trim_qual=20.0, poly_g_min_len=10, min_length=60)
    clean_for_polish = trimmer(raw_reads)
    pipe = trimmer | Assembler(k=21, min_count=2) | WalkSpeller() | polisher.bind_queries(clean_for_polish)
    final_tigs = pipe(raw_reads)
    assert len(final_tigs) == 1 and bytes(final_tigs[0].seq) in (truth, _rc(truth))

    # Validation guard: Polisher requires emit_cigar=True
    with pytest.raises(ValueError, match="emit_cigar"):
        Polisher(indexer=MapIndexer(), mapper=ReadMapper(aligner=None))
