"""Tests for ErrorModel singletons, analytical helpers, empirical calibration, and chemistry-aware variant calling."""

from pathlib import Path

import numpy as np
import pytest

from baclib.interval import Interval, Intervals, Strand
from baclib.seq.align.cigar import CigarOp, Cigars, CigarStep
from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.align.pairwise import PairwiseAligner, PairwiseAlignments
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.seeds import MinimizerSeeder, RandstrobeSeeder, SyncmerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import PairOrientation, ReadChemistry, Reads
from baclib.seq.reads.qc import ReadTrimmer
from baclib.seq.reads.simulate import ReadSimulator
from baclib.seq.variants import Polisher, Variants


def _make_hp_del_reads(ref: bytes, del_pos: int, n_ref: int, n_alt: int, qual: int, chem: ReadChemistry) -> Reads:
    alt = ref[:del_pos] + ref[del_pos + 1 :]
    seqs = [ref] * n_ref + [alt] * n_alt
    ids = [f"r{i}".encode() for i in range(len(seqs))]
    quals = [np.full(len(s), qual, dtype=np.uint8) for s in seqs]
    return Reads.from_parts(ids, seqs, quals, chemistry=chem)


def _exact_hp_alns(reads: Reads, ref_len: int, del_pos: int, n_ref: int) -> PairwiseAlignments:
    n = len(reads)
    q_idx = np.arange(n, dtype=np.uint32)
    t_idx = np.zeros(n, dtype=np.uint32)
    q_ends = reads.lengths.copy()
    t_ends = np.full(n, ref_len, dtype=np.int32)
    steps_per_aln: list[list[int]] = []
    matches = np.empty(n, dtype=np.int32)
    gaps = np.empty(n, dtype=np.int32)
    for i in range(n):
        if i < n_ref:
            steps_per_aln.append([int(CigarStep(ref_len, CigarOp.EQ))])
            matches[i] = ref_len
            gaps[i] = 0
        else:
            tail = ref_len - del_pos - 1
            steps_per_aln.append(
                [
                    int(CigarStep(del_pos, CigarOp.EQ)),
                    int(CigarStep(1, CigarOp.D)),
                    int(CigarStep(tail, CigarOp.EQ)),
                ]
            )
            matches[i] = ref_len - 1
            gaps[i] = 1
    flat = np.array([s for row in steps_per_aln for s in row], dtype=np.uint32)
    lens = np.array([len(row) for row in steps_per_aln], dtype=np.int32)
    offs = Cigars.lengths_to_offsets(lens)
    return PairwiseAlignments(
        query_indices=q_idx,
        target_indices=t_idx,
        scores=matches * 2,
        matches=matches,
        mismatches=np.zeros(n, dtype=np.int32),
        gaps=gaps,
        mapq=np.full(n, 60, dtype=np.uint8),
        query_intervals=Intervals(np.zeros(n, dtype=np.int32), q_ends, np.full(n, Strand.FORWARD, dtype=np.int8)),
        target_intervals=Intervals(np.zeros(n, dtype=np.int32), t_ends, np.full(n, Strand.FORWARD, dtype=np.int8)),
        cigars=Cigars(ops=flat, offsets=offs, lengths=lens),
    )


def test_singletons_bacz_roundtrip_rna_and_validation(tmp_path: Path) -> None:
    for chem in ReadChemistry:
        em = ErrorModel.for_chemistry(chem)
        assert em.chemistry is chem and em.alphabet is Alphabet.DNA
        assert em.sub_spectrum.shape == (4, 4) and em.homopolymer_scale.shape == (32,)
        assert em.pos_qual_mean.shape == (32,) and em.phred_err_lut.shape == (256,)
    assert ErrorModel.PHRED.is_neutral and not ErrorModel.ILLUMINA.is_neutral
    assert ErrorModel.ONT.n_regimes == 3 and ErrorModel.PACBIO_CLR.n_regimes == 3
    assert ErrorModel.ONT_DUPLEX.n_regimes == 2 and ErrorModel.PACBIO_HIFI.n_regimes == 2
    assert ErrorModel.ILLUMINA.n_regimes == 1 and ErrorModel.PHRED.n_regimes == 1
    assert ErrorModel.ONT.homopolymer_scale[8] > ErrorModel.ILLUMINA.homopolymer_scale[8]
    assert ErrorModel.ELEMENT.total_error_rate < ErrorModel.ILLUMINA.total_error_rate < ErrorModel.ONT.total_error_rate

    path = tmp_path / "ont_model.bacz"
    ErrorModel.ONT.save(path)
    loaded = ErrorModel.load(path)
    assert loaded == ErrorModel.ONT and loaded.chemistry is ReadChemistry.ONT

    rna_em = ErrorModel.from_rates(alphabet=Alphabet.RNA, chemistry=ReadChemistry.ONT, sub_rate=0.005, hp_alpha=0.5)
    assert rna_em.alphabet is Alphabet.RNA and rna_em.sub_spectrum.shape == (4, 4)
    assert np.allclose(rna_em.sub_spectrum.sum(axis=1), 1.0, atol=1e-5)

    with pytest.raises(ValueError, match="sub_rate"):
        ErrorModel(sub_rate=-0.01)
    with pytest.raises(ValueError, match="indel_extend"):
        ErrorModel(indel_extend=1.0)
    with pytest.raises(ValueError, match="sub_spectrum"):
        ErrorModel(sub_spectrum=np.ones((4, 4), dtype=np.float32) * 0.25)
    with pytest.raises(ValueError, match="homopolymer_scale"):
        ErrorModel(homopolymer_scale=np.ones(16, dtype=np.float32))
    with pytest.raises(ValueError, match="regime_transitions"):
        ErrorModel(regime_transitions=np.array([[0.5, 0.1], [0.2, 0.8]], dtype=np.float32))
    with pytest.raises(ValueError, match="regime_params"):
        ErrorModel(
            regime_transitions=np.eye(2, dtype=np.float32),
            regime_params=np.array([[0.0, 1.0, 1.0, 1.0], [-5.0, 0.0, 1.0, 1.0]], dtype=np.float32),
        )


def test_analytical_scoring_seed_survival_and_trimmer_lut() -> None:
    ill, ont = ErrorModel.ILLUMINA, ErrorModel.ONT
    assert ill.kmer_survival(21) > ont.kmer_survival(21) > ErrorModel.PACBIO_CLR.kmer_survival(21)

    go_ill, ge_ill = ill.gap_penalties(scale=1.0)
    go_ont, ge_ont = ont.gap_penalties(scale=1.0)
    assert go_ill > go_ont >= 0 and ge_ill >= 1 and ge_ont >= 1

    mat_ont = ont.substitution_matrix(scale=1.0, divergence=0.02)
    assert mat_ont.alphabet is Alphabet.DNA and int(mat_ont.scores[0, 0]) > 0 and int(mat_ont.scores[0, 1]) < 0
    q = Seqs.from_parts([b"q0"], [b"ACGTACGTACGTACGTACGTACGT"])
    t = Seqs.from_parts([b"t0"], [b"ACGTACGTACGTCCGTACGTACGT"])
    alns = PairwiseAligner(matrix=mat_ont, gap_open=go_ont, gap_extend=ge_ont, emit_cigar=True)(q, t)
    assert len(alns) == 1 and int(alns.matches[0]) == 23

    min_s = MinimizerSeeder(k=15, w=10)
    sync_s = SyncmerSeeder(k=15, s=5)
    rand_s = RandstrobeSeeder(alphabet=Alphabet.DNA, k=11, s=5, w_min=10, w_max=20)
    h_ill = ill.min_seed_hits(150, min_s, recall=0.99)
    h_ont_short = ont.min_seed_hits(150, min_s, recall=0.99)
    h_ont_long = ont.min_seed_hits(2000, min_s, recall=0.99)
    assert h_ill >= h_ont_short >= 1 and h_ont_long > h_ont_short
    assert ill.min_seed_hits(150, 21) > ill.min_seed_hits(150, sync_s) >= 1
    assert ill.min_seed_hits(150, rand_s) >= 1
    assert ErrorModel.PACBIO_CLR.min_seed_hits(80, 21) == 1

    # Recalibrated phred_err_lut drives both ErrorModel.expected_errors and ReadTrimmer.
    reads = Reads.from_parts([b"r0"], [b"ACGTACGTACGT"], [np.full(12, 30, dtype=np.uint8)])
    noisy_lut = Reads.PHRED_ERR_LUT.copy()
    noisy_lut[30] = 0.25
    recal = ErrorModel.ILLUMINA.replace(phred_err_lut=noisy_lut)
    assert float(recal.expected_errors(reads)[0]) == pytest.approx(3.0, abs=1e-4)
    assert float(ErrorModel.PHRED.expected_errors(reads)[0]) == pytest.approx(0.012, abs=1e-4)
    assert len(ReadTrimmer(mode="none", max_expected_errors=1.0, error_model=ErrorModel.PHRED)(reads)) == 1
    assert len(ReadTrimmer(mode="none", max_expected_errors=1.0, error_model=recal)(reads)) == 0


def test_empirical_from_alignments_variant_masking_and_recalibration() -> None:
    rng = np.random.default_rng(77)
    bases = np.frombuffer(b"ACGT", dtype=np.uint8)
    truth_arr = bases[rng.integers(0, 4, size=1800)].copy()
    # Embed 6-bp A homopolymers to measure empirical homopolymer indel scaling.
    for pos in range(150, 1650, 150):
        truth_arr[pos : pos + 6] = ord("A")
    truth_seq = truth_arr.tobytes()
    ref_arr = truth_arr.copy()
    # Introduce 10 clonal biological SNPs (~0.55% divergence) that mask_variants=True must ignore.
    for p in range(60, 1760, 170):
        ref_arr[p] = ord("C") if ref_arr[p] != ord("C") else ord("G")

    truth = Seqs.from_parts([b"chr1"], [truth_seq])
    ref = Seqs.from_parts([b"chr1"], [ref_arr.tobytes()])

    # Deliberately biased G->T spectrum + homopolymer indel stutter + overconfident reported Q36.
    spec = np.full((4, 4), 1.0 / 3.0, dtype=np.float32)
    np.fill_diagonal(spec, 0.0)
    spec[2] = np.array([0.05, 0.05, 0.0, 0.90], dtype=np.float32)  # G -> T dominates
    custom = ErrorModel.from_rates(
        chemistry=ReadChemistry.ILLUMINA,
        sub_rate=0.008,
        ins_rate=0.001,
        del_rate=0.002,
        hp_onset=4,
        hp_alpha=1.2,
        hp_power=1.5,
        qual_5p=36.0,
        qual_mid=36.0,
        qual_3p=22.0,
        qual_std=1.5,
    ).replace(sub_spectrum=spec)

    reads = ReadSimulator(
        error_model=custom,
        coverage=35.0,
        read_length=150,
        orientation=PairOrientation.FR,
        insert_mean=300.0,
        insert_std=30.0,
        seed=99,
    )(truth)
    idx = MapIndexer(seeder=MinimizerSeeder(k=13, w=4))(ref)
    mappings = ReadMapper()(reads, idx)
    assert len(mappings) > 100

    fitted_masked = ErrorModel.from_alignments(
        reads,
        ref,
        mappings,
        base_model=ErrorModel.ILLUMINA,
        min_mapq=0,
        min_fident=0.85,
        mask_variants=True,
        max_site_af=0.25,
        prior_weight=50.0,
    )
    fitted_unmasked = ErrorModel.from_alignments(
        reads,
        ref,
        mappings,
        base_model=ErrorModel.ILLUMINA,
        min_mapq=0,
        min_fident=0.85,
        mask_variants=False,
        prior_weight=50.0,
    )
    assert fitted_masked.sub_rate < fitted_unmasked.sub_rate - 0.002
    assert float(fitted_masked.sub_spectrum[2, 3]) > 0.65  # Recovered G -> T sequencing bias
    assert float(fitted_masked.pos_qual_mean[0]) > float(fitted_masked.pos_qual_mean[-1]) + 8.0
    assert float(fitted_masked.homopolymer_scale[6]) > 1.5
    assert float(fitted_masked.phred_err_lut[36]) > float(Reads.PHRED_ERR_LUT[36]) * 5.0


def test_homopolymer_and_hybrid_chemistry_variant_calling_and_polisher() -> None:
    ref_seq = b"ACGTACGTACGTCGTACGTAAAAAAAAACGTACGTACGTACGTACGTACGTACGTACGT"
    del_pos = ref_seq.index(b"AAAAAAAAA")
    ref = Seqs.from_parts([b"locus"], [ref_seq])

    # 30% AF 1-bp homopolymer deletion at Q20: strongly discounted under ONT, high-Q under Illumina.
    ont_reads = _make_hp_del_reads(ref_seq, del_pos, n_ref=14, n_alt=6, qual=20, chem=ReadChemistry.ONT)
    ill_reads = _make_hp_del_reads(ref_seq, del_pos, n_ref=14, n_alt=6, qual=20, chem=ReadChemistry.ILLUMINA)
    unk_reads = _make_hp_del_reads(ref_seq, del_pos, n_ref=14, n_alt=6, qual=20, chem=ReadChemistry.UNKNOWN)

    alns_ont = _exact_hp_alns(ont_reads, len(ref_seq), del_pos, n_ref=14)
    alns_ill = _exact_hp_alns(ill_reads, len(ref_seq), del_pos, n_ref=14)
    alns_unk = _exact_hp_alns(unk_reads, len(ref_seq), del_pos, n_ref=14)

    v_ont = Variants.from_alignments(ont_reads, ref, alns_ont, mode="continuous", error_model="auto", min_qual=0.0)
    v_ill = Variants.from_alignments(ill_reads, ref, alns_ill, mode="continuous", error_model="auto", min_qual=0.0)
    assert len(v_ont) == 1 and len(v_ill) == 1
    assert float(v_ill.qualities[0]) > float(v_ont.qualities[0]) + 15.0

    # Neutral parity: ReadChemistry.UNKNOWN with "auto" matches error_model=None and ErrorModel.PHRED bit-for-bit.
    v_unk_auto = Variants.from_alignments(unk_reads, ref, alns_unk, mode="continuous", error_model="auto")
    v_unk_none = Variants.from_alignments(unk_reads, ref, alns_unk, mode="continuous", error_model=None)
    v_unk_phred = Variants.from_alignments(unk_reads, ref, alns_unk, mode="continuous", error_model=ErrorModel.PHRED)
    assert v_unk_auto == v_unk_none == v_unk_phred

    # Hybrid Illumina + ONT batch resolves per-read chemistry automatically via ReadInfo.CHEMISTRY.
    hyb_reads = Reads.concat([ill_reads, ont_reads])
    hyb_alns = PairwiseAlignments.concat([alns_ill, alns_ont])
    hyb_alns = hyb_alns.replace(query_indices=np.arange(len(hyb_reads), dtype=np.uint32))
    v_hyb = Variants.from_alignments(hyb_reads, ref, hyb_alns, mode="continuous", error_model="auto", min_qual=0.0)
    assert len(v_hyb) == 1 and float(v_hyb.qualities[0]) > float(v_ont.qualities[0])

    # Polisher accepts error_model="auto", explicit ErrorModel, and None.
    rng = np.random.default_rng(19)
    truth = np.frombuffer(b"ACGT", dtype=np.uint8)[rng.integers(0, 4, size=320)].tobytes()
    alt_b = b"C" if truth[120:121] != b"C" else b"G"
    draft = Seqs.from_parts([b"ctg0"], [truth[:120] + alt_b + truth[121:]])
    sim_reads = ReadSimulator(error_model=ErrorModel.ILLUMINA, coverage=20.0, read_length=120, seed=5)(
        Seqs.from_parts([b"ctg0"], [truth])
    )
    polished = Polisher(rounds=2, error_model="auto")(sim_reads, draft)
    assert bytes(polished[0].seq) == truth
    assert isinstance(Interval(0, 10, Strand.FORWARD), Interval)


def test_markov_regime_empirical_fitting_and_autocorrelation() -> None:
    ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=6000, rng=111)
    tr = np.array([[0.99, 0.01], [0.04, 0.96]], dtype=np.float32)
    pa = np.array([[2.0, 1.0, 1.0, 1.0], [-10.0, 1.0, 1.5, 1.5]], dtype=np.float32)
    two_reg = ErrorModel.from_rates(
        chemistry=ReadChemistry.ONT,
        sub_rate=0.005,
        ins_rate=0.003,
        del_rate=0.003,
        qual_5p=26.0,
        qual_mid=26.0,
        qual_3p=26.0,
        qual_std=1.5,
        regime_transitions=tr,
        regime_params=pa,
    )
    reads, truth = ReadSimulator(
        error_model=two_reg,
        n_fragments=80,
        read_length=1500,
        length_std=0.0,
        seed=73,
    ).with_truth(ref)
    assert len(reads) == 80 and len(truth) == 80

    # Within-read demeaned lag-1 Phred autocorrelation is high under sticky 2-state regimes.
    ac_vals = []
    for r in reads:
        qf = r.qual.astype(np.float64)
        qf = qf - qf.mean()
        denom = float(np.dot(qf, qf))
        if denom > 1e-6:
            ac_vals.append(float(np.dot(qf[:-1], qf[1:]) / denom))
    assert float(np.mean(ac_vals)) > 0.5

    fitted = ErrorModel.from_alignments(
        reads,
        ref,
        truth,
        base_model=ErrorModel.PHRED,
        n_regimes=2,
        min_mapq=0,
        min_fident=0.5,
        prior_weight=5.0,
    )
    assert fitted.n_regimes == 2
    assert float(fitted.regime_transitions[0, 0]) > 0.90
    assert float(fitted.regime_transitions[1, 1]) > 0.75
    assert float(fitted.regime_params[0, 0]) > float(fitted.regime_params[1, 0]) + 5.0
