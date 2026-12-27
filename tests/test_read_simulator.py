"""Tests for ReadSimulator across short, paired, long, circular, weighted, and RNA regimes."""

import numpy as np
import pytest

from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.alphabet import Alphabet
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import PairOrientation, ReadChemistry, ReadMate, Reads
from baclib.seq.reads.qc import ReadTrimmer
from baclib.seq.reads.simulate import ReadSimulator


def test_determinism_chemistry_defaults_and_orientations() -> None:
    ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=3000, rng=101)

    sim_ill = ReadSimulator(error_model=ErrorModel.ILLUMINA, coverage=12.0, seed=7)
    r_a = sim_ill(ref, run_name=b"lane1")
    r_b = sim_ill(ref, run_name=b"lane1")
    r_c = ReadSimulator(error_model=ErrorModel.ILLUMINA, coverage=12.0, seed=8)(ref)
    assert r_a == r_b and r_a != r_c
    assert r_a.n_pairs > 0 and r_a.n_pairs == len(r_a) // 2
    assert r_a.run_names.tolist() == [b"lane1"]
    assert r_a[0].info.mate is ReadMate.R1 and r_a[1].info.mate is ReadMate.R2
    assert r_a[0].info.orientation is PairOrientation.FR and r_a[0].info.chemistry is ReadChemistry.ILLUMINA
    assert not r_a[0].info.is_long
    # Verify 3' quality decay across simulated Illumina reads.
    q_5p = float(np.mean([float(r.qual[:20].mean()) for r in r_a]))
    q_3p = float(np.mean([float(r.qual[-20:].mean()) for r in r_a]))
    assert q_5p > q_3p + 2.0

    # ONT defaults automatically to unpaired long reads with log-normal length spread.
    long_ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=25_000, rng=102)
    ont = ReadSimulator(
        error_model=ErrorModel.ONT,
        n_fragments=60,
        read_length=3000,
        length_std=1500.0,
        seed=13,
    )(long_ref)
    assert len(ont) == 60 and ont.n_pairs == 0
    assert bool(np.all(ont.is_long_mask))
    assert ont[0].info.chemistry is ReadChemistry.ONT and ont[0].info.orientation is PairOrientation.NONE
    assert float(ont.lengths.std()) > 300.0

    # RF and FF paired orientations preserve orientation metadata and mate pairing.
    for orient in (PairOrientation.RF, PairOrientation.FF):
        pe = ReadSimulator(error_model=ErrorModel.ILLUMINA, n_fragments=10, orientation=orient, seed=3)(ref)
        assert len(pe) == 20 and pe.n_pairs == 10 and pe[0].info.orientation is orient


def test_circular_origin_wrapping_vs_linear_contigs() -> None:
    # Construct a 600 bp plasmid whose origin junction (550..600 + 0..50) is unique.
    raw = Seqs.random(Alphabet.DNA, n_seqs=1, length=600, rng=202)[0].seq.tobytes()
    junction_20 = raw[-10:] + raw[:10]
    junction_rc = Seqs.from_parts([b"j"], [junction_20]).reverse_complement()[0].seq.tobytes()

    perfect = ErrorModel.from_rates(sub_rate=0.0, ins_rate=0.0, del_rate=0.0, qual_std=0.0)
    ann_circ = AnnotatedSeqs.from_parts(Seqs.from_parts([b"p0"], [raw]), circular=True)
    ann_lin = AnnotatedSeqs.from_parts(Seqs.from_parts([b"p0"], [raw]), circular=False)

    sim = ReadSimulator(
        error_model=perfect,
        n_fragments=200,
        read_length=120,
        orientation=PairOrientation.NONE,
        seed=21,
    )
    reads_circ = sim(ann_circ)
    reads_lin = sim(ann_lin)
    reads_seqs_circ = sim(Seqs.from_parts([b"p0"], [raw]), circular=True)

    def _has_junction(batch: Reads) -> int:
        return sum(1 for r in batch if (junction_20 in bytes(r.seq) or junction_rc in bytes(r.seq)))

    assert _has_junction(reads_circ) >= 10
    assert _has_junction(reads_seqs_circ) >= 10
    assert _has_junction(reads_lin) == 0


def test_metagenomic_weights_n_fragments_rna_and_pipeline_integration() -> None:
    chr_seq = Seqs.random(Alphabet.DNA, n_seqs=1, length=4000, rng=301)[0].seq.tobytes()
    pls_seq = Seqs.random(Alphabet.DNA, n_seqs=1, length=1000, rng=302)[0].seq.tobytes()
    ann = AnnotatedSeqs.from_parts(Seqs.from_parts([b"chr", b"pls"], [chr_seq, pls_seq]), circular=[False, True])

    # 5x copy-number plasmid (1 kb * 5 = 5 kb effective mass vs 4 kb chromosome).
    reads_w = ReadSimulator(
        error_model=ErrorModel.ILLUMINA,
        n_fragments=300,
        read_length=100,
        orientation=PairOrientation.NONE,
        seed=44,
    )(ann, weights=[1.0, 5.0])
    assert len(reads_w) == 300
    n_chr = sum(1 for rid in reads_w.ids.tolist() if rid.startswith(b"chr:"))
    n_pls = sum(1 for rid in reads_w.ids.tolist() if rid.startswith(b"pls:"))
    assert n_chr + n_pls == 300 and n_pls > n_chr

    # Direct-RNA simulation over Alphabet.RNA emits U and zero T bytes.
    rna_tpl = Seqs.random(Alphabet.RNA, n_seqs=1, length=1000, rng=303)
    rna_model = ErrorModel.from_rates(alphabet=Alphabet.RNA, chemistry=ReadChemistry.ONT, sub_rate=0.01)
    rna_reads = ReadSimulator(
        error_model=rna_model,
        n_fragments=20,
        read_length=200,
        length_std=0.0,
        seed=55,
    )(rna_tpl)
    assert len(rna_reads) == 20 and b"U" in rna_reads.seqs.tobytes() and b"T" not in rna_reads.seqs.tobytes()

    # Pipe ReadSimulator | ReadTrimmer directly into ReadMapper.
    pipe = ReadSimulator(error_model=ErrorModel.ILLUMINA, coverage=15.0, read_length=120, seed=66) | ReadTrimmer(
        mode="mott", trim_qual=15.0, min_length=60
    )
    trimmed = pipe(ann)
    idx = MapIndexer(seeder=MinimizerSeeder(k=13, w=5))(ann.seqs)
    hits = ReadMapper()(trimmed, idx)
    assert len(hits) > 50 and float(hits.fidents.mean()) > 0.95


def test_simulator_validation_and_empty_inputs() -> None:
    empty = Seqs.empty()
    assert len(ReadSimulator(coverage=10.0)(empty)) == 0
    ref = Seqs.random(Alphabet.DNA, n_seqs=2, length=500, rng=404)
    assert len(ReadSimulator(n_fragments=0)(ref)) == 0
    assert len(ReadSimulator(coverage=10.0)(ref, weights=[0.0, 0.0])) == 0

    with pytest.raises(ValueError, match="coverage"):
        ReadSimulator(coverage=None, n_fragments=None)
    with pytest.raises(ValueError, match="coverage"):
        ReadSimulator(coverage=-1.0)
    with pytest.raises(ValueError, match="n_fragments"):
        ReadSimulator(n_fragments=-5)
    with pytest.raises(ValueError, match="weights"):
        ReadSimulator(coverage=10.0)(ref, weights=[1.0])
    with pytest.raises(ValueError, match="circular"):
        ReadSimulator(coverage=10.0)(ref, circular=[True])
