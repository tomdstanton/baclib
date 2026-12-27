from pathlib import Path

import numpy as np
import pytest

from baclib.io.bacz import BaczWriter
from baclib.io.store import BatchStore
from baclib.math.sparse import PairHitsBase
from baclib.seq.alphabet import GeneticCode
from baclib.seq.codons import CodonDeltaFlags, CodonDeltas
from baclib.seq.models import Seqs


def _make_cds_batch() -> Seqs:
    kf0 = b"ATGAAAACTTTTGGTCGCGAAGTTGCTCTGAAACTGATTGATCCGGTTCGTAAAGAATAA"
    # a1: syn + nonsyn SNP; a2: GTG start + 1-codon del; a3: 1-codon ins + IUPAC/lowercase + 2-bp overhang
    a1 = b"ATGGAAACTTTCTG"[:9] + b"TTC" + kf0[12:]
    a2 = b"GTGAAAACTTTT" + kf0[15:]
    a3 = b"ATGAAAACTGCTTTnggTCGCGAAGTTGCTCTGAAACTGATTGATCCGGTTCGTAAAGAATAAAC"
    kf1 = b"ATGGATGCTCGCTACAAACCGTTTGACGAAATTCTGAATCAGTGGGTCAAACGTTTCTGA"
    return Seqs.from_parts(
        [b"kf0", b"a1", b"a2", b"a3", b"kf1", b"p1", b"p2", b"empty"], [kf0, a1, a2, a3, kf1, b"A", b"GT", b""]
    )


def test_codon_deltas_lossless_encoding_append_and_hints() -> None:
    seqs = _make_cds_batch()
    deltas = CodonDeltas.from_seqs(seqs, genetic_code=GeneticCode.BACTERIAL, min_aa_identity=0.80)
    assert len(deltas) == len(seqs) and deltas.to_seqs() == seqs and deltas.to_seqs([3, 0, 7, -1]) == seqs[[3, 0, 7, 7]]
    assert len(deltas[b"a3"]) == len(seqs[b"a3"])
    assert (
        deltas[b"kf0"].keyframe_id
        == deltas[b"a1"].keyframe_id
        == deltas[b"a2"].keyframe_id
        == deltas[b"a3"].keyframe_id
        != deltas[b"kf1"].keyframe_id
    )
    # Longest-first standalone selection picks `a3` (65 bp) as keyframe 0 and stays 100% lossless
    assert bool(deltas[b"a3"].flags & CodonDeltaFlags.ALL_PRESENT) and bool(
        deltas[b"a3"].flags & CodonDeltaFlags.HAS_ESCAPES
    )

    # Explicit `kf0`-rooted hints exercise 0-byte payload, 6-byte 2-SNP payload, deletion mask, and escapes
    hints_root = np.array([0, 0, 0, 0, -1, -1, -1, -1], dtype=np.int32)
    rooted = CodonDeltas.from_seqs(
        seqs, keyframe_hints=hints_root, genetic_code=GeneticCode.BACTERIAL, min_aa_identity=0.80
    )
    assert rooted.to_seqs() == seqs
    assert bool(rooted[b"kf0"].flags & CodonDeltaFlags.ALL_PRESENT) and bool(
        rooted[b"a1"].flags & CodonDeltaFlags.ALL_PRESENT
    )
    assert not bool(rooted[b"a2"].flags & CodonDeltaFlags.ALL_PRESENT) and bool(
        rooted[b"a3"].flags & CodonDeltaFlags.HAS_ESCAPES
    )
    assert len(rooted[b"kf0"].payload) == 0 and len(rooted[b"a1"].payload) == 6

    # Append-only immutability with combined-index `keyframe_hints`
    old_len, old_kfs, old_kf_ids = len(deltas), deltas.keyframes, deltas.keyframe_ids.copy()
    old_payloads = [bytes(deltas[i].payload) for i in range(old_len)]

    kf0_seq = bytes(seqs[0].seq)
    n0 = kf0_seq[:6] + b"ACG" + kf0_seq[9:]  # hint -> existing allele 0 (synonymous ACC->ACG)
    n1 = b"ATGCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTTGA"  # hint -> -1 (new keyframe)
    n2 = b"ATGCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGCTGA"  # hint -> old_len + 1 (chains to n1)
    n3 = b"ATGTGGTTTTACTGGTTTTACTGGTTTTACTGGTTTTACTGGTTTTACTGGTTTTACTAA"  # bad hint -> 0, auto-promoted
    new_batch = Seqs.from_parts([b"n0", b"n1", b"n2", b"n3"], [n0, n1, n2, n3])
    hints = np.array([0, -1, old_len + 1, 0], dtype=np.int32)

    appended = deltas.append(new_batch, keyframe_hints=hints, min_aa_identity=0.80)
    assert len(appended) == old_len + 4 and appended.keyframes[: len(old_kfs)] == old_kfs
    assert np.array_equal(appended.keyframe_ids[:old_len], old_kf_ids)
    assert [bytes(appended[i].payload) for i in range(old_len)] == old_payloads
    assert appended.to_seqs() == Seqs.concat((seqs, new_batch))
    assert appended[b"n0"].keyframe_id == appended[b"kf0"].keyframe_id
    assert appended[b"n1"].keyframe_id == appended[b"n2"].keyframe_id
    assert appended[b"n3"].keyframe_id != appended[b"kf0"].keyframe_id
    assert appended.append(Seqs.empty()) is appended

    # Standalone `append` (`keyframe_hints=None`) reuses existing keyframes without mutating base rows
    app_auto = deltas.append(new_batch)
    assert app_auto.keyframes[: len(old_kfs)] == old_kfs and np.array_equal(app_auto.keyframe_ids[:old_len], old_kf_ids)
    assert app_auto.to_seqs() == Seqs.concat((seqs, new_batch))
    assert (
        app_auto[b"n0"].keyframe_id == app_auto[b"kf0"].keyframe_id
        and app_auto[b"n1"].keyframe_id == app_auto[b"n2"].keyframe_id
    )


def test_codon_deltas_serialization_slicing_concat_and_arrow(tmp_path: Path) -> None:
    seqs = _make_cds_batch()
    deltas = CodonDeltas.from_seqs(seqs, genetic_code=GeneticCode.MYCOPLASMA)

    sub = deltas[1:5]
    assert sub.genetic_code is GeneticCode.MYCOPLASMA and sub.to_seqs() == seqs[1:5]
    assert deltas[[4, 0, 2]].to_seqs() == seqs[[4, 0, 2]]

    z_seq = Seqs.from_parts([b"z0"], [b"ATGCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCTAA"])
    other = CodonDeltas.from_seqs(z_seq, genetic_code=GeneticCode.MYCOPLASMA)
    assert CodonDeltas.concat([deltas[:3], other]).to_seqs() == Seqs.concat((seqs[:3], other.to_seqs()))

    assert CodonDeltas.from_bytes(deltas.to_bytes()) == deltas
    rt_arrow = CodonDeltas.from_arrow(deltas)
    assert rt_arrow == deltas and rt_arrow.genetic_code is GeneticCode.MYCOPLASMA and rt_arrow.to_seqs() == seqs

    p = tmp_path / "codons.bacz"
    with BaczWriter(p, CodonDeltas, row_group_size=3) as w:
        w.write(deltas[:4])
        w.write(deltas[4:])
    with BatchStore.open(p) as st:
        assert len(st) == len(deltas) and st[:].to_seqs() == seqs and st[[3, 0, 6]].to_seqs() == seqs[[3, 0, 6]]
        assert st[b"a2"].seq_length == len(seqs[b"a2"])


def test_codon_divergence_fast_path_fallback_and_nei_gojobori() -> None:
    # c0=ATG TTT AAA GGT GAA..; c1=1 syn + 1 nonsyn; c2=AAA->GAG (1 syn + 1 nonsyn); c3=del AAA (3 bp); c4=ATG (0 syn sites)
    base = b"ATGTTTAAAGGTGAACTGAAAGCTATCGTTCGTCAGCTGGAAGAAATCAAAGTTTAA"
    c1 = b"ATGTTCGAAGGTGAACTGAAAGCTATCGTTCGTCAGCTGGAAGAAATCAAAGTTTAA"
    c2 = b"ATGTTTGAGGGTGAACTGAAAGCTATCGTTCGTCAGCTGGAAGAAATCAAAGTTTAA"
    c3 = b"ATGTTTGGTGAACTGAAAGCTATCGTTCGTCAGCTGGAAGAAATCAAAGTTTAA"
    seqs = Seqs.from_parts([b"c0", b"c1", b"c2", b"c3", b"c4"], [base, c1, c2, c3, b"ATG"])

    same_kf = CodonDeltas.from_seqs(
        seqs, keyframe_hints=np.array([0, 0, 0, 0, -1], dtype=np.int32), min_aa_identity=0.7
    )
    assert same_kf.keyframe_ids[0] == same_kf.keyframe_ids[1] == same_kf.keyframe_ids[2] == same_kf.keyframe_ids[3]
    diff_kf = CodonDeltas.from_seqs(seqs, keyframe_hints=np.full(5, -1, dtype=np.int32))
    assert len(np.unique(diff_kf.keyframe_ids)) == 5

    q_idx, t_idx = np.array([0, 0, 0, 0, 1, 4], dtype=np.uint32), np.array([0, 1, 2, 3, 2, 4], dtype=np.uint32)
    div_fast = same_kf.pairwise_divergence(q_idx, t_idx, jukes_cantor=True)
    div_fall = diff_kf.pairwise_divergence(q_idx, t_idx, jukes_cantor=True)

    # Same-keyframe O(k_diff) bitwise path and cross-keyframe SIMD fallback must agree numerically
    assert np.array_equal(div_fast.aligned_codons, div_fall.aligned_codons)
    assert np.array_equal(div_fast.nt_diffs, div_fall.nt_diffs) and np.array_equal(div_fast.indel_bp, div_fall.indel_bp)
    assert np.allclose(div_fast.syn_diffs, div_fall.syn_diffs, atol=1e-5)
    assert np.allclose(div_fast.nonsyn_diffs, div_fall.nonsyn_diffs, atol=1e-5)
    assert np.allclose(div_fast.syn_sites, div_fall.syn_sites, atol=1e-4)
    assert np.allclose(div_fast.nonsyn_sites, div_fall.nonsyn_sites, atol=1e-4)
    assert np.allclose(div_fast.dn, div_fall.dn, atol=1e-5, equal_nan=True)
    assert np.allclose(div_fast.ds, div_fall.ds, atol=1e-5, equal_nan=True)

    # Exact analytical values
    assert div_fast[0].nt_diffs == 0 and div_fast[0].indel_bp == 0 and div_fast[0].dn == 0.0 and div_fast[0].ds == 0.0
    assert div_fast[1].nt_diffs == 2 and div_fast[1].indel_bp == 0
    assert div_fast[1].syn_diffs == pytest.approx(1.0) and div_fast[1].nonsyn_diffs == pytest.approx(1.0)
    assert np.isfinite(div_fast.omega[1]) and div_fast.omega[1] > 0.0
    assert (
        div_fast[2].nt_diffs == 2
        and div_fast[2].syn_diffs == pytest.approx(1.0)
        and div_fast[2].nonsyn_diffs == pytest.approx(1.0)
    )
    assert (
        div_fast[3].indel_bp == 3
        and div_fast[3].nt_diffs == 0
        and div_fast[3].aligned_codons == div_fast[0].aligned_codons - 1
    )
    assert div_fast[5].aligned_codons == 1 and div_fast[5].syn_sites == 0.0
    assert div_fast[5].dn == 0.0 and div_fast[5].ds == 0.0 and np.isnan(div_fast.omega[5])

    # Uncorrected p-distance + Modified Nei-Gojobori kappa scaling
    div_p = same_kf.pairwise_divergence([0], [1], kappa=2.0, jukes_cantor=False)
    assert div_p.ds[0] == pytest.approx(div_p.syn_diffs[0] / div_p.syn_sites[0], rel=1e-5)
    assert div_p.dn[0] == pytest.approx(div_p.nonsyn_diffs[0] / div_p.nonsyn_sites[0], rel=1e-5)

    for k_val in (1.0, 3.5, None):
        df = same_kf.pairwise_divergence(q_idx, t_idx, kappa=k_val, jukes_cantor=True)
        fb = diff_kf.pairwise_divergence(q_idx, t_idx, kappa=same_kf.estimate_kappa() if k_val is None else k_val)
        assert np.allclose(df.syn_sites, fb.syn_sites, atol=1e-4)
        assert np.allclose(df.dn, fb.dn, atol=1e-5, equal_nan=True) and np.allclose(
            df.ds, fb.ds, atol=1e-5, equal_nan=True
        )

    # Exact Modified Nei-Gojobori (1998) site formulas: TTT (s = kappa/(kappa+2)), TAC (s = 1.0)
    single_codons = CodonDeltas.from_seqs(Seqs.from_parts([b"phe", b"tyr"], [b"TTT", b"TAC"]))
    for kappa, exp_phe in ((1.0, 1.0 / 3.0), (2.0, 0.5), (4.0, 2.0 / 3.0)):
        d_k = single_codons.pairwise_divergence([0, 1], [0, 1], kappa=kappa)
        assert d_k.syn_sites[0] == pytest.approx(exp_phe, abs=1e-5) and d_k.syn_sites[1] == pytest.approx(1.0, abs=1e-5)

    # Empirical `estimate_kappa` on 4-fold degenerate Gly (8 transitions, 2 transversions -> kappa = 8.0)
    gly_seqs = Seqs.from_parts(
        [b"g0", b"g1"], [b"ATG" + b"GGT" * 10 + b"TAA", b"ATG" + b"GGC" * 8 + b"GGAGGG" + b"TAA"]
    )
    gly_deltas = CodonDeltas.from_seqs(gly_seqs, keyframe_hints=np.array([0, 0], dtype=np.int32))
    assert gly_deltas.estimate_kappa() == pytest.approx(8.0, rel=1e-5)
    assert CodonDeltas.empty().estimate_kappa(default=3.25) == pytest.approx(3.25)

    # PairHitsBase contract on CodonDivergence (`scores`, `top_hits`, `to_csr`)
    assert isinstance(div_fast, PairHitsBase) and np.allclose(div_fast.scores, div_fast.omega, equal_nan=True)
    top = div_fast.top_hits()
    assert len(top) == 3 and np.isfinite(top.scores[0])
    ds_csr = div_fast.to_csr(n_queries=5, n_targets=5, values=div_fast.ds)
    assert ds_csr.shape == (5, 5) and ds_csr.to_dense()[0, 1] == pytest.approx(float(div_fast.ds[1]), rel=1e-5)

    with pytest.raises(ValueError):
        same_kf.pairwise_divergence([0], [1], kappa=0.0)
    with pytest.raises(ValueError):
        same_kf.estimate_kappa(default=-1.0)
