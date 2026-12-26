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
    # 1 synonymous SNP (TTT->TTC) + 1 nonsynonymous SNP (AAA->GAA)
    a1 = b"ATGGAAACTTTTGGTCGCGAAGTTGCTCTGAAACTGATTGATCCGGTTCGTAAAGAATAA"
    a1 = a1[:9] + b"TTC" + a1[12:]
    # Alternative bacterial start GTG + 1-codon deletion at codon 4 (GGT removed)
    a2 = b"GTGAAAACTTTT" + kf0[15:]
    # 1-codon insertion before codon 3 + IUPAC 'N' + lowercase + 2-bp partial overhang
    a3 = b"ATGAAAACT" + b"GCT" + b"TTnggTCGCGAAGTTGCTCTGAAACTGATTGATCCGGTTCGTAAAGAATAA" + b"AC"
    # Distant unrelated CDS (different keyframe)
    kf1 = b"ATGGATGCTCGCTACAAACCGTTTGACGAAATTCTGAATCAGTGGGTCAAACGTTTCTGA"
    # Single-bp, 2-bp, and empty edge cases
    return Seqs.from_parts(
        [b"kf0", b"a1", b"a2", b"a3", b"kf1", b"p1", b"p2", b"empty"],
        [kf0, a1, a2, a3, kf1, b"A", b"GT", b""],
    )


def test_codon_deltas_lossless_encoding_append_and_hints() -> None:
    seqs = _make_cds_batch()
    deltas = CodonDeltas.from_seqs(seqs, genetic_code=GeneticCode.BACTERIAL, min_aa_identity=0.80)
    assert len(deltas) == len(seqs)
    assert deltas.to_seqs() == seqs
    assert deltas.to_seqs([3, 0, 7, -1]) == seqs[[3, 0, 7, 7]]
    assert len(deltas[b"a3"]) == len(seqs[b"a3"])
    assert deltas[b"kf0"].keyframe_id == deltas[b"a1"].keyframe_id
    assert deltas[b"kf0"].keyframe_id == deltas[b"a2"].keyframe_id
    assert deltas[b"kf0"].keyframe_id == deltas[b"a3"].keyframe_id
    assert deltas[b"kf0"].keyframe_id != deltas[b"kf1"].keyframe_id
    # Longest-first standalone selection picks `a3` (65 bp) as keyframe 0 and stays 100% lossless.
    assert bool(deltas[b"a3"].flags & CodonDeltaFlags.ALL_PRESENT)
    assert bool(deltas[b"a3"].flags & CodonDeltaFlags.HAS_ESCAPES)

    # Explicit `kf0`-rooted hints exercise 0-byte identical payload, 6-byte 2-SNP payload, deletion mask, and escapes.
    rooted = CodonDeltas.from_seqs(
        seqs,
        keyframe_hints=np.array([0, 0, 0, 0, -1, -1, -1, -1], dtype=np.int32),
        genetic_code=GeneticCode.BACTERIAL,
        min_aa_identity=0.80,
    )
    assert rooted.to_seqs() == seqs
    assert bool(rooted[b"kf0"].flags & CodonDeltaFlags.ALL_PRESENT)
    assert bool(rooted[b"a1"].flags & CodonDeltaFlags.ALL_PRESENT)
    assert not bool(rooted[b"a2"].flags & CodonDeltaFlags.ALL_PRESENT)
    assert bool(rooted[b"a3"].flags & CodonDeltaFlags.HAS_ESCAPES)
    assert len(rooted[b"kf0"].payload) == 0
    assert len(rooted[b"a1"].payload) == 6  # 2 subs * (2-byte col + 1-byte codon)

    # Append-only immutability with combined-index `keyframe_hints` (existing, new chain, -1, low-identity auto-promote).
    old_len = len(deltas)
    old_kfs = deltas.keyframes
    old_kf_ids = deltas.keyframe_ids.copy()
    old_payloads = [bytes(deltas[i].payload) for i in range(old_len)]

    kf0_seq = bytes(seqs[0].seq)
    n0 = kf0_seq[:6] + b"ACG" + kf0_seq[9:]  # hint -> existing allele 0 (synonymous ACC->ACG)
    n1 = b"ATGCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTTGA"  # hint -> -1 (new keyframe)
    n2 = b"ATGCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGTCGCTGA"  # hint -> old_len + 1 (chains to n1)
    n3 = b"ATGTGGTTTTACTGGTTTTACTGGTTTTACTGGTTTTACTGGTTTTACTGGTTTTACTAA"  # bad hint -> 0, auto-promoted!
    new_batch = Seqs.from_parts([b"n0", b"n1", b"n2", b"n3"], [n0, n1, n2, n3])
    hints = np.array([0, -1, old_len + 1, 0], dtype=np.int32)

    appended = deltas.append(new_batch, keyframe_hints=hints, min_aa_identity=0.80)
    assert len(appended) == old_len + 4
    assert appended.keyframes[: len(old_kfs)] == old_kfs
    assert np.array_equal(appended.keyframe_ids[:old_len], old_kf_ids)
    assert [bytes(appended[i].payload) for i in range(old_len)] == old_payloads
    assert appended.to_seqs() == Seqs.concat((seqs, new_batch))
    assert appended[b"n0"].keyframe_id == appended[b"kf0"].keyframe_id
    assert appended[b"n1"].keyframe_id == appended[b"n2"].keyframe_id
    assert appended[b"n3"].keyframe_id != appended[b"kf0"].keyframe_id
    assert appended.append(Seqs.empty()) is appended

    # Standalone `append` (`keyframe_hints=None`) reuses existing keyframes without mutating base rows.
    app_auto = deltas.append(new_batch)
    assert app_auto.keyframes[: len(old_kfs)] == old_kfs
    assert np.array_equal(app_auto.keyframe_ids[:old_len], old_kf_ids)
    assert app_auto.to_seqs() == Seqs.concat((seqs, new_batch))
    assert app_auto[b"n0"].keyframe_id == app_auto[b"kf0"].keyframe_id
    assert app_auto[b"n1"].keyframe_id == app_auto[b"n2"].keyframe_id


def test_codon_deltas_serialization_slicing_concat_and_arrow(tmp_path: Path) -> None:
    seqs = _make_cds_batch()
    deltas = CodonDeltas.from_seqs(seqs, genetic_code=GeneticCode.MYCOPLASMA)

    # Slicing, fancy indexing, and concat across distinct keyframe catalogs.
    sub = deltas[1:5]
    assert sub.genetic_code is GeneticCode.MYCOPLASMA
    assert sub.to_seqs() == seqs[1:5]
    fancy = deltas[[4, 0, 2]]
    assert fancy.to_seqs() == seqs[[4, 0, 2]]

    other = CodonDeltas.from_seqs(
        Seqs.from_parts([b"z0"], [b"ATGCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCTAA"]),
        genetic_code=GeneticCode.MYCOPLASMA,
    )
    cat = CodonDeltas.concat([deltas[:3], other])
    assert cat.to_seqs() == Seqs.concat((seqs[:3], other.to_seqs()))

    # `.bacz` single-file, multi-RG `BaczWriter`/`BatchStore`, and Arrow round-trips.
    assert CodonDeltas.from_bytes(deltas.to_bytes()) == deltas
    rt_arrow = CodonDeltas.from_arrow(deltas)
    assert rt_arrow == deltas
    assert rt_arrow.genetic_code is GeneticCode.MYCOPLASMA
    assert rt_arrow.to_seqs() == seqs

    p = tmp_path / "codons.bacz"
    with BaczWriter(p, CodonDeltas, row_group_size=3) as w:
        w.write(deltas[:4])
        w.write(deltas[4:])
    with BatchStore.open(p) as st:
        assert len(st) == len(deltas)
        assert st[:].to_seqs() == seqs
        assert st[[3, 0, 6]].to_seqs() == seqs[[3, 0, 6]]
        assert st[b"a2"].seq_length == len(seqs[b"a2"])


def test_codon_divergence_fast_path_fallback_and_nei_gojobori() -> None:
    # Exact controlled codons:
    # c0 = ATG TTT AAA GGT GAA TAA (Met Phe Lys Gly Glu *)
    # c1 = ATG TTC GAA GGT GAA TAA -> 1 syn SNP (TTT->TTC), 1 nonsyn SNP (AAA->GAA)
    # c2 = ATG TTT AAA GGT GAA TAA with 2-nt codon change on AAA->GAG (Lys->Glu, 2-step Nei-Gojobori:
    #      AAA->AAG (syn) -> GAG (nonsyn) and AAA->GAA (nonsyn) -> GAG (syn) => 1.0 syn + 1.0 nonsyn!)
    # c3 = ATG TTT GGT GAA TAA -> 1 deleted codon (AAA) => indel_bp = 3
    # c4 = ATG (Met-only: 0 syn sites, self-divergence ds must be 0.0 not NaN)
    base = b"ATGTTTAAAGGTGAACTGAAAGCTATCGTTCGTCAGCTGGAAGAAATCAAAGTTTAA"
    c1 = b"ATGTTCGAAGGTGAACTGAAAGCTATCGTTCGTCAGCTGGAAGAAATCAAAGTTTAA"
    c2 = b"ATGTTTGAGGGTGAACTGAAAGCTATCGTTCGTCAGCTGGAAGAAATCAAAGTTTAA"
    c3 = b"ATGTTTGGTGAACTGAAAGCTATCGTTCGTCAGCTGGAAGAAATCAAAGTTTAA"
    c4 = b"ATG"
    seqs = Seqs.from_parts([b"c0", b"c1", b"c2", b"c3", b"c4"], [base, c1, c2, c3, c4])

    # Shared keyframe (`min_aa_identity=0.70`) puts c0, c1, c2, c3 on the SAME keyframe.
    same_kf = CodonDeltas.from_seqs(
        seqs, keyframe_hints=np.array([0, 0, 0, 0, -1], dtype=np.int32), min_aa_identity=0.7
    )
    assert same_kf.keyframe_ids[0] == same_kf.keyframe_ids[1] == same_kf.keyframe_ids[2] == same_kf.keyframe_ids[3]

    # Force DISTINCT keyframes (`hints = -1` for every allele) to exercise the SIMD fallback on identical pairs!
    diff_kf = CodonDeltas.from_seqs(seqs, keyframe_hints=np.full(5, -1, dtype=np.int32))
    assert len(np.unique(diff_kf.keyframe_ids)) == 5

    q_idx = np.array([0, 0, 0, 0, 1, 4], dtype=np.uint32)
    t_idx = np.array([0, 1, 2, 3, 2, 4], dtype=np.uint32)
    div_fast = same_kf.pairwise_divergence(q_idx, t_idx, jukes_cantor=True)
    div_fall = diff_kf.pairwise_divergence(q_idx, t_idx, jukes_cantor=True)

    # Same-keyframe O(k_diff) bitwise path and cross-keyframe SIMD fallback MUST agree numerically!
    assert np.array_equal(div_fast.aligned_codons, div_fall.aligned_codons)
    assert np.array_equal(div_fast.nt_diffs, div_fall.nt_diffs)
    assert np.array_equal(div_fast.indel_bp, div_fall.indel_bp)
    assert np.allclose(div_fast.syn_diffs, div_fall.syn_diffs, atol=1e-5)
    assert np.allclose(div_fast.nonsyn_diffs, div_fall.nonsyn_diffs, atol=1e-5)
    assert np.allclose(div_fast.syn_sites, div_fall.syn_sites, atol=1e-4)
    assert np.allclose(div_fast.nonsyn_sites, div_fall.nonsyn_sites, atol=1e-4)
    assert np.allclose(div_fast.dn, div_fall.dn, atol=1e-5, equal_nan=True)
    assert np.allclose(div_fast.ds, div_fall.ds, atol=1e-5, equal_nan=True)

    # Check exact analytical values:
    # (0, 0): self pair -> 0 diffs, 0 indels, dn = ds = 0.0
    assert div_fast[0].nt_diffs == 0 and div_fast[0].indel_bp == 0
    assert div_fast[0].dn == 0.0 and div_fast[0].ds == 0.0
    # (0, 1): 1 syn SNP (TTT->TTC) + 1 nonsyn SNP (AAA->GAA)
    assert div_fast[1].nt_diffs == 2 and div_fast[1].indel_bp == 0
    assert div_fast[1].syn_diffs == pytest.approx(1.0)
    assert div_fast[1].nonsyn_diffs == pytest.approx(1.0)
    assert np.isfinite(div_fast.omega[1]) and div_fast.omega[1] > 0.0
    # (0, 2): AAA -> GAG (2 nt diffs, 2 valid 2-step pathways: 1 syn + 1 nonsyn each)
    assert div_fast[2].nt_diffs == 2
    assert div_fast[2].syn_diffs == pytest.approx(1.0)
    assert div_fast[2].nonsyn_diffs == pytest.approx(1.0)
    # (0, 3): 1 deleted codon (AAA) -> indel_bp == 3, 0 nt diffs
    assert div_fast[3].indel_bp == 3 and div_fast[3].nt_diffs == 0
    assert div_fast[3].aligned_codons == div_fast[0].aligned_codons - 1
    # (4, 4): Met-only ATG -> 0 syn sites, self dn == ds == 0.0, omega == NaN
    assert div_fast[5].aligned_codons == 1 and div_fast[5].syn_sites == 0.0
    assert div_fast[5].dn == 0.0 and div_fast[5].ds == 0.0 and np.isnan(div_fast.omega[5])

    # Uncorrected p-distance mode (`jukes_cantor=False`) + Modified Nei-Gojobori kappa scaling
    div_p = same_kf.pairwise_divergence([0], [1], kappa=2.0, jukes_cantor=False)
    assert div_p.ds[0] == pytest.approx(div_p.syn_diffs[0] / div_p.syn_sites[0], rel=1e-5)
    assert div_p.dn[0] == pytest.approx(div_p.nonsyn_diffs[0] / div_p.nonsyn_sites[0], rel=1e-5)

    for k_val in (1.0, 3.5, None):
        df = same_kf.pairwise_divergence(q_idx, t_idx, kappa=k_val, jukes_cantor=True)
        fb = diff_kf.pairwise_divergence(q_idx, t_idx, kappa=same_kf.estimate_kappa() if k_val is None else k_val)
        assert np.allclose(df.syn_sites, fb.syn_sites, atol=1e-4)
        assert np.allclose(df.dn, fb.dn, atol=1e-5, equal_nan=True)
        assert np.allclose(df.ds, fb.ds, atol=1e-5, equal_nan=True)

    # Exact Modified Nei-Gojobori (1998) site formulas:
    # - `TTT` (2-fold transition-degenerate Phe): s = kappa / (kappa + 2) => 1/3 at k=1, 1/2 at k=2, 2/3 at k=4
    # - `TAC` (stop-adjacent Tyr: TAA*, TAG* excluded): s = 1.0 regardless of kappa
    single_codons = CodonDeltas.from_seqs(Seqs.from_parts([b"phe", b"tyr"], [b"TTT", b"TAC"]))
    d_k1 = single_codons.pairwise_divergence([0, 1], [0, 1], kappa=1.0)
    d_k2 = single_codons.pairwise_divergence([0, 1], [0, 1], kappa=2.0)
    d_k4 = single_codons.pairwise_divergence([0, 1], [0, 1], kappa=4.0)
    assert d_k1.syn_sites[0] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert d_k2.syn_sites[0] == pytest.approx(0.5, abs=1e-5)
    assert d_k4.syn_sites[0] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert d_k1.syn_sites[1] == pytest.approx(1.0, abs=1e-5)
    assert d_k4.syn_sites[1] == pytest.approx(1.0, abs=1e-5)

    # Empirical `estimate_kappa` on 4-fold degenerate Gly (`GGT` -> 8 transitions `GGC`, 2 transversions `GGA`/`GGG`):
    # expected kappa = 2 * 8 / 2 = 8.0.
    kf_gly = b"ATG" + b"GGT" * 10 + b"TAA"
    ti_mut = b"ATG" + b"GGC" * 8 + b"GGAGGG" + b"TAA"
    gly_deltas = CodonDeltas.from_seqs(
        Seqs.from_parts([b"g0", b"g1"], [kf_gly, ti_mut]),
        keyframe_hints=np.array([0, 0], dtype=np.int32),
    )
    assert gly_deltas.estimate_kappa() == pytest.approx(8.0, rel=1e-5)
    assert CodonDeltas.empty().estimate_kappa(default=3.25) == pytest.approx(3.25)

    # PairHitsBase contract on CodonDivergence (`scores`, `top_hits`, `to_csr`)
    assert isinstance(div_fast, PairHitsBase)
    assert np.allclose(div_fast.scores, div_fast.omega, equal_nan=True)
    top = div_fast.top_hits()
    assert len(top) == 3 and np.isfinite(top.scores[0])
    ds_csr = div_fast.to_csr(n_queries=5, n_targets=5, values=div_fast.ds)
    assert ds_csr.shape == (5, 5)
    assert ds_csr.to_dense()[0, 1] == pytest.approx(float(div_fast.ds[1]), rel=1e-5)

    with pytest.raises(ValueError):
        same_kf.pairwise_divergence([0], [1], kappa=0.0)
    with pytest.raises(ValueError):
        same_kf.estimate_kappa(default=-1.0)
