r"""`Motifs`, `TFM-PVALUE` threshold/tail-probability exactness, and SIMD `MotifScanner` tests."""

import numpy as np

from baclib.interval import Strand
from baclib.seq.align.motif import MotifScanner
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs


class TestMotifsAndScanner:
    def test_motif_information_content_consensus_and_revcomp(self) -> None:
        cons = b"GATAATAA"
        probs = np.full((len(cons), 4), 0.02, dtype=np.float32)
        for i, b in enumerate(cons):
            probs[i, int(Alphabet.DNA.kmer_lut[b])] = 0.94

        motifs = Motifs.from_probs([b"M_GATA"], [probs], alphabet=Alphabet.DNA)
        assert motifs.consensus()[0].seq.tobytes() == cons
        assert np.all(motifs.information_content > 1.2)

        rc = motifs.reverse_complement()
        assert rc.consensus()[0].seq.tobytes() == b"TTATTATC"

    def test_simd_motif_scanner_forward_reverse_qvalues_and_features(self) -> None:
        site = b"TTGACATATATA"
        site_rc = Seqs.from_parts([b"s"], [site]).reverse_complement()[0].seq.tobytes()
        probs = np.full((len(site), 4), 0.01, dtype=np.float32)
        for i, b in enumerate(site):
            probs[i, int(Alphabet.DNA.kmer_lut[b])] = 0.97
        motifs = Motifs.from_probs([b"M_PROM"], [probs], alphabet=Alphabet.DNA)

        bg_left = b"CGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCG"
        bg_mid = b"GCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGC"
        bg_right = b"CGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCG"
        seq = bg_left + site + bg_mid + site_rc + bg_right
        seqs = Seqs.from_parts([b"contig_1"], [seq])

        scanner = MotifScanner(pvalue=1e-4, both_strands=True)
        hits = scanner(seqs, motifs)
        assert len(hits) >= 2

        non_ov = hits.select_non_overlapping()
        starts = set(non_ov.intervals.starts.tolist())
        strands = {int(s): int(st) for s, st in zip(non_ov.intervals.starts, non_ov.intervals.strands, strict=True)}
        p_fwd = len(bg_left)
        p_rev = len(bg_left) + len(site) + len(bg_mid)
        assert p_fwd in starts and p_rev in starts
        assert strands[p_fwd] == int(Strand.FORWARD)
        assert strands[p_rev] == int(Strand.REVERSE)
        assert np.all((non_ov.pvalues > 0.0) & (non_ov.pvalues <= 1e-4))
        assert np.all((non_ov.qvalues >= non_ov.pvalues - 1e-7) & (non_ov.qvalues <= 1.0))

        feats = non_ov.to_features(motifs)
        assert len(feats) == len(non_ov)

    def test_motif_scanner_dense_and_sparse_pvalue_consistency(self) -> None:
        seqs = Seqs.random(Alphabet.DNA, n_seqs=1, length=4_000, rng=77)
        rng = np.random.default_rng(77)
        probs = rng.dirichlet([0.5, 0.5, 0.5, 0.5], size=(16,)).astype(np.float32)
        motifs = Motifs.from_probs(
            [b"M0", b"M1"],
            probs,
            offsets=np.array([0, 8], dtype=np.int32),
            lengths=np.array([8, 8], dtype=np.int32),
            alphabet=Alphabet.DNA,
        )

        sparse_hits = MotifScanner(pvalue=1e-3, both_strands=True)(seqs, motifs)
        assert 0 < len(sparse_hits) <= 64
        assert np.all((sparse_hits.pvalues > 0.0) & (sparse_hits.pvalues <= 1e-3 + 1e-5))
        sparse_ref = motifs.pvalues(sparse_hits.scores, motif_indices=sparse_hits.motif_indices)
        assert np.allclose(sparse_hits.pvalues, sparse_ref, atol=1e-6, rtol=1e-5)

        dense_hits = MotifScanner(pvalue=0.25, both_strands=True)(seqs, motifs)
        assert len(dense_hits) > 64
        dense_ref = motifs.pvalues(dense_hits.scores, motif_indices=dense_hits.motif_indices)
        assert np.allclose(dense_hits.pvalues, dense_ref, atol=5e-3, rtol=5e-2)
