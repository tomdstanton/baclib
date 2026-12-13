r"""`block-aligner`, `WFA2`, `ProfileAligner`, vendored `HMMER 3.4` `HmmAligner`, and `SeqClusterer` integration tests."""

import numpy as np
import pytest

from baclib.graph.clustering import MarkovClusterer
from baclib.interval import Interval, Intervals, Strand
from baclib.io.hmm import HmmWriter
from baclib.seq.align.anchors import AnchorFinder
from baclib.seq.align.chaining import Chainer
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.hmm import HmmAligner, HmmCutoff, HmmHit, HmmHits, HmmProfiles
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.profile import ProfileAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.clustering import AlignerClusterer, SeederClusterer, SketcherClusterer
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs, Profiles


class TestPairwiseAndProfileAlignment:
    def test_block_aligner_and_wfa_modes_with_cigar_scoring(self) -> None:
        ref = b"ACGTACGTACGTACGTACGTGGGGCCCCAAAATTTTACGTACGTACGT"
        q_snp_del = b"ACGTACGTATGTACGTACGTGGGCCCCAAAATTTTACGTACGTACGT"
        q_rc = Seqs.from_parts([b"q"], [q_snp_del]).reverse_complement()[0].seq.tobytes()

        queries = Seqs.from_parts([b"q_fwd", b"q_rev"], [q_snp_del, q_rc])
        targets = Seqs.from_parts([b"t0", b"t1"], [ref, ref])

        for mode in ("block", "banded", "wfa"):
            aligner = PairwiseAligner(
                matrix=SubstitutionMatrix.DNA,
                gap_open=4,
                gap_extend=2,
                mode=mode,
                emit_cigar=True,
                both_strands=True,
            )
            alns = aligner(queries, targets)
            assert len(alns) == 2
            assert alns[0].query_interval.strand == Strand.FORWARD
            assert alns[1].query_interval.strand == Strand.REVERSE
            assert alns[0].matches >= 45 and alns[0].mismatches == 1 and alns[0].gaps == 1
            assert alns[0].score == alns[1].score
            assert alns.has_cigars

        seeds_q = MinimizerSeeder(k=9, w=3)(queries[:1])
        seeds_t = MinimizerSeeder(k=9, w=3)(targets[:1])
        anchors = AnchorFinder(k=9, min_score=1, mode="all")(seeds_q, seeds_t)
        chains = Chainer(min_score=10)(anchors)
        primary = chains.filter(chains.is_primary)
        guided = PairwiseAligner(mode="block", emit_cigar=True)(queries[:1], targets[:1], guide=primary)
        assert len(guided) == 1 and guided[0].matches >= 45

    def test_protein_block_and_profile_aligner_iterative_search(self) -> None:
        p0 = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELK"
        p1 = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPDLRQQTEWQSGQRWELALGRFWEFLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELK"
        decoy = Seqs.random(Alphabet.AMINO, n_seqs=6, length=90, rng=55)
        db = Seqs.concat([Seqs.from_parts([b"homolog_0", b"homolog_1"], [p0, p1]), decoy])
        q_seq = Seqs.from_parts([b"query"], [p0])

        pw = PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62, mode="block", emit_cigar=True)(q_seq, db[:1])
        assert float(pw.pidents[0]) == 100.0
        assert float(pw.bitscores(SubstitutionMatrix.BLOSUM62)[0]) > 100.0
        assert len(pw.pileup(q_seq, db[:1])) == 1
        scales = SubstitutionMatrix.BLOSUM62.to_scales(k=3)
        assert len(scales) == 3 and len(scales[0]) == 20

        one_hot = np.eye(20, dtype=np.float32)[Alphabet.AMINO.kmer_lut[np.frombuffer(p0, dtype=np.uint8)]]
        prof = Profiles.from_motifs(Motifs.from_probs([b"prof0"], [one_hot], alphabet=Alphabet.AMINO))
        p_aln = ProfileAligner(emit_cigar=True)(prof, db[:2], query_indices=[0, 0], target_indices=[0, 1])
        assert len(p_aln) == 2 and p_aln[0].score > p_aln[1].score > 100

        hits = ProfileAligner(emit_cigar=True).search(q_seq, db, num_iterations=2, max_evalue=1e-5)
        hit_targets = set(hits.target_indices.tolist())
        assert 0 in hit_targets and 1 in hit_targets


class TestHmmer34AlignerAndSequenceClustering:
    def test_hmmer34_search_guided_pairs_lossless_io_and_legacy_compat(self) -> None:
        dom = b"MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
        mut_dom = bytearray(dom)
        mut_dom[15] = ord("A")
        mut_dom[42] = ord("Y")
        flank = Seqs.random(Alphabet.AMINO, n_seqs=1, length=40, rng=9)[0].seq.tobytes()
        decoys = Seqs.random(Alphabet.AMINO, n_seqs=8, length=150, rng=77)
        targets = Seqs.concat(
            [Seqs.from_parts([b"hit_exact", b"hit_flanked"], [dom, flank + bytes(mut_dom) + flank]), decoys]
        )

        hmms = HmmProfiles.from_seqs(Seqs.from_parts([b"globin"], [dom]))
        assert hmms.stats.shape == (1, 12)
        assert np.all(np.isfinite(hmms.stats[0, [0, 1, 8, 9, 10, 11]]))
        assert np.all(np.isfinite(hmms.compo))

        # Lossless `.hmm` round-trip preserves COMPO, insert_emissions, transitions, and 12-col stats
        raw_hmm = HmmWriter.to_bytes(hmms)
        rt_hmms = HmmProfiles.from_p7hmm(raw_hmm)
        assert len(hmms.to_profiles()) == 1
        assert len(hmms.consensus()[0]) == len(dom)
        np.testing.assert_allclose(rt_hmms.compo, hmms.compo, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(rt_hmms.insert_emissions, hmms.insert_emissions, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(
            rt_hmms.stats[:, [0, 1, 8, 9, 10, 11]], hmms.stats[:, [0, 1, 8, 9, 10, 11]], rtol=1e-4
        )
        with pytest.raises(ValueError, match="non-amino"):
            HmmProfiles.from_p7hmm(raw_hmm.replace(b"ALPH  amino", b"ALPH  DNA"))

        # Legacy `(N, 8)` `stats` and legacy Arrow schema upgrade cleanly
        legacy_hmms = HmmProfiles(
            ids=hmms.ids,
            accessions=hmms.accessions,
            match_emissions=hmms.match_emissions,
            transitions=hmms.transitions,
            entry_transitions=hmms.entry_transitions,
            stats=hmms.stats[:, :8],
            offsets=hmms.offsets,
            lengths=hmms.lengths,
        )
        assert legacy_hmms.stats.shape == (1, 12) and np.all(np.isnan(legacy_hmms.stats[:, 8:]))
        legacy_cols = {
            k: v
            for k, v in legacy_hmms._to_arrow_columns().items()
            if k not in ("insert_emissions", "entry_insert_emissions", "compo")
        }
        legacy_cols["stats"] = legacy_hmms.stats[:, :8]
        assert HmmProfiles._from_arrow_columns(legacy_cols).stats.shape == (1, 12)

        aligner = HmmAligner(max_evalue=1e-4, emit_cigar=True)
        full_hits = aligner.search(hmms, targets)
        pair_hits = aligner(hmms, targets, query_indices=[0, 0, 0], target_indices=[0, 1, 0], db_size=len(targets))

        assert set(full_hits.target_indices.tolist()) == {0, 1}
        assert len(pair_hits) == 2  # duplicate `(0, 0)` pair deduplicated
        assert full_hits[0].bit_score > 100.0
        assert full_hits[0].evalue < 1e-20
        assert full_hits[0].c_evalue <= full_hits[0].evalue
        assert full_hits[0].envelope_interval.start <= full_hits[0].target_interval.start
        assert full_hits[0].envelope_interval.end >= full_hits[0].target_interval.end
        assert len(full_hits[0].cigar) > 0
        assert len(full_hits.to_alignments()) == len(full_hits)

        # Two-tier sequence vs domain cutoff check on synthetic HmmHits + legacy Arrow upgrade
        synth = HmmHits.from_list(
            [
                HmmHit(
                    0,
                    0,
                    22.0,
                    1e-6,
                    1e-5,
                    Interval(0, 50),
                    Interval(10, 60),
                    envelope_interval=Interval(8, 63),
                    seq_bit_score=24.0,
                ),
                HmmHit(
                    0,
                    1,
                    22.0,
                    1e-6,
                    1e-5,
                    Interval(0, 50),
                    Interval(10, 60),
                    envelope_interval=Interval(5, 65),
                    seq_bit_score=30.0,
                ),
            ]
        )
        ga_hmm = legacy_hmms.replace(
            stats=np.array(
                [[0.7, -3.5, 25.0, 20.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]],
                dtype=np.float32,
            )
        )
        assert len(synth.filter_cutoffs(ga_hmm, HmmCutoff.GA)) == 1  # default domain=None enforces seq>=25 & dom>=20
        assert len(synth.filter_cutoffs(ga_hmm, HmmCutoff.GA, domain=True)) == 2
        assert len(synth.filter_cutoffs(ga_hmm, HmmCutoff.GA, domain=False)) == 1
        assert synth.to_domains(2, use_envelopes=True)[0].t_starts.tolist() == [8]
        old_hit_cols = {
            k: v
            for k, v in synth._to_arrow_columns().items()
            if not k.startswith("envelope_intervals.") and k not in ("seq_bit_scores", "seq_evalues", "c_evalues")
        }
        upgraded_hits = HmmHits._from_arrow_columns(old_hit_cols)
        assert isinstance(upgraded_hits.envelope_intervals, Intervals) and len(upgraded_hits) == 2

        cigs = Cigars.parse([b"5=1X4=2I1D4=", b"3M2M", b"*"])
        assert cigs.to_bytes_list() == [b"5=1X4=2I1D4=", b"3M2M", b"*"]
        assert cigs.matches.tolist() == [13, 0, 0]
        assert cigs.mismatches.tolist() == [1, 0, 0]
        assert cigs.insertions.tolist() == [2, 0, 0]
        assert cigs.deletions.tolist() == [1, 0, 0]
        assert cigs.gaps.tolist() == [3, 0, 0]
        assert cigs.coalesce().to_bytes_list()[1] == b"5M"

        norm_q = Seqs.from_parts([b"q"], [b"ACAAAAT"])
        norm_t = Seqs.from_parts([b"t"], [b"ACAAAT"])
        unnorm = Cigars.parse([b"4=1I2="])
        lnorm = unnorm.left_normalize(norm_q, norm_t, query_indices=[0], target_indices=[0])
        assert lnorm.to_bytes_list() == [b"2=1I4="]

    def test_sequence_clusterers_leiden_and_greedy(self) -> None:
        a = Seqs.random(Alphabet.DNA, n_seqs=1, length=400, rng=11)[0].seq.tobytes()
        b = Seqs.random(Alphabet.DNA, n_seqs=1, length=400, rng=22)[0].seq.tobytes()
        a_mut = bytearray(a)
        a_mut[100] = ord("C") if a_mut[100] != ord("C") else ord("G")
        b_mut = bytearray(b)
        b_mut[200] = ord("T") if b_mut[200] != ord("T") else ord("A")
        seqs = Seqs.from_parts([b"a1", b"a2", b"b1", b"b2"], [a, bytes(a_mut), b, bytes(b_mut)])

        for cl in (
            SeederClusterer(seeder=MinimizerSeeder(k=11, w=3), min_shared_seeds=3),
            SketcherClusterer(greedy=True, min_similarity=0.5),
            AlignerClusterer(min_identity=0.9, greedy=False),
            AlignerClusterer(min_identity=0.9, graph_clusterer=MarkovClusterer(inflation=2.0)),
        ):
            clusters = cl.cluster(seqs)
            assert len(clusters) == 2
            cids = clusters.cluster_ids
            assert cids[0] == cids[1] and cids[2] == cids[3] and cids[0] != cids[2]
