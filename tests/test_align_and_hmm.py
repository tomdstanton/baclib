r"""`block-aligner`, `WFA2`, `ProfileAligner`, and vendored `HMMER 3.4` `HmmAligner` / `Domains` tests."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from baclib.interval import Interval, Strand
from baclib.io.hmm import HmmReader, HmmWriter
from baclib.seq.align.anchors import AnchorFinder
from baclib.seq.align.chaining import Chainer
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.hmm import Domain, Domains, HmmAligner, HmmHit, HmmHits, HmmProfile, HmmProfiles
from baclib.seq.align.pairwise import PairwiseAligner, PairwiseAlignment
from baclib.seq.align.pileup import Pileups
from baclib.seq.align.profile import ProfileAligner, ProfileSearcher
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs, Profiles
from baclib.struct import Struct


def _peaked_profile(seq_bytes: bytes, prf_id: bytes, *, ga: tuple[float, float] | None = None) -> HmmProfile:
    em = np.full((len(seq_bytes), 20), 0.005, dtype=np.float32)
    em[np.arange(len(seq_bytes)), Alphabet.AMINO.kmer_lut[np.frombuffer(seq_bytes, dtype=np.uint8)]] = 0.905
    tc = (45.0, 40.0) if ga is not None else None
    nc = (12.0, 10.0) if ga is not None else None
    return HmmProfile(prf_id, em, gathering=ga, trusted=tc, noise=nc)


def test_block_aligner_and_wfa_modes_with_cigar_scoring() -> None:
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
        assert alns[0].query_interval.strand == Strand.FORWARD and alns[1].query_interval.strand == Strand.REVERSE
        assert alns[0].matches >= 45 and alns[0].mismatches == 1 and alns[0].gaps == 1
        assert alns[0].score == alns[1].score and alns.has_cigars

    seeds_q = MinimizerSeeder(k=9, w=3)(queries[:1])
    seeds_t = MinimizerSeeder(k=9, w=3)(targets[:1])
    anchors = AnchorFinder(k=9, min_score=1, mode="all")(seeds_q, seeds_t)
    chains = Chainer(min_score=10)(anchors)
    primary = chains.filter(chains.is_primary)
    guided = PairwiseAligner(mode="block", emit_cigar=True)(queries[:1], targets[:1], guide=primary)
    assert len(guided) == 1 and guided[0].matches >= 45


def test_protein_block_and_profile_aligner_iterative_search() -> None:
    p0 = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELK"
    p1 = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPDLRQQTEWQSGQRWELALGRFWEFLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELK"
    decoy = Seqs.random(Alphabet.AMINO, n_seqs=6, length=90, seed=55)
    db = Seqs.concat([Seqs.from_parts([b"homolog_0", b"homolog_1"], [p0, p1]), decoy])
    q_seq = Seqs.from_parts([b"query"], [p0])

    pw = PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62, mode="block", emit_cigar=True)(q_seq, db[:1])
    assert float(pw.fidents[0]) == 1.0
    assert float(pw.bitscores(SubstitutionMatrix.BLOSUM62)[0]) > 100.0
    assert len(Pileups.from_alignments(q_seq, db[:1], pw, alphabet=Alphabet.AMINO)) == 1
    assert PairwiseAlignment(0, 1, 10, 5, 0, 0, Interval(0, 5), Interval(0, 5)).target_index == 1
    scales = SubstitutionMatrix.BLOSUM62.to_scales(k=3)
    assert len(scales) == 3 and len(scales[0]) == 20

    one_hot = np.eye(20, dtype=np.float32)[Alphabet.AMINO.kmer_lut[np.frombuffer(p0, dtype=np.uint8)]]
    prof = Profiles.from_motifs(Motifs.from_probs([b"prof0"], [one_hot], alphabet=Alphabet.AMINO))
    p_aln = ProfileAligner(emit_cigar=True)(prof, db[:2], query_indices=[0, 0], target_indices=[0, 1])
    assert len(p_aln) == 2 and p_aln[0].score > p_aln[1].score > 100

    hits = ProfileSearcher(aligner=ProfileAligner(emit_cigar=True), num_iterations=2, max_evalue=1e-5)(q_seq, db)
    hit_targets = set(hits.target_indices.tolist())
    assert 0 in hit_targets and 1 in hit_targets

    bad_wfa: Any = "wfa"
    with pytest.raises(ValueError):
        ProfileAligner(mode=bad_wfa)


def test_hmmer34_search_guided_pairs_lossless_io_and_legacy_compat() -> None:
    dom = b"MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
    mut_dom = bytearray(dom)
    mut_dom[15] = ord("A")
    mut_dom[42] = ord("Y")
    flank = Seqs.random(Alphabet.AMINO, n_seqs=1, length=40, seed=9)[0].seq.tobytes()
    decoys = Seqs.random(Alphabet.AMINO, n_seqs=8, length=150, seed=77)
    targets = Seqs.concat(
        [Seqs.from_parts([b"hit_exact", b"hit_flanked"], [dom, flank + bytes(mut_dom) + flank]), decoys]
    )

    hmms = HmmProfiles.from_seqs(Seqs.from_parts([b"globin"], [dom]))
    assert hmms.stats.shape == (1, 12)
    assert np.all(np.isfinite(hmms.stats[0, [0, 1, 8, 9, 10, 11]])) and np.all(np.isfinite(hmms.compo))

    # Lossless `.hmm` round-trip via `HmmWriter.to_bytes`, `HmmReader.parse_bytes`, and `from_p7hmm`
    raw_hmm = HmmWriter.to_bytes(hmms)
    rt_hmms = HmmReader.parse_bytes(raw_hmm)
    assert rt_hmms == HmmProfiles.from_p7hmm(raw_hmm)
    assert len(hmms.consensus()[0]) == len(dom)
    np.testing.assert_allclose(rt_hmms.compo, hmms.compo, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(rt_hmms.insert_emissions, hmms.insert_emissions, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(rt_hmms.stats[:, [0, 1, 8, 9, 10, 11]], hmms.stats[:, [0, 1, 8, 9, 10, 11]], rtol=1e-4)
    with pytest.raises(ValueError, match="non-amino"):
        HmmProfiles.from_p7hmm(raw_hmm.replace(b"ALPH  amino", b"ALPH  DNA"))

    # Legacy `(N, 8)` `stats` and Arrow round-trip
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
    assert HmmProfiles.from_arrow(hmms) == hmms

    aligner = HmmAligner(max_evalue=1e-4, emit_cigar=True)
    full_hits = aligner(hmms, targets)
    pair_hits = aligner(hmms, targets, query_indices=[0, 0, 0], target_indices=[0, 1, 0], db_size=len(targets))

    assert set(full_hits.target_indices.tolist()) == {0, 1}
    assert len(pair_hits) == 2  # duplicate `(0, 0)` pair deduplicated
    assert full_hits[0].bitscore > 100.0 and full_hits[0].evalue < 1e-20
    assert full_hits[0].c_evalue <= full_hits[0].evalue
    assert full_hits[0].envelope_interval.start <= full_hits[0].target_interval.start
    assert full_hits[0].envelope_interval.end >= full_hits[0].target_interval.end
    assert len(full_hits[0].cigar) > 0

    # Two-tier sequence vs domain cutoff check on synthetic HmmHits + Arrow round-trip
    iv_q, iv_t = Interval(0, 50), Interval(10, 60)
    synth = HmmHits.from_list(
        [
            HmmHit(0, 0, 22.0, 1e-6, 1e-5, iv_q, iv_t, envelope_interval=Interval(8, 63), seq_bitscore=24.0),
            HmmHit(0, 1, 22.0, 1e-6, 1e-5, iv_q, iv_t, envelope_interval=Interval(5, 65), seq_bitscore=30.0),
        ]
    )
    np.testing.assert_array_equal(synth.scores, synth.bitscores)
    assert len(synth.top_hits(min_score=20.0)) == 1 and len(synth.top_hits(min_score=25.0)) == 0
    ga_hmm = legacy_hmms.replace(
        stats=np.array(
            [[0.7, -3.5, 25.0, 20.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]],
            dtype=np.float32,
        )
    )
    assert len(synth.filter_cutoffs(ga_hmm, "ga")) == 1  # default domain=None enforces seq>=25 & dom>=20
    assert len(synth.filter_cutoffs(ga_hmm, "ga", domain=True)) == 2
    assert len(synth.filter_cutoffs(ga_hmm, "ga", domain=False)) == 1
    hmm_ga = HmmAligner(cutoff="ga")
    hmm_rt = HmmAligner.from_bytes(hmm_ga.to_bytes())
    assert hmm_rt == hmm_ga and type(hmm_rt.cutoff) is str and hmm_rt.cutoff == "ga"
    for bad in ("GA", "gathering", "", 1):
        bad_cut: Any = bad
        with pytest.raises(ValueError):
            HmmAligner(cutoff=bad_cut)
    assert synth.to_domains(2, use_envelopes=True)[0].target_intervals.starts.tolist() == [8]
    assert HmmHits.from_arrow(synth) == synth

    cigs = Cigars.parse([b"5=1X4=2I1D4=", b"3M2M", b"*"])
    assert cigs.to_bytes_list() == [b"5=1X4=2I1D4=", b"3M2M", b"*"]
    assert cigs.matches.tolist() == [13, 0, 0] and cigs.mismatches.tolist() == [1, 0, 0]
    assert cigs.insertions.tolist() == [2, 0, 0] and cigs.deletions.tolist() == [1, 0, 0]
    assert cigs.gaps.tolist() == [3, 0, 0]


def test_multidomain_repeats_short_profile_and_domains_container(tmp_path: Path) -> None:
    # 64-aa PCP-like domain (< 85 aa) + 52-aa standalone MbtH-like domain (< 85 aa) + weaker decoy
    dom_seq = b"GLDSIRAVELAAALEEEFGVSVPDDDLFFELGGHSLAAVRLLSRIRKELGVELPLRLLFEAPTI"
    mbth_seq = b"STNPFDDENGVYVLVNDEGQHSLWPAFADVPAGWTVVFGEDTREACLAYIEE"
    decoy_seq = b"GLDSIRAVELAAALEEEFGVSVPDDDLFFELGGHSLAAVRLLSRIRKELGVEAAAAAAAAAAAA"

    p_dom = _peaked_profile(dom_seq, b"PF00550", ga=(25.0, 20.0))
    p_mbth = _peaked_profile(mbth_seq, b"PF03621", ga=(25.0, 20.0))
    p_decoy = _peaked_profile(decoy_seq, b"DECOY_PCP", ga=None)
    hmms = HmmProfiles.from_list([p_dom, p_mbth, p_decoy])

    linker = b"GGGGSSSSAAAATTTTGGGGSSSSAAAA"
    targets = Seqs.from_parts(
        [b"nrps_4mod", b"mbth_orf", b"empty_ctrl"],
        [linker + (dom_seq + linker) * 4, b"AA" + mbth_seq + b"GG", linker * 2],
    )

    aligner = HmmAligner(max_evalue=1e-2, min_bitscore=10.0)
    hits_multi = aligner(hmms, targets, multi_domain=True)
    assert len(hits_multi[(hits_multi.query_indices == 0) & (hits_multi.target_indices == 0)]) == 4
    assert len(hits_multi[(hits_multi.query_indices == 1) & (hits_multi.target_indices == 1)]) == 1

    # Single-domain mode returns at most 1 hit per `(query, target)`
    hits_single = aligner(hmms, targets, multi_domain=False)
    assert int(np.sum((hits_single.query_indices == 0) & (hits_single.target_indices == 0))) == 1

    # Cutoff filtering (`GA`/`TC`/`NC` + fallback_bits on NaN-cutoff decoy)
    ga_hits = hits_multi.filter_cutoffs(hmms, "ga", domain=True, fallback_bits=9999.0)
    assert not np.any(ga_hits.query_indices == 2)
    assert int(np.sum((ga_hits.query_indices == 0) & (ga_hits.target_indices == 0))) == 4

    # Non-overlapping per-target architecture packing (`Domains`) suppresses weaker overlapping decoy
    domains = hits_multi.to_domains(len(targets), max_overlap=18)
    assert len(domains) == 3
    d0: Domain = domains[0]
    assert len(d0) == 4 and len(d0.bitscores) == 4 and d0.query_indices.tolist() == [0, 0, 0, 0]
    assert len(d0.query_intervals) == 4
    assert np.all(d0.target_intervals.starts[1:] >= d0.target_intervals.ends[:-1])
    assert domains[1].query_indices.tolist() == [1] and len(domains[2]) == 0

    # Arrow and `.bacz` save / `Struct.load` round-trips
    assert Domains.from_arrow(domains) == domains
    out_path = tmp_path / "domains.bacz"
    domains.save(out_path)
    assert Struct.load(out_path) == domains

    # Pfam-style trailing semicolon (`GA 25.00 20.00;`) round-trip via `HmmWriter.to_bytes` / `HmmReader.parse_bytes`
    p7_bytes = HmmWriter.to_bytes(hmms)
    assert b"GA    25.00 20.00;" in p7_bytes
    parsed_hmms = HmmReader.parse_bytes(p7_bytes)
    assert len(parsed_hmms) == 3
    np.testing.assert_allclose(parsed_hmms.stats[:2, 2:4], hmms.stats[:2, 2:4], rtol=1e-4)

    # 3,264-aa megasynthase search recovers exact domain alignment, envelope, and score
    flank = b"ARNDCEQGHILKMFPSTWYV" * 80
    h_full = aligner(p_dom.to_batch(), Seqs.from_parts([b"mega"], [flank + dom_seq + flank]))
    assert len(h_full) == 1
    assert int(h_full.envelope_intervals.starts[0]) <= int(h_full.target_intervals.starts[0])
    assert int(h_full.envelope_intervals.ends[0]) >= int(h_full.target_intervals.ends[0])
    assert float(h_full.seq_bitscores[0]) >= float(h_full.bitscores[0]) - 0.5
