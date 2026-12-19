r"""Tests for Generalized Enhanced Suffix Array (`SuffixArray`), `ExactMatches`, `RepeatIntervals`, and bridges."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from baclib.interval import Strand
from baclib.seq.align.anchors import Anchors
from baclib.seq.align.chaining import Chainer
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.struct import Struct
from baclib.suffix import ExactMatch, ExactMatches, RepeatInterval, RepeatIntervals, SuffixArray


class TestSuffixArraySeqs:
    r"""Verify `u8` Generalized Suffix Array search, boundary isolation, wildcard masking, repeats, MEMs, and MUMs."""

    def test_boundary_isolation_and_wildcard_masking(self) -> None:
        seqs = Seqs.from_parts(
            [b"c0", b"c1"],
            [b"AAACCCNNNNNNNNNNGGGTTT", b"TTTAAAGGGNNNNNNNNNNCCC"],
        )
        sa = seqs.suffix_array()
        # Cross-boundary 'GGGTTT' + 'TTTAAA' -> 'TTTTTT' does not exist within either contig
        assert int(sa.count([b"TTTTTT"])[0]) == 0
        # Wildcard 'N' runs must never match queries or form repeats/MEMs
        assert int(sa.count([b"NNNNNN"])[0]) == 0
        reps = sa.repeats(min_length=4, min_occurrences=2)
        occ = reps.occurrences(sa)
        for m in occ:
            sub = bytes(seqs[m.target_index].seq[m.t_start : m.t_end])
            assert b"N" not in sub

    def test_count_and_locate_both_strands_parity(self) -> None:
        # 'GAATTC' is palindromic; 'ATGCAA' has reverse-complement 'TTGCAT' at offset 14 in contig 1
        seqs = Seqs.from_parts(
            [b"s0", b"s1"],
            [b"CCCATGCAAGGGGGAATTC", b"AAACCCGGGTTTTTTTGCATAAA"],
        )
        sa_1x = seqs.suffix_array(both_strands=False)
        sa_2x = seqs.suffix_array(both_strands=True)

        queries = [b"atgcaa", b"TTGCAT", b"XYZ"]
        c1 = sa_1x.count(queries, both_strands=True)
        c2 = sa_2x.count(queries, both_strands=True)
        np.testing.assert_array_equal(c1, np.array([2, 2, 0], dtype=np.uint32))
        np.testing.assert_array_equal(c1, c2)

        loc1 = sa_1x.locate([b"ATGCAA"], both_strands=True)
        loc2 = sa_2x.locate([b"ATGCAA"], both_strands=True)
        assert loc1 == loc2
        assert len(loc1) == 2
        coords = [(m.target_index, m.t_start, m.t_end, m.strand) for m in loc1]
        assert coords == [
            (0, 3, 9, Strand.FORWARD),
            (1, 14, 20, Strand.REVERSE),
        ]

    def test_direct_and_inverted_repeats(self) -> None:
        # 14-bp terminal inverted repeat 'CTGACTCTTATACA' ... RC='TGTATAAGAGTCAG'
        ir_left = b"CTGACTCTTATACA"
        ir_right = b"TGTATAAGAGTCAG"
        contig0 = b"AAAA" + ir_left + b"ACACAGAC" + ir_right + b"AAAA"
        contig1 = b"GGCC" + ir_left + b"CTATATAT"
        seqs = Seqs.from_parts([b"c0", b"c1"], [contig0, contig1])

        sa_fwd = seqs.suffix_array(both_strands=False)
        cross_reps = sa_fwd.repeats(min_length=12, min_occurrences=2, min_docs=2, mode="supermaximal")
        assert len(cross_reps) == 1
        assert int(cross_reps.depths[0]) == 14
        assert int(cross_reps.doc_counts[0]) == 2
        for bad in ("SUPERMAXIMAL", 0):
            bad_mode: Any = bad
            with pytest.raises(ValueError):
                sa_fwd.repeats(mode=bad_mode)

        sa_rc = seqs.suffix_array(both_strands=True)
        inv_super = sa_rc.repeats(min_length=14, min_occurrences=3, mode="supermaximal")
        assert any(int(r.depth) == 14 and int(r.sa_length) == 3 for r in inv_super)
        inv_max = sa_rc.repeats(min_length=14, min_occurrences=3, mode="maximal")
        assert any(int(r.depth) == 14 and int(r.sa_length) >= 3 for r in inv_max)
        expanded = inv_super.occurrences(sa_rc)
        assert np.any(expanded.strands == int(Strand.REVERSE))

    def test_mums_mems_and_chainer_bridge(self) -> None:
        # Syntenic block A (forward, 40 bp) + duplicated repeat R (22 bp) + syntenic block B (inverted, 38 bp)
        blk_a = b"ACGTACGTACGTTGCATGCATGCAACCTTGGACCTTGGAA"
        rep_r = b"GGGGAAAACCCCGGGGAAAACC"
        blk_b = b"TTAACCGGTTAACCGGACACGTGTACACGTGTCAGTCA"
        blk_b_rc = Seqs.from_parts([b"b"], [blk_b]).reverse_complement()[0].seq.tobytes()

        ref = Seqs.from_parts(
            [b"ref"], [b"AAAA" + blk_a + b"TTTT" + rep_r + b"CCCC" + rep_r + b"GGGG" + blk_b + b"TTTT"]
        )
        qry = Seqs.from_parts([b"qry"], [b"CCCC" + blk_a + b"GGGGAAAA" + rep_r + b"AAAATTTT" + blk_b_rc + b"GGGG"])

        ref_sa = ref.suffix_array()
        mums = ref_sa.mums(qry, min_length=20, both_strands=True)
        # Duplicated `rep_r` (22 bp) must be excluded from MUMs; blk_a (+) and blk_b (-) must be found
        assert len(mums) == 2
        by_strand = {Strand(int(m.strand)): m for m in mums}
        assert by_strand[Strand.FORWARD].length == len(blk_a)
        assert by_strand[Strand.REVERSE].length == len(blk_b)
        assert qry[0].seq[by_strand[Strand.FORWARD].q_start : by_strand[Strand.FORWARD].q_end].tobytes() == blk_a
        assert qry[0].seq[by_strand[Strand.REVERSE].q_start : by_strand[Strand.REVERSE].q_end].tobytes() == blk_b_rc

        # MEMs must include the duplicated 22-bp repeat occurrences as well
        mems = ref_sa.mems(qry, min_length=20, both_strands=True)
        assert len(mems) >= 4

        # Tile MUMs with small max_span=16 to exercise multi-tile splitting into Chainer
        tiled_anchors = Anchors.from_matches(mums, queries=qry, max_span=16)
        assert len(tiled_anchors) == 6  # ceil(40/16)=3 + ceil(38/16)=3
        chains = Chainer(min_cnt=2, min_score=20)(tiled_anchors, queries=qry)
        assert len(chains) == 2
        chain_strands = set(chains.strands.tolist())
        assert chain_strands == {int(Strand.FORWARD), int(Strand.REVERSE)}

    def test_self_corpus_mums(self) -> None:
        u1 = b"ACGTTGCAACGTAGCTAGCTAGCTAGCTA"
        u2 = b"GGCCAATTGGCCAATTCTAGCTAGCTAGC"
        seqs = Seqs.from_parts(
            [b"d0", b"d1"],
            [b"AAAA" + u1 + b"TTTT" + u2, b"CCCC" + u1 + b"GGGG" + u2],
        )
        sa = seqs.suffix_array()
        self_mums = sa.mums(min_length=20)
        assert len(self_mums) == 2
        assert list(self_mums.lengths) == [len(u1), len(u2)]

    def test_protein_alphabet_validation(self) -> None:
        prots = Seqs.from_parts([b"p0", b"p1"], [b"MKTLLILAVVAAXXXXGHTYKPW", b"AVVAAGHTYKPWLL"])
        sa = prots.suffix_array(alphabet=Alphabet.AMINO)
        assert int(sa.count([b"XXXX"])[0]) == 0
        assert int(sa.count([b"GHTYKPW"])[0]) == 2
        with pytest.raises(ValueError, match="both_strands=True"):
            prots.suffix_array(alphabet=Alphabet.AMINO, both_strands=True)


class TestSuffixArrayIntegerTapes:
    r"""Verify domain-agnostic `uint32` and `from_oriented_u32` token streams, serialization, and Arrow exchange."""

    def test_sparse_u32_cassettes_and_stopper_zero(self) -> None:
        # Sparse gene/domain IDs with 0 acting as unclustered stopper
        doc0 = [900_001, 42, 100_500, 777_777, 0, 0, 0, 12, 19]
        doc1 = [55, 42, 100_500, 777_777, 88, 0, 0, 0, 99]
        sa = SuffixArray.from_u32([doc0, doc1], zero_is_stopper=True)

        # 0,0,0 stopper run must never match or form repeats
        assert int(sa.count([[0, 0, 0]])[0]) == 0
        reps = sa.repeats(min_length=2, min_occurrences=2, min_docs=2)
        assert len(reps) == 1
        assert int(reps.depths[0]) == 3
        hits = sa.locate([[42, 100_500, 777_777]])
        assert len(hits) == 2
        assert list(hits.t_starts) == [1, 1]

    def test_oriented_u32_inverted_cassette_matching(self) -> None:
        # Forward cassette: (10, +), (25, +), (40, -)
        # Inverted cassette on doc 1: (40, +), (25, -), (10, -)
        ids = np.array([5, 10, 25, 40, 0, 99, 40, 25, 10, 7], dtype=np.uint32)
        strands = np.array([1, 1, 1, -1, 1, 1, 1, -1, -1, 1], dtype=np.int8)
        sa = SuffixArray.from_oriented_u32(ids, strands, lengths=[5, 5], both_strands=True)

        q_tok = SuffixArray.encode_oriented_u32([10, 25, 40], [1, 1, -1])
        hits = sa.locate([q_tok])
        assert len(hits) == 2
        assert (int(hits.target_indices[0]), int(hits.t_starts[0]), Strand(int(hits.strands[0]))) == (
            0,
            1,
            Strand.FORWARD,
        )
        assert (int(hits.target_indices[1]), int(hits.t_starts[1]), Strand(int(hits.strands[1]))) == (
            1,
            1,
            Strand.REVERSE,
        )

        mums = sa.mums(min_length=3)
        assert len(mums) == 1
        assert mums[0].length == 3
        assert mums[0].strand == Strand.REVERSE

    def test_serialization_views_and_arrow_roundtrip(self, tmp_path: Path) -> None:
        m0 = ExactMatch(0, 1, 4, 12, 25, Strand.REVERSE)
        assert (m0.q_end, m0.t_end, len(m0), m0.strand) == (29, 37, 25, Strand.REVERSE)
        r0 = RepeatInterval(3, 4, 18, 2)
        assert (r0.sa_end, len(r0), r0.doc_count) == (7, 18, 2)

        seqs = Seqs.from_parts([b"a", b"b"], [b"ACGTACGTGGGG", b"TTTTACGTACGT"])
        sa = seqs.suffix_array()
        out_p = tmp_path / "esa.baclib"
        sa.save(out_p)
        loaded = Struct.load(out_p)
        assert isinstance(loaded, SuffixArray)
        assert loaded == sa

        matches = sa.locate([b"ACGTACGT"])
        assert ExactMatches.from_arrow(matches) == matches
        reps = sa.repeats(min_length=4)
        assert RepeatIntervals.from_arrow(reps) == reps
