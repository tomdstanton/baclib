r"""Unit tests for multi-mapper EM reweighting, weighted interval coverage, junction support, and breakpoints."""

import numpy as np

from baclib.interval import Interval, Intervals, Strand
from baclib.seq.align.chaining import Chainer
from baclib.seq.align.mapper import MapIndexer, MappingInfo, ReadMapper, ReadMapping, ReadMappings
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.seq.reads import PairOrientation, ReadChemistry, ReadMate, Reads


class TestReadMapperStructural:
    def test_multimapper_em_reweighting_recovers_conserved_gene_coverage(self) -> None:
        # Simulate two homologous capsule loci KL1 and KL2 sharing an identical 600 bp conserved rmlA flank
        # [0, 600) and distinct 900 bp allele-specific wzy/wzx cores [600, 1500).
        rng = np.random.default_rng(505)
        parts = Seqs.random(Alphabet.DNA, n_seqs=3, length=900, rng=rng)
        conserved = parts[0].seq.tobytes()[:600]
        kl1_core = parts[1].seq.tobytes()
        kl2_core = parts[2].seq.tobytes()
        refs = Seqs.from_parts([b"KL1", b"KL2"], [conserved + kl1_core, conserved + kl2_core])
        idx = MapIndexer()(refs)

        # Sample reads exclusively from KL1: 8 reads from conserved rmlA + 12 reads from unique KL1 core.
        kl1_seq = refs[0].seq.tobytes()
        read_seqs: list[bytes] = []
        read_ids: list[bytes] = []
        for i in range(8):
            pos = 30 + i * 50
            read_seqs.append(kl1_seq[pos : pos + 130])
            read_ids.append(f"rmlA_{i}".encode())
        for i in range(12):
            pos = 630 + i * 60
            read_seqs.append(kl1_seq[pos : pos + 130])
            read_ids.append(f"wzy_{i}".encode())
        reads = Seqs.from_parts(read_ids, read_seqs)

        mapper = ReadMapper(
            chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40, max_secondary=4, secondary_ratio=0.8
        )
        raw_maps = mapper(reads, idx)

        # Before EM, conserved rmlA reads split ~0.5 / 0.5 between KL1 and KL2.
        rmla_q0 = raw_maps[raw_maps.query_indices == 0]
        assert len(rmla_q0) == 2
        assert np.allclose(rmla_q0.weights, [0.5, 0.5], atol=0.05)

        # After EM deconvolution, KL1 abundance approaches 1.0 and conserved rmlA weight concentrates on KL1.
        reweighted, em = raw_maps.deconvolve(len(refs), target_lengths=refs.lengths, bic_prune=True)
        assert float(em.proportions[0]) > 0.99 and float(em.proportions[1]) < 0.01
        assert float(em.rates[0]) > 0.01 and float(em.rates[1]) == 0.0

        rmla_ivs = Intervals(
            starts=np.array([50, 50], dtype=np.int32),
            ends=np.array([450, 450], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.FORWARD], dtype=np.int8),
        )
        cov = reweighted.interval_coverage(refs, rmla_ivs, target_indices=[0, 1], min_depth=1.0)
        assert float(cov.breadths[0]) > 0.95 and float(cov.mean_depths[0]) > 1.5
        assert float(cov.mean_depths[1]) < 0.05

    def test_deconvolve_unequal_lengths_splits_conserved_rmla_by_depth(self) -> None:
        # KL1 (2400 bp = 600 bp rmlA + 1800 bp core) vs KL2 (1200 bp = 600 bp rmlA + 600 bp core)
        # sampled at equal per-base depth (1 read / 60 bp -> 10 rmlA reads each, 30 KL1 core, 10 KL2 core).
        rng = np.random.default_rng(707)
        conserved = Seqs.random(Alphabet.DNA, n_seqs=1, length=600, rng=rng)[0].seq.tobytes()
        kl1_core = Seqs.random(Alphabet.DNA, n_seqs=1, length=1800, rng=rng)[0].seq.tobytes()
        kl2_core = Seqs.random(Alphabet.DNA, n_seqs=1, length=600, rng=rng)[0].seq.tobytes()
        refs = Seqs.from_parts([b"KL1", b"KL2"], [conserved + kl1_core, conserved + kl2_core])
        idx = MapIndexer()(refs)
        s0, s1 = refs[0].seq.tobytes(), refs[1].seq.tobytes()
        r_seqs: list[bytes] = []
        r_ids: list[bytes] = []
        for i in range(16):
            pos = 15 + (i % 8) * 55
            r_seqs.append(s0[pos : pos + 130])
            r_ids.append(f"rmla_{i}".encode())
        for i in range(24):
            pos = 630 + i * 65
            r_seqs.append(s0[pos : pos + 130])
            r_ids.append(f"k1_{i}".encode())
        for i in range(8):
            pos = 630 + i * 55
            r_seqs.append(s1[pos : pos + 130])
            r_ids.append(f"k2_{i}".encode())
        mapper = ReadMapper(
            chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40, max_secondary=4, secondary_ratio=0.8
        )
        raw_maps = mapper(Seqs.from_parts(r_ids, r_seqs), idx)
        _, res = raw_maps.deconvolve(len(refs), target_lengths=refs.lengths, bic_prune=True)
        assert res.n_active == 2
        assert np.allclose(res.proportions, [0.5, 0.5], atol=0.12)
        assert np.isclose(res.rates[0] / res.rates[1], 1.0, atol=0.35)

    def test_weighted_interval_coverage_deduplicates_overlapping_mates(self) -> None:
        # Pair 0 has two overlapping mates [10, 50) and [30, 70) with weight 0.8 -> overlap [30, 50) must be 0.8.
        info1 = MappingInfo.encode(is_primary=True, is_proper_pair=True, is_mate_mapped=True, mate=ReadMate.R1)
        info2 = MappingInfo.encode(is_primary=True, is_proper_pair=True, is_mate_mapped=True, mate=ReadMate.R2)
        m1 = ReadMapping(
            0, 0, 80, 40, 0, 0, Interval(0, 40, Strand.FORWARD), Interval(10, 50), pair_id=0, info=info1, weight=0.8
        )
        m2 = ReadMapping(
            1, 0, 80, 40, 0, 0, Interval(0, 40, Strand.REVERSE), Interval(30, 70), pair_id=0, info=info2, weight=0.8
        )
        maps = ReadMappings.from_list([m1, m2])
        ivs = Intervals(
            starts=np.array([30, 10], dtype=np.int32),
            ends=np.array([50, 70], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.FORWARD], dtype=np.int8),
        )
        cov = maps.interval_coverage([100], ivs, target_indices=[0, 0], min_depth=0.5)
        assert np.isclose(float(cov.mean_depths[0]), 0.8, atol=1e-5)
        assert np.isclose(float(cov.min_depths[0]), 0.8, atol=1e-5)
        assert np.isclose(float(cov.breadths[1]), 1.0, atol=1e-5)

    def test_junction_support_single_reads_and_concordant_pairs(self) -> None:
        rng = np.random.default_rng(606)
        ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=2000, rng=rng)
        seq = ref[0].seq.tobytes()
        idx = MapIndexer()(ref)

        # Two adjacent genes: galF=[200, 600) and wzy=[600, 1000); unbridged control gene=[1400, 1800).
        # 2 spanning single reads across pos 600 + 3 concordant pairs (R1 in [400, 520), R2 in [680, 800)).
        sp_reads = Reads.from_parts(
            [b"sp0", b"sp1"],
            [seq[530:670], seq[540:680]],
            [b"I" * 140, b"I" * 140],
            phred_offset=33,
        )
        r1s = Reads.from_parts(
            [b"jp0/1", b"jp1/1", b"jp2/1"],
            [seq[400:520], seq[410:530], seq[420:540]],
            [b"I" * 120] * 3,
            phred_offset=33,
        )
        r2s = Reads.from_parts(
            [b"jp0/2", b"jp1/2", b"jp2/2"],
            [
                Seqs.from_parts([b"t"], [seq[680:800]]).reverse_complement()[0].seq.tobytes(),
                Seqs.from_parts([b"t"], [seq[690:810]]).reverse_complement()[0].seq.tobytes(),
                Seqs.from_parts([b"t"], [seq[700:820]]).reverse_complement()[0].seq.tobytes(),
            ],
            [b"I" * 120] * 3,
            phred_offset=33,
        )
        pe = Reads.from_paired(r1s, r2s, orientation=PairOrientation.FR, chemistry=ReadChemistry.ILLUMINA)
        sample = Reads.concat([sp_reads, pe])

        maps = ReadMapper(chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40, min_insert=200, max_insert=600)(
            sample, idx
        ).primary()
        left_ivs = Intervals(
            starts=np.array([200, 600], dtype=np.int32),
            ends=np.array([600, 1000], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.FORWARD], dtype=np.int8),
        )
        right_ivs = Intervals(
            starts=np.array([600, 1400], dtype=np.int32),
            ends=np.array([1000, 1800], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.FORWARD], dtype=np.int8),
        )
        js = maps.junction_support(left_ivs, right_ivs, target_indices=[0, 0], min_anchor_bp=20)
        assert int(js.spanning_reads[0]) == 2
        assert int(js.spanning_pairs[0]) == 3
        assert int(js.template_counts[0]) == 5
        assert np.isclose(float(js.weighted_supports[0]), 5.0, atol=0.1)
        assert int(js.template_counts[1]) == 0

    def test_soft_clip_and_split_read_breakpoints_pinpoint_insertion(self) -> None:
        rng = np.random.default_rng(707)
        ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=2000, rng=rng)
        seq = ref[0].seq.tobytes()
        is_elem = Seqs.random(Alphabet.DNA, n_seqs=1, length=200, rng=np.random.default_rng(708))[0].seq.tobytes()
        idx = MapIndexer()(ref)

        # Simulate an IS-element insertion at pos 1000:
        # - 4 reads entering from the left ending at 1000 with 40 bp right soft-clip into is_elem
        # - 4 reads exiting to the right starting at 1000 with 40 bp left soft-clip from is_elem
        # - 2 chimeric deletion/split reads jumping directly from [860, 1000) to [1400, 1540)
        q_seqs: list[bytes] = []
        q_ids: list[bytes] = []
        for i in range(4):
            q_seqs.append(seq[880 + i * 5 : 1000] + is_elem[:40])
            q_ids.append(f"rc_{i}".encode())
            q_seqs.append(is_elem[-40:] + seq[1000 : 1120 + i * 5])
            q_ids.append(f"lc_{i}".encode())
        for i in range(2):
            q_seqs.append(seq[850 + i * 5 : 1000] + seq[1400 : 1550 + i * 5])
            q_ids.append(f"split_{i}".encode())
        reads = Seqs.from_parts(q_ids, q_seqs)

        maps = ReadMapper(chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40, split_reads=True)(reads, idx)
        assert len(maps.supplementary()) >= 2

        bps = maps.breakpoints(ref, min_clip_len=15, min_support=3, merge_window=8)
        assert len(bps) >= 1
        near_1000 = bps[np.abs(bps.positions - 1000) <= 6]
        assert len(near_1000) == 1
        assert int(near_1000.left_clip_counts[0]) >= 4
        assert int(near_1000.right_clip_counts[0]) >= 4
        assert int(near_1000.split_counts[0]) >= 2
        assert float(near_1000.clip_fractions[0]) > 0.5
