r"""Unit tests for `MappedBase`/`AlignedBase` mixins, `MapIndex`/`MapIndexer`, `ReadMapper`, EM deconvolution, and breakpoints."""

from pathlib import Path

import numpy as np

from baclib.interval import Interval, Intervals, Strand
from baclib.io.fastq import FastqReader, FastqWriter
from baclib.io.paf import PafReader, PafWriter
from baclib.math.decomposition import Deconvolver
from baclib.pipeline import Pipeline
from baclib.seq.align.anchors import AnchorFinder
from baclib.seq.align.base import AlignedBase, MappedBase, PairMatchBase
from baclib.seq.align.chaining import Chainer
from baclib.seq.align.hmm import HmmAligner, HmmProfiles
from baclib.seq.align.mapper import MapIndex, MapIndexer, MappingInfo, ReadMapper, ReadMapping, ReadMappings
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.pileup import Pileups
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder, Pseudoaligner, RandstrobeSeeder, SyncmerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads.models import PairOrientation, ReadChemistry, ReadMate, Reads
from baclib.seq.variants import Variants


def test_orthogonal_mixins_paf_and_variants_parity() -> None:
    ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=600, seed=101)
    mut = bytearray(ref[0].seq.tobytes()[100:260])
    mut[80] = ord("T") if mut[80] != ord("T") else ord("A")
    reads = Reads.from_seqs(Seqs.from_parts([b"r0", b"r1", b"r2"], [bytes(mut)] * 3), default_qual=40)

    # Chains implements MappedBase (not AlignedBase) and exports to PAF.
    seeder = MinimizerSeeder(k=13, w=4, canonical=True)
    anchors = AnchorFinder(k=13, mode="all", matrix=SubstitutionMatrix.DNA)(seeder(reads), seeder(ref))
    chains = Chainer(min_cnt=2, min_score=15)(anchors, queries=reads)
    assert isinstance(chains, MappedBase) and not isinstance(chains, AlignedBase)
    assert len(chains.primary().filter_mapq(1).top_hits()) == 3
    paf_chains = PafWriter.to_bytes(chains.primary(), queries=reads, targets=ref)
    assert b"AS:i:" in paf_chains and b"cg:Z:" not in paf_chains

    # PairwiseAlignments & HmmHits implement AlignedBase.
    pw = PairwiseAligner(matrix=SubstitutionMatrix.DNA, emit_cigar=True)(
        reads[:1], ref, query_indices=[0], target_indices=[0]
    )
    assert isinstance(pw, AlignedBase) and int(pw.edit_distances[0]) == 1

    prot = Seqs.from_parts([b"recA"], [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQS"])
    hh = HmmAligner(max_evalue=10.0, emit_cigar=True)(HmmProfiles.from_seqs(prot), prot)
    assert isinstance(hh, AlignedBase) and isinstance(hh, PairMatchBase)
    assert len(hh) >= 1 and float(hh.fidents[0]) > 0.9

    # ReadMappings composes BOTH MappedBase and AlignedBase, integrating with PAF, Pileups, and Variants.
    indexer = MapIndexer(seeder=MinimizerSeeder(k=15, w=5, canonical=True, hasher=NtHash2.DNA))
    assert isinstance(indexer, Pipeline) and len(indexer.tools) == 2 and len(MapIndexer(colorer=None).tools) == 1
    idx = indexer(ref)

    ch = Chainer(min_cnt=2, min_score=15)
    mapper = ReadMapper(chainer=ch, min_aln_score=40)
    assert isinstance(mapper, Pipeline) and len(mapper.tools) == 2
    maps = mapper(reads, idx)
    assert isinstance(maps, MappedBase) and isinstance(maps, AlignedBase)
    assert len(maps.primary()) == 3 and int(maps.edit_distances[0]) == 1

    # Score/edit DP verification without CIGAR storage (aligner.emit_cigar=False).
    no_cig = PairwiseAligner(
        matrix=SubstitutionMatrix.DNA, gap_open=4, gap_extend=2, emit_cigar=False, both_strands=True
    )
    dp_only = ReadMapper(chainer=ch, aligner=no_cig, min_aln_score=40)(reads, idx)
    assert len(dp_only.primary()) == 3 and not dp_only.has_cigars and int(dp_only.edit_distances[0]) == 1

    parsed = PafReader.parse_bytes(PafWriter.to_bytes(maps.primary(), queries=reads, targets=ref))
    assert len(parsed) == 3 and parsed.has_cigars
    assert int(Pileups.from_alignments(reads, idx.targets, maps).depths[180]) == 3
    var = Variants.from_alignments(reads, idx.targets, maps, min_alt_count=2)
    assert len(var) == 1 and int(var.positions[0]) == 180


def test_map_index_bacz_slice_concat_bloom_and_pseudoalign(tmp_path: Path) -> None:
    refs = Seqs.random(Alphabet.DNA, n_seqs=3, length=800, seed=202)
    read_seq = refs[1].seq.tobytes()[120:270]
    decoy_seq = Seqs.random(Alphabet.DNA, n_seqs=1, length=150, seed=999)[0].seq.tobytes()
    fq_path = tmp_path / "reads.fq"
    FastqWriter.to_file(
        fq_path, Reads.from_seqs(Seqs.from_parts([b"hit", b"miss"], [read_seq, decoy_seq]), default_qual=40)
    )

    seeders = (
        ("min", MinimizerSeeder(k=21, w=11, canonical=True, hasher=NtHash2.DNA)),
        ("sync", SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2.DNA, k=15, s=5, canonical=True)),
        ("strobe", RandstrobeSeeder(alphabet=Alphabet.DNA, k=15, s=11, w_min=2, w_max=7, hasher=NtHash2.DNA)),
    )
    for tag, sd in seeders:
        idx = MapIndexer(seeder=sd)(refs)
        assert len(idx) == 3 and len(idx.sorted_hashes) == idx.seeds.total_elements
        bacz = tmp_path / f"ref_{tag}.idx.bacz"
        idx.save(bacz)
        reloaded = MapIndex.load(bacz)
        assert reloaded == idx and np.array_equal(reloaded.sorted_hashes, idx.sorted_hashes)
        if tag == "sync":
            assert reloaded.is_canonical and isinstance(reloaded.seeder, SyncmerSeeder) and reloaded.seeder.canonical
        elif tag == "min":
            assert reloaded.is_canonical and isinstance(reloaded.seeder, MinimizerSeeder)
        else:
            assert not reloaded.is_canonical and isinstance(reloaded.seeder, RandstrobeSeeder)

        # Slicing and concatenation maintain sorted table invariants.
        sub01, sub2 = reloaded[:2], reloaded[2:]
        assert len(sub01) == 2 and len(sub01.sorted_hashes) == sub01.seeds.total_elements
        merged = MapIndex.concat([sub01, sub2])
        assert len(merged) == 3 and len(merged.sorted_hashes) == idx.seeds.total_elements

        # Bloom filter works directly with FastqReader across minimizer, syncmer, and randstrobe indices.
        bf = reloaded.bloom_filter(fpr=1e-4)
        with FastqReader.from_file(fq_path, bloom=bf, seeder=reloaded.seeder, min_hits=2) as rdr:
            assert rdr.load().ids.tolist() == [b"hit"]

    # Colored seeds inside MapIndex also drive Stage 1 Pseudoaligner directly.
    idx_short = MapIndexer()(refs)
    q_seeds, _ = idx_short.extract_query_seeds(Seqs.from_parts([b"q_ref1"], [refs[1].seq.tobytes()[100:300]]))
    ecs = Pseudoaligner(min_hits=2)(q_seeds, idx_short.seeds)
    assert ecs.n_mapped == 1 and ecs[0].colors.tolist() == [1]


def test_single_end_strands_strobe_and_mapping_only_mode() -> None:
    refs = Seqs.random(Alphabet.DNA, n_seqs=2, length=1500, seed=303)
    r0, r1 = refs[0].seq.tobytes(), refs[1].seq.tobytes()
    rev_read = Seqs.from_parts([b"tmp"], [r1[500:650]]).reverse_complement()[0].seq.tobytes()
    clipped_read = b"GGGGCCCCAAAATTTTGGGG" + r0[900:1030]
    queries = Seqs.from_parts([b"q_fwd", b"q_rev", b"q_clip"], [r0[200:350], rev_read, clipped_read])

    seeders = (
        MinimizerSeeder(k=21, w=11, canonical=True, hasher=NtHash2.DNA),
        SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2.DNA, k=15, s=5, canonical=True),
        RandstrobeSeeder(alphabet=Alphabet.DNA, k=15, s=11, w_min=2, w_max=7, hasher=NtHash2.DNA),
    )
    ch = Chainer(min_cnt=2, min_score=15)
    for sd in seeders:
        maps = ReadMapper(chainer=ch, min_aln_score=40)(queries, MapIndexer(seeder=sd)(refs)).primary()
        assert len(maps) == 3 and maps.target_indices.tolist() == [0, 1, 0]
        assert maps.strands.tolist() == [int(Strand.FORWARD), int(Strand.REVERSE), int(Strand.FORWARD)]
        assert abs(int(maps.target_intervals.starts[0]) - 200) <= 2
        assert abs(int(maps.target_intervals.starts[1]) - 500) <= 2
        assert int(maps.clip_lefts[2]) >= 15 and maps.has_cigars and len(maps[2].cigar) > 0

    # Pure chain-level coordinate mapping (aligner=None) skips base-level DP completely.
    coord_mapper = ReadMapper(chainer=ch, aligner=None)
    assert len(coord_mapper.tools) == 1
    fast_maps = coord_mapper(queries, MapIndexer()(refs)).primary()
    assert len(fast_maps) == 3 and not fast_maps.has_cigars


def test_paired_end_concordance_mate_rescue_and_streaming(tmp_path: Path) -> None:
    ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=2000, seed=404)
    seq = ref[0].seq.tobytes()
    idx = MapIndexer()(ref)

    # 20 clean FR pairs (insert=350 bp) + 1 pair whose R2 has SNPs every 10 bp (forces SIMD SW mate rescue).
    r1_seqs = [seq[100 + i * 40 : 220 + i * 40] for i in range(20)] + [seq[1200:1320]]
    r2_fwd_seqs = [seq[330 + i * 40 : 450 + i * 40] for i in range(20)]
    res_r2 = bytearray(seq[1430:1550])
    for p in range(5, 120, 10):
        res_r2[p] = ord("A") if res_r2[p] != ord("A") else ord("C")
    r2_fwd_seqs.append(bytes(res_r2))
    r1_ids = [f"p{i}/1".encode() for i in range(20)] + [b"rescue/1"]
    r2_ids = [f"p{i}/2".encode() for i in range(20)] + [b"rescue/2"]
    r1_b = Reads.from_seqs(Seqs.from_parts(r1_ids, r1_seqs), default_qual=40)
    r2_b = Reads.from_seqs(Seqs.from_parts(r2_ids, r2_fwd_seqs).reverse_complement(), default_qual=40)
    paired = Reads.from_paired(r1_b, r2_b, orientation=PairOrientation.FR, chemistry=ReadChemistry.ILLUMINA)

    mapper = ReadMapper(chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40, min_insert=150, max_insert=600)
    maps = mapper(paired, idx).primary()
    assert len(maps) == len(paired) and bool(np.all(maps.is_proper_pair)) and bool(np.all(maps.is_mate_mapped))

    # Signed TLEN (+350 / -350) on pair 0 and SIMD SW mate rescue on pair 20 (q_idx 40, 41).
    p0 = maps[maps.pair_ids == 0]
    assert len(p0) == 2 and sorted(p0.template_lengths.tolist()) == [-350, 350]
    rescued = maps[maps.query_indices == 41]
    assert len(rescued) == 1 and bool(rescued.is_mate_rescued[0]) and bool(rescued.is_proper_pair[0])
    assert rescued[0].info.mate is ReadMate.R2 and abs(int(rescued.target_intervals.starts[0]) - 1430) <= 3

    # Streaming bound mapper across multiple FASTQ chunks shifts query_indices and pair_ids cleanly.
    f1, f2 = tmp_path / "r1.fq", tmp_path / "r2.fq"
    FastqWriter.to_paired_files(paired, f1, f2)
    with FastqReader.from_paired(f1, f2, orientation=PairOrientation.FR) as rdr:
        chunks = list(mapper.bind_targets(idx).stream(rdr, batch_size=10))
    streamed = ReadMappings.concat(chunks).primary()
    assert len(chunks) >= 3 and len(streamed) == len(paired) and len(np.unique(streamed.pair_ids)) == len(r1_seqs)

    # MappingInfo bit-pack round-trip.
    mi = MappingInfo.encode(is_primary=True, is_proper_pair=True, is_mate_rescued=True, mate=ReadMate.R2)
    assert mi.is_primary and mi.is_proper_pair and mi.is_mate_rescued
    assert mi.mate is ReadMate.R2 and not mi.is_supplementary


def test_multimapper_em_deconvolve_and_weighted_interval_coverage() -> None:
    # Unequal-length KL1 (2400 bp = 600 bp rmlA + 1800 bp core) vs KL2 (1200 bp = 600 bp rmlA + 600 bp core).
    conserved = Seqs.random(Alphabet.DNA, n_seqs=1, length=600, seed=707)[0].seq.tobytes()
    kl1_core = Seqs.random(Alphabet.DNA, n_seqs=1, length=1800, seed=708)[0].seq.tobytes()
    kl2_core = Seqs.random(Alphabet.DNA, n_seqs=1, length=600, seed=709)[0].seq.tobytes()
    refs = Seqs.from_parts([b"KL1", b"KL2"], [conserved + kl1_core, conserved + kl2_core])
    idx = MapIndexer()(refs)
    s0, s1 = refs[0].seq.tobytes(), refs[1].seq.tobytes()
    mapper = ReadMapper(
        chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40, max_secondary=4, secondary_ratio=0.8
    )

    # Case 1: KL1-only reads -> pre-EM 0.5/0.5 split on rmlA resolves to ~100%/0% and full rmlA coverage on KL1.
    kl1_reads = Seqs.from_parts(
        [f"rmlA_{i}".encode() for i in range(8)] + [f"wzy_{i}".encode() for i in range(20)],
        [s0[30 + i * 50 : 160 + i * 50] for i in range(8)] + [s0[630 + i * 80 : 760 + i * 80] for i in range(20)],
    )
    raw_kl1 = mapper(kl1_reads, idx)
    rmla_q0 = raw_kl1[raw_kl1.query_indices == 0]
    assert len(rmla_q0) == 2 and np.allclose(rmla_q0.weights, [0.5, 0.5], atol=0.05)

    deconv = Deconvolver(bic_prune=True)
    reweighted, em = raw_kl1.deconvolve(len(refs), deconv, target_lengths=refs.lengths)
    assert float(em.proportions[0]) > 0.99 and float(em.proportions[1]) < 0.01
    assert float(em.rates[0]) > 0.01 and float(em.rates[1]) == 0.0

    rmla_ivs = Intervals.from_list([Interval(50, 450, Strand.FORWARD), Interval(50, 450, Strand.FORWARD)])
    cov = reweighted.interval_coverage(refs, rmla_ivs, target_indices=[0, 1], min_depth=1.0)
    assert float(cov.breadths[0]) > 0.95 and float(cov.mean_depths[0]) > 1.5 and float(cov.mean_depths[1]) < 0.05

    # Case 2: Equal-depth KL1+KL2 mix -> length-normalized rates and proportions stay ~50%/50%.
    mix_ids = (
        [f"r_{i}".encode() for i in range(16)]
        + [f"k1_{i}".encode() for i in range(24)]
        + [f"k2_{i}".encode() for i in range(8)]
    )
    mix_seqs = (
        [s0[15 + (i % 8) * 55 : 145 + (i % 8) * 55] for i in range(16)]
        + [s0[630 + i * 65 : 760 + i * 65] for i in range(24)]
        + [s1[630 + i * 55 : 760 + i * 55] for i in range(8)]
    )
    _, mix_em = mapper(Seqs.from_parts(mix_ids, mix_seqs), idx).deconvolve(
        len(refs), deconv, target_lengths=refs.lengths
    )
    assert mix_em.n_active == 2 and np.allclose(mix_em.proportions, [0.5, 0.5], atol=0.12)
    assert np.isclose(mix_em.rates[0] / mix_em.rates[1], 1.0, atol=0.35)

    # Overlapping paired mates [10, 50) and [30, 70) with weight 0.8 deduplicate on [30, 50).
    i1 = MappingInfo.encode(is_primary=True, is_proper_pair=True, is_mate_mapped=True, mate=ReadMate.R1)
    i2 = MappingInfo.encode(is_primary=True, is_proper_pair=True, is_mate_mapped=True, mate=ReadMate.R2)
    qf, qr = Interval(0, 40, Strand.FORWARD), Interval(0, 40, Strand.REVERSE)
    ov_maps = ReadMappings.from_list(
        [
            ReadMapping(0, 0, 80, 40, 0, 0, qf, Interval(10, 50), pair_id=0, info=i1, weight=0.8),
            ReadMapping(1, 0, 80, 40, 0, 0, qr, Interval(30, 70), pair_id=0, info=i2, weight=0.8),
        ]
    )
    ov_ivs = Intervals.from_list([Interval(30, 50, Strand.FORWARD), Interval(10, 70, Strand.FORWARD)])
    ov_cov = ov_maps.interval_coverage([100], ov_ivs, target_indices=[0, 0], min_depth=0.5)
    assert np.isclose(float(ov_cov.mean_depths[0]), 0.8, atol=1e-5)
    assert np.isclose(float(ov_cov.min_depths[0]), 0.8, atol=1e-5)
    assert np.isclose(float(ov_cov.breadths[1]), 1.0, atol=1e-5)
    ov_unw = ov_maps.interval_coverage([100], ov_ivs, target_indices=[0, 0], min_depth=0.5, weighted=False)
    assert np.isclose(float(ov_unw.mean_depths[0]), 1.0, atol=1e-5)


def test_junction_support_single_reads_and_concordant_pairs() -> None:
    ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=2000, seed=606)
    seq = ref[0].seq.tobytes()

    # Adjacent genes galF=[200, 600) and wzy=[600, 1000) vs unbridged control [1400, 1800).
    sp = Reads.from_seqs(Seqs.from_parts([b"sp0", b"sp1"], [seq[530:670], seq[540:680]]), default_qual=40)
    r1_s = Seqs.from_parts([b"jp0/1", b"jp1/1", b"jp2/1"], [seq[400:520], seq[410:530], seq[420:540]])
    r2_s = Seqs.from_parts(
        [b"jp0/2", b"jp1/2", b"jp2/2"], [seq[680:800], seq[690:810], seq[700:820]]
    ).reverse_complement()
    pe = Reads.from_paired(
        Reads.from_seqs(r1_s, default_qual=40),
        Reads.from_seqs(r2_s, default_qual=40),
        orientation=PairOrientation.FR,
        chemistry=ReadChemistry.ILLUMINA,
    )
    maps = ReadMapper(chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40, min_insert=200, max_insert=600)(
        Reads.concat([sp, pe]), MapIndexer()(ref)
    ).primary()
    left_ivs = Intervals.from_list([Interval(200, 600, Strand.FORWARD), Interval(600, 1000, Strand.FORWARD)])
    right_ivs = Intervals.from_list([Interval(600, 1000, Strand.FORWARD), Interval(1400, 1800, Strand.FORWARD)])
    js = maps.junction_support(left_ivs, right_ivs, target_indices=[0, 0], min_anchor_bp=20)
    assert int(js.spanning_reads[0]) == 2 and int(js.spanning_pairs[0]) == 3 and int(js.template_counts[0]) == 5
    assert np.isclose(float(js.weighted_supports[0]), 5.0, atol=0.1) and int(js.template_counts[1]) == 0


def test_soft_clip_and_split_read_breakpoints_pinpoint_insertion() -> None:
    ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=2000, seed=707)
    seq = ref[0].seq.tobytes()
    is_elem = Seqs.random(Alphabet.DNA, n_seqs=1, length=200, seed=708)[0].seq.tobytes()

    # IS-element insertion at pos 1000: 4 right-clipped, 4 left-clipped, and 2 chimeric split reads.
    q_ids = [f"rc_{i}".encode() for i in range(4)] + [f"lc_{i}".encode() for i in range(4)] + [b"split_0", b"split_1"]
    q_seqs = (
        [seq[880 + i * 5 : 1000] + is_elem[:40] for i in range(4)]
        + [is_elem[-40:] + seq[1000 : 1120 + i * 5] for i in range(4)]
        + [seq[850 + i * 5 : 1000] + seq[1400 : 1550 + i * 5] for i in range(2)]
    )
    maps = ReadMapper(chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40, split_reads=True)(
        Seqs.from_parts(q_ids, q_seqs), MapIndexer()(ref)
    )
    assert len(maps.supplementary()) >= 2

    bps = maps.breakpoints(ref, min_clip_len=15, min_support=3, merge_window=8)
    near_1000 = bps[np.abs(bps.positions - 1000) <= 6]
    assert len(bps) >= 1 and len(near_1000) == 1
    assert int(near_1000.left_clip_counts[0]) >= 4 and int(near_1000.right_clip_counts[0]) >= 4
    assert int(near_1000.split_counts[0]) >= 2 and float(near_1000.clip_fractions[0]) > 0.5
