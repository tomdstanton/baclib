r"""Unit tests for `MappedBase`/`AlignedBase` mixins, `MapIndex`/`MapIndexer`, and fused `ReadMapper`."""

from pathlib import Path

import numpy as np

from baclib.interval import Interval, Strand
from baclib.io.fastq import FastqReader, FastqWriter
from baclib.io.paf import PafReader, PafWriter
from baclib.pipeline import Pipeline
from baclib.seq.align.anchors import AnchorFinder
from baclib.seq.align.base import AlignedBase, MappedBase, PairMatchBase
from baclib.seq.align.chaining import Chainer
from baclib.seq.align.hmm import HmmAligner, HmmProfiles
from baclib.seq.align.mapper import MapIndex, MapIndexer, MappingInfo, ReadMapper, ReadMappings
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder, Pseudoaligner, RandstrobeSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads import PairOrientation, ReadChemistry, ReadMate, Reads
from baclib.seq.variants import Variants


class TestAlignMixinsAndMapIndex:
    def test_orthogonal_mixins_paf_and_variants_parity(self) -> None:
        rng = np.random.default_rng(101)
        ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=600, rng=rng)
        ref_b = ref[0].seq.tobytes()
        mut = bytearray(ref_b[100:260])
        mut[80] = ord("T") if mut[80] != ord("T") else ord("A")
        reads = Reads.from_parts(
            [b"r0", b"r1", b"r2"],
            [bytes(mut), bytes(mut), bytes(mut)],
            [b"I" * len(mut)] * 3,
            phred_offset=33,
        )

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
        hmms = HmmProfiles.from_seqs(prot)
        hh = HmmAligner(max_evalue=10.0, emit_cigar=True)(hmms, prot)
        assert isinstance(hh, AlignedBase) and isinstance(hh, PairMatchBase)
        assert len(hh) >= 1 and float(hh.pidents[0]) > 90.0

        # ReadMappings composes BOTH MappedBase and AlignedBase, integrates with PafWriter, Pileups, Variants.
        indexer = MapIndexer(seeder=MinimizerSeeder(k=15, w=5, canonical=True, hasher=NtHash2.DNA))
        assert isinstance(indexer, Pipeline) and len(indexer.tools) == 2
        assert len(MapIndexer(colorer=None).tools) == 1
        idx = indexer(ref)

        mapper = ReadMapper(chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40)
        assert isinstance(mapper, Pipeline) and len(mapper.tools) == 2
        maps = mapper(reads, idx)
        assert isinstance(maps, MappedBase) and isinstance(maps, AlignedBase)
        assert len(maps.primary()) == 3
        assert int(maps.edit_distances[0]) == 1

        # Score/edit DP verification without CIGAR storage (aligner.emit_cigar=False).
        no_cig_aln = PairwiseAligner(
            matrix=SubstitutionMatrix.DNA, gap_open=4, gap_extend=2, emit_cigar=False, both_strands=True
        )
        dp_only = ReadMapper(chainer=Chainer(min_cnt=2, min_score=15), aligner=no_cig_aln, min_aln_score=40)(reads, idx)
        assert len(dp_only.primary()) == 3 and not dp_only.has_cigars and int(dp_only.edit_distances[0]) == 1

        paf_maps = PafWriter.to_bytes(maps.primary(), queries=reads, targets=ref)
        parsed = PafReader.parse_bytes(paf_maps)
        assert len(parsed) == 3 and parsed.has_cigars

        pile = maps.pileup(reads, idx.targets)
        assert int(pile.depths[180]) == 3
        var = Variants.from_alignments(reads, idx.targets, maps, min_alt_count=2)
        assert len(var) == 1 and int(var.positions[0]) == 180

    def test_map_index_bacz_slice_concat_bloom_and_pseudoalign(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(202)
        refs = Seqs.random(Alphabet.DNA, n_seqs=3, length=800, rng=rng)
        seeders = (
            ("min", MinimizerSeeder(k=21, w=11, canonical=True, hasher=NtHash2.DNA)),
            ("strobe", RandstrobeSeeder(k=15, s=11, w_min=2, w_max=7, hasher=NtHash2.DNA)),
        )
        for tag, sd in seeders:
            idx = MapIndexer(seeder=sd)(refs)
            assert len(idx) == 3 and len(idx.sorted_hashes) == idx.seeds.total_elements
            bacz = tmp_path / f"ref_{tag}.idx.bacz"
            idx.save(bacz)
            reloaded = MapIndex.load(bacz)
            assert reloaded == idx
            assert np.array_equal(reloaded.sorted_hashes, idx.sorted_hashes)

            # Slicing and concatenation maintain sorted table invariants.
            sub01 = reloaded[:2]
            sub2 = reloaded[2:]
            assert len(sub01) == 2 and len(sub01.sorted_hashes) == sub01.seeds.total_elements
            merged = MapIndex.concat([sub01, sub2])
            assert len(merged) == 3 and len(merged.sorted_hashes) == idx.seeds.total_elements

            # Bloom filter works directly with FastqReader for both minimizer and randstrobe indices.
            read_seq = refs[1].seq.tobytes()[120:270]
            decoy_seq = Seqs.random(Alphabet.DNA, n_seqs=1, length=150, rng=np.random.default_rng(999))[0].seq.tobytes()
            fq_path = tmp_path / f"reads_{tag}.fq"
            FastqWriter.to_file(
                fq_path,
                Reads.from_parts([b"hit", b"miss"], [read_seq, decoy_seq], [b"I" * 150, b"I" * 150], phred_offset=33),
            )
            with FastqReader.from_file(fq_path, bloom=reloaded.bloom_filter(fpr=1e-4), k=reloaded.k, min_hits=2) as rdr:
                kept = Reads.concat(list(rdr.iter_batches(batch_size=8)))
            assert kept.ids.tolist() == [b"hit"]

        # Colored seeds inside MapIndex also drive Stage 1 Pseudoaligner directly.
        idx_short = MapIndexer()(refs)
        q_hit = Seqs.from_parts([b"q_ref1"], [refs[1].seq.tobytes()[100:300]])
        q_seeds, _ = idx_short.extract_query_seeds(q_hit)
        ecs = Pseudoaligner(min_hits=2)(q_seeds, idx_short.seeds)
        assert ecs.n_mapped == 1 and ecs[0].colors.tolist() == [1]


class TestReadMapperExecution:
    def test_single_end_strands_strobe_and_mapping_only_mode(self) -> None:
        rng = np.random.default_rng(303)
        refs = Seqs.random(Alphabet.DNA, n_seqs=2, length=1500, rng=rng)
        r0 = refs[0].seq.tobytes()
        r1 = refs[1].seq.tobytes()
        fwd_read = r0[200:350]
        rev_read = Seqs.from_parts([b"tmp"], [r1[500:650]]).reverse_complement()[0].seq.tobytes()
        # Add 20 bp unaligned 5' overhang to test clip_left + sam_cigars.
        clipped_read = b"GGGGCCCCAAAATTTTGGGG" + r0[900:1030]
        queries = Seqs.from_parts([b"q_fwd", b"q_rev", b"q_clip"], [fwd_read, rev_read, clipped_read])

        seeders = (
            MinimizerSeeder(k=21, w=11, canonical=True, hasher=NtHash2.DNA),
            RandstrobeSeeder(k=15, s=11, w_min=2, w_max=7, hasher=NtHash2.DNA),
        )
        ch = Chainer(min_cnt=2, min_score=15)
        for sd in seeders:
            idx = MapIndexer(seeder=sd)(refs)
            maps = ReadMapper(chainer=ch, min_aln_score=40)(queries, idx).primary()
            assert len(maps) == 3
            assert maps.target_indices.tolist() == [0, 1, 0]
            assert maps.strands.tolist() == [int(Strand.FORWARD), int(Strand.REVERSE), int(Strand.FORWARD)]
            assert abs(int(maps.target_intervals.starts[0]) - 200) <= 2
            assert abs(int(maps.target_intervals.starts[1]) - 500) <= 2
            assert int(maps.clip_lefts[2]) >= 15
            sam_cigs = maps.sam_cigars()
            assert b"S" in sam_cigs.to_bytes_list()[2]

        # Pure chain-level coordinate mapping (aligner=None) skips base-level DP completely.
        idx_fast = MapIndexer()(refs)
        coord_mapper = ReadMapper(chainer=ch, aligner=None)
        assert len(coord_mapper.tools) == 1
        fast_maps = coord_mapper(queries, idx_fast).primary()
        assert len(fast_maps) == 3 and not fast_maps.has_cigars

    def test_paired_end_concordance_mate_rescue_and_streaming(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(404)
        ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=2000, rng=rng)
        seq = ref[0].seq.tobytes()
        idx = MapIndexer()(ref)

        # Build 20 clean FR pairs (insert=350 bp) + 1 pair whose R2 has dense SNPs every 10 bp
        # (breaking every 21-mer seed so R2 must be rescued by SIMD SW mate rescue).
        r1_seqs: list[bytes] = []
        r2_seqs: list[bytes] = []
        r1_ids: list[bytes] = []
        r2_ids: list[bytes] = []
        for i in range(20):
            s = 100 + i * 40
            frag = seq[s : s + 350]
            r1_seqs.append(frag[:120])
            r2_seqs.append(Seqs.from_parts([b"t"], [frag[-120:]]).reverse_complement()[0].seq.tobytes())
            r1_ids.append(f"p{i}/1".encode())
            r2_ids.append(f"p{i}/2".encode())

        # Divergent R2 for rescue test: mutate every 10th base (12 SNPs in 120 bp -> 0 exact 21-mers).
        res_frag = seq[1200:1550]
        res_r1 = res_frag[:120]
        res_r2_fwd = bytearray(res_frag[-120:])
        for p in range(5, 120, 10):
            res_r2_fwd[p] = ord("A") if res_r2_fwd[p] != ord("A") else ord("C")
        res_r2 = Seqs.from_parts([b"t"], [bytes(res_r2_fwd)]).reverse_complement()[0].seq.tobytes()
        r1_seqs.append(res_r1)
        r2_seqs.append(res_r2)
        r1_ids.append(b"rescue/1")
        r2_ids.append(b"rescue/2")

        r1_b = Reads.from_parts(r1_ids, r1_seqs, [b"I" * 120] * len(r1_seqs), phred_offset=33)
        r2_b = Reads.from_parts(r2_ids, r2_seqs, [b"I" * 120] * len(r2_seqs), phred_offset=33)
        paired = Reads.from_paired(r1_b, r2_b, orientation=PairOrientation.FR, chemistry=ReadChemistry.ILLUMINA)

        mapper = ReadMapper(chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40, min_insert=150, max_insert=600)
        maps = mapper(paired, idx).primary()
        assert len(maps) == len(paired)
        assert bool(np.all(maps.is_proper_pair))
        assert bool(np.all(maps.is_mate_mapped))

        # Verify signed TLEN (+350 / -350) on pair 0 and SIMD SW mate rescue on pair 20 (q_idx 40, 41).
        p0 = maps[maps.pair_ids == 0]
        assert len(p0) == 2 and sorted(p0.template_lengths.tolist()) == [-350, 350]
        rescued = maps[maps.query_indices == 41]
        assert len(rescued) == 1
        assert bool(rescued.is_mate_rescued[0]) and bool(rescued.is_proper_pair[0])
        assert rescued[0].info.mate is ReadMate.R2
        assert abs(int(rescued.target_intervals.starts[0]) - 1430) <= 3

        # Streaming bound mapper across multiple FASTQ chunks shifts query_indices and pair_ids cleanly.
        f1, f2 = tmp_path / "r1.fq", tmp_path / "r2.fq"
        FastqWriter.to_paired_files(paired, f1, f2)
        bound = mapper.bind_targets(idx)
        with FastqReader.from_paired(f1, f2, orientation=PairOrientation.FR) as rdr:
            chunks = list(bound.stream(rdr, batch_size=10))
        assert len(chunks) >= 3
        streamed = ReadMappings.concat(chunks).primary()
        assert len(streamed) == len(paired)
        assert len(np.unique(streamed.pair_ids)) == len(r1_seqs)

        # Verify MappingInfo bit-pack round-trip.
        mi = MappingInfo.encode(is_primary=True, is_proper_pair=True, is_mate_rescued=True, mate=ReadMate.R2)
        assert mi.is_primary and mi.is_proper_pair and mi.is_mate_rescued and mi.mate is ReadMate.R2
        assert not mi.is_supplementary
        assert len(Interval(0, 10)) == 10
