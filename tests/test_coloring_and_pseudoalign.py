r"""Tests for `ColorSets`, `ColoredBase`, `ColoredSeeds`, `ColoredSketches`, `Pseudoaligner`, and `EquivalenceClasses.deconvolve`."""

from pathlib import Path

import numpy as np

from baclib.coloring import ColorSet, ColorSets, EquivalenceClass, EquivalenceClasses
from baclib.interval import Interval, Strand
from baclib.io.bacz import BaczWriter
from baclib.io.gfa import GfaReader, GfaWriter
from baclib.io.store import BatchStore
from baclib.math.decomposition import DeconvolutionResult, DirichletModel
from baclib.math.sparse import CSRMatrix
from baclib.seq.align.anchors import AnchorFinder
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assemblies
from baclib.seq.genome import Genomes
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import ColoredSeeds, MinimizerSeeder, Pseudoaligner, SeedColorer, Seeds
from baclib.seq.kmers.sketches import ColoredSketches, FracMinHashSketcher, SketchColorer, Sketches
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.reads.models import ReadChemistry, Reads


def _mutate_dna(seq: bytes, rng: np.random.Generator, rate: float = 0.01) -> bytes:
    arr = np.frombuffer(seq, dtype=np.uint8).copy()
    mask = rng.random(len(arr)) < rate
    if n := int(mask.sum()):
        bases = np.frombuffer(b"ACGT", dtype=np.uint8)
        arr[mask] = bases[(np.searchsorted(bases, arr[mask]) + rng.integers(1, 4, size=n)) & 3]
    return arr.tobytes()


def _sample_reads(
    loci: Seqs,
    counts_per_locus: list[int],
    read_len: int = 150,
    seed: int = 123,
    err_rate: float = 0.01,
) -> Seqs:
    rng = np.random.default_rng(seed)
    rc_loci = loci.reverse_complement()
    ids: list[bytes] = []
    raw_seqs: list[bytes] = []
    rid = 0
    for li, n_reads in enumerate(counts_per_locus):
        fwd = loci[li].seq.tobytes()
        rev = rc_loci[li].seq.tobytes()
        max_s = len(fwd) - read_len
        for _ in range(n_reads):
            src = rev if bool(rng.integers(0, 2)) else fwd
            st = int(rng.integers(0, max_s + 1))
            ids.append(f"r{rid}".encode())
            raw_seqs.append(_mutate_dna(src[st : st + read_len], rng, rate=err_rate))
            rid += 1
    return Seqs.from_parts(ids, raw_seqs)


class TestColorSetsAndColoredBase:
    r"""Verify `ColorSets`, `ColoredBase` adoption across `Assemblies` and `Genomes`, and GFA round-trips."""

    def test_color_sets_constructors_and_csr_roundtrip(self) -> None:
        cids, csets = ColorSets.intern_pairs(
            item_ids=[0, 0, 1, 2, 2, 2],
            colors=[2, 0, 1, 0, 2, 0],
            n_items=4,
            names=[b"KL1", b"KL2", b"KL107"],
        )
        assert cids.tolist() == [0, 1, 0, 2]
        assert len(csets) == 3 and csets.num_colors == 3
        assert csets[0].colors.tolist() == [0, 2] and csets[1].colors.tolist() == [1] and len(csets[2]) == 0
        assert csets.names.tolist() == [b"KL1", b"KL2", b"KL107"]

        csr = csets.to_csr()
        assert csr.shape == (3, 3) and ColorSets.from_csr(csr, names=csets.names) == csets
        assert ColorSet([2, 0, 2]).colors.tolist() == [0, 2]

        cids2, csets2 = ColorSets.from_lists([[2, 0], [1], [0, 2], []], names=[b"KL1", b"KL2", b"KL107"])
        assert cids2.tolist() == [0, 1, 0, 2] and csets2 == csets
        assert csets.with_names([b"A", b"B", b"C"]).names.tolist() == [b"A", b"B", b"C"]

    def test_gfa_assemblies_and_genomes_color_propagation(self) -> None:
        gfa = (
            b"H\tVN:Z:1.0\n"
            b"S\tu0\t" + b"A" * 200 + b"\tCL:Z:0,2\n"
            b"S\tu1\t" + b"G" * 200 + b"\tCL:Z:1\n"
            b"S\tu2\t" + b"C" * 200 + b"\tCL:Z:0,2\n"
            b"L\tu0\t+\tu1\t+\t20M\n"
        )
        asm = GfaReader.parse_bytes(gfa)
        assert asm.is_colored and asm.num_colors == 3 and asm.color_ids.tolist() == [0, 1, 0]
        assert (
            asm.color_counts().tolist() == [2, 1, 2]
            and asm.color_matrix().shape == (3, 3)
            and len(asm.item_colors) == 3
        )

        gfa_rt = GfaReader.parse_bytes(GfaWriter.to_bytes(asm))
        assert gfa_rt.is_colored and gfa_rt.color_counts().tolist() == [2, 1, 2]
        assert gfa_rt.color_matrix().to_dense().tolist() == asm.color_matrix().to_dense().tolist()

        feats = Features.from_list(
            [
                Feature(FeatureKey.CDS, Interval(20, 160, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"wza"})),
                Feature(FeatureKey.CDS, Interval(30, 170, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"wzy"})),
                Feature(FeatureKey.CDS, Interval(10, 150, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"rmlA"})),
            ]
        )
        genomes = asm.to_genomes(feats, [0, 1, 2])
        assert genomes.is_colored and genomes.num_colors == 3 and genomes[0].color_ids.tolist() == [0, 1, 0]
        assert genomes.color_counts().tolist() == [2, 1, 2]

        sub = genomes.subgraph([0, 2])
        assert sub.is_colored and sub.color_counts().tolist() == [2, 0, 2]
        assert Genomes.concat([genomes, genomes]).color_counts().tolist() == [4, 2, 4]
        assert genomes.with_ids([10, 20, 30]).color_sets == genomes.color_sets


class TestSerializationAndArrowRoundTrips:
    r"""Verify `.bacz`, `BatchStore` (compressed + `mmap`), and Arrow round-trips for colored containers."""

    def test_bacz_store_and_arrow_roundtrips(self, tmp_path: Path) -> None:
        loci = Seqs.random(Alphabet.DNA, n_seqs=3, length=350, rng=17)
        seeder = MinimizerSeeder(k=13, w=5, canonical=True)
        cseeds = (seeder | SeedColorer(names=loci.ids))(loci)
        csketches = (FracMinHashSketcher(k=13, scaled=2) | SketchColorer(names=loci.ids))(loci)

        cids, csets = ColorSets.intern_pairs([0, 0, 1], [0, 1, 1], n_items=2, names=[b"pK12_1", b"pK12_2"])
        asm = Assemblies.from_parts(loci[:2], color_ids=cids, color_sets=csets)
        feats = Features.from_list(
            [
                Feature(FeatureKey.CDS, Interval(10, 150, Strand.FORWARD)),
                Feature(FeatureKey.CDS, Interval(20, 160, Strand.FORWARD)),
            ]
        )
        gen = asm.to_genomes(feats, [0, 1])
        ec = EquivalenceClass([0, 2], count=5.0, num_colors=3).to_batch()

        # Arrow round-trips (once, independent of compression flag)
        assert ColorSets.from_arrow(cseeds.color_sets) == cseeds.color_sets
        assert ColoredSeeds.from_arrow(cseeds) == cseeds
        assert ColoredSketches.from_arrow(csketches) == csketches
        assert Assemblies.from_arrow(asm) == asm
        assert Genomes.from_arrow(gen) == gen
        assert EquivalenceClasses.from_arrow(ec) == ec

        u_h_orig, u_c_orig = cseeds.color_lookup()
        for compress in (True, False):
            assert ColorSets.from_bytes(cseeds.color_sets.to_bytes(compress=compress)) == cseeds.color_sets
            cseeds_rt = ColoredSeeds.from_bytes(cseeds.to_bytes(compress=compress))
            assert cseeds_rt == cseeds and cseeds_rt._color_lookup_cache is None
            u_h_rt, u_c_rt = cseeds_rt.color_lookup()
            assert np.array_equal(u_h_rt, u_h_orig) and np.array_equal(u_c_rt, u_c_orig)
            assert EquivalenceClasses.from_bytes(ec.to_bytes(compress=compress)) == ec

            store_path = tmp_path / f"cseeds_{int(compress)}.bacz"
            with BaczWriter(store_path, ColoredSeeds, row_group_size=2, compress=compress) as w:
                w.write(cseeds)
            with BatchStore.open(store_path, ColoredSeeds) as store:
                assert len(store) == 3 and store[:] == cseeds and store[:].color_names.tolist() == loci.ids.tolist()

            gen_path = tmp_path / f"gen_{int(compress)}.bacz"
            with BaczWriter(gen_path, Genomes, row_group_size=1, compress=compress) as gw:
                gw.write(gen)
            with BatchStore.open(gen_path, Genomes) as gs:
                assert gs[:] == gen


class TestPseudoalignAndMosaicDeconvolution:
    r"""Verify `Pseudoaligner`, paired `pair_mode`, streaming `EquivalenceClasses.merge`, and BIC mosaic pruning."""

    def test_pseudoaligner_streaming_and_bic_mosaic_pruning(self) -> None:
        # 4 synthetic loci: KL1 (rmlA+wzy1+u1), KL2 (rmlA+wzy2+u2), KL_mosaic (rmlA+wzy1+wzy2+um), KL3 (decoy)
        blocks = Seqs.random(Alphabet.DNA, n_seqs=7, length=900, rng=42)
        rmla = blocks[0].seq.tobytes()
        wzy1, uniq1 = blocks[1].seq.tobytes(), blocks[2].seq.tobytes()
        wzy2, uniq2 = blocks[3].seq.tobytes(), blocks[4].seq.tobytes()
        uniq_m, kl3 = blocks[5].seq.tobytes(), (blocks[6].seq.tobytes() * 3)

        loci = Seqs.from_parts(
            [b"KL1", b"KL2", b"KL_mosaic", b"KL3"],
            [rmla + wzy1 + uniq1, rmla + wzy2 + uniq2, rmla + wzy1 + wzy2 + uniq_m, kl3],
        )
        seeder = MinimizerSeeder(k=15, w=5, canonical=True)
        target_index = (seeder | SeedColorer(names=loci.ids))(loci)
        assert isinstance(target_index, Seeds)
        assert target_index.is_colored and target_index.num_colors == 4

        anchors = AnchorFinder(k=15)(seeder(loci[:1]), target_index)
        assert len(anchors) > 0 and 0 in set(anchors.target_indices.tolist())

        # Mixed sample: 60% KL1 + 40% KL2, 0% KL_mosaic, 0% KL3 (with 1% sequencing errors & RC)
        reads = _sample_reads(loci, [360, 240, 0, 0], read_len=150, seed=77, err_rate=0.01)
        pipeline = seeder | Pseudoaligner(min_fraction=0.8, min_hits=2).bind_targets(target_index)

        ecs_full = pipeline(reads)
        ecs_stream = EquivalenceClasses.merge(pipeline.stream(iter([reads[:200], reads[200:450], reads[450:]])))
        assert ecs_stream.n_queries == ecs_full.n_queries == len(reads) and ecs_stream.n_mapped == ecs_full.n_mapped
        assert ecs_stream.mapping_rate > 0.90 and np.isclose(ecs_stream.total_counts, ecs_full.total_counts)
        assert np.allclose(
            ecs_stream.deconvolve(bic_prune=True).proportions, ecs_full.deconvolve(bic_prune=True).proportions
        )

        # BIC backward pruning eliminates phantom KL_mosaic and decoy KL3
        res = ecs_full.deconvolve(bic_prune=True)
        assert isinstance(res, DeconvolutionResult) and res.n_active == 2
        assert res.proportions[2] == 0.0 and res.proportions[3] == 0.0
        assert np.allclose(res.proportions[:2], [0.6, 0.4], atol=0.07)
        assert res.unique_counts[0] > 0.0 and res.unique_counts[1] > 0.0
        assert res.exclusive_counts[0] > 0.0 and res.exclusive_counts[1] > 0.0
        assert res.exclusive_counts[2] == 0.0 and res.log_likelihood < 0.0

        # Adding reads hitting KL_mosaic's unique segment protects it from BIC pruning
        reads_with_mosaic = Seqs.concat(
            [reads, _sample_reads(Seqs.from_parts([b"m"], [uniq_m]), [60], read_len=150, seed=88, err_rate=0.01)]
        )
        res_m = pipeline(reads_with_mosaic).deconvolve(bic_prune=True)
        assert res_m.n_active == 3 and res_m.exclusive_counts[2] > 0.0 and res_m.proportions[2] > 0.03

    def test_paired_pseudoaligner_modes_and_chunked_records(self) -> None:
        parts = Seqs.random(Alphabet.DNA, n_seqs=5, length=400, rng=77)
        rmla, wzy1, wzy2, wzy3, flank_bg = (
            bytes(parts[0].seq),
            bytes(parts[1].seq)[:300],
            bytes(parts[2].seq)[:300],
            bytes(parts[3].seq)[:300],
            bytes(parts[4].seq),
        )
        loci = Seqs.from_parts([b"KL1", b"KL2", b"KL107"], [rmla + wzy1, rmla + wzy2, rmla + wzy3])
        seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=15, w=3, canonical=True)
        index = SeedColorer(names=loci.ids)(seeder(loci))

        # Pair A: conserved R1 + diagnostic R2; Pair B: boundary (R1 hit, R2 off-locus); Pair C: discordant chimera
        r1_seqs = [rmla[20:280], wzy2[40:160], wzy1[40:160]]
        r2_seqs = [wzy1[40:75], flank_bg[20:140], wzy2[40:160]]
        r1_b = Reads.from_parts([b"A/1", b"B/1", b"C/1"], r1_seqs, [b"I" * len(s) for s in r1_seqs], phred_offset=33)
        r2_b = Reads.from_parts([b"A/2", b"B/2", b"C/2"], r2_seqs, [b"I" * len(s) for s in r2_seqs], phred_offset=33)
        pe = Reads.from_paired(r1_b, r2_b, chemistry=ReadChemistry.ILLUMINA)
        q_seeds = seeder(pe)
        assert len(q_seeds._read_infos) == len(pe)

        ecs_inter = Pseudoaligner(min_fraction=0.8, pair_mode="intersect")(q_seeds, index)
        assert ecs_inter.n_queries == 3 and ecs_inter.n_mapped == 2
        rows_inter = {tuple(ecs_inter[i].colors.tolist()): float(ecs_inter[i].count) for i in range(len(ecs_inter))}
        assert rows_inter == {(0,): 1.0, (1,): 1.0}

        ecs_pool_a = Pseudoaligner(min_fraction=0.8, pair_mode="pool")(q_seeds[:2], index)
        assert ecs_pool_a.n_queries == 1 and ecs_pool_a.n_mapped == 1 and ecs_pool_a[0].colors.tolist() == [0, 1, 2]
        assert Pseudoaligner(min_fraction=0.8, pair_mode="independent")(q_seeds, index).n_queries == 6

        # >64-record chunk-straddling paired pseudoalignment (200 templates = 400 reads)
        sq1 = [rmla[10:150]] * 100 + [flank_bg[:120]] * 100
        sq2 = [wzy1[20:160]] * 70 + [wzy2[20:160]] * 30 + [flank_bg[120:240]] * 100
        pe_all = Reads.from_paired(
            Reads.from_parts(
                [f"r{i}/1".encode() for i in range(200)], sq1, [b"I" * len(s) for s in sq1], phred_offset=33
            ),
            Reads.from_parts(
                [f"r{i}/2".encode() for i in range(200)], sq2, [b"I" * len(s) for s in sq2], phred_offset=33
            ),
        )
        ecs_chunked = Pseudoaligner(min_fraction=0.8, pair_mode="intersect")(seeder(pe_all), index)
        assert ecs_chunked.n_queries == 200 and ecs_chunked.n_mapped == 100
        assert np.allclose(ecs_chunked.deconvolve(bic_prune=True).proportions, [0.7, 0.3, 0.0], atol=0.02)

    def test_colored_sketches_strict_mode_and_empty_inputs(self) -> None:
        loci = Seqs.random(Alphabet.DNA, n_seqs=3, length=1200, rng=91)
        sk_tool = FracMinHashSketcher(k=15, scaled=2)
        csk = (sk_tool | SketchColorer(names=loci.ids))(loci)
        assert isinstance(csk, Sketches) and csk.is_colored and csk.num_colors == 3
        assert csk.color_counts().sum() == csk.total_elements

        q_sk = sk_tool(Seqs.from_parts([b"q0", b"q1"], [loci[0].seq.tobytes()[:600], loci[2].seq.tobytes()[:600]]))
        ecs_sk = csk.pseudoalign(q_sk, min_fraction=0.5, min_hits=2)
        assert ecs_sk.n_queries == 2 and ecs_sk.n_mapped == 2 and ecs_sk.deconvolve(bic_prune=True).n_active == 2

        seeder = MinimizerSeeder(k=15, w=5, canonical=True)
        cs = SeedColorer(names=loci.ids)(seeder(loci))
        strict_ecs = Pseudoaligner(min_fraction=1.0, min_hits=1, max_targets_per_seed=2)(seeder(loci[:1]), cs)
        assert strict_ecs.n_mapped == 1 and strict_ecs[0].colors.tolist() == [0]

        empty_ec = Pseudoaligner()(Seeds.empty(), cs)
        assert len(empty_ec) == 0 and empty_ec.n_queries == 0 and empty_ec.mapping_rate == 0.0
        empty_res = DirichletModel.from_reference(CSRMatrix.empty(0, 3)).deconvolve(
            np.empty(0, dtype=np.float64), bic_prune=True
        )
        assert empty_res.n_active == 0 and empty_res.iters == 0 and empty_res.log_likelihood == 0.0
