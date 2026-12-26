r"""Tests for seeded hashing, abundance/quality/run-grouped sketching, resampling, and Mashtree clade support."""

from pathlib import Path

import numpy as np
import pytest

from baclib.hashing import SplitMix64
from baclib.interval import Intervals, Strand
from baclib.io.newick import NewickWriter
from baclib.math.resampling import Bootstrap, Jackknife
from baclib.phylo.inference import NeighborJoining, PhyloSupport, RobinsonFoulds, SupportAnnotator
from baclib.phylo.models import PhyloNode, PhyloTrees
from baclib.pipeline import Pipeline
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import AAHash, NtHash2
from baclib.seq.kmers.sketches import ColoredSketches, FracMinHashSketcher, MinHashSketcher, SketchDistancer
from baclib.seq.models import Seqs
from baclib.seq.reads import Reads


def _mutate_bytes(seq: bytes, rate: float, rng: np.random.Generator) -> bytes:
    arr = np.frombuffer(seq, dtype=np.uint8).copy()
    mask = rng.random(len(arr)) < rate
    alt = np.array([ord("A"), ord("C"), ord("G"), ord("T")], dtype=np.uint8)
    idx = np.flatnonzero(mask)
    for pos in idx:
        choices = alt[alt != arr[pos]]
        arr[pos] = choices[int(rng.integers(0, 3))]
    return arr.tobytes()


def _make_quartet_cohort() -> tuple[Seqs, Reads]:
    a1 = Seqs.random(Alphabet.DNA, n_seqs=1, length=6000, rng=101)[0].seq.tobytes()
    b1 = Seqs.random(Alphabet.DNA, n_seqs=1, length=6000, rng=202)[0].seq.tobytes()
    rng = np.random.default_rng(7)
    a2 = _mutate_bytes(a1, 0.015, rng)
    b2 = _mutate_bytes(b1, 0.015, rng)
    refs = Seqs.from_parts([b"A1", b"A2", b"B1", b"B2"], [a1, a2, b1, b2])

    alt = np.array([ord("A"), ord("C"), ord("G"), ord("T")], dtype=np.uint8)
    run_batches: list[Reads] = []
    read_len = 150
    n_reads = 600  # 15x depth across 6000 bp
    for name, genome in zip([b"A1", b"A2", b"B1", b"B2"], [a1, a2, b1, b2], strict=True):
        g_arr = np.frombuffer(genome, dtype=np.uint8)
        starts = rng.integers(0, len(g_arr) - read_len, size=n_reads)
        r_ids: list[bytes] = []
        r_seqs: list[bytes] = []
        r_quals: list[bytes] = []
        for idx, st in enumerate(starts):
            frag = g_arr[int(st) : int(st) + read_len].copy()
            q = np.full(read_len, 35, dtype=np.uint8)
            err = rng.random(read_len) < 0.02
            for ep in np.flatnonzero(err):
                frag[ep] = alt[alt != frag[ep]][int(rng.integers(0, 3))]
                if rng.random() < 0.5:
                    q[ep] = 5
            r_ids.append(f"{name.decode()}_r{idx}".encode("ascii"))
            r_seqs.append(frag.tobytes())
            r_quals.append(q.tobytes())
        run_batches.append(Reads.from_parts(r_ids, r_seqs, r_quals, run_name=name))
    return refs, Reads.concat(run_batches)


class TestSeededHashingAndAbundanceSketching:
    def test_seeded_rolling_hashers_and_sketchers(self) -> None:
        h7 = NtHash2(seed=7)
        h9 = NtHash2(seed=9)
        assert not np.array_equal(h7.seed_lut, NtHash2.DNA.seed_lut)
        assert not np.array_equal(h7.seed_lut, h9.seed_lut)
        assert h7.comp_seed_lut[ord("A")] == h7.seed_lut[ord("T")]
        assert h7.seed_lut[ord("N")] == 0

        aa2 = AAHash(level=2, seed=13)
        assert aa2.seed_lut[ord("D")] == aa2.seed_lut[ord("E")] != 0
        assert aa2.seed_lut[ord("K")] == aa2.seed_lut[ord("R")] != 0
        assert aa2.seed_lut[ord("D")] != AAHash.LEVEL2.seed_lut[ord("D")]
        assert aa2.seed_lut[ord("X")] == 0

        seqs = Seqs.random(Alphabet.DNA, n_seqs=2, length=2000, rng=3)
        for hasher in (SplitMix64, NtHash2, NtHash2.DNA):
            s0 = MinHashSketcher(hasher=hasher, k=15, num_hashes=100, seed=0)(seqs)
            s1 = MinHashSketcher(hasher=hasher, k=15, num_hashes=100, seed=11)(seqs)
            s1_dup = MinHashSketcher(hasher=hasher, k=15, num_hashes=100, seed=11)(seqs)
            s2 = MinHashSketcher(hasher=hasher, k=15, num_hashes=100, seed=29)(seqs)
            assert s1 == s1_dup
            assert not np.array_equal(s0[0].hashes, s1[0].hashes)
            assert not np.array_equal(s1[0].hashes, s2[0].hashes)

        f0 = FracMinHashSketcher(k=15, scaled=10, seed=0)(seqs)
        f1 = FracMinHashSketcher(k=15, scaled=10, seed=17)(seqs)
        assert not np.array_equal(f0.hashes, f1.hashes)

    def test_abundance_valley_quality_and_grouped_reads(self) -> None:
        refs, cohort = _make_quartet_cohort()
        assert len(cohort.run_names) == 4

        raw_sk = MinHashSketcher(k=15, num_hashes=400, min_count=1, group_by="run")(cohort)
        fixed_sk = MinHashSketcher(k=15, num_hashes=400, min_count=4, group_by="run")(cohort)
        auto_sk = MinHashSketcher(k=15, num_hashes=400, min_count="auto", group_by="run")(cohort)
        qual_sk = FracMinHashSketcher(k=15, scaled=10, min_count="auto", min_base_qual=20, group_by="run")(cohort)

        d_raw = raw_sk.mash_distance(k=15)
        d_fixed = fixed_sk.mash_distance(k=15)
        d_auto = auto_sk.mash_distance(k=15)
        d_qual = qual_sk.mash_distance(k=15)

        assert len(auto_sk) == 4 and len(qual_sk) == 4
        assert d_raw[0, 1] > d_auto[0, 1] + 0.01
        assert d_fixed[0, 1] < 0.03 and d_auto[0, 1] < 0.03 and d_qual[0, 1] < 0.03
        assert d_auto[2, 3] < 0.03 and d_auto[0, 2] > 0.15

        # Direct Phred quality mask drops low-Q bases
        q_reads = Reads.from_parts(
            [b"r0"],
            [b"ACGTACGTACGTACGTACGT"],
            [bytes([35] * 10 + [5] + [35] * 9)],
        )
        assert len(MinHashSketcher(k=11, num_hashes=20, min_base_qual=0)(q_reads)[0]) > 0
        assert len(MinHashSketcher(k=11, num_hashes=20, min_base_qual=20)(q_reads)[0]) == 0

        # 1x assembly with a 7-copy repeat operon must fall back safely to min_count=1
        repeat = Seqs.random(Alphabet.DNA, n_seqs=1, length=200, rng=9)[0].seq.tobytes()
        asm_seq = refs[0].seq.tobytes() + (repeat * 7)
        asm = Seqs.from_parts([b"asm"], [asm_seq])
        sk_1x = MinHashSketcher(k=15, num_hashes=200, min_count=1)(asm)
        sk_auto = MinHashSketcher(k=15, num_hashes=200, min_count="auto")(asm)
        assert sk_auto == sk_1x

        # Streamability and validation guards
        assert MinHashSketcher(group_by="record").is_streamable
        assert not MinHashSketcher(group_by="run").is_streamable
        assert not MinHashSketcher(group_by="batch").is_streamable
        with pytest.raises(TypeError, match="Reads"):
            MinHashSketcher(group_by="run")(refs)
        with pytest.raises(ValueError, match="min_count"):
            MinHashSketcher(min_count=0)
        with pytest.raises(ValueError, match="min_base_qual"):
            MinHashSketcher(min_base_qual=94)


class TestResamplingAndMashtreeSupport:
    def test_bootstrap_and_jackknife_all_axes(self) -> None:
        iv = Intervals(
            starts=np.arange(0, 1000, 100, dtype=np.int32),
            ends=np.arange(50, 1050, 100, dtype=np.int32),
            strands=np.full(10, Strand.FORWARD, dtype=np.int8),
        )
        jk_rec = Jackknife(axis="records", drop=3, seed=5)(iv)
        assert len(jk_rec) == 7 and bool((jk_rec.starts[:-1] < jk_rec.starts[1:]).all())
        bt_rec = Bootstrap(axis="records", fraction=1.0, seed=5)(iv)
        assert len(bt_rec) == 10 and bt_rec == Bootstrap(axis="records", fraction=1.0, seed=5)(iv)

        seqs = Seqs.random(Alphabet.DNA, n_seqs=3, length=1500, rng=11)
        sk = MinHashSketcher(k=15, num_hashes=100)(seqs)
        csk = ColoredSketches.from_sketches(sk, names=seqs.ids)

        jk_sk = Jackknife(axis="elements", fraction=0.5, seed=13)(csk)
        assert isinstance(jk_sk, ColoredSketches) and jk_sk.lengths.tolist() == [50, 50, 50]
        for i in range(3):
            assert bool((jk_sk[i].hashes[:-1] < jk_sk[i].hashes[1:]).all())
            assert len(jk_sk[i].color_ids) == 50

        bt_sk = Bootstrap(axis="elements", fraction=1.0, seed=13)(sk)
        for i in range(3):
            assert 40 <= len(bt_sk[i]) <= 100
            assert bool((bt_sk[i].hashes[:-1] < bt_sk[i].hashes[1:]).all())

        # Synchronized MSA columns on RaggedBatch Seqs and 2D Padded
        msa = Seqs.from_parts([b"s0", b"s1"], [b"AAAAACCCCC", b"AAAAAGGGGG"])
        bt_col = Bootstrap(axis="columns", seed=17)(msa)
        assert bt_col.lengths.tolist() == [10, 10]
        s0_b, s1_b = bt_col[0].seq, bt_col[1].seq
        # Column j came from either first half (A==A) or second half (C!=G)
        assert bool(np.all(((s0_b == ord("A")) & (s1_b == ord("A"))) | ((s0_b == ord("C")) & (s1_b == ord("G")))))
        jk_pad = Jackknife(axis="columns", fraction=0.5, seed=17)(msa.pad())
        assert jk_pad.width == 5 and jk_pad.lengths.tolist() == [5, 5]

        with pytest.raises(ValueError, match="equal length"):
            Bootstrap(axis="columns")(Seqs.from_parts([b"a", b"b"], [b"ACGT", b"ACG"]))
        with pytest.raises(ValueError, match="estimator"):
            Bootstrap(axis="seeds")(seqs)
        with pytest.raises(ValueError, match="seed"):
            Bootstrap(estimator=SketchDistancer(), axis="seeds", n_replicates=2)(sk)

    def test_mashtree_jackknife_bootstrap_support_and_partial_taxa(self, tmp_path: Path) -> None:
        _, cohort = _make_quartet_cohort()
        jk_pipe = MinHashSketcher(
            k=15, num_hashes=400, min_count="auto", min_base_qual=20, group_by="run"
        ) | PhyloSupport(
            estimator=SketchDistancer(k=15) | NeighborJoining(),
            resampler=Jackknife(axis="elements", fraction=0.5, n_replicates=20, seed=7),
        )
        jk_tree = jk_pipe(cohort)
        assert len(jk_tree) == 1
        annotated_vals = jk_tree.supports[jk_tree.supports < PhyloNode.UNANNOTATED_SUPPORT]
        assert len(annotated_vals) >= 1 and int(annotated_vals.max()) == 100
        assert bool(np.all(jk_tree.supports[jk_tree.is_leaf] == PhyloNode.UNANNOTATED_SUPPORT))

        nwk = NewickWriter.to_bytes(jk_tree, taxa=cohort.run_names)
        for name in (b"A1", b"A2", b"B1", b"B2", b"100"):
            assert name in nwk

        # .bacz pipeline round-trip
        p_path = tmp_path / "mashtree.bacz"
        jk_pipe.save(p_path)
        restored = Pipeline.load(p_path)
        assert restored == jk_pipe and restored(cohort) == jk_tree

        # Multi-seed Mashtree bootstrap pipeline
        boot_pipe = PhyloSupport(
            estimator=MinHashSketcher(k=15, num_hashes=400, min_count="auto", group_by="run")
            | SketchDistancer(k=15)
            | NeighborJoining(),
            resampler=Bootstrap(axis="seeds", n_replicates=10, seed=11),
        )
        boot_tree = boot_pipe(cohort)
        assert len(boot_tree) == 1
        assert RobinsonFoulds(unrooted=True).pair_distance(jk_tree[0], boot_tree[0]) == 0.0
        assert int(boot_tree.supports[boot_tree.supports < PhyloNode.UNANNOTATED_SUPPORT].max()) == 100

        # Rooted vs unrooted SupportAnnotator + partial-taxon gene-tree concordance
        t_ref = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 2, 3, 4])
        t_reroot = t_ref.root_at_outgroup(3)
        t_alt = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 3, 2, 4])
        reps = PhyloTrees.concat([t_reroot, t_reroot, t_alt])
        unr = SupportAnnotator(unrooted=True).bind_targets(reps)(t_ref)
        rtd = SupportAnnotator(unrooted=False)(t_ref, reps)
        assert unr.supports[1:3].tolist() == [67, 67]
        assert int(rtd.supports[1:3].min()) < 67

        # 5-taxon reference annotated against 4-taxon partial-leaf gene trees
        t5 = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2, 6, 6], taxon_ids=[0, 0, 0, 1, 2, 3, 0, 4, 5])
        gene_a = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 2, 3, 4])
        gene_b = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 3, 4, 5])
        partial = SupportAnnotator(unrooted=True)(t5, PhyloTrees.concat([gene_a, gene_b]))
        # Clade {1,2} appears in gene_a (1/1=100); clade {4,5} appears in gene_b (1/1=100)
        assert int(partial.supports[1]) == 100 and int(partial.supports[6]) == 100
