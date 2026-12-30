from dataclasses import field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from baclib.graph.walks import SafeWalker
from baclib.interval import Interval, Strand
from baclib.io.gfa import GfaReader, GfaWriter
from baclib.io.store import BatchStore
from baclib.math.clustering import Clusters
from baclib.seq.align.cigar import Cigars
from baclib.seq.alphabet import Alphabet
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.assembly import Assemblies, ContigNode, SeederAssembler, WalkSpeller
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder, RandstrobeSeeder, SyncmerSeeder
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.reads.models import Reads
from baclib.seq.variants import Polisher
from baclib.types import Types


class _TaggedAssemblies(Assemblies):
    tags: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)


def _jitter_homopolymers(seq: bytes, rng: np.random.Generator, rate: float = 0.2) -> bytes:
    out = bytearray()
    i, n = 0, len(seq)
    while i < n:
        b = seq[i]
        j = i + 1
        while j < n and seq[j] == b:
            j += 1
        run = j - i
        if run >= 3 and rng.random() < rate:
            run = max(2, run + int(rng.choice([-1, 1])))
        out.extend(bytes([b]) * run)
        i = j
    return bytes(out)


def _alternate_rc(frags: list[bytes], prefix: str) -> Seqs:
    raw = Seqs.from_parts([f"{prefix}{i}".encode() for i in range(len(frags))], frags)
    return Seqs.concat([raw[::2], raw[1::2].reverse_complement()])


def test_assemblies_names_keyed_gfa_walks_subgraphs_and_subclass(tmp_path: Path) -> None:
    s_a, s_b = b"ATG" + b"GCTAGC" * 20 + b"TAA", b"ATG" + b"CGTACG" * 20 + b"TGA"
    seqs = Seqs.from_parts([b"p1", b"p2"], [s_a, s_b])
    asm = Assemblies.from_seqs(seqs, circular=[True, False], per_record=True)
    assert asm.names.tolist() == [b"p1", b"p2"] and asm[0].name == b"p1" and b"p2" in asm
    assert asm[b"p2"].contig_lengths.tolist() == [len(s_b)]

    dropped = asm.drop(b"p1")
    assert len(dropped) == 1 and dropped[0].name == b"p2"
    upserted = dropped.upsert(Assemblies.from_seqs(Seqs.from_parts([b"p3"], [s_a]), per_record=True))
    assert upserted.names.tolist() == [b"p2", b"p3"]

    ann = AnnotatedSeqs.from_parts(seqs, circular=[True, False])
    assert Assemblies.from_annotated(ann, per_record=True).names.tolist() == [b"p1", b"p2"]

    feats = Features.from_list(
        [
            Feature(FeatureKey.CDS, Interval(0, len(s_a), Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"repA"})),
            Feature(FeatureKey.CDS, Interval(0, len(s_b), Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"mobA"})),
        ]
    )
    named_asm = Assemblies.from_seqs(seqs, per_record=True, names=[b"custom_p1", b""])
    assert named_asm.to_genomes(feats, contig_indices=[0, 1]).names.tolist() == [b"custom_p1", b"p2"]

    raw_named = GfaWriter.to_bytes(named_asm, version=b"1.1")
    assert b"NM:Z:custom_p1" in raw_named and GfaReader.parse_bytes(raw_named).names.tolist() == [b"custom_p1", b""]
    raw_unnamed = GfaWriter.to_bytes(Assemblies.from_seqs(Seqs.from_parts([b"u1"], [b"ACGTACGT"])), version=b"1.1")
    assert raw_unnamed.startswith(b"H\tVN:Z:1.1\n")

    ctgs = Seqs.from_parts([b"c0", b"c1", b"c2", b"c3"], [b"A" * 60, b"C" * 60, b"G" * 60, b"T" * 60])
    srcs, tgts = np.array([0, 2, 2], dtype=np.int32), np.array([1, 3, 2], dtype=np.int32)
    cigs = Cigars.from_exact_matches(np.array([10, 10, 0], dtype=np.int32))
    comp_asm = Assemblies.from_parts(ctgs, sources=srcs, targets=tgts, cigars=cigs, names=b"mix")

    walked = comp_asm.with_walks()
    assert len(walked.paths) >= 2 and walked.path_offsets.tolist() == [0, len(walked.paths)]
    assert len(walked[0].paths) == len(walked.paths)

    split = comp_asm.subgraphs()
    assert len(split) == 2 and split.names.tolist() == [b"mix", b"mix"]
    assert split[0].n_nodes == 2 and split[1].n_nodes == 2
    assert split[1].node_types[0] & int(ContigNode.IS_CYCLE.mask) != 0

    renamed = comp_asm.subgraphs([[0, 1], [1, 2]], names=[b"sub_a", b"sub_b"])
    assert renamed.names.tolist() == [b"sub_a", b"sub_b"] and renamed[0].nnz == 2 and renamed[1].nnz == 2
    assert comp_asm.subgraphs([[1, 2]], drop_self_loops=True)[0].nnz == 0
    by_cl = comp_asm.subgraphs(Clusters.from_labels([0, 0, 1, 1]), names=[b"c_a", b"c_b"])
    assert by_cl.names.tolist() == [b"c_a", b"c_b"] and by_cl.node_lengths.tolist() == [2, 2]

    tagged = _TaggedAssemblies.from_parts(ctgs, sources=srcs, targets=tgts, cigars=cigs, names=b"g0").replace(
        tags=np.array([b"KL1"], dtype="S")
    )
    cat = _TaggedAssemblies.concat(
        [tagged, tagged.replace(names=np.array([b"g1"], dtype="S"), tags=np.array([b"KL2"], dtype="S"))]
    )
    assert cat.names.tolist() == [b"g0", b"g1"] and cat.tags.tolist() == [b"KL1", b"KL2"]
    assert cat[1:2].tags.tolist() == [b"KL2"] and cat[[1, 0]].tags.tolist() == [b"KL2", b"KL1"]
    assert cat.filter_edges(np.zeros(cat.total_nnz, dtype=np.bool_)).tags.tolist() == [b"KL1", b"KL2"]
    assert cat.subgraph([0, 1, 4, 5]).tags.tolist() == [b"KL1", b"KL2"]
    assert cat.subgraphs().tags.tolist() == [b"KL1", b"KL1", b"KL2", b"KL2"]

    bacz = tmp_path / "tagged.bacz"
    with BatchStore.from_batch(bacz, cat):
        pass
    with BatchStore.open(bacz, _TaggedAssemblies) as st:
        rt_cat = st.to_batch()
    assert rt_cat.names.tolist() == [b"g0", b"g1"] and rt_cat.tags.tolist() == [b"KL1", b"KL2"]


def test_seeder_assembler_hpc_consensus_and_validation() -> None:
    with pytest.raises(ValueError, match="odd k"):
        SeederAssembler(k=6, canonical=True)
    with pytest.raises(ValueError, match="odd seeder.k"):
        SeederAssembler(k=5, seeder=SyncmerSeeder(k=14, s=5, canonical=True))
    with pytest.raises(TypeError, match="SyncmerSeeder or MinimizerSeeder"):
        SeederAssembler(k=5, seeder=RandstrobeSeeder(k=15, s=5))
    aligned = SeederAssembler(
        k=5, seeder=SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=15, s=5, canonical=False)
    )
    assert isinstance(aligned.seeder, SyncmerSeeder) and aligned.seeder.canonical is True

    rng = np.random.default_rng(123)
    chunks = Seqs.random(Alphabet.DNA, n_seqs=16, length=240, seed=123)
    hps = (b"AAAAA", b"TTTTTT", b"GGGG", b"CCCCC", b"AAAAAAA")
    truth = b"".join(bytes(chunks[i].seq) + hps[i % len(hps)] for i in range(len(chunks)))
    rc_truth = bytes(Seqs.from_parts([b"t"], [truth]).reverse_complement()[0].seq)

    read_seqs = [_jitter_homopolymers(truth if r % 2 == 0 else rc_truth, rng, rate=0.20) for r in range(24)]
    reads = Seqs.from_parts([f"r{i}".encode() for i in range(len(read_seqs))], read_seqs)

    asm = SeederAssembler(k=5, min_count=3)(reads)
    assert asm.total_nodes == 1
    u_seq = bytes(asm.contigs[0].seq)
    assert len(u_seq) >= len(truth) - 60 and (u_seq in truth or u_seq in rc_truth)


def test_seeder_assembler_circular_plasmid_recovery() -> None:
    rng = np.random.default_rng(77)
    plasmid_batch = Seqs.random(Alphabet.DNA, n_seqs=1, length=5000, seed=77)
    plasmid = bytes(plasmid_batch[0].seq)
    rc_plasmid = bytes(plasmid_batch.reverse_complement()[0].seq)
    doubled, rc_doubled = plasmid + plasmid, rc_plasmid + rc_plasmid

    frags = [doubled[int(p) : int(p) + 2500] for p in rng.integers(0, len(plasmid), size=40)]
    reads = _alternate_rc(frags, "p")

    asm = SeederAssembler(k=5, min_count=2)(reads)
    assert asm.total_nodes == 1 and asm.is_circular_nodes.tolist() == [True]

    tigs = (SeederAssembler(k=5, min_count=2) | WalkSpeller(walker=SafeWalker()))(reads)
    assert len(tigs) == 1
    spelled = bytes(tigs[0].seq)
    assert len(spelled) == len(plasmid) and (spelled in doubled or spelled in rc_doubled)


def test_seeder_assembler_coloring_tips_minimizer_and_polisher() -> None:
    flank_l, flank_r = (bytes(s.seq) for s in Seqs.random(Alphabet.DNA, n_seqs=2, length=900, seed=3))
    mid_1, mid_2 = (bytes(s.seq) for s in Seqs.random(Alphabet.DNA, n_seqs=2, length=600, seed=5))
    err_tail = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=400, seed=8)[0].seq)

    a1, a2 = flank_l + mid_1 + flank_r, flank_l + mid_2 + flank_r
    alleles = Seqs.from_parts([b"KL1", b"KL2"], [a1, a2])
    colored = SeederAssembler(k=5, min_count=1, color_by="record")(alleles)
    assert colored.is_colored and colored.color_names.tolist() == [b"KL1", b"KL2"] and colored.total_nodes == 4

    r1 = Reads.from_seqs(Seqs.from_parts([b"r1a", b"r1b"], [a1, a1]), run_name=b"run_A")
    r2 = Reads.from_seqs(Seqs.from_parts([b"r2a", b"r2b"], [a2, a2]), run_name=b"run_B")
    run_asm = SeederAssembler(k=5, min_count=2, color_by="run")(Reads.concat([r1, r2]))
    assert run_asm.is_colored and run_asm.color_names.tolist() == [b"run_A", b"run_B"] and run_asm.total_nodes == 4

    tip_reads = Seqs.from_parts(
        [b"t0", b"t1", b"t2", b"t3", b"err0", b"err1"],
        [a1, a1, a1, a1, flank_l + err_tail, flank_l + err_tail],
    )
    assert SeederAssembler(k=5, min_count=2, max_tip_len=0)(tip_reads).total_nodes > 1
    assert SeederAssembler(k=5, min_count=2, max_tip_len=1000)(tip_reads).total_nodes == 1

    min_sd = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=15, w=5, canonical=True)
    min_asm = SeederAssembler(k=5, seeder=min_sd, homopolymer_compress=False, min_count=2)(
        Seqs.from_parts([b"m0", b"m1", b"m2"], [a1, a1, a1])
    )
    u = bytes(min_asm.contigs[0].seq)
    rc_a1 = bytes(alleles[:1].reverse_complement()[0].seq)
    assert min_asm.total_nodes == 1 and (u in a1 or u in rc_a1)

    pipe_reads = Reads.from_seqs(Seqs.from_parts([b"p0", b"p1", b"p2", b"p3"], [a1, a1, a1, a1]))
    polished = (SeederAssembler(k=5, min_count=2) | WalkSpeller() | Polisher(rounds=1).bind_queries(pipe_reads))(
        pipe_reads
    )
    assert len(polished) == 1 and len(polished[0].seq) >= len(a1) - 60
    assert SeederAssembler(k=5, min_count=1, max_bubble_len=1500, color_by="record")(alleles).total_nodes == 4


def test_seeder_assembler_minimizer_indels_and_bubble_popping() -> None:
    rng = np.random.default_rng(404)
    chunks = Seqs.random(Alphabet.DNA, n_seqs=20, length=240, seed=404)
    hps = (b"AAAAA", b"TTTT", b"GGGGG", b"CCCC")
    plasmid = b"".join(bytes(chunks[i].seq) + hps[i % len(hps)] for i in range(len(chunks)))
    rc_plasmid = bytes(Seqs.from_parts([b"p"], [plasmid]).reverse_complement()[0].seq)
    doubled, rc_doubled = plasmid + plasmid, rc_plasmid + rc_plasmid

    def _inject_non_hp_indels(seq: bytes) -> bytes:
        buf = bytearray(seq)
        for pos in range(250, len(buf) - 250, 700):
            if rng.random() < 0.35:
                del buf[pos]
            elif rng.random() < 0.35:
                buf.insert(pos, ord("C") if buf[pos] != ord("C") else ord("G"))
        return bytes(buf)

    frags = [
        _inject_non_hp_indels(_jitter_homopolymers(doubled[int(p) : int(p) + 2600], rng, rate=0.15))
        for p in rng.integers(0, len(plasmid), size=44)
    ]
    mut = bytearray(doubled[400:3000])
    mut[1200] = ord("A") if mut[1200] != ord("A") else ord("T")
    reads = Seqs.concat([_alternate_rc(frags, "ont"), Seqs.from_parts([b"m0", b"m1", b"m2", b"m3"], [bytes(mut)] * 4)])

    seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=15, canonical=True)
    asm = SeederAssembler(k=5, seeder=seeder, min_count=3, max_tip_len=1500, max_bubble_len=1500)(reads)
    assert asm.total_nodes == 1 and asm.is_circular_nodes.tolist() == [True]
    spelled = WalkSpeller(walker=SafeWalker())(asm)
    assert len(spelled) == 1
    sp_seq = bytes(spelled[0].seq)
    assert abs(len(sp_seq) - len(plasmid)) <= 120
    assert len(sp_seq) >= 900 and (sp_seq in doubled or sp_seq in rc_doubled)


def test_seeder_assembler_min_base_qual_n_runs_noncanonical_and_bounds() -> None:
    bad_cases: tuple[dict[str, Any], ...] = (
        {"k": 1},
        {"k": 65},
        {"k": 5, "seeder": MinimizerSeeder(alphabet=Alphabet.RNA, k=15, w=5)},
        {"k": 5, "min_count": 0},
        {"k": 5, "min_base_qual": -1},
        {"k": 5, "min_base_qual": 94},
        {"k": 5, "max_tip_len": -1},
        {"k": 5, "max_bubble_len": -1},
        {"k": 5, "max_bubble_depth_ratio": 0.0},
        {"k": 5, "max_bubble_depth_ratio": 1.2},
        {"k": 5, "min_depth": -0.1},
        {"k": 5, "color_by": "invalid"},
    )
    for bad_kw in bad_cases:
        with pytest.raises(ValueError):
            SeederAssembler(**bad_kw)

    tpl = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=1600, seed=607)[0].seq)
    rc_tpl = bytes(Seqs.from_parts([b"t"], [tpl]).reverse_complement()[0].seq)
    q_hi = np.full(len(tpl), 35, dtype=np.uint8)
    err_seq = bytearray(tpl)
    for pos in range(700, 900, 15):
        err_seq[pos] = ord("A") if err_seq[pos] != ord("A") else ord("C")
    q_low_mid = q_hi.copy()
    q_low_mid[680:920] = 5
    q_reads = Reads.from_parts(
        [b"c0", b"c1", b"c2", b"e0", b"e1", b"e2"],
        [tpl, tpl, tpl, bytes(err_seq), bytes(err_seq), bytes(err_seq)],
        [q_hi, q_hi, q_hi, q_low_mid, q_low_mid, q_low_mid],
    )
    for hpc in (True, False):
        assert SeederAssembler(k=5, min_count=2, min_base_qual=0, homopolymer_compress=hpc)(q_reads).total_nodes > 1
        clean = SeederAssembler(k=5, min_count=2, min_base_qual=20, homopolymer_compress=hpc)(q_reads)
        assert clean.total_nodes == 1
        u_seq = bytes(clean.contigs[0].seq)
        assert u_seq in tpl or u_seq in rc_tpl
    all_low = Reads.from_parts([b"l0", b"l1"], [tpl, tpl], [np.full(len(tpl), 5, dtype=np.uint8)] * 2)
    assert SeederAssembler(k=5, min_count=1, min_base_qual=20)(all_low).total_nodes == 0

    # Internal 'N' runs flush segments cleanly without leaking 'N' into assembled unitigs
    left, right = tpl[:800], tpl[800:]
    n_seq = left + (b"N" * 20) + right
    n_batch = Seqs.from_parts([b"n0", b"n1", b"n2"], [n_seq] * 3)
    for hpc in (True, False):
        n_asm = SeederAssembler(k=5, min_count=2, homopolymer_compress=hpc)(n_batch)
        assert n_asm.total_nodes == 2 and n_asm.total_nnz == 0
        assert all(b"N" not in bytes(n_asm.contigs[i].seq) for i in range(n_asm.total_nodes))

    # Non-canonical stranded assembly permits even k and keeps forward and reverse-complement strands separate
    stranded = Seqs.from_parts([b"fwd", b"rev"], [tpl, rc_tpl])
    st_asm = SeederAssembler(
        k=4,
        seeder=SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=14, s=5, canonical=False),
        canonical=False,
        min_count=1,
    )(stranded)
    assert st_asm.total_nodes == 2 and st_asm.total_nnz == 0
