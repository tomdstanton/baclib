from dataclasses import field
from pathlib import Path

import numpy as np
import pytest

from baclib.graph.walks import SafeWalker
from baclib.interval import Interval, Strand
from baclib.io.gfa import GfaReader, GfaWriter
from baclib.io.store import BatchStore
from baclib.math.clustering import Clusters
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.mapper import MapIndex, MapIndexer
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assemblies, ContigNode, SeederAssembler, WalkSpeller
from baclib.seq.genome import AnnotatedSeqs
from baclib.seq.hashing import NtHash2, SplitMix64
from baclib.seq.kmers.seeds import MinimizerSeeder, RandstrobeSeeder, SyncmerSeeder
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.reads import Reads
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


def test_canonical_syncmer_rc_symmetry_and_map_indexer(tmp_path: Path) -> None:
    seqs = Seqs.from_parts(
        [b"s1", b"s2"],
        [
            b"ACGTACGTAAAACCCCGGGGTTTT" + bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=600, rng=11)[0].seq),
            bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=450, rng=29)[0].seq),
        ],
    )
    rc_seqs = seqs.reverse_complement()
    for hasher in (NtHash2.DNA, SplitMix64):
        seeder = SyncmerSeeder(alphabet=Alphabet.DNA, hasher=hasher, k=15, s=5, canonical=True)
        fwd, rev = seeder(seqs), seeder(rc_seqs)
        for i in range(len(seqs)):
            L = len(seqs[i])
            assert np.array_equal(fwd[i].hashes, rev[i].hashes[::-1])
            assert np.array_equal((L - 15) - fwd[i].positions, rev[i].positions[::-1])
            assert np.array_equal(fwd[i].strands, -rev[i].strands[::-1])
            assert int(np.max(np.diff(fwd[i].positions))) <= 15 - 5

    idx = MapIndexer(seeder=SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2.DNA, k=15, s=5, canonical=True))(seqs)
    assert idx.is_canonical is True
    assert isinstance(idx.seeder, SyncmerSeeder) and idx.seeder.canonical is True
    store_path = tmp_path / "sync_idx.bacz"
    with BatchStore.from_batch(store_path, idx) as store:
        rt = store.to_batch()
    assert rt.is_canonical is True
    assert isinstance(rt.seeder, SyncmerSeeder) and rt.seeder.canonical is True
    with BatchStore.open(store_path, MapIndex) as store:
        rt2 = store.to_batch()
    assert rt2.is_canonical is True
    assert isinstance(rt2.seeder, SyncmerSeeder) and rt2.seeder.canonical is True


def test_assemblies_names_keyed_gfa_walks_subgraphs_and_subclass(tmp_path: Path) -> None:
    s_a = b"ATG" + b"GCTAGC" * 20 + b"TAA"
    s_b = b"ATG" + b"CGTACG" * 20 + b"TGA"
    seqs = Seqs.from_parts([b"p1", b"p2"], [s_a, s_b])
    asm = Assemblies.from_seqs(seqs, circular=[True, False], per_record=True)
    assert asm.names.tolist() == [b"p1", b"p2"]
    assert asm[0].name == b"p1" and b"p2" in asm
    assert asm[b"p2"].contig_lengths.tolist() == [len(s_b)]

    dropped = asm.drop(b"p1")
    assert len(dropped) == 1 and dropped[0].name == b"p2"
    upserted = dropped.upsert(Assemblies.from_seqs(Seqs.from_parts([b"p3"], [s_a]), per_record=True))
    assert upserted.names.tolist() == [b"p2", b"p3"]

    ann = AnnotatedSeqs.from_parts(seqs, circular=[True, False])
    asm_ann = Assemblies.from_annotated(ann, per_record=True)
    assert asm_ann.names.tolist() == [b"p1", b"p2"]

    feats = Features.from_list(
        [
            Feature(FeatureKey.CDS, Interval(0, len(s_a), Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"repA"})),
            Feature(FeatureKey.CDS, Interval(0, len(s_b), Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"mobA"})),
        ]
    )
    named_asm = Assemblies.from_seqs(seqs, per_record=True, names=[b"custom_p1", b""])
    gen = named_asm.to_genomes(feats, contig_indices=[0, 1])
    assert gen.names.tolist() == [b"custom_p1", b"p2"]

    raw_named = GfaWriter.to_bytes(named_asm, version=b"1.1")
    assert b"NM:Z:custom_p1" in raw_named
    rt_named = GfaReader.parse_bytes(raw_named)
    assert rt_named.names.tolist() == [b"custom_p1", b""]
    raw_unnamed = GfaWriter.to_bytes(Assemblies.from_seqs(Seqs.from_parts([b"u1"], [b"ACGTACGT"])), version=b"1.1")
    assert raw_unnamed.startswith(b"H\tVN:Z:1.1\n")

    ctgs = Seqs.from_parts([b"c0", b"c1", b"c2", b"c3"], [b"A" * 60, b"C" * 60, b"G" * 60, b"T" * 60])
    comp_asm = Assemblies.from_parts(
        ctgs,
        sources=np.array([0, 2, 2], dtype=np.int32),
        targets=np.array([1, 3, 2], dtype=np.int32),
        cigars=Cigars.from_exact_matches(np.array([10, 10, 0], dtype=np.int32)),
        names=b"mix",
    )
    walked = comp_asm.with_walks()
    assert len(walked.paths) >= 2 and walked.path_offsets.tolist() == [0, len(walked.paths)]
    assert len(walked[0].paths) == len(walked.paths)

    split = comp_asm.subgraphs()
    assert len(split) == 2 and split.names.tolist() == [b"mix", b"mix"]
    assert split[0].num_nodes == 2 and split[1].num_nodes == 2
    assert split[1].node_types[0] & int(ContigNode.IS_CYCLE.mask) != 0

    renamed = comp_asm.subgraphs([[0, 1], [1, 2]], names=[b"sub_a", b"sub_b"])
    assert renamed.names.tolist() == [b"sub_a", b"sub_b"]
    assert renamed[0].nnz == 2 and renamed[1].nnz == 2
    assert comp_asm.subgraphs([[1, 2]], remove_self_loops=True)[0].nnz == 0
    cl = Clusters.from_labels([0, 0, 1, 1])
    by_cl = comp_asm.subgraphs(cl, names=[b"c_a", b"c_b"])
    assert by_cl.names.tolist() == [b"c_a", b"c_b"] and by_cl.node_lengths.tolist() == [2, 2]

    tagged = _TaggedAssemblies(
        comp_asm.node_types,
        comp_asm.node_offsets,
        comp_asm.edge_indptr,
        comp_asm.edge_targets,
        comp_asm.edge_types,
        contigs=comp_asm.contigs,
        contig_lengths=comp_asm.contig_lengths,
        kmer_counts=comp_asm.kmer_counts,
        depths=comp_asm.depths,
        color_ids=comp_asm.color_ids,
        edge_cigars=comp_asm.edge_cigars,
        paths=comp_asm.paths,
        path_offsets=comp_asm.path_offsets,
        names=np.array([b"g0"], dtype="S"),
        tags=np.array([b"KL1"], dtype="S"),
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
    assert aligned.seeder._is_canonical is True

    rng = np.random.default_rng(123)
    chunks = [bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=240, rng=int(s))[0].seq) for s in range(16)]
    hps = [b"AAAAA", b"TTTTTT", b"GGGG", b"CCCCC", b"AAAAAAA"]
    truth = b"".join(c + hps[i % len(hps)] for i, c in enumerate(chunks))
    rc_truth = bytes(Seqs.from_parts([b"t"], [truth]).reverse_complement()[0].seq)

    read_seqs: list[bytes] = []
    for r in range(24):
        src = truth if (r % 2 == 0) else rc_truth
        read_seqs.append(_jitter_homopolymers(src, rng, rate=0.20))
    reads = Seqs.from_parts([f"r{i}".encode() for i in range(len(read_seqs))], read_seqs)

    asm = SeederAssembler(k=5, min_count=3)(reads)
    assert asm.total_nodes == 1
    u_seq = bytes(asm.contigs[0].seq)
    assert len(u_seq) >= len(truth) - 60
    assert (u_seq in truth) or (u_seq in rc_truth)


def test_seeder_assembler_circular_plasmid_recovery() -> None:
    rng = np.random.default_rng(77)
    plasmid = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=5000, rng=77)[0].seq)
    rc_plasmid = bytes(Seqs.from_parts([b"p"], [plasmid]).reverse_complement()[0].seq)
    doubled, rc_doubled = plasmid + plasmid, rc_plasmid + rc_plasmid

    read_seqs: list[bytes] = []
    for i in range(40):
        pos = int(rng.integers(0, len(plasmid)))
        frag = doubled[pos : pos + 2500]
        if i % 2 == 1:
            frag = bytes(Seqs.from_parts([b"f"], [frag]).reverse_complement()[0].seq)
        read_seqs.append(frag)
    reads = Seqs.from_parts([f"p{i}".encode() for i in range(len(read_seqs))], read_seqs)

    asm = SeederAssembler(k=5, min_count=2)(reads)
    assert asm.total_nodes == 1
    assert asm.is_circular_nodes.tolist() == [True]

    tigs = (SeederAssembler(k=5, min_count=2) | WalkSpeller(walker=SafeWalker()))(reads)
    assert len(tigs) == 1
    spelled = bytes(tigs[0].seq)
    assert len(spelled) == len(plasmid)
    assert (spelled in doubled) or (spelled in rc_doubled)


def test_seeder_assembler_coloring_tips_minimizer_and_polisher() -> None:
    flank_l = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=900, rng=3)[0].seq)
    flank_r = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=900, rng=4)[0].seq)
    mid_1 = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=600, rng=5)[0].seq)
    mid_2 = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=600, rng=6)[0].seq)
    err_tail = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=400, rng=8)[0].seq)

    a1, a2 = flank_l + mid_1 + flank_r, flank_l + mid_2 + flank_r
    alleles = Seqs.from_parts([b"KL1", b"KL2"], [a1, a2])
    colored = SeederAssembler(k=5, min_count=1, color_by="record")(alleles)
    assert colored.is_colored and colored.color_names.tolist() == [b"KL1", b"KL2"]
    assert colored.total_nodes == 4

    r1 = Reads.from_seqs(Seqs.from_parts([b"r1a", b"r1b"], [a1, a1]), run_name=b"run_A")
    r2 = Reads.from_seqs(Seqs.from_parts([b"r2a", b"r2b"], [a2, a2]), run_name=b"run_B")
    run_asm = SeederAssembler(k=5, min_count=2, color_by="run")(Reads.concat([r1, r2]))
    assert run_asm.is_colored and run_asm.color_names.tolist() == [b"run_A", b"run_B"]
    assert run_asm.total_nodes == 4

    tip_reads = Seqs.from_parts(
        [b"t0", b"t1", b"t2", b"t3", b"err0", b"err1"],
        [a1, a1, a1, a1, flank_l + err_tail, flank_l + err_tail],
    )
    raw_tip = SeederAssembler(k=5, min_count=2, max_tip_len=0)(tip_reads)
    clipped = SeederAssembler(k=5, min_count=2, max_tip_len=1000)(tip_reads)
    assert raw_tip.total_nodes > 1 and clipped.total_nodes == 1

    min_sd = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=15, w=5, canonical=True)
    min_asm = SeederAssembler(k=5, seeder=min_sd, homopolymer_compress=False, min_count=2)(
        Seqs.from_parts([b"m0", b"m1", b"m2"], [a1, a1, a1])
    )
    assert (
        min_asm.total_nodes == 1
        and bytes(min_asm.contigs[0].seq) in a1
        or bytes(min_asm.contigs[0].seq) in bytes(Seqs.from_parts([b"a1"], [a1]).reverse_complement()[0].seq)
    )

    pipe_reads = Reads.from_seqs(Seqs.from_parts([b"p0", b"p1", b"p2", b"p3"], [a1, a1, a1, a1]))
    polished = (SeederAssembler(k=5, min_count=2) | WalkSpeller() | Polisher(rounds=1).bind_queries(pipe_reads))(
        pipe_reads
    )
    assert len(polished) == 1 and len(polished[0].seq) >= len(a1) - 60

    colored_bubble = SeederAssembler(k=5, min_count=1, max_bubble_len=1500, color_by="record")(alleles)
    assert colored_bubble.total_nodes == 4


def test_seeder_assembler_minimizer_indels_and_bubble_popping() -> None:
    rng = np.random.default_rng(404)
    chunks = [bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=240, rng=100 + s)[0].seq) for s in range(20)]
    hps = [b"AAAAA", b"TTTT", b"GGGGG", b"CCCC"]
    plasmid = b"".join(c + hps[i % len(hps)] for i, c in enumerate(chunks))
    rc_plasmid = bytes(Seqs.from_parts([b"p"], [plasmid]).reverse_complement()[0].seq)
    doubled, rc_doubled = plasmid + plasmid, rc_plasmid + rc_plasmid

    def _inject_non_hp_indels(seq: bytes) -> bytes:
        buf = bytearray(seq)
        for pos in range(250, len(buf) - 250, 700):
            if rng.random() < 0.35:
                del buf[pos]
            elif rng.random() < 0.35:
                ins = ord("C") if buf[pos] != ord("C") else ord("G")
                buf.insert(pos, ins)
        return bytes(buf)

    read_seqs: list[bytes] = []
    for i in range(44):
        pos = int(rng.integers(0, len(plasmid)))
        frag = _inject_non_hp_indels(_jitter_homopolymers(doubled[pos : pos + 2600], rng, rate=0.15))
        if i % 2 == 1:
            frag = bytes(Seqs.from_parts([b"f"], [frag]).reverse_complement()[0].seq)
        read_seqs.append(frag)

    # Add 4x minor-depth seed-mutation bubble reads (4x vs ~22x true backbone)
    mut = bytearray(doubled[400:3000])
    mut[1200] = ord("A") if mut[1200] != ord("A") else ord("T")
    mut_seq = bytes(mut)
    read_seqs.extend([mut_seq] * 4)

    reads = Seqs.from_parts([f"ont{i}".encode() for i in range(len(read_seqs))], read_seqs)
    seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=15, canonical=True)
    asm = SeederAssembler(k=5, seeder=seeder, min_count=3, max_tip_len=1500, max_bubble_len=1500)(reads)
    assert asm.total_nodes == 1
    assert asm.is_circular_nodes.tolist() == [True]
    spelled = WalkSpeller(walker=SafeWalker())(asm)
    assert len(spelled) == 1
    assert abs(len(spelled[0].seq) - len(plasmid)) <= 120
    assert (len(doubled) > 0) and (len(rc_doubled) > 0)
