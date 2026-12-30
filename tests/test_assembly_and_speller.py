"""Tests for compacted de Bruijn `Assembler` and `WalkSpeller` pipelines."""

from collections import Counter
from typing import Any

import numpy as np
import pytest

from baclib.graph.walks import EulerianWalker, NonBranchingWalker, PostmanWalker, SafeWalker
from baclib.io.gfa import GfaReader, GfaWriter
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, Assemblies, WalkSpeller
from baclib.seq.models import Seqs
from baclib.seq.orf import OrfFinder, Orfs, Translator
from baclib.seq.reads.models import Reads


def _kmer_counts(seqs: list[bytes], k: int, *, canonical: bool = True, circular: bool = False) -> Counter[bytes]:
    ext = [raw + raw[: k - 1] if circular and len(raw) >= k else raw for raw in seqs]
    rc_ext = (
        Seqs.from_parts([f"s{i}".encode() for i in range(len(ext))], ext).reverse_complement() if canonical else None
    )
    counts: Counter[bytes] = Counter()
    for idx, s in enumerate(ext):
        n = len(s)
        rc_s = bytes(rc_ext[idx].seq) if rc_ext is not None else b""
        for i in range(max(n - k + 1, 0)):
            km = s[i : i + k]
            if canonical:
                rc = rc_s[n - i - k : n - i]
                km = km if km <= rc else rc
            counts[km] += 1
    return counts


def _tile_reads(
    template: bytes,
    read_len: int,
    step: int,
    *,
    qual: int = 35,
    circular: bool = False,
    run_name: bytes | None = None,
) -> Reads:
    ext = template + template[: read_len - 1] if circular else template
    max_start = len(template) if circular else max(len(template) - read_len + 1, 1)
    frags = [
        ext[pos : pos + read_len] if pos + read_len <= len(ext) else ext[-read_len:]
        for pos in range(0, max_start, step)
    ]
    if not circular:
        if (len(template) - read_len) % step != 0:
            frags.append(template[-read_len:])
        frags.extend((template[:read_len], template[-read_len:]))
    raw = Seqs.from_parts([f"r{i}".encode() for i in range(len(frags))], frags)
    mixed = Seqs.concat([raw[::2], raw[1::2].reverse_complement()])
    return Reads.from_seqs(mixed, default_qual=qual, run_name=run_name)


def test_assembler_multi_width_and_validation() -> None:
    for idx, (k, seq_len) in enumerate(((15, 220), (45, 260), (81, 320))):
        seqs = Seqs.random(Alphabet.DNA, n_seqs=1, length=seq_len, seed=42 + idx)
        dna, rc_dna = bytes(seqs[0].seq), bytes(seqs.reverse_complement()[0].seq)
        asm = Assembler(k=k)(seqs)
        assert asm.total_nodes == 1 and int(asm.contig_lengths[0]) == seq_len
        assert int(asm.kmer_counts[0]) == seq_len - k + 1 and float(asm.depths[0]) == pytest.approx(1.0)
        spelled = WalkSpeller()(asm)
        assert len(spelled) == 1
        out_seq = bytes(spelled[0].seq)
        assert out_seq in (dna, rc_dna) and set(_kmer_counts([out_seq], k)) == set(_kmer_counts([dna], k))

    # Non-canonical stranded graph permits even k and separates s from RC(s)
    s_batch = Seqs.random(Alphabet.DNA, n_seqs=1, length=160, seed=50)
    s_even, rc_even = bytes(s_batch[0].seq), bytes(s_batch.reverse_complement()[0].seq)
    stranded = Seqs.from_parts([b"fwd", b"rev"], [s_even, rc_even])
    asm_even = Assembler(k=16, canonical=False)(stranded)
    assert asm_even.total_nodes == 2
    tigs_even = WalkSpeller()(asm_even)
    assert set(_kmer_counts([bytes(t.seq) for t in tigs_even], 16, canonical=False)) == set(
        _kmer_counts([s_even, rc_even], 16, canonical=False)
    )

    assert len(Assembler(k=15)(Seqs.empty())) == 0 and len(WalkSpeller()(Assemblies.empty())) == 0

    bad_cases: tuple[dict[str, Any], ...] = (
        {"k": 0},
        {"k": 129},
        {"k": 16, "canonical": True},
        {"min_count": 0},
        {"min_base_qual": 94},
        {"max_tip_len": -1},
        {"min_depth": -0.1},
        {"color_by": "invalid"},
    )
    for bad_kwargs in bad_cases:
        with pytest.raises(ValueError):
            Assembler(**bad_kwargs)


def test_assembler_noisy_reads_cleaning() -> None:
    tpl_batch = Seqs.random(Alphabet.DNA, n_seqs=1, length=600, seed=7)
    template, rc_template = bytes(tpl_batch[0].seq), bytes(tpl_batch.reverse_complement()[0].seq)
    clean_reads = _tile_reads(template, read_len=100, step=8, qual=35)

    def _mutate(seq: bytes, pos: int) -> bytes:
        return seq[:pos] + (b"C" if seq[pos : pos + 1] != b"C" else b"G") + seq[pos + 1 :]

    q_hi = np.full(100, 35, dtype=np.uint8)
    # 1. Singleton high-Q error (min_count=2), 2. Repeated Q=5 error (min_base_qual=20), 3. 2x dead-end tip (max_tip_len=42)
    err_singleton = _mutate(template[100:200], 50)
    err_lowq = _mutate(template[250:350], 50)
    q_low = q_hi.copy()
    q_low[50] = 5
    tip_seed = 8
    tip_suffix = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=12, seed=tip_seed)[0].seq)
    while tip_suffix[:1] == template[240:241]:
        tip_seed += 1
        tip_suffix = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=12, seed=tip_seed)[0].seq)
    tip_read = template[152:240] + tip_suffix

    noise = Reads.from_parts(
        [b"e_s1", b"e_q1", b"e_q2", b"e_q3", b"tip1", b"tip2"],
        [err_singleton, err_lowq, err_lowq, err_lowq, tip_read, tip_read],
        [q_hi, q_low, q_low, q_low, q_hi, q_hi],
    )
    noisy = Reads.concat([clean_reads, noise])
    assert Assembler(k=21, min_count=1)(noisy).total_nodes > 1

    cleaned = Assembler(k=21, min_count=2, min_base_qual=20, max_tip_len=42)(noisy)
    assert cleaned.total_nodes == 1 and int(cleaned.contig_lengths[0]) == 600
    assert bytes(cleaned.contigs[0].seq) in (template, rc_template)

    # Depth pruning drops a 2x isolated contaminant while preserving the ~12x main contig
    contam = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=90, seed=99)[0].seq)
    contam_reads = Reads.from_seqs(Seqs.from_parts([b"c1", b"c2"], [contam, contam]), default_qual=35)
    pruned = Assembler(k=21, min_count=2, min_depth=5.0)(Reads.concat([clean_reads, contam_reads]))
    assert pruned.total_nodes == 1 and bytes(pruned.contigs[0].seq) in (template, rc_template)


def test_assembler_colored_ccdbg_and_gfa_roundtrip() -> None:
    flank_l, flank_r = (bytes(s.seq) for s in Seqs.random(Alphabet.DNA, n_seqs=2, length=60, seed=19))
    wzy_kl1, wzy_kl2 = (bytes(s.seq) for s in Seqs.random(Alphabet.DNA, n_seqs=2, length=80, seed=20))
    seq_kl1, seq_kl2 = flank_l + wzy_kl1 + flank_r, flank_l + wzy_kl2 + flank_r
    alleles = Seqs.from_parts([b"KL1", b"KL2"], [seq_kl1, seq_kl2])

    asm = Assembler(k=21, color_by="record")(alleles)
    assert asm.is_colored and asm.color_names.tolist() == [b"KL1", b"KL2"] and asm.total_nodes == 4
    color_sets = sorted(asm.color_sets[int(cid)].colors.tolist() for cid in asm.color_ids)
    assert color_sets == [[0], [0, 1], [0, 1], [1]]

    rt = GfaReader.parse_bytes(GfaWriter.to_bytes(asm))
    assert rt.total_nodes == asm.total_nodes and rt.total_nnz == asm.total_nnz and rt.is_colored
    assert sorted(rt.color_sets[int(cid)].colors.tolist() for cid in rt.color_ids) == color_sets

    with pytest.raises(TypeError, match="Reads"):
        Assembler(k=21, color_by="run")(alleles)

    r_kl1 = _tile_reads(seq_kl1, read_len=80, step=15, run_name=b"run_KL1")
    r_kl2 = _tile_reads(seq_kl2, read_len=80, step=15, run_name=b"run_KL2")
    asm_run = Assembler(k=21, color_by="run")(Reads.concat([r_kl1, r_kl2]))
    assert asm_run.is_colored and asm_run.color_names.tolist() == [b"run_KL1", b"run_KL2"] and asm_run.total_nodes == 4

    asm_exp = Assembler(k=21)(alleles, colors=[0, 1], color_names=[b"OCL1", b"OCL2"])
    assert asm_exp.color_names.tolist() == [b"OCL1", b"OCL2"]
    with pytest.raises(ValueError, match="colors length"):
        Assembler(k=21)(alleles, colors=[0])
    with pytest.raises(ValueError, match="non-negative"):
        Assembler(k=21)(alleles, colors=[0, -1])


def test_walk_speller_all_four_tig_modes() -> None:
    k = 11
    l1, l2, r1, r2 = (bytes(s.seq) for s in Seqs.random(Alphabet.DNA, n_seqs=4, length=45, seed=101))
    rep = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=15, seed=102)[0].seq)
    s1, s2 = l1 + rep + r1, l2 + rep + r2
    loci = Seqs.from_parts([b"loc1", b"loc2"], [s1, s2])
    expected_kmers = set(_kmer_counts([s1, s2], k))

    assert Assembler(k=k)(loci).total_nodes == 5
    unitigs = (Assembler(k=k) | WalkSpeller(walker=NonBranchingWalker()))(loci)
    omnitigs = (Assembler(k=k) | WalkSpeller(walker=SafeWalker()))(loci)
    eulertigs = (Assembler(k=k) | WalkSpeller(walker=EulerianWalker()))(loci)
    matchtigs = (Assembler(k=k) | WalkSpeller(walker=PostmanWalker()))(loci)
    assert (len(unitigs), len(omnitigs), len(eulertigs), len(matchtigs)) == (5, 4, 3, 2)

    for tigs in (unitigs, omnitigs, eulertigs, matchtigs):
        assert set(_kmer_counts([bytes(t.seq) for t in tigs], k)) == expected_kmers
    assert all(len(t) <= 60 for t in omnitigs)
    assert all(c == 1 for c in _kmer_counts([bytes(t.seq) for t in eulertigs], k).values())
    assert int(matchtigs.lengths.sum()) < int(eulertigs.lengths.sum()) < int(unitigs.lengths.sum())
    assert len((Assembler(k=k) | WalkSpeller(walker=PostmanWalker(break_cost=2)))(loci)) == 3


def test_circular_plasmid_and_three_stage_pipeline() -> None:
    rng, k = np.random.default_rng(303), 21
    plasmid = bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=300, seed=303)[0].seq)
    circ_reads = _tile_reads(plasmid, read_len=60, step=10, qual=35, circular=True)

    asm = Assembler(k=k)(circ_reads)
    assert asm.total_nodes == 1 and asm.is_circular_nodes.tolist() == [True]

    tigs = (Assembler(k=k) | WalkSpeller())(circ_reads)
    assert len(tigs) == 1 and len(tigs[0]) == 300
    assert set(_kmer_counts([bytes(tigs[0].seq)], k, circular=True)) == set(_kmer_counts([plasmid], k, circular=True))
    assert (
        bytes(WalkSpeller()(Assemblies.from_seqs(Seqs.from_parts([b"p0"], [plasmid]), circular=True))[0].seq) == plasmid
    )

    # End-to-end 3-stage pipeline: Assembler | WalkSpeller(SafeWalker) | OrfFinder
    sense = np.frombuffer(b"GCTGCCCTGATCGTTGACGATGAAAAAAAGTTCTACAACACCGGCCGTTCCCAGCCGGTG", dtype="S3")
    cds = b"ATG" + sense[rng.integers(0, len(sense), size=78)].tobytes() + b"TAA"
    flanks = Seqs.random(Alphabet.DNA, n_seqs=2, length=72, seed=304)
    contig = bytes(flanks[0].seq[:69]) + b"TAA" + cds + bytes(flanks[1].seq)
    pipe = (
        Assembler(k=21, min_count=2)
        | WalkSpeller(walker=SafeWalker())
        | OrfFinder(min_length=90, include_partial=False)
    )
    orfs = pipe(_tile_reads(contig, read_len=80, step=10, qual=35))
    assert isinstance(orfs, Orfs) and len(orfs) >= 1
    tr = Translator(to_stop=True, init_met=True)
    assert bytes(tr(Seqs.from_parts([b"cds"], [cds]))[0].seq) in {bytes(p.seq) for p in tr(orfs)}


def test_assembler_bubble_popping_and_sharded_kmer_widths() -> None:
    tpl_batch = Seqs.random(Alphabet.DNA, n_seqs=1, length=600, seed=515)
    template, rc_template = bytes(tpl_batch[0].seq), bytes(tpl_batch.reverse_complement()[0].seq)
    clean_reads = _tile_reads(template, read_len=100, step=8, qual=35)

    mut = bytearray(template[200:300])
    mut[50] = ord("A") if mut[50] != ord("A") else ord("C")
    bub_reads = Reads.concat(
        [clean_reads, Reads.from_seqs(Seqs.from_parts([b"b0", b"b1", b"b2"], [bytes(mut)] * 3), default_qual=35)]
    )

    assert Assembler(k=21, min_count=2)(bub_reads).total_nodes == 4
    popped = Assembler(k=21, min_count=2, max_bubble_len=120)(bub_reads)
    assert popped.total_nodes == 1 and bytes(popped.contigs[0].seq) in (template, rc_template)
    assert Assembler(k=21, min_count=2, max_bubble_len=120, max_bubble_depth_ratio=0.1)(bub_reads).total_nodes == 4

    # Colored multi-allele bubbles must not be popped across differing colors; equal-depth uncolored pops at ratio=1.0
    flank_l, flank_r = (bytes(s.seq) for s in Seqs.random(Alphabet.DNA, n_seqs=2, length=60, seed=516))
    m1, m2 = (bytes(s.seq) for s in Seqs.random(Alphabet.DNA, n_seqs=2, length=40, seed=517))
    alleles = Seqs.from_parts([b"c1", b"c2"], [flank_l + m1 + flank_r, flank_l + m2 + flank_r])
    assert Assembler(k=21, max_bubble_len=200, color_by="record")(alleles).total_nodes == 4
    assert Assembler(k=21, max_bubble_len=200)(alleles).total_nodes == 4
    assert Assembler(k=21, max_bubble_len=200, max_bubble_depth_ratio=1.0)(alleles).total_nodes == 1

    # Cross SHARD_THRESHOLD_BP (65,536 bp) to exercise 256-way parallel sharded counting for u64 & u128
    g_batch = Seqs.random(Alphabet.DNA, n_seqs=1, length=4000, seed=518)
    genome, rc_genome = bytes(g_batch[0].seq), bytes(g_batch.reverse_complement()[0].seq)
    r_a = _tile_reads(genome, read_len=150, step=8, qual=35, run_name=b"runA")
    r_b = _tile_reads(genome, read_len=150, step=16, qual=35, run_name=b"runB")
    big_reads = Reads.concat([r_a, r_b])
    assert int(big_reads.lengths.sum()) > 100_000
    for k in (31, 55):
        asm_u = Assembler(k=k, min_count=2)(big_reads)
        assert asm_u.total_nodes == 1 and bytes(asm_u.contigs[0].seq) in (genome, rc_genome)
        asm_c = Assembler(k=k, min_count=2, color_by="run")(big_reads)
        assert asm_c.is_colored and asm_c.total_nodes == 1 and asm_c.color_names.tolist() == [b"runA", b"runB"]


def test_walk_speller_prepopulated_paths_and_graph_index_rebasing() -> None:
    gfa_a = b"H\tVN:Z:1.0\nS\ta0\tAAAAACGT\nS\ta1\tCGTACGTT\nL\ta0\t+\ta1\t+\t3M\nP\tpa\ta0+,a1+\t*\n"
    gfa_b = b"H\tVN:Z:1.0\nS\tb0\tGGGGTTTT\nS\tb1\tTTTTCCCC\nL\tb0\t+\tb1\t+\t4M\nP\tpb\tb0+,b1+\t*\n"
    asm_a, asm_b = GfaReader.parse_bytes(gfa_a), GfaReader.parse_bytes(gfa_b)
    assert asm_a.paths.graph_indices.tolist() == [0] and asm_b.paths.graph_indices.tolist() == [0]

    speller = WalkSpeller(walker=None)
    assert bytes(speller(asm_a)[0].seq) == b"AAAAACGTACGTT"
    assert bytes(speller(asm_b)[0].seq) == b"GGGGTTTTCCCC"

    # Concatenated, sliced, and reordered Assemblies rebase paths.graph_indices and spell accurately
    cat = Assemblies.concat([asm_a, asm_b])
    assert cat.paths.graph_indices.tolist() == [0, 1] and cat.path_offsets.tolist() == [0, 1, 2]
    sp_cat = speller(cat)
    assert sp_cat.ids.tolist() == [b"pa", b"pb"]
    assert [bytes(s.seq) for s in sp_cat] == [b"AAAAACGTACGTT", b"GGGGTTTTCCCC"]

    sl = cat[1:]
    assert sl.paths.graph_indices.tolist() == [0] and sl.path_offsets.tolist() == [0, 1]
    sp_sl = speller(sl)
    assert sp_sl.ids.tolist() == [b"pb"] and bytes(sp_sl[0].seq) == b"GGGGTTTTCCCC"

    reord = cat[[1, 0]]
    assert reord.paths.graph_indices.tolist() == [0, 1] and reord.path_offsets.tolist() == [0, 1, 2]
    assert [bytes(s.seq) for s in speller(reord)] == [b"GGGGTTTTCCCC", b"AAAAACGTACGTT"]

    no_paths = Assemblies.from_seqs(Seqs.from_parts([b"u0"], [b"ATGCTAGCTGCA"]))
    assert len(speller(no_paths)) == 0
    assert speller(no_paths.with_walks()) == WalkSpeller(walker=SafeWalker())(no_paths)
