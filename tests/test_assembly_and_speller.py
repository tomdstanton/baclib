"""Tests for compacted de Bruijn `Assembler` and `WalkSpeller` pipelines."""

from collections import Counter
from typing import Any

import numpy as np
import pytest

from baclib.graph.walks import EulerianWalker, NonBranchingWalker, PostmanWalker, SafeWalker
from baclib.io.gfa import GfaReader, GfaWriter
from baclib.seq.assembly import Assembler, Assemblies, WalkSpeller
from baclib.seq.models import Seqs
from baclib.seq.orf import OrfFinder, Orfs, Translator
from baclib.seq.reads import Reads

_COMP = bytes.maketrans(b"ACGTacgt", b"TGCAtgca")


def _rc(seq: bytes) -> bytes:
    return seq.translate(_COMP)[::-1]


def _rand_dna(rng: np.random.Generator, n: int) -> bytes:
    bases = np.frombuffer(b"ACGT", dtype=np.uint8)
    return bases[rng.integers(0, 4, size=n)].tobytes()


def _kmer_counts(seqs: list[bytes], k: int, *, canonical: bool = True, circular: bool = False) -> Counter[bytes]:
    counts: Counter[bytes] = Counter()
    for raw in seqs:
        s = raw + raw[: k - 1] if circular and len(raw) >= k else raw
        for i in range(max(len(s) - k + 1, 0)):
            km = s[i : i + k]
            if canonical:
                rc = _rc(km)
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
    seq_list: list[bytes] = []
    qual_list: list[np.ndarray] = []
    ids: list[bytes] = []
    q_arr = np.full(read_len, qual, dtype=np.uint8)
    for idx, pos in enumerate(range(0, max_start, step)):
        frag = ext[pos : pos + read_len]
        if len(frag) < read_len:
            frag = ext[-read_len:]
        seq_list.append(_rc(frag) if (idx % 2 == 1) else frag)
        qual_list.append(q_arr)
        ids.append(f"r{idx}".encode())
    if not circular and (len(template) - read_len) % step != 0:
        seq_list.append(template[-read_len:])
        qual_list.append(q_arr)
        ids.append(b"r_end")
    return Reads.from_parts(ids, seq_list, qual_list, run_name=run_name)


def test_assembler_multi_width_and_validation() -> None:
    rng = np.random.default_rng(42)
    for k, seq_len in ((15, 220), (45, 260), (81, 320)):
        dna = _rand_dna(rng, seq_len)
        seqs = Seqs.from_parts([f"s_{k}".encode()], [dna])
        asm = Assembler(k=k)(seqs)
        assert asm.total_nodes == 1
        assert int(asm.contig_lengths[0]) == seq_len
        assert int(asm.kmer_counts[0]) == seq_len - k + 1
        assert float(asm.depths[0]) == pytest.approx(1.0)
        spelled = WalkSpeller()(asm)
        assert len(spelled) == 1
        out_seq = bytes(spelled[0].seq)
        assert out_seq in (dna, _rc(dna))
        assert set(_kmer_counts([out_seq], k)) == set(_kmer_counts([dna], k))

    # Non-canonical stranded graph permits even k and separates s from RC(s)
    s_even = _rand_dna(rng, 160)
    stranded = Seqs.from_parts([b"fwd", b"rev"], [s_even, _rc(s_even)])
    asm_even = Assembler(k=16, canonical=False)(stranded)
    assert asm_even.total_nodes == 2
    tigs_even = WalkSpeller()(asm_even)
    assert set(_kmer_counts([bytes(t.seq) for t in tigs_even], 16, canonical=False)) == set(
        _kmer_counts([s_even, _rc(s_even)], 16, canonical=False)
    )

    assert len(Assembler(k=15)(Seqs.empty())) == 0
    assert len(WalkSpeller()(Assemblies.empty())) == 0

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
    rng = np.random.default_rng(7)
    template = _rand_dna(rng, 600)
    q_hi = np.full(100, 35, dtype=np.uint8)
    clean_reads = Reads.concat(
        [
            _tile_reads(template, read_len=100, step=8, qual=35),
            Reads.from_parts([b"end_l", b"end_r"], [template[:100], template[-100:]], [q_hi, q_hi]),
        ]
    )

    def _mutate(seq: bytes, pos: int) -> bytes:
        alt = b"C" if seq[pos : pos + 1] != b"C" else b"G"
        return seq[:pos] + alt + seq[pos + 1 :]

    # 1. Singleton high-Q error read (removed by min_count=2)
    err_singleton = _mutate(template[100:200], 50)
    # 2. Repeated error read with low Phred Q=5 on mutated base (removed by min_base_qual=20)
    err_lowq = _mutate(template[250:350], 50)
    q_low = np.full(100, 35, dtype=np.uint8)
    q_low[50] = 5
    # 3. 2x terminal dead-end tip (12 bp erroneous suffix branching at pos 240, clipped by max_tip_len=42)
    tip_suffix = _rand_dna(rng, 12)
    while tip_suffix[:1] == template[240:241]:
        tip_suffix = _rand_dna(rng, 12)
    tip_read = template[152:240] + tip_suffix

    noise = Reads.from_parts(
        [b"e_s1", b"e_q1", b"e_q2", b"e_q3", b"tip1", b"tip2"],
        [err_singleton, err_lowq, err_lowq, err_lowq, tip_read, tip_read],
        [q_hi, q_low, q_low, q_low, q_hi, q_hi],
    )
    noisy = Reads.concat([clean_reads, noise])

    raw_asm = Assembler(k=21, min_count=1)(noisy)
    assert raw_asm.total_nodes > 1

    cleaned = Assembler(k=21, min_count=2, min_base_qual=20, max_tip_len=42)(noisy)
    assert cleaned.total_nodes == 1
    assert int(cleaned.contig_lengths[0]) == 600
    assert bytes(cleaned.contigs[0].seq) in (template, _rc(template))

    # Depth pruning drops a 2x isolated contaminant while preserving the ~12x main contig
    contam = _rand_dna(rng, 90)
    contam_reads = Reads.from_parts([b"c1", b"c2"], [contam, contam], [np.full(90, 35, dtype=np.uint8)] * 2)
    mixed = Reads.concat([clean_reads, contam_reads])
    pruned = Assembler(k=21, min_count=2, min_depth=5.0)(mixed)
    assert pruned.total_nodes == 1
    assert bytes(pruned.contigs[0].seq) in (template, _rc(template))


def test_assembler_colored_ccdbg_and_gfa_roundtrip() -> None:
    rng = np.random.default_rng(19)
    flank_l = _rand_dna(rng, 60)
    flank_r = _rand_dna(rng, 60)
    wzy_kl1 = _rand_dna(rng, 80)
    wzy_kl2 = _rand_dna(rng, 80)
    seq_kl1 = flank_l + wzy_kl1 + flank_r
    seq_kl2 = flank_l + wzy_kl2 + flank_r
    alleles = Seqs.from_parts([b"KL1", b"KL2"], [seq_kl1, seq_kl2])

    asm = Assembler(k=21, color_by="record")(alleles)
    assert asm.is_colored
    assert asm.color_names.tolist() == [b"KL1", b"KL2"]
    assert asm.total_nodes == 4
    color_sets = sorted(asm.color_sets[int(cid)].colors.tolist() for cid in asm.color_ids)
    assert color_sets == [[0], [0, 1], [0, 1], [1]]

    # GFA v1 round-trip preserves colored unitigs and overlap links
    gfa_bytes = GfaWriter.to_bytes(asm)
    rt = GfaReader.parse_bytes(gfa_bytes)
    assert rt.total_nodes == asm.total_nodes
    assert rt.total_nnz == asm.total_nnz
    assert rt.is_colored
    rt_sets = sorted(rt.color_sets[int(cid)].colors.tolist() for cid in rt.color_ids)
    assert rt_sets == color_sets

    # color_by="run" colors by ReadInfo.RUN_ID on Reads and rejects plain Seqs
    with pytest.raises(TypeError, match="Reads"):
        Assembler(k=21, color_by="run")(alleles)

    r_kl1 = _tile_reads(seq_kl1, read_len=80, step=15, run_name=b"run_KL1")
    r_kl2 = _tile_reads(seq_kl2, read_len=80, step=15, run_name=b"run_KL2")
    asm_run = Assembler(k=21, color_by="run")(Reads.concat([r_kl1, r_kl2]))
    assert asm_run.is_colored
    assert asm_run.color_names.tolist() == [b"run_KL1", b"run_KL2"]
    assert asm_run.total_nodes == 4

    # Explicit colors and color_names override color_by
    asm_exp = Assembler(k=21)(alleles, colors=[0, 1], color_names=[b"OCL1", b"OCL2"])
    assert asm_exp.color_names.tolist() == [b"OCL1", b"OCL2"]
    with pytest.raises(ValueError, match="colors length"):
        Assembler(k=21)(alleles, colors=[0])
    with pytest.raises(ValueError, match="non-negative"):
        Assembler(k=21)(alleles, colors=[0, -1])


def test_walk_speller_all_four_tig_modes() -> None:
    rng = np.random.default_rng(101)
    k = 11
    l1, l2, r1, r2 = (_rand_dna(rng, 45) for _ in range(4))
    rep = _rand_dna(rng, 15)  # repeat node_weight = 15 - 10 = 5 < break_cost = 10
    s1 = l1 + rep + r1
    s2 = l2 + rep + r2
    loci = Seqs.from_parts([b"loc1", b"loc2"], [s1, s2])
    expected_kmers = set(_kmer_counts([s1, s2], k))

    asm = Assembler(k=k)(loci)
    assert asm.total_nodes == 5

    unitigs = (Assembler(k=k) | WalkSpeller(walker=NonBranchingWalker()))(loci)
    omnitigs = (Assembler(k=k) | WalkSpeller(walker=SafeWalker()))(loci)
    eulertigs = (Assembler(k=k) | WalkSpeller(walker=EulerianWalker()))(loci)
    matchtigs = (Assembler(k=k) | WalkSpeller(walker=PostmanWalker()))(loci)

    assert len(unitigs) == 5
    assert len(omnitigs) == 4
    assert len(eulertigs) == 3
    assert len(matchtigs) == 2

    # Every -tig mode preserves 100% of the canonical k-mer spectrum
    for tigs in (unitigs, omnitigs, eulertigs, matchtigs):
        assert set(_kmer_counts([bytes(t.seq) for t in tigs], k)) == expected_kmers

    # SafeWalker omnitigs never emit chimeric L1+rep+R2 or L2+rep+R1 joins
    for t in omnitigs:
        assert len(t) <= 60  # max(45 + 15)

    # Eulertigs cover every canonical k-mer with exact multiplicity 1 (zero duplicate k-mers)
    eul_counts = _kmer_counts([bytes(t.seq) for t in eulertigs], k)
    assert all(c == 1 for c in eul_counts.values())

    # Matchtigs strictly minimize total spelled characters over eulertigs and unitigs
    assert int(matchtigs.lengths.sum()) < int(eulertigs.lengths.sum()) < int(unitigs.lengths.sum())

    # Explicit tight break_cost < repeat weight prevents repeat duplication
    pm_tight = (Assembler(k=k) | WalkSpeller(walker=PostmanWalker(break_cost=2)))(loci)
    assert len(pm_tight) == 3


def test_circular_plasmid_and_three_stage_pipeline() -> None:
    rng = np.random.default_rng(303)
    plasmid = _rand_dna(rng, 300)
    k = 21
    circ_reads = _tile_reads(plasmid, read_len=60, step=10, qual=35, circular=True)

    asm = Assembler(k=k)(circ_reads)
    assert asm.total_nodes == 1
    assert asm.is_circular_nodes.tolist() == [True]

    tigs = (Assembler(k=k) | WalkSpeller())(circ_reads)
    assert len(tigs) == 1
    assert len(tigs[0]) == 300
    assert set(_kmer_counts([bytes(tigs[0].seq)], k, circular=True)) == set(_kmer_counts([plasmid], k, circular=True))

    # Assemblies.from_seqs(..., circular=True) has 0M self-loop -> WalkSpeller trims 0 bp
    wrapped = Assemblies.from_seqs(Seqs.from_parts([b"p_zero"], [plasmid]), circular=True)
    spelled_wrapped = WalkSpeller()(wrapped)
    assert len(spelled_wrapped) == 1 and bytes(spelled_wrapped[0].seq) == plasmid

    # End-to-end 3-stage pipeline: Assembler | WalkSpeller(SafeWalker) | OrfFinder
    sense = (
        b"GCT GCC GCA GCG CGT CGC AAT AAC GAT GAC TGT TGC CAA CAG GAA GAG GGT GGC CAT CAC ATT ATC CTG CTC AAA AAG"
        b" TTC TTT CCG CCA"
    ).split()
    cds = b"ATG" + b"".join(sense[int(i)] for i in rng.integers(0, len(sense), size=78)) + b"TAA"
    contig = _rand_dna(rng, 69) + b"TAA" + cds + _rand_dna(rng, 72)
    orf_reads = _tile_reads(contig, read_len=80, step=10, qual=35)
    pipe = (
        Assembler(k=21, min_count=2)
        | WalkSpeller(walker=SafeWalker())
        | OrfFinder(min_length=90, include_partial=False)
    )
    orfs = pipe(orf_reads)
    assert isinstance(orfs, Orfs) and len(orfs) >= 1
    expected_prot = bytes(Translator(to_stop=True, init_met=True)(Seqs.from_parts([b"cds"], [cds]))[0].seq)
    proteins = {bytes(p.seq) for p in Translator(to_stop=True, init_met=True)(orfs)}
    assert expected_prot in proteins


def test_assembler_bubble_popping_and_sharded_kmer_widths() -> None:
    rng = np.random.default_rng(515)
    template = _rand_dna(rng, 600)
    q_hi = np.full(100, 35, dtype=np.uint8)
    clean_reads = Reads.concat(
        [
            _tile_reads(template, read_len=100, step=8, qual=35),
            Reads.from_parts([b"el", b"er"], [template[:100], template[-100:]], [q_hi, q_hi]),
        ]
    )
    mut = bytearray(template[200:300])
    mut[50] = ord("A") if mut[50] != ord("A") else ord("C")
    mut_seq = bytes(mut)
    bub_reads = Reads.concat([clean_reads, Reads.from_parts([b"b0", b"b1", b"b2"], [mut_seq] * 3, [q_hi] * 3)])

    unpopped = Assembler(k=21, min_count=2)(bub_reads)
    assert unpopped.total_nodes == 4
    popped = Assembler(k=21, min_count=2, max_bubble_len=120)(bub_reads)
    assert popped.total_nodes == 1
    assert bytes(popped.contigs[0].seq) in (template, _rc(template))

    # Colored multi-allele bubbles must not be popped across differing colors
    flank_l, flank_r = _rand_dna(rng, 60), _rand_dna(rng, 60)
    alleles = Seqs.from_parts(
        [b"c1", b"c2"], [flank_l + _rand_dna(rng, 40) + flank_r, flank_l + _rand_dna(rng, 40) + flank_r]
    )
    assert Assembler(k=21, max_bubble_len=200, color_by="record")(alleles).total_nodes == 4

    # Cross SHARD_THRESHOLD_BP (65,536 bp) to exercise 256-way parallel sharded counting for u64 & u128
    genome = _rand_dna(rng, 4000)
    r_a = _tile_reads(genome, read_len=150, step=8, qual=35, run_name=b"runA")  # ~75 kbp
    r_b = _tile_reads(genome, read_len=150, step=16, qual=35, run_name=b"runB")  # ~37.5 kbp
    big_reads = Reads.concat([r_a, r_b])
    assert int(big_reads.lengths.sum()) > 100_000
    for k in (31, 55):
        asm_u = Assembler(k=k, min_count=2)(big_reads)
        assert asm_u.total_nodes == 1 and bytes(asm_u.contigs[0].seq) in (genome, _rc(genome))
        asm_c = Assembler(k=k, min_count=2, color_by="run")(big_reads)
        assert asm_c.is_colored and asm_c.total_nodes == 1 and asm_c.color_names.tolist() == [b"runA", b"runB"]
