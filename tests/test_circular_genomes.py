r"""Tests for Stage-1 upgrades: circular `GeneFinder`/`OrfFinder`, zero-`Features` `to_genomes`, and `Genomes` schema."""

from pathlib import Path

import numpy as np
import pytest

from baclib.interval import Intervals, Strand
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assemblies, ContigEdge, ContigNode
from baclib.seq.gene import GeneFinder, Genes
from baclib.seq.genome import AnnotatedSeqs, Genomes
from baclib.seq.models import FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.orf import OrfFinder


def _revcomp(dna: bytes) -> bytes:
    comp = Alphabet.DNA.complement_lut
    return bytes(comp[np.frombuffer(dna, dtype=np.uint8)[::-1]])


def _synthetic_plasmid(n_operons: int = 5, *, extra_bp: int = 0, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    codons = np.array(
        [
            b"GCT",
            b"GCC",
            b"CTG",
            b"ATC",
            b"GTT",
            b"GAC",
            b"GAT",
            b"GAA",
            b"AAA",
            b"AAG",
            b"TTC",
            b"TAC",
            b"AAC",
            b"ACC",
            b"GGC",
            b"CGT",
            b"TCC",
            b"CAG",
            b"CCG",
            b"GTG",
        ],
        dtype="S3",
    )
    ig = np.frombuffer(b"AAATTTCCGG", dtype=np.uint8)
    parts: list[bytes] = [bytes(ig[rng.integers(0, len(ig), size=60)])]
    for i in range(n_operons):
        start = (b"ATG", b"GTG", b"TTG")[i % 3]
        fwd = b"TTTTAAGGAGGTAAAAAA" + start + b"".join(codons[rng.integers(0, len(codons), size=240)].tolist()) + b"TAA"
        rev = (
            b"TTTTAAGGAGGTAAAAAA" + b"ATG" + b"".join(codons[rng.integers(0, len(codons), size=210)].tolist()) + b"TGA"
        )
        parts.extend(
            (
                fwd,
                bytes(ig[rng.integers(0, len(ig), size=57)]),
                _revcomp(rev),
                bytes(ig[rng.integers(0, len(ig), size=63)]),
            )
        )
    if extra_bp > 0:
        parts.append(b"A" * extra_bp)
    return b"".join(parts)


def test_circular_gene_finder_origin_spanning_fwd_and_rev() -> None:
    base = _synthetic_plasmid(n_operons=5, extra_bp=1)  # L % 3 != 0
    gf_meta = GeneFinder(meta=True)
    ref = gf_meta.find(Seqs.from_parts([b"ref"], [base]))
    fwd_genes = [ref[i] for i in range(len(ref)) if ref[i].interval.strand == Strand.FORWARD]
    rev_genes = [ref[i] for i in range(len(ref)) if ref[i].interval.strand == Strand.REVERSE]
    assert len(fwd_genes) >= 3 and len(rev_genes) >= 3

    target_fwd, target_rev = fwd_genes[1], rev_genes[1]
    cut_fwd = (target_fwd.interval.start + target_fwd.interval.end) // 2
    cut_rev = (target_rev.interval.start + target_rev.interval.end) // 2
    rot_fwd = base[cut_fwd:] + base[:cut_fwd]
    rot_rev = base[cut_rev:] + base[:cut_rev]
    L = len(base)

    circ_seqs = Seqs.from_parts([b"p_fwd", b"p_rev"], [rot_fwd, rot_rev])
    genes = gf_meta(circ_seqs, circular=True)
    prots = genes.translate()
    ref_prots = ref.translate()
    fwd_idx = [i for i in range(len(ref)) if ref[i].interval == target_fwd.interval][0]
    rev_idx = [i for i in range(len(ref)) if ref[i].interval == target_rev.interval][0]

    wrap_fwd = [i for i in range(len(genes)) if genes[i].contig_index == 0 and genes[i].interval.end > L]
    wrap_rev = [i for i in range(len(genes)) if genes[i].contig_index == 1 and genes[i].interval.end > L]
    assert len(wrap_fwd) == 1 and len(wrap_rev) == 1
    wf, wr = genes[wrap_fwd[0]], genes[wrap_rev[0]]
    assert 0 <= wf.interval.start < L < wf.interval.end
    assert 0 <= wr.interval.start < L < wr.interval.end
    assert wf.interval.strand == Strand.FORWARD and wr.interval.strand == Strand.REVERSE
    assert not wf.is_partial and not wf.partial_5p and not wf.partial_3p
    assert not wr.is_partial and not wr.partial_5p and not wr.partial_3p
    assert wf.seq.seq.tobytes() == target_fwd.seq.seq.tobytes()
    assert wr.seq.seq.tobytes() == target_rev.seq.seq.tobytes()
    assert prots[wrap_fwd[0]].seq.tobytes() == ref_prots[fwd_idx].seq.tobytes()
    assert prots[wrap_rev[0]].seq.tobytes() == ref_prots[rev_idx].seq.tobytes()

    # Single-genome train + find with circular=True
    big = _synthetic_plasmid(n_operons=12, extra_bp=2, seed=11)
    gf_single = GeneFinder()
    ref_s = gf_single.find(Seqs.from_parts([b"big"], [big]))
    mid = (ref_s[2].interval.start + ref_s[2].interval.end) // 2
    rot_big = Seqs.from_parts([b"big_rot"], [big[mid:] + big[:mid]])
    tinfo = gf_single.train(rot_big, circular=True)
    called_s = gf_single.find(rot_big, circular=True, training_info=tinfo)
    wrap_s = [called_s[i] for i in range(len(called_s)) if called_s[i].interval.end > len(big)]
    assert len(wrap_s) == 1 and wrap_s[0].seq.seq.tobytes() == ref_s[2].seq.seq.tobytes()
    assert not wrap_s[0].is_partial


def test_circular_gene_finder_mixed_and_validation() -> None:
    base = _synthetic_plasmid(n_operons=4, seed=19)
    gf = GeneFinder(meta=True)
    ref = gf.find(Seqs.from_parts([b"r"], [base]))
    cut = (ref[1].interval.start + ref[1].interval.end) // 2
    rot = base[cut:] + base[:cut]
    batch = Seqs.from_parts([b"circ", b"lin"], [rot, rot])
    called = gf.find(batch, circular=[True, False])
    c0 = [called[i] for i in range(len(called)) if called[i].contig_index == 0]
    c1 = [called[i] for i in range(len(called)) if called[i].contig_index == 1]
    assert any(g.interval.end > len(rot) and not g.is_partial for g in c0)
    assert all(g.interval.end <= len(rot) for g in c1)
    assert any(g.is_partial for g in c1)

    with pytest.raises(ValueError, match="circular length"):
        gf.find(batch, circular=[True])


def test_circular_orf_finder_fwd_rev_and_non_mult3() -> None:
    # Construct L % 3 == 0 (300 bp) and L % 3 == 1 (301 bp) plasmids with origin-spanning + and - ORFs
    body_f = b"ATG" + b"GCT" * 35 + b"TAA"  # 111 bp
    body_r = b"ATG" + b"GCC" * 32 + b"TGA"  # 102 bp
    linear = b"TAA" + b"CCC" * 10 + body_f + b"TGA" + b"AAA" * 8 + _revcomp(body_r) + b"TAA" + b"TTT" * 6
    cut_f = 33 + 50  # inside body_f
    rot_f = linear[cut_f:] + linear[:cut_f]
    linear_p1 = linear + b"A"  # L % 3 != 0 (extra base in intergenic spacer)
    rot_f_p1 = linear_p1[cut_f:] + linear_p1[:cut_f]

    # Also rotate inside body_r
    rev_start = linear.index(_revcomp(body_r))
    cut_r = rev_start + 45
    rot_r = linear[cut_r:] + linear[:cut_r]

    of = OrfFinder(min_length=90, require_start=True, longest_per_stop=True, include_partial=True)
    seqs = Seqs.from_parts([b"f0", b"f1", b"r0"], [rot_f, rot_f_p1, rot_r])
    orfs = of(seqs, circular=True)

    c0_wrap = [orfs[i] for i in range(len(orfs)) if orfs[i].contig_index == 0 and orfs[i].interval.end > len(rot_f)]
    c1_wrap = [orfs[i] for i in range(len(orfs)) if orfs[i].contig_index == 1 and orfs[i].interval.end > len(rot_f_p1)]
    c2_wrap = [orfs[i] for i in range(len(orfs)) if orfs[i].contig_index == 2 and orfs[i].interval.end > len(rot_r)]
    assert any(
        o.interval.strand == Strand.FORWARD and o.seq.seq.tobytes() == body_f and not o.is_partial for o in c0_wrap
    )
    assert any(
        o.interval.strand == Strand.FORWARD and o.seq.seq.tobytes() == body_f and not o.is_partial for o in c1_wrap
    )
    assert any(
        o.interval.strand == Strand.REVERSE and o.seq.seq.tobytes() == body_r and not o.is_partial for o in c2_wrap
    )

    # Ensure zero internal-start duplicate at the same stop across the origin
    with_int = b"TAA" + b"CCC" * 5 + (b"ATG" + b"GCT" * 15 + b"ATG" + b"GCT" * 35 + b"TAA") + b"TAG" + b"AAA" * 10
    cut_m = 18 + 30  # cuts between first ATG and internal ATG
    rot_m = with_int[cut_m:] + with_int[:cut_m]
    orfs_m = of.find(Seqs.from_parts([b"m"], [rot_m]), circular=True)
    fwd_m = [orfs_m[i] for i in range(len(orfs_m)) if orfs_m[i].interval.strand == Strand.FORWARD]
    assert len([o for o in fwd_m if o.seq.seq.tobytes().endswith(b"GCT" * 35 + b"TAA")]) == 1
    assert any(o.interval.end > len(rot_m) and len(o) == 159 for o in fwd_m)


def test_orfs_to_genomes_schema_zero_orf_translate_and_roundtrips(tmp_path: Path) -> None:
    p1 = _synthetic_plasmid(n_operons=2, seed=3)
    p2 = b"ACGTACGTACGT"  # 0-ORF short plasmid
    p3 = _synthetic_plasmid(n_operons=2, seed=5)
    contigs = Seqs.from_parts([b"plasmid_1", b"plasmid_empty", b"plasmid_3"], [p1, p2, p3])
    circ = [True, True, False]

    gf = GeneFinder(meta=True)
    genes = gf.find(contigs, circular=circ)
    g = genes.to_genomes(contigs, circular=circ, per_contig=True)

    assert len(g) == 3
    assert len(g.features) == 0
    assert len(g.intervals) == g.total_nodes and len(g.seqs) == g.total_nodes
    assert g.total_nodes == len(genes)
    assert list(g.names) == [b"plasmid_1", b"plasmid_empty", b"plasmid_3"]
    assert list(g.lengths_bp) == [len(p1), len(p2), len(p3)]
    assert list(g.circular) == circ
    assert g[0].name == b"plasmid_1" and g[0].length_bp == len(p1) and g[0].is_circular is True
    assert (
        g[1].num_nodes == 0 and g[1].name == b"plasmid_empty" and g[1].length_bp == len(p2) and g[1].is_circular is True
    )
    assert g[2].is_circular is False and len(g[2].intervals) == g[2].num_nodes and len(g[2].seqs) == g[2].num_nodes

    # All-empty Genes still preserves 0-ORF records when contigs or genome_offsets are supplied
    g_zero = Genes.empty().to_genomes(contigs, circular=circ, per_contig=True)
    assert len(g_zero) == 3 and g_zero.total_nodes == 0
    assert list(g_zero.names) == [b"plasmid_1", b"plasmid_empty", b"plasmid_3"]
    assert list(g_zero.lengths_bp) == [len(p1), len(p2), len(p3)]
    assert list(g_zero.circular) == circ

    # Genomes.translate matches Genes.translate (including GTG/TTG -> M)
    g_prots = g.translate()
    assert len(g_prots) == g.total_nodes
    ref_prots = genes.translate()
    ref_map = {genes[i].seq.seq.tobytes(): ref_prots[i].seq.tobytes() for i in range(len(genes))}
    for i in range(len(g_prots)):
        assert g_prots[i].seq.tobytes() == ref_map[g.seqs[i].seq.tobytes()]

    # with_ids / subgraph / sense_edges / concat / slicing preserve node & record fields
    g_id = g.with_ids(np.arange(1, g.total_nodes + 1, dtype=np.uint32))
    assert g_id.intervals == g.intervals and g_id.seqs == g.seqs
    assert np.array_equal(g_id.names, g.names) and np.array_equal(g_id.lengths_bp, g.lengths_bp)
    assert np.array_equal(g_id.circular, g.circular)

    keep = np.zeros(g.total_nodes, dtype=np.bool_)
    keep[::2] = True
    sub = g_id.subgraph(keep)
    assert len(sub.intervals) == sub.total_nodes and len(sub.seqs) == sub.total_nodes
    assert np.array_equal(sub.names, g_id.names)

    sense = g_id.sense_edges()
    assert sense.intervals == g_id.intervals and sense.seqs == g_id.seqs

    sl = g_id[1:3]
    assert len(sl) == 2 and sl[0].name == b"plasmid_empty" and sl[1].name == b"plasmid_3"
    assert len(sl.active_intervals) == sl.total_nodes and len(sl.active_seqs) == sl.total_nodes
    cat = Genomes.concat([g_id[:1], g_id[1:]])
    assert cat == g_id

    # Arrow round-trip & .bacz slice compaction round-trip
    rt_arrow = Genomes.from_arrow(g_id)
    assert rt_arrow == g_id
    rt_sl_arrow = Genomes.from_arrow(sl)
    assert rt_sl_arrow == sl and len(rt_sl_arrow.node_types) == sl.total_nodes

    bacz_path = tmp_path / "plasmids.bacz"
    g_id.save(bacz_path)
    assert Genomes.load(bacz_path) == g_id
    rt_sl_bacz = Genomes.from_bytes(sl.to_bytes())
    assert rt_sl_bacz == sl and len(rt_sl_bacz.node_types) == sl.total_nodes


def test_origin_spanning_circular_synteny_gap_and_overlap() -> None:
    # Contig length L = 1000: head gene [150, 450) (+), tail origin-spanning gene [800, 1100) (+) -> gap = 150 - 100 = +50
    ivs_gap = Intervals(
        np.array([150, 800], dtype=np.int32), np.array([450, 1100], dtype=np.int32), np.array([1, 1], dtype=np.int8)
    )
    g_gap = Genomes._from_linear_inputs(ivs_gap, None, circular=True, contig_lengths=[1000], expand_twins=False)
    e_gap = g_gap.edge_gaps
    assert 50 in e_gap and 350 in e_gap  # 800 - 450 = 350 intra, 150 - 100 = 50 across origin

    # Tail gene [800, 1160) (+) overlaps head [150, 450) (+) by 10 bp across origin -> gap = 150 - 160 = -10
    ivs_ov = Intervals(
        np.array([150, 800], dtype=np.int32), np.array([450, 1160], dtype=np.int32), np.array([1, 1], dtype=np.int8)
    )
    g_ov = Genomes._from_linear_inputs(ivs_ov, None, circular=True, contig_lengths=[1000], expand_twins=False)
    assert -10 in g_ov.edge_gaps


def test_annotated_seqs_and_assemblies_to_genomes_unification() -> None:
    dna = _synthetic_plasmid(n_operons=1, seed=29)
    s = Seqs.from_parts([b"ctgA", b"ctgB"], [dna, b"ACGTACGT"])
    f0 = Features(
        keys=np.array([int(FeatureKey.CDS)], dtype=np.uint8),
        intervals=Intervals(
            np.array([60], dtype=np.int32), np.array([240], dtype=np.int32), np.array([1], dtype=np.int8)
        ),
        qualifiers=Qualifiers.empty(),
        offsets=np.array([0], dtype=np.int32),
        lengths=np.array([0], dtype=np.int32),
    )
    ann = AnnotatedSeqs.from_parts(s, [f0, Features.empty()], circular=[True, False])
    ga = ann.to_genomes()
    assert len(ga) == 2 and ga[0].name == b"ctgA" and ga[1].name == b"ctgB"
    assert ga[0].length_bp == len(dna) and ga[1].length_bp == 8
    assert ga[0].is_circular is True and ga[1].is_circular is False
    assert len(ga.seqs) == 1 and len(ga.intervals) == 1 and len(ga[0].seqs[0]) == 180

    # Assemblies.to_genomes(Orfs) skips Features fabrication and preserves Orfs.seqs + assembly metadata
    orfs = OrfFinder(min_length=90).find(Seqs.from_parts([b"c0"], [dna]))
    asm = Assemblies.from_coo(
        1,
        np.empty(0, dtype=np.uint32),
        np.empty(0, dtype=np.uint32),
        node_types=np.array([int(ContigNode(coverage=10))], dtype=np.uint32),
        edge_types=np.empty(0, dtype=np.uint32),
    )
    asm = Assemblies(
        asm.node_types,
        asm.node_offsets,
        asm.edge_indptr,
        asm.edge_targets,
        asm.edge_types,
        contigs=Seqs.from_parts([b"asm_c0"], [dna]),
    )
    g_asm = asm.to_genomes(orfs)
    assert len(g_asm) == 1 and len(g_asm.features) == 0
    assert len(g_asm.seqs) == len(orfs) and len(g_asm.intervals) == len(orfs)
    assert g_asm[0].name == b"asm_c0" and g_asm[0].length_bp == len(dna)
    assert ContigEdge.WEIGHT.mask > 0
