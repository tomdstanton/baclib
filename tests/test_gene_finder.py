r"""Tests for Prodigal v2.6.3 `GeneFinder`, `Genes`, `Gene`, `TrainingInfo`, circular calling, and `Orfs` partiality."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from baclib.interval import Interval, Intervals, Strand
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.assembly import Assemblies
from baclib.seq.gene import Gene, GeneFinder, Genes, TrainingInfo
from baclib.seq.models import Seq, Seqs
from baclib.seq.orf import Orf, OrfFinder, Orfs
from baclib.struct import Struct

_SENSE_CODONS = np.frombuffer(b"GCTGCCCTGATCGTTGACGATGAAAAAAAGTTCTACAACACCGGCCGTTCCCAGCCGGTG", dtype="S3")
_IG_BASES = np.frombuffer(b"AAATTTCCGG", dtype=np.uint8)


def _revcomp(dna: bytes) -> bytes:
    return Alphabet.DNA.complement_lut[np.frombuffer(dna, dtype=np.uint8)[::-1]].tobytes()


def _seqs(parts: list[bytes], ids: list[bytes] | None = None) -> Seqs:
    return Seqs.from_parts([b"seq_%d" % (i + 1) for i in range(len(parts))] if ids is None else ids, parts)


def _synthetic_contig(n_operons: int = 12, *, seed: int = 42, extra_bp: int = 0) -> bytes:
    r"""Build a deterministic synthetic bacterial contig with RBS-preceded `+1` and `-1` CDSs."""
    rng = np.random.default_rng(seed)

    def _body(n: int) -> bytes:
        return _SENSE_CODONS[rng.integers(0, len(_SENSE_CODONS), size=n)].tobytes()

    def _ig(n: int) -> bytes:
        return _IG_BASES[rng.integers(0, len(_IG_BASES), size=n)].tobytes()

    parts: list[bytes] = [_ig(60)]
    for i in range(n_operons):
        rbs = b"TTTTAAGGAGGTAAAAAA" if i % 2 == 0 else b"TTATAAGGAGGTGAAAAA"
        fwd = rbs + (b"ATG", b"GTG", b"TTG")[i % 3] + _body(260) + b"TAA"
        rev = b"TTTTAAGGAGGTAAAAAAATG" + _body(220) + b"TGA"
        parts.extend((fwd, _ig(57), _revcomp(rev), _ig(63)))
    if extra_bp > 0:
        parts.append(b"A" * extra_bp)
    return b"".join(parts)


def test_gene_finder_defaults_and_validation() -> None:
    gf = GeneFinder()
    assert not gf.meta and not gf.closed and not gf.mask and not gf.force_nonsd
    assert (gf.min_mask, gf.min_gene, gf.min_edge_gene, gf.max_overlap) == (50, 90, 60, 60)
    assert (gf.min_train_length, gf.genetic_code, gf.training_info, gf.prefix) == (
        0,
        GeneticCode.BACTERIAL,
        None,
        b"cds",
    )
    assert gf.start_weight == pytest.approx(4.35)
    assert not gf.is_streamable and GeneFinder(meta=True).is_streamable
    assert GeneFinder(genetic_code=1).genetic_code is GeneticCode.STANDARD

    bad_cases: tuple[tuple[dict[str, Any], str], ...] = (
        ({"genetic_code": 0}, "translation table"),
        ({"genetic_code": 2}, "translation table"),
        ({"genetic_code": 4}, "genetic_code"),
        ({"genetic_code": GeneticCode.MYCOPLASMA}, "genetic_code"),
        ({"genetic_code": 15}, "translation table"),
        ({"min_gene": 2}, "min_gene"),
        ({"min_edge_gene": 0}, "min_edge_gene"),
        ({"min_mask": 0}, "min_mask"),
        ({"max_overlap": -1}, "max_overlap"),
        ({"min_train_length": -5}, "min_train_length"),
        ({"start_weight": 0.0}, "start_weight"),
    )
    for kw, pat in bad_cases:
        with pytest.raises(ValueError, match=pat):
            GeneFinder(**kw)

    with pytest.raises(RuntimeError, match="meta=True"):
        GeneFinder(meta=True).train(_seqs([b"ATGC" * 1000]))
    with pytest.raises(ValueError, match="too short"):
        gf.train(_seqs([b"ATGC" * 200]))


def test_orfs_partial_5p_3p_and_init_met_translation() -> None:
    # 0: 5'-complete GTG..TAA; 1: 3'-partial TTG..; 2: 5'-partial GTG..TAA (literal V even with init_met=True)
    seqs = _seqs([b"GTGGCTGCTGAATAA", b"TTGGCTGCT", b"GTGGCTGCTGAATAA"], ids=[b"g1", b"g2", b"g3"])
    orfs = Orfs(
        intervals=Intervals(
            np.array([0, 0, 0], dtype=np.int32),
            np.array([15, 9, 15], dtype=np.int32),
            np.array([1, 1, 1], dtype=np.int8),
        ),
        seqs=seqs,
        partial_5p=np.array([False, False, True], dtype=np.bool_),
        partial_3p=np.array([False, True, False], dtype=np.bool_),
    )
    assert np.array_equal(orfs.is_partial, np.array([False, True, True]))

    prots_met = orfs.translate(init_met=True)
    assert [bytes(prots_met[i].seq) for i in range(3)] == [b"MAAE", b"MAA", b"VAAE"]
    prots_raw = orfs.translate(init_met=False)
    assert [bytes(prots_raw[i].seq) for i in range(3)] == [b"VAAE", b"LAA", b"VAAE"]

    # 6-frame OrfFinder sets strand-aware partial_5p and partial_3p:
    # frame 0 [0..12) -> 5'-partial; frame 1 [1..25) -> 5'&3'-partial; frame 0 [15..27) -> 3'-partial
    found = OrfFinder(min_length=9, include_partial=True, both_strands=False)(_seqs([b"GCTGCTGAATAAGGGATGGCTGCTGAA"]))
    assert len(found) == 3
    assert found[0].partial_5p and not found[0].partial_3p
    assert found[1].partial_5p and found[1].partial_3p
    assert not found[2].partial_5p and found[2].partial_3p


def test_single_genome_train_persistence_and_find_equivalence(tmp_path: Path) -> None:
    contig = _synthetic_contig(14)
    assert len(contig) >= 20_000
    seqs = _seqs([contig], ids=[b"chr1"])

    gf = GeneFinder()
    ti = gf.train(seqs)
    assert isinstance(ti, TrainingInfo) and ti.genetic_code is GeneticCode.BACTERIAL
    assert 0.35 < ti.gc < 0.65 and ti.uses_sd

    model_path = tmp_path / "prodigal_train.npz.zst"
    ti.save(model_path)
    ti_loaded = TrainingInfo.load(model_path)
    assert ti_loaded == ti and Struct.load(model_path) == ti

    gf_pre = GeneFinder(training_info=ti_loaded)
    assert gf_pre.is_streamable
    genes_auto = gf(seqs)
    genes_pre = gf_pre(seqs)
    assert len(genes_auto) >= 24 and genes_auto == genes_pre
    assert genes_auto.seqs.ids[0] == b"cds_00001"
    assert GeneFinder(training_info=ti_loaded, prefix=b"AB307")(seqs).seqs.ids[0] == b"AB307_00001"
    assert bool(np.any(genes_auto.intervals.strands == 1)) and bool(np.any(genes_auto.intervals.strands == -1))
    assert bool(np.all(genes_auto.scores > 0.0))

    # Alternative GTG / TTG starts in 5'-complete genes must translate to N-terminal M
    prots = genes_auto.translate()
    for idx in np.flatnonzero(~genes_auto.partial_5p):
        assert bytes(prots[int(idx)].seq).startswith(b"M")

    # Non-SD forced training mode also converges
    ti_nonsd = GeneFinder(force_nonsd=True).train(seqs)
    assert not ti_nonsd.uses_sd
    assert len(GeneFinder(force_nonsd=True, training_info=ti_nonsd)(seqs)) >= 20


def test_meta_mode_auto_fallback_closed_mask_and_table1() -> None:
    short_bgc = _synthetic_contig(2)
    assert 3_000 < len(short_bgc) < 10_000
    seqs = _seqs([short_bgc], ids=[b"bgc1"])

    assert len(GeneFinder(meta=True)(Seqs.empty())) == 0
    genes_meta = GeneFinder(meta=True)(seqs)
    assert len(genes_meta) >= 4 and GeneFinder(min_train_length=20_000)(seqs) == genes_meta

    ti_full = GeneFinder().train(_seqs([_synthetic_contig(12)]))
    with pytest.raises(ValueError, match="training_info"):
        GeneFinder(meta=True, training_info=ti_full)

    # Edge partiality: closed=False predicts edge-truncated CDSs; closed=True forbids them
    body = b"GCTGAAGCCCTGGTTAAAGACCTGATCGAAGCC" * 12
    open_edge_seq = _seqs([body + b"TAA" + b"TTTAAACCC" * 6 + b"TAAGGAGGTAAAAATG" + body])
    g_open = GeneFinder(meta=True, closed=False)(open_edge_seq)
    g_closed = GeneFinder(meta=True, closed=True)(open_edge_seq)
    assert bool(np.any(g_open.partial_5p)) and bool(np.any(g_open.partial_3p))
    assert not bool(np.any(g_closed.is_partial))

    # N-masking: mask=True prevents genes from spanning >= min_mask Ns
    m_seq = _seqs([b"TAAGGAGGTAAAAATG" + body[:198] + (b"N" * 60) + body[:198] + b"TAA"])
    g_unmasked = GeneFinder(meta=True, mask=False)(m_seq)
    g_masked = GeneFinder(meta=True, mask=True, min_mask=50)(m_seq)
    assert any(b"N" * 50 in bytes(g.seq.seq) for g in g_unmasked)
    assert all(b"N" * 50 not in bytes(g.seq.seq) for g in g_masked)

    # Translation table 1 attaches GeneticCode.STANDARD
    g_tt1 = GeneFinder(genetic_code=1)(_seqs([_synthetic_contig(12)]))
    assert g_tt1.genetic_code is GeneticCode.STANDARD and len(g_tt1) >= 10


def test_genes_view_serialization_features_genomes_and_parallel_determinism(tmp_path: Path) -> None:
    c1, c2 = _synthetic_contig(3), _revcomp(_synthetic_contig(2))
    batch = _seqs([c1, c2, c1, c2], ids=[b"c1", b"c2", b"c3", b"c4"])

    gf_meta = GeneFinder(meta=True, mask=True)
    g_par_1, g_par_2 = gf_meta(batch), gf_meta(batch)
    assert g_par_1 == g_par_2 and set(g_par_1.contig_indices.tolist()) == {0, 1, 2, 3}

    first = g_par_1[0]
    assert isinstance(first, Gene) and isinstance(first, Orf) and isinstance(first.interval, Interval)
    assert first.score == pytest.approx(float(g_par_1.scores[0])) and first.to_batch() == g_par_1[:1]

    scalar_gene = Gene(Interval(0, 9, Strand.FORWARD), Seq(b"g0", b"ATGGCTTAA"), score=12.5)
    assert scalar_gene.score == pytest.approx(12.5) and len(scalar_gene) == 9

    assert Genes.from_arrow(g_par_1) == g_par_1
    npz_path = tmp_path / "genes.npz.zst"
    g_par_1.save(npz_path)
    assert Genes.load(npz_path) == g_par_1
    assert len(g_par_1.to_features()) == len(g_par_1)
    assert len(g_par_1.to_genomes(n_contigs=4, per_record=True)) == 4


def test_circular_gene_finder_origin_spanning_mixed_and_validation() -> None:
    base = _synthetic_contig(5, seed=7, extra_bp=1)  # L % 3 != 0
    L = len(base)
    gf_meta = GeneFinder(meta=True)
    ref = gf_meta(_seqs([base], ids=[b"ref"]))
    fwd_idxs = [i for i in range(len(ref)) if ref[i].interval.strand == Strand.FORWARD]
    rev_idxs = [i for i in range(len(ref)) if ref[i].interval.strand == Strand.REVERSE]
    assert len(fwd_idxs) >= 3 and len(rev_idxs) >= 3

    fwd_idx, rev_idx = fwd_idxs[1], rev_idxs[1]
    target_fwd, target_rev = ref[fwd_idx], ref[rev_idx]
    cut_fwd = (target_fwd.interval.start + target_fwd.interval.end) // 2
    cut_rev = (target_rev.interval.start + target_rev.interval.end) // 2
    rot_fwd, rot_rev = base[cut_fwd:] + base[:cut_fwd], base[cut_rev:] + base[:cut_rev]

    genes = gf_meta(_seqs([rot_fwd, rot_rev], ids=[b"p_fwd", b"p_rev"]), circular=True)
    prots, ref_prots = genes.translate(), ref.translate()
    wrap_fwd = [i for i in range(len(genes)) if genes[i].contig_index == 0 and genes[i].interval.end > L]
    wrap_rev = [i for i in range(len(genes)) if genes[i].contig_index == 1 and genes[i].interval.end > L]
    assert len(wrap_fwd) == 1 and len(wrap_rev) == 1

    wf, wr = genes[wrap_fwd[0]], genes[wrap_rev[0]]
    assert 0 <= wf.interval.start < L < wf.interval.end and wf.interval.strand == Strand.FORWARD
    assert 0 <= wr.interval.start < L < wr.interval.end and wr.interval.strand == Strand.REVERSE
    assert not (wf.is_partial or wf.partial_5p or wf.partial_3p or wr.is_partial or wr.partial_5p or wr.partial_3p)
    assert wf.seq.seq.tobytes() == target_fwd.seq.seq.tobytes() and wr.seq.seq.tobytes() == target_rev.seq.seq.tobytes()
    assert prots[wrap_fwd[0]].seq.tobytes() == ref_prots[fwd_idx].seq.tobytes()
    assert prots[wrap_rev[0]].seq.tobytes() == ref_prots[rev_idx].seq.tobytes()

    # Mixed [True, False] circular/linear mask and length validation (reusing rot_fwd)
    mixed_batch = _seqs([rot_fwd, rot_fwd], ids=[b"circ", b"lin"])
    called_mix = gf_meta(mixed_batch, circular=[True, False])
    c0 = [called_mix[i] for i in range(len(called_mix)) if called_mix[i].contig_index == 0]
    c1 = [called_mix[i] for i in range(len(called_mix)) if called_mix[i].contig_index == 1]
    assert any(g.interval.end > L and not g.is_partial for g in c0)
    assert all(g.interval.end <= L for g in c1) and any(g.is_partial for g in c1)
    ann_mix = AnnotatedSeqs.from_parts(mixed_batch, circular=[True, False])
    asm_mix = Assemblies.from_seqs(mixed_batch, circular=[True, False])
    assert gf_meta(ann_mix) == called_mix and gf_meta(asm_mix) == called_mix
    with pytest.raises(ValueError, match="circular length"):
        gf_meta(mixed_batch, circular=[True])

    # Single-genome train + find with circular=True
    big = _synthetic_contig(12, seed=11, extra_bp=2)
    gf_single = GeneFinder()
    ref_s = gf_single(_seqs([big], ids=[b"big"]))
    mid = (ref_s[2].interval.start + ref_s[2].interval.end) // 2
    rot_big = _seqs([big[mid:] + big[:mid]], ids=[b"big_rot"])
    tinfo = gf_single.train(rot_big, circular=True)
    called_s = GeneFinder(training_info=tinfo)(rot_big, circular=True)
    wrap_s = [called_s[i] for i in range(len(called_s)) if called_s[i].interval.end > len(big)]
    assert len(wrap_s) == 1 and wrap_s[0].seq.seq.tobytes() == ref_s[2].seq.seq.tobytes() and not wrap_s[0].is_partial


def test_circular_orf_finder_fwd_rev_and_non_mult3() -> None:
    # Plasmids with L % 3 == 0 and L % 3 != 0 containing origin-spanning + and - ORFs
    body_f = b"ATG" + b"GCT" * 35 + b"TAA"  # 111 bp
    body_r = b"ATG" + b"GCC" * 32 + b"TGA"  # 102 bp
    linear = b"TAA" + b"CCC" * 10 + body_f + b"TGA" + b"AAA" * 8 + _revcomp(body_r) + b"TAA" + b"TTT" * 6
    cut_f, cut_r = 33 + 50, linear.index(_revcomp(body_r)) + 45
    rot_f = linear[cut_f:] + linear[:cut_f]
    linear_p1 = linear + b"A"
    rot_f_p1 = linear_p1[cut_f:] + linear_p1[:cut_f]
    rot_r = linear[cut_r:] + linear[:cut_r]

    of = OrfFinder(min_length=90, require_start=True, longest_per_stop=True, include_partial=True)
    orfs = of(_seqs([rot_f, rot_f_p1, rot_r], ids=[b"f0", b"f1", b"r0"]), circular=True)
    lens = (len(rot_f), len(rot_f_p1), len(rot_r))
    for ci, (strand, body) in enumerate(((Strand.FORWARD, body_f), (Strand.FORWARD, body_f), (Strand.REVERSE, body_r))):
        wraps = [orfs[i] for i in range(len(orfs)) if orfs[i].contig_index == ci and orfs[i].interval.end > lens[ci]]
        assert any(o.interval.strand == strand and o.seq.seq.tobytes() == body and not o.is_partial for o in wraps)

    # Zero internal-start duplicate at the same stop across the origin
    with_int = b"TAA" + b"CCC" * 5 + (b"ATG" + b"GCT" * 15 + b"ATG" + b"GCT" * 35 + b"TAA") + b"TAG" + b"AAA" * 10
    rot_m = with_int[48:] + with_int[:48]
    orfs_m = of(_seqs([rot_m], ids=[b"m"]), circular=True)
    fwd_m = [orfs_m[i] for i in range(len(orfs_m)) if orfs_m[i].interval.strand == Strand.FORWARD]
    assert len([o for o in fwd_m if o.seq.seq.tobytes().endswith(b"GCT" * 35 + b"TAA")]) == 1
    assert any(o.interval.end > len(rot_m) and len(o) == 159 for o in fwd_m)
