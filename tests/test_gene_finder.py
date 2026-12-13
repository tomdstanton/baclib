r"""Tests for Prodigal v2.6.3 `GeneFinder`, `Genes`, `Gene`, `TrainingInfo`, and `Orfs` 5'/3' partiality."""

from pathlib import Path

import numpy as np
import pytest

from baclib.interval import Interval, Intervals, Strand
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.gene import Gene, GeneFinder, Genes, TrainingInfo
from baclib.seq.models import Seq, Seqs
from baclib.seq.orf import Orf, OrfFinder, Orfs
from baclib.struct import Struct


def _revcomp(dna: bytes) -> bytes:
    comp = Alphabet.DNA.complement_lut
    arr = np.frombuffer(dna, dtype=np.uint8)
    return bytes(comp[arr[::-1]])


def _seqs(parts: list[bytes], ids: list[bytes] | None = None) -> Seqs:
    eff_ids = [b"seq_%d" % (i + 1) for i in range(len(parts))] if ids is None else ids
    return Seqs.from_parts(eff_ids, parts)


def _synthetic_bacterial_contig(n_operons: int = 12) -> bytes:
    r"""Build a deterministic ~30 kb synthetic bacterial contig with RBS-preceded `+1` and `-1` CDSs."""
    rng = np.random.default_rng(42)
    sense_codons = np.array(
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
    ig_bases = np.frombuffer(b"AAATTTCCGG", dtype=np.uint8)

    def _rand_body(n_codons: int) -> bytes:
        return b"".join(sense_codons[rng.integers(0, len(sense_codons), size=n_codons)].tolist())

    def _rand_spacer(n_bp: int = 54) -> bytes:
        return bytes(ig_bases[rng.integers(0, len(ig_bases), size=n_bp)])

    parts: list[bytes] = [_rand_spacer(60)]
    for idx in range(n_operons):
        start_codon = (b"ATG", b"GTG", b"TTG")[idx % 3]
        rbs_fwd = b"TTTTAAGGAGGTAAAAAA" if idx % 2 == 0 else b"TTATAAGGAGGTGAAAAA"
        fwd_gene = rbs_fwd + start_codon + _rand_body(260) + b"TAA"
        rev_cds = b"TTTTAAGGAGGTAAAAAA" + b"ATG" + _rand_body(220) + b"TGA"
        parts.append(fwd_gene)
        parts.append(_rand_spacer(57))
        parts.append(_revcomp(rev_cds))
        parts.append(_rand_spacer(63))
    return b"".join(parts)


def test_gene_finder_defaults_and_validation() -> None:
    gf = GeneFinder()
    assert not gf.meta
    assert not gf.closed
    assert not gf.mask
    assert gf.min_mask == 50
    assert gf.min_gene == 90
    assert gf.min_edge_gene == 60
    assert gf.max_overlap == 60
    assert gf.min_train_length == 0
    assert gf.translation_table == 11
    assert not gf.force_nonsd
    assert gf.start_weight == pytest.approx(4.35)

    for bad_tt in (0, 2, 4, 15):
        with pytest.raises(ValueError, match="translation_table"):
            GeneFinder(translation_table=bad_tt)
    with pytest.raises(ValueError, match="min_gene"):
        GeneFinder(min_gene=2)
    with pytest.raises(ValueError, match="min_edge_gene"):
        GeneFinder(min_edge_gene=0)
    with pytest.raises(ValueError, match="min_mask"):
        GeneFinder(min_mask=0)
    with pytest.raises(ValueError, match="max_overlap"):
        GeneFinder(max_overlap=-1)
    with pytest.raises(ValueError, match="min_train_length"):
        GeneFinder(min_train_length=-5)
    with pytest.raises(ValueError, match="start_weight"):
        GeneFinder(start_weight=0.0)

    with pytest.raises(RuntimeError, match="meta=True"):
        GeneFinder(meta=True).train(_seqs([b"ATGC" * 1000]))
    with pytest.raises(ValueError, match="too short"):
        gf.train(_seqs([b"ATGC" * 200]))


def test_orfs_partial_5p_3p_and_init_met_translation() -> None:
    # Orf 0: 5'-complete GTG..TAA -> M.. (init_met=True) vs V.. (init_met=False)
    # Orf 1: 5'-complete TTG.. (partial_3p=True) -> M.. (init_met=True) vs L.. (init_met=False)
    # Orf 2: 5'-partial edge starting with GTG..TAA (partial_5p=True) -> literal V.. even with init_met=True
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
    assert bytes(prots_met[0].seq) == b"MAAE"
    assert bytes(prots_met[1].seq) == b"MAA"
    assert bytes(prots_met[2].seq) == b"VAAE"

    prots_raw = orfs.translate(init_met=False)
    assert bytes(prots_raw[0].seq) == b"VAAE"
    assert bytes(prots_raw[1].seq) == b"LAA"
    assert bytes(prots_raw[2].seq) == b"VAAE"

    # Verify 6-frame OrfFinder sets strand-aware partial_5p and partial_3p:
    # frame 0 [0..12) -> 5'-partial; frame 1 [1..25) -> 5'&3'-partial; frame 0 [15..27) -> 3'-partial
    edge_contig = _seqs([b"GCTGCTGAATAAGGGATGGCTGCTGAA"])
    found = OrfFinder(min_length=9, include_partial=True, both_strands=False)(edge_contig)
    assert len(found) == 3
    assert found[0].partial_5p and not found[0].partial_3p
    assert found[1].partial_5p and found[1].partial_3p
    assert not found[2].partial_5p and found[2].partial_3p


def test_single_genome_train_persistence_and_find_equivalence(tmp_path: Path) -> None:
    contig = _synthetic_bacterial_contig(14)
    assert len(contig) >= 20_000
    seqs = _seqs([contig], ids=[b"chr1"])

    gf = GeneFinder()
    ti = gf.train(seqs)
    assert isinstance(ti, TrainingInfo)
    assert ti.translation_table == 11
    assert 0.35 < ti.gc < 0.65
    assert ti.uses_sd

    model_path = tmp_path / "prodigal_train.npz.zst"
    ti.save(model_path)
    ti_loaded = TrainingInfo.load(model_path)
    ti_generic = Struct.load(model_path)
    assert ti_loaded == ti
    assert ti_generic == ti

    genes_auto = gf(seqs)
    genes_pre = gf.find(seqs, training_info=ti_loaded)
    assert len(genes_auto) >= 24
    assert genes_auto == genes_pre
    assert bool(np.any(genes_auto.intervals.strands == 1))
    assert bool(np.any(genes_auto.intervals.strands == -1))
    assert bool(np.all(genes_auto.scores > 0.0))

    # Alternative GTG / TTG starts in 5'-complete genes must translate to N-terminal M
    prots = genes_auto.translate()
    complete_mask = ~genes_auto.partial_5p
    for idx in np.flatnonzero(complete_mask):
        assert bytes(prots[int(idx)].seq).startswith(b"M")

    # Non-SD forced training mode also converges without stack overflow
    ti_nonsd = GeneFinder(force_nonsd=True).train(seqs)
    assert not ti_nonsd.uses_sd
    genes_nonsd = GeneFinder(force_nonsd=True).find(seqs, training_info=ti_nonsd)
    assert len(genes_nonsd) >= 20


def test_meta_mode_auto_fallback_closed_mask_and_table1() -> None:
    short_bgc = _synthetic_bacterial_contig(2)
    assert 3_000 < len(short_bgc) < 10_000
    seqs = _seqs([short_bgc], ids=[b"bgc1"])

    assert len(GeneFinder(meta=True)(Seqs.empty())) == 0
    genes_meta = GeneFinder(meta=True)(seqs)
    genes_fallback = GeneFinder(min_train_length=20_000)(seqs)
    assert len(genes_meta) >= 4
    assert genes_fallback == genes_meta

    ti_full = GeneFinder().train(_seqs([_synthetic_bacterial_contig(12)]))
    with pytest.raises(ValueError, match="training_info"):
        GeneFinder(meta=True).find(seqs, training_info=ti_full)

    # Edge partiality: closed=False predicts edge-truncated CDSs; closed=True forbids them
    body = b"GCTGAAGCCCTGGTTAAAGACCTGATCGAAGCC" * 12
    open_edge_seq = _seqs([body + b"TAA" + b"TTTAAACCC" * 6 + b"TAAGGAGGTAAAAATG" + body])
    g_open = GeneFinder(meta=True, closed=False)(open_edge_seq)
    g_closed = GeneFinder(meta=True, closed=True)(open_edge_seq)
    assert bool(np.any(g_open.partial_5p)) and bool(np.any(g_open.partial_3p))
    assert not bool(np.any(g_closed.is_partial))

    # N-masking: mask=True prevents genes from spanning >= min_mask Ns
    masked_orf = b"TAAGGAGGTAAAAATG" + (body[:198]) + (b"N" * 60) + (body[:198]) + b"TAA"
    m_seq = _seqs([masked_orf])
    g_unmasked = GeneFinder(meta=True, mask=False)(m_seq)
    g_masked = GeneFinder(meta=True, mask=True, min_mask=50)(m_seq)
    assert any(b"N" * 50 in bytes(g.seq.seq) for g in g_unmasked)
    assert all(b"N" * 50 not in bytes(g.seq.seq) for g in g_masked)

    # Translation table 1 attaches GeneticCode.STANDARD
    g_tt1 = GeneFinder(translation_table=1)(_seqs([_synthetic_bacterial_contig(12)]))
    assert g_tt1.genetic_code is GeneticCode.STANDARD
    assert len(g_tt1) >= 10


def test_genes_view_serialization_features_genomes_and_parallel_determinism(tmp_path: Path) -> None:
    c1 = _synthetic_bacterial_contig(3)
    c2 = _revcomp(_synthetic_bacterial_contig(2))
    batch = _seqs([c1, c2, c1, c2], ids=[b"c1", b"c2", b"c3", b"c4"])

    gf_meta = GeneFinder(meta=True, mask=True)
    g_par_1 = gf_meta(batch)
    g_par_2 = gf_meta(batch)
    assert g_par_1 == g_par_2
    assert set(g_par_1.contig_indices.tolist()) == {0, 1, 2, 3}

    first = g_par_1[0]
    assert isinstance(first, Gene)
    assert isinstance(first, Orf)
    assert isinstance(first.interval, Interval)
    assert first.score == pytest.approx(float(g_par_1.scores[0]))
    assert first.to_batch() == g_par_1[:1]

    scalar_gene = Gene(Interval(0, 9, Strand.FORWARD), Seq(b"g0", b"ATGGCTTAA"), score=12.5)
    assert scalar_gene.score == pytest.approx(12.5)
    assert len(scalar_gene) == 9

    # Zero-copy Arrow C Stream & .npz.zst round-trip
    assert Genes.from_arrow(g_par_1) == g_par_1

    npz_path = tmp_path / "genes.npz.zst"
    g_par_1.save(npz_path)
    assert Genes.load(npz_path) == g_par_1

    feats = g_par_1.to_features()
    assert len(feats) == len(g_par_1)
    genomes = g_par_1.to_genomes(n_contigs=4, per_contig=True)
    assert len(genomes) == 4
