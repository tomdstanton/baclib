"""Unified tests for single-file Parquet-style `BatchStore` random access across flat, ragged, nested, and CSR graph batches."""

from compression import zstd
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from baclib.client.prodoric import Regulon, RegulonEdge, Regulons
from baclib.graph.models import Graphs
from baclib.graph.pathway import MetaboliteNode, Pathway, Pathways, ReactionCatalog, ReactionEdge
from baclib.graph.walks import Walk, Walks
from baclib.hashing import KeyedBase
from baclib.interval import Interval, Intervals, Strand
from baclib.io.bacz import BaczWriter
from baclib.io.codec import BaczCodec
from baclib.io.newick import NewickReader
from baclib.io.store import BatchStore
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.hmm import HmmProfiles
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.assembly import Assemblies
from baclib.seq.gene import Genes
from baclib.seq.genome import Genomes
from baclib.seq.kmers.seeds import MinimizerSeeder, Seeds
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.orf import Orfs
from baclib.struct import Batch, Column, Struct, View
from baclib.types import Types


class _DemoEntry(View["_DemoCatalog"]):
    __slots__ = ()
    _batch: _DemoCatalog
    name: Column[bytes] = Column("names")
    weight: Column[float] = Column("weights", float)


class _DemoCatalog(Batch[_DemoEntry], KeyedBase):
    _key_field: ClassVar[str] = "names"
    _key_strip_whitespace: ClassVar[bool] = True
    _key_skip_empty: ClassVar[bool] = True
    names: Types.BytesArray
    weights: Types.Float32Array


def _make_sample_genomes(n: int, *, with_features: bool = False) -> Genomes:
    parts: list[Genomes] = []
    for i in range(n):
        k = (i % 4) + 2
        starts = np.arange(k, dtype=np.int32) * 400 + 50
        ivs = Intervals(starts, starts + 300, np.where((np.arange(k) + i) % 2 == 0, 1, -1).astype(np.int8))
        nm, ids, clen = [f"p_{i:02d}".encode()], list(range(10, 10 + k)), [k * 400 + 200]
        if with_features:
            q = Qualifiers.from_mapping
            fs = [Feature(FeatureKey.CDS, ivs[j], q({b"ID": f"f{i}_{j}".encode()})) for j in range(k)]
            parts.append(
                Genomes.from_features(Features.from_list(fs), names=nm, ids=ids, contig_lengths=clen, circular=True)
            )
        else:
            s_ids = [f"g{i}_{j}".encode() for j in range(k)]
            seqs = Seqs.from_parts(s_ids, [b"ATG" + b"GCT" * (98 + j) + b"TAA" for j in range(k)])
            orfs = Orfs(intervals=ivs, seqs=seqs)
            parts.append(
                orfs.to_genomes(names=nm, ids=ids, contig_lengths=clen, circular=(i % 2 == 0), per_record=True)
            )
    return Genomes.concat(parts)


def test_batch_store_multi_row_group_seqs_and_from_bytes(tmp_path: Path) -> None:
    rng, bases = np.random.default_rng(123), np.frombuffer(b"ACGT", dtype=np.uint8)
    chunks: list[Seqs] = []
    for c_idx in range(4):
        batch = Seqs.from_parts(
            [f"s{c_idx}_{j:02d}".encode() for j in range(15)],
            [bases[rng.integers(0, 4, size=int(rng.integers(25, 180)))].tobytes() for _ in range(15)],
        )
        chunks.append(batch[3:12] if c_idx == 2 else batch)
    long_id = b"contig_with_outlier_90_byte_identifier_" + (b"X" * 51)
    chunks.append(Seqs.from_parts([b"short", long_id, b"empty_seq"], [b"ACGTACGT", b"TGCA" * 60, b""]))
    expected = Seqs.concat(chunks)

    store_path = tmp_path / "seqs.bacz"
    with BaczWriter(store_path, Seqs, row_group_size=12, frame_size=1024) as bw:
        for ch in (*chunks, Seqs.empty()):
            bw.write(ch)
    assert store_path.is_file() and zstd.decompress(store_path.read_bytes())[:8] == b"BACZ\x02\x00\x00\x00"
    assert Seqs.load(store_path) == expected and Struct.load(store_path) == expected

    with BatchStore.open(store_path, Seqs) as store:
        assert not isinstance(store, Struct) and store.n_row_groups >= 4 and len(store) == len(expected)
        np.testing.assert_array_equal(store.read_column("lengths"), expected.lengths)
        np.testing.assert_array_equal(store.read_column("offsets"), expected.offsets.astype(np.int64))
        assert store[0] == expected[0] and store[19] == expected[19] and store[-1] == expected[-1]
        assert store[5:38] == expected[5:38] and store[2:45:4] == expected[2:45:4]
        fancy = [len(expected) - 2, 3, len(expected) - 2, 0, -1, 27]
        assert store[fancy] == expected[fancy] and store[expected.lengths > 80] == expected[expected.lengths > 80]
        assert long_id in store and b"missing" not in store and store[long_id] == expected[long_id]
        assert store[[b"s0_00", long_id, b"empty_seq"]] == expected[[b"s0_00", long_id, b"empty_seq"]]
        assert Seqs.concat(store.iter_batches()) == expected and Seqs.concat(store.iter_batches(11)) == expected
        assert store.to_batch() == expected

    saved_path = tmp_path / "from_struct_save.bacz"
    expected.save(saved_path, row_group_size=12, frame_size=1024)
    with BatchStore.open(saved_path, Seqs) as s2, BatchStore.from_bytes(expected.to_bytes(), Seqs) as s_mem:
        assert not isinstance(s2, Struct) and s2.n_row_groups > 1 and s2.to_batch() == expected
        assert s2[10:25] == expected[10:25] and s_mem[long_id] == expected[long_id]


def test_batch_store_flat_nested_ragged_shared_and_custom_key(tmp_path: Path) -> None:
    s = np.array([0, 50, 120, 300], np.int32)
    e = np.array([40, 90, 200, 450], np.int32)
    ivs = Intervals(s, e, np.array([1, -1, 1, 0], np.int8))
    with BatchStore.from_batch(tmp_path / "ivs.bacz", ivs, compress=False) as iv_store:
        assert not iv_store.is_compressed and iv_store[[3, 1, 0]] == ivs[[3, 1, 0]]
    genes = Genes(
        intervals=ivs[:2],
        seqs=Seqs.from_parts([b"g1", b"g2"], [b"ATGTGATAA", b"ATGAAATAG"]),
        scores=np.array([14.5, 22.0], np.float32),
        translation_tables=np.array([4, 4], np.uint8),
    ).with_genetic_code(GeneticCode.MYCOPLASMA)
    with BatchStore.from_batch(tmp_path / "genes.bacz", genes) as g_store:
        assert g_store.to_batch().genetic_code is GeneticCode.MYCOPLASMA and g_store[b"g2"] == genes[1]
        assert g_store[[1, 0]].translate() == genes[[1, 0]].translate()
        np.testing.assert_array_equal(g_store.read_column("intervals.starts"), genes.intervals.starts)
        np.testing.assert_array_equal(g_store.read_column("seqs.ids"), genes.seqs.ids)
        np.testing.assert_array_equal(g_store.read_column("seqs.offsets"), genes.seqs.offsets.astype(np.int64))
    motifs = Motifs.from_probs(
        [b"m1", b"m2"], [np.full((3, 4), 0.25, np.float32), np.full((4, 4), 0.25, np.float32)], alphabet=Alphabet.DNA
    )
    with BatchStore.from_batch(tmp_path / "motifs.bacz", motifs) as m_store:
        assert m_store[[1, 0]] == motifs[[1, 0]]
    hmms = HmmProfiles.from_seqs(Seqs.from_parts([b"h1", b"h2", b"h3"], [b"ACDEFGHIK", b"MNPQRST", b"VWYA"]))
    with BatchStore.from_batch(tmp_path / "hmms.bacz", hmms, row_group_size=2, frame_size=1024) as h_store:
        assert h_store.n_row_groups == 2 and h_store[[2, 0, 2]] == hmms[[2, 0, 2]] and h_store[b"h2"] == hmms[1]
    with BaczWriter(tmp_path / "empty_hmms.bacz", HmmProfiles) as ehw:
        assert ehw.n_rows == 0
    with BatchStore.open(tmp_path / "empty_hmms.bacz", HmmProfiles) as eh_store:
        assert eh_store.to_batch() == HmmProfiles.empty()
    q = Qualifiers.from_mapping
    f1 = Features.from_list(
        [
            Feature(FeatureKey.CDS, Interval(0, 9, Strand.FORWARD), q({b"ID": b"c1", b"gene": b"dnaA"})),
            Feature(FeatureKey.GENE, Interval(12, 21, Strand.REVERSE), q({b"ID": b"c2"})),
        ]
    )
    f2 = Features.from_list([Feature(FeatureKey.TRNA, Interval(3, 15, Strand.FORWARD), q({b"note": b"tRNA-Ala"}))])
    ann = AnnotatedSeqs.from_parts(
        Seqs.from_parts([b"chr1", b"plasmid", b"unannot"], [b"ACGT" * 10, b"TGCA" * 8, b"GGGGCCCC"]),
        [f1, f2, Features.empty()],
        circular=[True, True, False],
    )
    with BatchStore.from_batch(tmp_path / "annot.bacz", ann, row_group_size=2, frame_size=1024) as a_store:
        assert a_store[0] == ann[0] and a_store[b"plasmid"] == ann[1]
        assert a_store[1:3] == ann[1:3] and a_store[[2, 0, 1, 0]] == ann[[2, 0, 1, 0]]
        np.testing.assert_array_equal(a_store.read_column("seqs.ids"), ann.seqs.ids)
        np.testing.assert_array_equal(a_store.read_column("features.intervals.starts"), ann.features.intervals.starts)
    cat = _DemoCatalog(np.array([b"PF00001", b"PF00593", b"NF007792"], "|S12"), np.array([1.25, 4.5, 9.75], np.float32))
    assert b"PF00593" in cat and b"MISSING" not in cat and cat.index(b"NF007792") == 2 and cat[b"PF00593"].weight == 4.5
    with BatchStore.from_batch(tmp_path / "cat.bacz", cat) as c_store:
        assert b"PF00593" in c_store and c_store[b"PF00593"] == cat[b"PF00593"] and c_store[2] == cat[2]
        assert c_store[[b"NF007792", b"PF00001"]] == cat[[b"NF007792", b"PF00001"]]
    empty_aa = Motifs.empty(alphabet=Alphabet.AMINO)
    assert Motifs.from_bytes(empty_aa.to_bytes()) == empty_aa
    with BaczWriter(tmp_path / "empty_aa.bacz", Motifs) as writer:
        assert writer.write(empty_aa) == 0
    with BatchStore.open(tmp_path / "empty_aa.bacz", Motifs) as empty_aa_store:
        assert empty_aa_store.to_batch() == empty_aa


def test_batch_store_graphs_and_genomes(tmp_path: Path) -> None:
    empty_g = Graphs(Types.EMPTY_U32, np.zeros(2, np.uint32), Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.EMPTY_U32)
    iso_g = Graphs.from_coo(3, [], [], node_types=[1, 2, 3])
    all_g = Graphs.concat([empty_g, iso_g, Graphs.random(8, n_nodes=(3, 7), p=0.4, directed=True, seed=11)])

    g_path = tmp_path / "graphs.bacz"
    with BaczWriter(g_path, Graphs, row_group_size=3, frame_size=1024) as bw:
        for ch in (all_g[:4], all_g[4:], Graphs.empty()):
            bw.write(ch)
    assert Graphs.load(g_path) == all_g
    with BatchStore.open(g_path, Graphs) as store:
        assert store.n_row_groups == 4 and len(store) == len(all_g)
        assert store[0] == all_g[0] and store[1] == all_g[1] and store[2:9] == all_g[2:9]
        assert store[1:10:3] == all_g[1:10:3] and store[[8, 0, 8, 1, -1, 4]] == all_g[[8, 0, 8, 1, -1, 4]]
        np.testing.assert_array_equal(store.read_column("node_offsets"), all_g.node_offsets.astype(np.int64))
        np.testing.assert_array_equal(store.read_column("edge_targets"), all_g.active_edge_targets)
        assert Graphs.concat(store.iter_batches(3)) == all_g

    g_orf = _make_sample_genomes(9, with_features=False)
    orf_path = tmp_path / "genomes_orf.bacz"
    with BaczWriter(orf_path, Genomes, row_group_size=4, frame_size=1024) as bw:
        for ch in (g_orf[:3], g_orf[3:7], g_orf[7:]):
            bw.write(ch)
    with BatchStore.open(orf_path, Genomes) as gs:
        assert gs.n_row_groups == 3 and len(gs) == 9 and b"p_04" in gs and b"missing" not in gs
        assert gs[b"p_04"] == g_orf[4] and gs[[b"p_07", b"p_01", b"p_07"]] == g_orf[[7, 1, 7]]
        assert gs[2:8] == g_orf[2:8] and gs[[8, 1, 8, 0]] == g_orf[[8, 1, 8, 0]]
        assert gs[g_orf.circular] == g_orf[g_orf.circular] and gs.to_batch() == g_orf
        np.testing.assert_array_equal(gs.read_column("names"), g_orf.names)
        np.testing.assert_array_equal(gs.read_column("node_offsets"), g_orf.node_offsets.astype(np.int64))
        np.testing.assert_array_equal(gs.read_column("edge_targets"), g_orf.active_edge_targets)

    g_feat = _make_sample_genomes(6, with_features=True)
    save_path = tmp_path / "genomes_feat.bacz"
    g_feat.save(save_path)
    with BatchStore.open(save_path, Genomes) as fs:
        assert fs[b"p_03"] == g_feat[3] and fs[[5, 0, 2]] == g_feat[[5, 0, 2]] and fs.to_batch() == g_feat


def test_batch_store_all_graph_subclasses(tmp_path: Path) -> None:
    a1 = Assemblies.from_parts(
        Seqs.from_parts([b"c1", b"c2"], [b"ACGT" * 8, b"TGCA" * 6]),
        sources=np.array([0], np.int32),
        targets=np.array([1], np.int32),
        cigars=Cigars.from_exact_matches([10]),
        paths=Walks.from_list([Walk(b"path1", [0, 1], [1, 1])]),
    )
    asm = Assemblies.concat([a1, Assemblies.from_parts(Seqs.from_parts([b"c3"], [b"GGCC" * 5])), a1])
    assert Assemblies.from_arrow(asm) == asm
    with BatchStore.from_batch(tmp_path / "asm.bacz", asm, row_group_size=2, frame_size=1024) as a_st:
        assert a_st[0] == asm[0] and a_st[1] == asm[1] and a_st[[2, 1, 0, 2]] == asm[[2, 1, 0, 2]]
        assert a_st.to_batch() == asm
    rxns, cpds = ReactionCatalog.from_dnf([b"R00001"], reaction_complexes=[[[b"K00001"]]]), [b"C00031", b"C00022"]
    pw1 = Pathway(
        [MetaboliteNode(mol_id=0), MetaboliteNode(mol_id=1)],
        [ReactionEdge(0, 1, reaction_id=0)],
        code=b"map00010",
        name=b"Glycolysis",
        coords_2d=np.array([[1.0, 2.0], [3.5, 4.5]], np.float32),
        compound_codes=cpds,
        reactions=rxns,
    ).to_batch()
    pw2 = Pathway([], [], code=b"map00020", name=b"TCA", compound_codes=cpds, reactions=rxns).to_batch()
    pws = Pathways.concat([pw1, pw2])
    with BatchStore.from_batch(tmp_path / "pws.bacz", pws, row_group_size=1, frame_size=1024) as p_st:
        assert p_st[b"map00010"] == pws[0] and p_st[[1, 0]] == pws[[1, 0]] and p_st.to_batch() == pws
    trees = NewickReader.parse_bytes(b"(A:0.1,B:0.2);\n((C:0.3,D:0.4):0.5,E:0.6);\n(X:0.2,Y:0.3);\n")
    with BatchStore.from_batch(tmp_path / "trees.bacz", trees, row_group_size=2, frame_size=1024) as t_st:
        assert t_st[[2, 0, 1]] == trees[[2, 0, 1]] and t_st.to_batch() == trees
    r1 = Regulon(
        [1, 2],
        [RegulonEdge(0, 1)],
        network_id=b"net_a",
        locus_tags=[b"b0001", b"b0002"],
        gene_names=[b"dnaA", b"dnaN"],
        matrix_ids=[b"MX001", b"MX002"],
    )
    r2 = Regulon([3], [], network_id=b"net_b", locus_tags=[b"b0003"], gene_names=[b"recF"], matrix_ids=[b"MX003"])
    regs = Regulons.concat([r1.to_batch(), r2.to_batch()])
    with BatchStore.from_batch(tmp_path / "regs.bacz", regs, row_group_size=1, frame_size=1024) as r_st:
        assert r_st[b"net_b"] == regs[1] and r_st[[1, 0, 1]] == regs[[1, 0, 1]] and r_st.to_batch() == regs
    q_graphs = Graphs.random(4, n_nodes=5, p=0.4, seed=7).quotient()
    with BatchStore.from_batch(tmp_path / "quot.bacz", q_graphs) as q_st:
        assert q_st.to_batch() == q_graphs


def test_batch_store_error_guards_and_seeds_canonical_roundtrip(tmp_path: Path) -> None:
    empty_file = tmp_path / "zero.bacz"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError, match="header magic"):
        BatchStore.open(empty_file, Seqs)

    corrupt_24 = tmp_path / "corrupt_24.bacz"
    corrupt_24.write_bytes(b"not-a-valid-bacz-archive")
    with pytest.raises(ValueError, match="header magic"):
        BatchStore.open(corrupt_24)

    corrupt_magic = tmp_path / "corrupt_magic.bacz"
    corrupt_magic.write_bytes(BaczCodec.BACZ_MAGIC + b"corrupt-payload-over-24-bytes")
    with pytest.raises(ValueError):
        BatchStore.open(corrupt_magic)

    scalar_struct = tmp_path / "scalar_struct.bacz"
    Alphabet.DNA.save(scalar_struct, compress=False)
    with pytest.raises(TypeError, match="Struct"):
        BatchStore.open(scalar_struct)

    ivs = Intervals(np.array([0, 10], np.int32), np.array([5, 25], np.int32), np.array([1, -1], np.int8))
    non_seekable = zstd.compress(ivs.to_bytes(compress=False))
    with pytest.raises(ValueError, match="seek table"):
        BatchStore.from_bytes(non_seekable, Intervals)
    non_seekable_path = tmp_path / "plain.zst"
    non_seekable_path.write_bytes(non_seekable)
    with pytest.raises(ValueError, match="seek table"):
        BatchStore.open(non_seekable_path, Intervals)

    store = BatchStore.from_bytes(ivs.to_bytes(), Intervals)
    assert not store.closed
    store.close()
    assert store.closed
    with pytest.raises(ValueError, match="closed"):
        _ = store[0]
    with pytest.raises(ValueError, match="closed"):
        store.read_column("starts")

    dna = Seqs.random(Alphabet.DNA, n_seqs=3, length=180, seed=23)
    for canonical in (True, False):
        seeds = MinimizerSeeder(k=13, w=6, canonical=canonical)(dna)
        assert seeds.is_canonical is canonical
        assert Seeds.from_bytes(seeds.to_bytes()).is_canonical is canonical
        out_path = tmp_path / f"seeds_{int(canonical)}.bacz"
        with BaczWriter(out_path, Seeds, row_group_size=2, frame_size=1024) as bw:
            bw.write(seeds)
        with BatchStore.open(out_path, Seeds) as s_store:
            full = s_store.to_batch()
            sub = s_store[:2]
            assert full == seeds and full.is_canonical is canonical
            assert sub == seeds[:2] and sub.is_canonical is canonical

    uncomp_seeds = tmp_path / "seeds_uncomp.bacz"
    seeds.save(uncomp_seeds, compress=False)
    with pytest.raises(TypeError, match="incompatible"):
        BatchStore.open(uncomp_seeds, Seqs)
    with pytest.raises(TypeError, match="incompatible"):
        BatchStore.from_bytes(bytearray(seeds.to_bytes(compress=False)), Seqs)
