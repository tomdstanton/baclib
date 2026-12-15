r"""Tests for `Assembly` / `Assemblies` (`baclib.seq.assembly`) and cross-contig projection onto `Genomes`."""

import numpy as np

from baclib.interval import Interval, Strand
from baclib.io.auto import BioIO
from baclib.io.gfa import GfaReader, GfaWriter
from baclib.seq.assembly import Assemblies, Assembly, ContigEdge, ContigNode
from baclib.seq.genome import AnnotatedSeq, GeneEdge, Genomes, IntergenicOrientation
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.orf import OrfFinder


class TestAssembliesAndGenomeProjection:
    def test_assemblies_gfa_bioio_and_arrow_roundtrip(self) -> None:
        gfa_raw = (
            b"H\tVN:Z:1.0\n"
            b"S\tc1\t" + b"A" * 120 + b"\tdp:f:18.0\n"
            b"S\tc2\t" + b"C" * 100 + b"\tdp:f:19.0\n"
            b"L\tc1\t+\tc2\t-\t25M\n"
            b"P\tscaf_1\tc1+,c2-\t*\n"
        )
        assemblies = BioIO.read_assemblies(gfa_raw)
        assert len(assemblies) == 1
        asm: Assembly = assemblies[0]
        assert len(asm.contigs) == 2
        assert asm.contigs.ids.tolist() == [b"c1", b"c2"]
        assert asm.contig_lengths.tolist() == [120, 100]
        assert len(asm.paths) == 1 and asm.paths[0].id == b"scaf_1"

        assert int(ContigNode.COVERAGE.extract(int(asm.node_types[0]))) == 18
        e_types = assemblies.active_edge_types.tolist()
        assert any(
            bool(ContigEdge.SRC_REV.extract(et)) is False and bool(ContigEdge.TGT_REV.extract(et)) is True
            for et in e_types
        )

        gfa_rt = GfaReader.parse_bytes(GfaWriter.to_bytes(assemblies))
        assert gfa_rt.contigs == assemblies.contigs
        assert Assemblies.from_arrow(assemblies).contigs == assemblies.contigs

        fna_raw = b">u1\nACGTACGTACGT\n>u2\nTTTTGGGGCCCC\n"
        fna_asm = BioIO.read_assemblies(fna_raw)
        assert len(fna_asm) == 1 and len(fna_asm[0].contigs) == 2
        fna_split = BioIO.read_assemblies(fna_raw, per_record=True)
        assert len(fna_split) == 2 and len(fna_split[1].contigs) == 1

        circ_seq = Seqs.from_parts([b"plasmid"], [b"ATG" + b"GCT" * 30 + b"TAA"])
        circ_asm = Assemblies.from_seqs(circ_seq, circular=True)
        assert circ_asm.is_circular_nodes.tolist() == [True]

    def test_direct_overlap_and_negative_gap_projection(self) -> None:
        # c0 (200 bp) --55M--> c1 (200 bp)
        # Case 1: m_A = 200 - 180 = 20, m_B = 45 => gap = 20 + 45 - 55 = +10 bp (frame_delta = 1)
        gfa = b"H\tVN:Z:1.0\nS\tc0\t" + b"A" * 200 + b"\nS\tc1\t" + b"G" * 200 + b"\nL\tc0\t+\tc1\t+\t55M\n"
        asm = GfaReader.parse_bytes(gfa)
        feats = Features.from_list(
            [
                Feature(FeatureKey.CDS, Interval(20, 180, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"iucA"})),
                Feature(FeatureKey.CDS, Interval(45, 190, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"iucB"})),
            ]
        )
        genomes = asm.to_genomes(feats, [0, 1])
        g = genomes[0]
        assert g.num_nodes == 2 and int(genomes.edge_lengths[0]) == 1 and g.nnz == 2
        assert g.contig_indices.tolist() == [0, 1]

        sense_batch = genomes.sense_edges()
        sense = sense_batch[0]
        assert sense.nnz == 1
        assert sense.edge_targets.tolist() == [1]
        assert sense_batch.edge_gaps.tolist() == [10]
        assert sense_batch.edge_frame_deltas.tolist() == [1]
        assert sense_batch.is_cross_contig_edges.tolist() == [True]

        # Case 2: -4 bp stop-start overlap straddling 55M unitig overlap (m_A=20, m_B=31 => 20 + 31 - 55 = -4)
        ov_feats = Features.from_list(
            [
                Feature(FeatureKey.CDS, Interval(20, 180, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"iucA"})),
                Feature(FeatureKey.CDS, Interval(31, 190, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"iucB"})),
            ]
        )
        ov_batch = asm.to_genomes(ov_feats, [0, 1]).sense_edges()
        assert ov_batch.edge_gaps.tolist() == [-4]
        assert ov_batch.edge_frame_deltas.tolist() == [(-4) % 3]
        assert GeneEdge(0, 1, gap=-4).is_overlap is True

    def test_inverted_contig_projection_and_sense_walk(self) -> None:
        # c0 (300 bp, forward): Fur_box [40, 59, +], iucA [80, 280, +] (m_A = 20 bp)
        # c1 (400 bp, assembled reverse-complemented): iucC [20, 180, -], iucB [195, 370, -] (right margin = 30 bp)
        # Link: c0+ -> c1- with 20M overlap => physical gap between iucA and iucB = 20 + 30 - 20 = 30 bp!
        # Along 5'->3' transcription: Fur_box -> iucA -> iucB -> iucC
        gfa = b"H\tVN:Z:1.0\nS\tc0\t" + b"A" * 300 + b"\nS\tc1\t" + b"T" * 400 + b"\nL\tc0\t+\tc1\t-\t20M\n"
        asm = GfaReader.parse_bytes(gfa)
        # Pass features intentionally out-of-order across contigs to test canonical sorting + alignment
        feats = Features.from_list(
            [
                Feature(FeatureKey.CDS, Interval(195, 370, Strand.REVERSE), Qualifiers.from_mapping({b"ID": b"iucB"})),
                Feature(FeatureKey.CDS, Interval(80, 280, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"iucA"})),
                Feature(FeatureKey.CDS, Interval(20, 180, Strand.REVERSE), Qualifiers.from_mapping({b"ID": b"iucC"})),
                Feature(
                    FeatureKey.REGULATORY,
                    Interval(40, 59, Strand.FORWARD),
                    Qualifiers.from_mapping({b"ID": b"Fur_box"}),
                ),
            ]
        )
        genomes = asm.to_genomes(feats, [1, 0, 1, 0])
        g = genomes[0]

        # Canonical node order: c0=[Fur_box (0), iucA (1)], c1=[iucC (2), iucB (3)]
        node_ids = [bytes(g.features[i].qualifiers[0].value) for i in range(4)]
        assert node_ids == [b"Fur_box", b"iucA", b"iucC", b"iucB"]
        assert all(o == int(IntergenicOrientation.CODIRECTIONAL) for o in genomes.edge_orientations.tolist())

        # Strictly 5'->3' sense edges must walk: 0 (Fur_box) -> 1 (iucA) -> 3 (iucB) -> 2 (iucC)
        sense_batch = genomes.sense_edges()
        sense = sense_batch[0]
        sense_gaps = sense_batch.edge_gaps
        sense_pairs = {
            (u, int(sense.edge_targets[k])): int(sense_gaps[k])
            for u in range(4)
            for k in range(int(sense.edge_indptr[u]), int(sense.edge_indptr[u + 1]))
        }
        assert sense_pairs == {
            (0, 1): 21,  # 80 - 59
            (1, 3): 30,  # (300 - 280) + (400 - 370) - 20 across c0+ -> c1-
            (3, 2): 15,  # 195 - 180 on c1 (-)
        }

        # Synteny connected components span the contig break by default, and split under intra_contig_edges()
        n_comp_joined, comp_joined = genomes.connected_components()
        assert n_comp_joined.tolist() == [1]
        assert len(set(comp_joined.tolist())) == 1

        n_comp_intra, _ = genomes.intra_contig_edges().connected_components()
        assert n_comp_intra.tolist() == [2]

    def test_zero_feature_repeat_bridge_contraction_and_nested_envelope(self) -> None:
        # c0 (300 bp) --55M--> r_empty (120 bp, 0 features) --55M--> c2 (300 bp)
        # On c0: g0 [20, 280, +] contains nested motif m_in [100, 119, -] (must NOT hijack tail boundary 280!)
        # Expected bridge gap between g0 (m_A=20) and g1 [30, 250, +] (m_B=30):
        # 20 + (120 - 55) + 30 - 55 = 60 bp
        gfa = (
            b"H\tVN:Z:1.0\n"
            b"S\tc0\t" + b"A" * 300 + b"\n"
            b"S\tr_empty\t" + b"C" * 120 + b"\n"
            b"S\tc2\t" + b"G" * 300 + b"\n"
            b"L\tc0\t+\tr_empty\t+\t55M\n"
            b"L\tr_empty\t+\tc2\t+\t55M\n"
        )
        asm = GfaReader.parse_bytes(gfa)
        feats = Features.from_list(
            [
                Feature(FeatureKey.CDS, Interval(20, 280, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"g0"})),
                Feature(
                    FeatureKey.REGULATORY, Interval(100, 119, Strand.REVERSE), Qualifiers.from_mapping({b"ID": b"m_in"})
                ),
                Feature(FeatureKey.CDS, Interval(30, 250, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"g1"})),
            ]
        )
        genomes = asm.to_genomes(feats, [0, 0, 2], max_bridge_bp=500)
        g = genomes[0]
        assert g.num_nodes == 3

        # Verify g0 (node 0) connects directly to g1 (node 2) with exact 60 bp gap, AND attaches m_in (node 1, gap -19)
        sense_batch = genomes.sense_edges()
        sense = sense_batch[0]
        assert sense.edge_targets[int(sense.edge_indptr[0]) : int(sense.edge_indptr[1])].tolist() == [2]
        assert sense_batch.edge_gaps[int(sense.edge_indptr[0]) : int(sense.edge_indptr[1])].tolist() == [60]

        # Tight max_bridge_bp suppresses the 0-feature bridge
        blocked = asm.to_genomes(feats, [0, 0, 2], max_bridge_bp=40)
        assert not np.any(blocked.is_cross_contig_edges)

        # Arrow round-trip, with_ids, and pangenome quotient preserve structure
        assert Genomes.from_arrow(genomes) == genomes
        stamped = genomes.with_ids([10, 20, 30])
        assert stamped.ids.tolist() == [10, 20, 30]
        assert len(stamped.features) == 3
        q = stamped.quotient()
        assert len(q) == 1 and q.total_nodes == 3

    def test_orfs_and_annotated_seqs_projection_on_assemblies(self) -> None:
        cds_a = b"ATG" + b"GCT" * 32 + b"TAA"
        cds_b = b"ATG" + b"CTG" * 32 + b"TAG"
        s0 = b"AAAA" + cds_a + b"ACGTACGTAC"
        s1 = b"ACGTACGTAC" + cds_b + b"TTTT"
        gfa = b"H\tVN:Z:1.0\nS\ts0\t" + s0 + b"\nS\ts1\t" + s1 + b"\nL\ts0\t+\ts1\t+\t10M\n"
        asm = GfaReader.parse_bytes(gfa)
        orfs = OrfFinder(min_length=90, include_partial=False, both_strands=False).find(asm.contigs)
        genomes = asm.to_genomes(orfs)
        assert genomes.total_nodes == 2
        assert np.any(genomes.is_cross_contig_edges)

        ann = AnnotatedSeq(asm.contigs[0], orfs[:1].to_features(), is_circular=True).to_batch()
        circ_asm = Assemblies.from_annotated(ann)
        assert len(circ_asm.to_genomes(ann)) == 1
