"""Tests for unified `Reads` metadata, paired-end lockstep `FastqReader` + Bloom sieve, and template `Pseudoaligner`."""

import gzip
from compression import zstd
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from baclib.coloring import EquivalenceClasses
from baclib.hashing import BloomFilter
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczWriter
from baclib.io.base import PeekableReader
from baclib.io.fastq import FastqReader, FastqWriter
from baclib.io.store import BatchStore
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder, Pseudoaligner, SeedColorer
from baclib.seq.models import Features, Seqs
from baclib.seq.reads import PairOrientation, Read, ReadChemistry, ReadMate, Reads, ReadTrimmer


def test_read_info_packing_orphan_clearing_multi_run_and_bacz_store(tmp_path: Path) -> None:
    single = Read(b"ont_0", b"ATGCGTAC", b"IIIIIIII", chemistry=ReadChemistry.ONT, run_name=b"ont_r10")
    assert single.mate is ReadMate.UNPAIRED and single.chemistry is ReadChemistry.ONT
    assert single.is_long is True and single.run_name == b"ont_r10" and not single.is_paired

    r1 = Reads.from_parts(
        [b"f0/1", b"f1/1", b"f2/1"],
        [b"ATGCGCTA", b"GCTAGCTA", b"TTTTCCCC"],
        [b"IIIIIIII", b"IIIIIIII", b"IIIIIIII"],
        phred_offset=33,
    )
    r2 = Reads.from_parts(
        [b"f0/2", b"f1/2", b"f2/2"],
        [b"TAGCGCAT", b"TAGCTAGC", b"GGGGAAAA"],
        [b"IIIIIIII", b"########", b"IIIIIIII"],
        phred_offset=33,
    )
    pe = Reads.from_paired(r1, r2, orientation=PairOrientation.FR, chemistry=ReadChemistry.ILLUMINA, run_name=b"lane1")
    assert len(pe) == 6 and pe.n_pairs == 3 and pe.n_templates == 3
    assert pe.ids.tolist() == [b"f0", b"f0", b"f1", b"f1", b"f2", b"f2"]
    assert pe[0].is_paired and pe[1].is_paired and not pe[0].is_long
    assert pe.r1.ids.tolist() == [b"f0", b"f1", b"f2"] and pe.r2.ids.tolist() == [b"f0", b"f1", b"f2"]

    # Non-contiguous slice separating f0/R1 (idx 0) and f2/R2 (idx 5) clears PAIR_TAG so orphans never falsely pair
    orphans = pe[[0, 5]]
    assert len(orphans) == 2 and orphans.n_pairs == 0 and orphans.n_templates == 2
    assert orphans[0].mate is ReadMate.R1 and orphans[1].mate is ReadMate.R2
    assert not orphans[0].is_paired and not orphans[1].is_paired

    # Quality filtering: keep_orphans=True retains f1/R1 as singleton; keep_orphans=False drops both mates of f1
    kept_orph = ReadTrimmer(mode="none", min_mean_qual=30.0, keep_orphans=True)(pe)
    assert len(kept_orph) == 5 and kept_orph.n_pairs == 2 and kept_orph.n_templates == 3
    assert kept_orph.unpaired.ids.tolist() == [b"f1"]
    kept_strict = ReadTrimmer(mode="none", min_mean_qual=30.0, keep_orphans=False)(pe)
    assert len(kept_strict) == 4 and kept_strict.n_pairs == 2 and kept_strict.unpaired.ids.tolist() == []

    # Multi-run hybrid sample concat auto-merges run_names and remaps 7-bit RUN_IDs
    ont = Reads.from_parts(
        [b"long0"], [b"ACGT" * 10], [b"I" * 40], chemistry=ReadChemistry.ONT, run_name=b"ont_r10", phred_offset=33
    )
    sample = pe + ont
    assert sample.run_names.tolist() == [b"lane1", b"ont_r10"]
    assert sample.run_ids.tolist() == [0, 0, 0, 0, 0, 0, 1]
    assert sample.is_long_mask.tolist() == [False, False, False, False, False, False, True]
    assert sample.n_pairs == 3 and sample.n_templates == 4

    # .bacz BatchStore round-trip across an odd row_group_size splitting a pair across row groups
    store_path = tmp_path / "hybrid_reads.bacz"
    with BaczWriter(store_path, Reads, row_group_size=3, compress=True) as writer:
        writer.write(sample)
    with BatchStore.open(store_path, Reads) as store:
        reloaded = store[:]
    assert reloaded == sample
    assert reloaded.n_pairs == 3 and reloaded.run_names.tolist() == [b"lane1", b"ont_r10"]


def test_bloom_filter_union_and_paired_fastq_sieve_and_writer(tmp_path: Path) -> None:
    seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=11, w=1, canonical=True)
    kl = Seqs.random(Alphabet.DNA, n_seqs=1, length=80, rng=11)
    ocl = Seqs.random(Alphabet.DNA, n_seqs=1, length=80, rng=22)
    bg = Seqs.random(Alphabet.DNA, n_seqs=2, length=80, rng=33)
    h_kl, h_ocl = seeder(kl).hashes, seeder(ocl).hashes

    bf_kl = BloomFilter.from_hashes(h_kl, fpr=1e-3, expected_items=200)
    bf_ocl = BloomFilter.from_hashes(h_ocl, fpr=1e-3, expected_items=200)
    bf_or = bf_kl | bf_ocl
    bf_union = BloomFilter.union([bf_kl, bf_ocl])
    bf_arrs = BloomFilter.from_hash_arrays([h_kl, h_ocl], fpr=1e-3)
    assert bf_or == bf_union
    for bf in (bf_or, bf_arrs):
        assert bool(bf(h_kl).all()) and bool(bf(h_ocl).all())

    with pytest.raises(ValueError, match="mismatched shape"):
        _ = bf_kl | BloomFilter.from_hashes(h_ocl, fpr=1e-3, expected_items=5000)

    # 3 paired templates: p0 has R1 in KL + R2 in bg (boundary pair), p1 has R1 in bg + R2 in OCL, p2 all bg
    s_kl, s_ocl = bytes(kl[0].seq), bytes(ocl[0].seq)
    s_bg0, s_bg1 = bytes(bg[0].seq), bytes(bg[1].seq)
    r1_fq = (
        f"@p0/1\n{s_kl.decode()}\n+\n{'I' * 80}\n"
        f"@p1 1:N:0:ATCG\n{s_bg0.decode()}\n+\n{'I' * 80}\n"
        f"@p2/1\n{s_bg1.decode()}\n+\n{'I' * 80}\n"
    ).encode()
    r2_fq = (
        f"@p0/2\n{s_bg0.decode()}\n+\n{'H' * 80}\n"
        f"@p1 2:N:0:ATCG\n{s_ocl.decode()}\n+\n{'H' * 80}\n"
        f"@p2/2\n{s_bg1.decode()}\n+\n{'H' * 80}\n"
    ).encode()

    # Plain, .gz, and .zst paired round-trip + OR-gated vs AND-gated Bloom sieving
    for ext in (".fq", ".fq.gz", ".fq.zst"):
        p1, p2 = tmp_path / f"s_R1{ext}", tmp_path / f"s_R2{ext}"
        with FastqReader.from_paired(r1_fq, r2_fq, chemistry=ReadChemistry.ILLUMINA, run_name=b"runA") as rdr:
            full = rdr.load()
        assert len(full) == 6 and full.n_pairs == 3 and full.ids.tolist() == [b"p0", b"p0", b"p1", b"p1", b"p2", b"p2"]
        FastqWriter.to_paired_files(full, p1, p2)

        with FastqReader.from_paired(p1, p2, bloom=bf_arrs, hasher=NtHash2.DNA, k=11, pair_mode="any") as r_any:
            kept_any = r_any.load()
        assert len(kept_any) == 4 and kept_any.n_pairs == 2 and kept_any.r1.ids.tolist() == [b"p0", b"p1"]

        with FastqReader.from_paired(p1, p2, bloom=bf_arrs, hasher=NtHash2.DNA, k=11, pair_mode="both") as r_both:
            kept_both = r_both.load()
        assert len(kept_both) == 0

        # Chunked streaming with odd batch_size rounds up cleanly to preserve pair boundaries
        with FastqReader.from_paired(p1, p2, bloom=bf_arrs, hasher=NtHash2.DNA, k=11, chunk_size=128) as r_st:
            chunks = list(r_st.iter_batches(batch_size=1))
        assert all(len(c) % 2 == 0 and c.n_pairs == len(c) // 2 for c in chunks)
        assert Reads.concat(chunks).ids.tolist() == [b"p0", b"p0", b"p1", b"p1"]

    # Interleaved FASTQ + wrapped multi-line fallback + mate mismatch error
    inter_raw = FastqWriter.to_bytes(full)
    with FastqReader.from_bytes(inter_raw, interleaved=True, bloom=bf_arrs, hasher=NtHash2.DNA, k=11) as r_int:
        assert r_int.load().r1.ids.tolist() == [b"p0", b"p1"]

    wrapped_r1 = f"@w0/1\n{s_kl[:40].decode()}\n{s_kl[40:].decode()}\n+\n{'I' * 40}\n{'I' * 40}\n".encode()
    wrapped_r2 = f"@w0/2\n{s_bg0[:40].decode()}\n{s_bg0[40:].decode()}\n+\n{'H' * 40}\n{'H' * 40}\n".encode()
    with FastqReader.from_paired(wrapped_r1, wrapped_r2, bloom=bf_arrs, hasher=NtHash2.DNA, k=11) as r_w:
        w_kept = r_w.load()
    assert len(w_kept) == 2 and w_kept.n_pairs == 1 and w_kept[0].id == b"w0"

    bad_r2 = f"@wrong/2\n{s_bg0.decode()}\n+\n{'H' * 80}\n".encode()
    with pytest.raises(ValueError, match="mate mismatch"):
        with FastqReader.from_paired(r1_fq, bad_r2) as r_bad:
            r_bad.load()

    # FastqWriter.to_paired_files separates intact pairs and unpaired singletons
    mixed = full + Reads.from_parts([b"u0"], [s_bg0], [b"I" * 80], phred_offset=33)
    out1, out2, out_u = tmp_path / "out1.fq", tmp_path / "out2.fq", tmp_path / "out_u.fq"
    FastqWriter.to_paired_files(mixed, out1, out2, unpaired_dest=out_u)
    assert len(FastqReader.from_file(out1).load()) == 3
    assert len(FastqReader.from_file(out2).load()) == 3
    assert FastqReader.from_file(out_u).load().ids.tolist() == [b"u0"]


def test_template_pseudoaligner_intersect_vs_pool_and_streaming_deconvolve(tmp_path: Path) -> None:
    # Build 3 synthetic loci sharing conserved rmlA (400 bp) plus distinct wzy cores (300 bp)
    parts = Seqs.random(Alphabet.DNA, n_seqs=5, length=400, rng=77)
    rmla = bytes(parts[0].seq)
    wzy1, wzy2, wzy3 = bytes(parts[1].seq)[:300], bytes(parts[2].seq)[:300], bytes(parts[3].seq)[:300]
    flank_bg = bytes(parts[4].seq)
    loci = Seqs.from_parts([b"KL1", b"KL2", b"KL107"], [rmla + wzy1, rmla + wzy2, rmla + wzy3])

    seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=15, w=3, canonical=True)
    index = SeedColorer(names=loci.ids)(seeder(loci))
    bf = index.bloom_filter(fpr=1e-3)

    # Pair A: R1 spans 260 bp of conserved rmlA (many hits in {KL1, KL2, KL107}) + R2 spans 35 bp of wzy1 (few hits in {KL1})
    # Pair B: locus-boundary template (R1 in wzy2, R2 in off-locus flank_bg with 0 hits)
    # Pair C: discordant chimera (R1 in wzy1, R2 in wzy2)
    r1_seqs = [rmla[20:280], wzy2[40:160], wzy1[40:160]]
    r2_seqs = [wzy1[40:75], flank_bg[20:140], wzy2[40:160]]
    r1_b = Reads.from_parts([b"A/1", b"B/1", b"C/1"], r1_seqs, [b"I" * len(s) for s in r1_seqs], phred_offset=33)
    r2_b = Reads.from_parts([b"A/2", b"B/2", b"C/2"], r2_seqs, [b"I" * len(s) for s in r2_seqs], phred_offset=33)
    pe = Reads.from_paired(r1_b, r2_b, chemistry=ReadChemistry.ILLUMINA)
    q_seeds = seeder(pe)
    assert len(q_seeds._read_infos) == len(pe)

    # Intersect mode resolves A -> {KL1}, B -> {KL2} (boundary fallback), drops discordant C
    ecs_inter = Pseudoaligner(min_fraction=0.8, pair_mode="intersect")(q_seeds, index)
    assert ecs_inter.n_queries == 3 and ecs_inter.n_mapped == 2
    rows_inter = {tuple(ecs_inter[i].colors.tolist()): float(ecs_inter[i].count) for i in range(len(ecs_inter))}
    assert rows_inter == {(0,): 1.0, (1,): 1.0}

    # Pool mode on pair A lets conserved R1 hits outweigh diagnostic R2 hits at min_fraction=0.8
    ecs_pool_a = Pseudoaligner(min_fraction=0.8, pair_mode="pool")(q_seeds[:2], index)
    assert ecs_pool_a.n_queries == 1 and ecs_pool_a.n_mapped == 1
    assert ecs_pool_a[0].colors.tolist() == [0, 1, 2]

    # Independent mode treats R1 and R2 as separate queries (6 queries instead of 3 templates)
    ecs_ind = Pseudoaligner(min_fraction=0.8, pair_mode="independent")(q_seeds, index)
    assert ecs_ind.n_queries == 6

    # End-to-end compressed paired FASTQ stream -> Bloom sieve -> Seeder | Pseudoaligner -> merge -> deconvolve (70% KL1, 30% KL2)
    ids1, sq1, ids2, sq2 = [], [], [], []
    for i in range(70):
        ids1.append(f"kl1_{i}/1".encode())
        sq1.append(rmla[10:150])
        ids2.append(f"kl1_{i}/2".encode())
        sq2.append(wzy1[20:160])
    for i in range(30):
        ids1.append(f"kl2_{i}/1".encode())
        sq1.append(rmla[10:150])
        ids2.append(f"kl2_{i}/2".encode())
        sq2.append(wzy2[20:160])
    for i in range(100):
        ids1.append(f"bg_{i}/1".encode())
        sq1.append(flank_bg[:120])
        ids2.append(f"bg_{i}/2".encode())
        sq2.append(flank_bg[120:240])
    p_r1, p_r2 = tmp_path / "meta_R1.fq.gz", tmp_path / "meta_R2.fq.gz"
    FastqWriter.to_file(p_r1, Reads.from_parts(ids1, sq1, [b"I" * len(s) for s in sq1], phred_offset=33))
    FastqWriter.to_file(p_r2, Reads.from_parts(ids2, sq2, [b"I" * len(s) for s in sq2], phred_offset=33))

    pipe = seeder | Pseudoaligner(min_fraction=0.8, pair_mode="intersect").bind_targets(index)
    with FastqReader.from_paired(p_r1, p_r2, bloom=bf, hasher=NtHash2.DNA, k=15, chunk_size=2048) as rdr:
        merged = EquivalenceClasses.merge(pipe.stream(rdr, batch_size=32))
    assert merged.n_queries == 100 and merged.n_mapped == 100
    res = merged.deconvolve(bic_prune=True)
    assert res.n_active == 2
    assert np.allclose(res.proportions, [0.7, 0.3, 0.0], atol=0.02)

    # Non-Bloom native Rust .fq.gz file loading + >64-record chunk-straddling paired pseudoalignment
    with FastqReader.from_file(p_r1) as r_se:
        se_all = r_se.load()
    with FastqReader.from_paired(p_r1, p_r2) as r_pe:
        pe_all = r_pe.load()
    assert len(se_all) == 200 and len(pe_all) == 400
    ecs_chunked = Pseudoaligner(min_fraction=0.8, pair_mode="intersect")(seeder(pe_all), index)
    assert ecs_chunked.n_queries == 200 and ecs_chunked.n_mapped == 100
    assert np.allclose(ecs_chunked.deconvolve(bic_prune=True).proportions, [0.7, 0.3, 0.0], atol=0.02)


def test_interleaved_auto_detection_and_bioio_paired_iter_batches(tmp_path: Path) -> None:
    s1, s2, s3, s4 = b"ATGCGTACGTAGCTAG", b"GCTAGCTACGTACGCA", b"TTGGCCAATTGGCCAA", b"CCAATTGGCCAATTGG"
    q = b"I" * 16
    sra_inter = (
        b"@SRR33236245.1 1 length=16\n" + s1 + b"\n+\n" + q + b"\n"
        b"@SRR33236245.1 2 length=16\n" + s2 + b"\n+\n" + q + b"\n"
        b"@SRR33236245.2 1 length=16\n" + s3 + b"\n+\n" + q + b"\n"
        b"@SRR33236245.2 2 length=16\n" + s4 + b"\n+\n" + q + b"\n"
    )
    want_ids = [b"SRR33236245.1", b"SRR33236245.1", b"SRR33236245.2", b"SRR33236245.2"]

    with FastqReader.from_bytes(sra_inter) as rdr:
        assert rdr.is_paired is True
        loaded = rdr.load()
    assert loaded.n_pairs == 2 and loaded.ids.tolist() == want_ids
    with FastqReader.from_bytes(sra_inter, interleaved=False) as rdr_se:
        assert rdr_se.is_paired is False and rdr_se.load().n_pairs == 0

    for ext, payload in (
        (".fq", sra_inter),
        (".fq.gz", gzip.compress(sra_inter)),
        (".fq.zst", zstd.compress(sra_inter)),
    ):
        p = tmp_path / f"sra_inter{ext}"
        p.write_bytes(payload)
        with FastqReader.from_file(p) as rdr:
            assert rdr.is_paired is True and rdr.load().n_pairs == 2
        with FastqReader.from_file(p) as rdr:
            chunks = list(rdr.iter_batches(batch_size=2))
        assert [len(c) for c in chunks] == [2, 2] and Reads.concat(chunks).n_pairs == 2
        assert BioIO.read_reads(p).n_pairs == 2

    with PeekableReader(BytesIO(sra_inter)) as pr:
        streamed_auto = Reads.concat(BioIO.iter_batches(pr, Reads, batch_size=2))
    assert streamed_auto.n_pairs == 2 and streamed_auto.ids.tolist() == want_ids

    # Positive & negative auto-detection edge cases
    sra_se_4 = b"".join(f"@SRR999.{i} {i} length=16\n{s1.decode()}\n+\n{q.decode()}\n".encode() for i in range(1, 5))
    sra_se_2 = b"".join(f"@SRR999.{i} {i} length=16\n{s1.decode()}\n+\n{q.decode()}\n".encode() for i in range(1, 3))
    sra_dot = (
        b"@SRR999.1.1\n" + s1 + b"\n+\n" + q + b"\n@SRR999.1.2\n" + s2 + b"\n+\n" + q + b"\n"
        b"@SRR999.2.1\n" + s3 + b"\n+\n" + q + b"\n@SRR999.2.2\n" + s4 + b"\n+\n" + q + b"\n"
    )
    casava_ok = (
        b"@inst:1 1:N:0:ATCG\n" + s1 + b"\n+\n" + q + b"\n@inst:1 2:N:0:ATCG\n" + s2 + b"\n+\n" + q + b"\n"
        b"@inst:2 1:N:0:ATCG\n" + s3 + b"\n+\n" + q + b"\n@inst:2 2:N:0:ATCG\n" + s4 + b"\n+\n" + q + b"\n"
    )
    casava_dup = b"@inst:1 1:N:0:ATCG\n" + s1 + b"\n+\n" + q + b"\n@inst:1 1:N:0:ATCG\n" + s2 + b"\n+\n" + q + b"\n"
    sim_dup = b"".join(b"@sim\n" + s1 + b"\n+\n" + q + b"\n" for _ in range(4))
    slash_one = b"@rA/1\n" + s1 + b"\n+\n" + q + b"\n@rA/2\n" + s2 + b"\n+\n" + q + b"\n"
    at_qual = b"@r1\n" + s1 + b"\n+\n" + b"@" * 16 + b"\n@r2\n" + s2 + b"\n+\n" + b"@" * 16 + b"\n"
    odd_hybrid = sra_inter + b"@orphan\n" + s1 + b"\n+\n" + q + b"\n"

    assert FastqReader.parse_bytes(sra_se_4).n_pairs == 0
    assert FastqReader.parse_bytes(sra_se_2).n_pairs == 0
    assert FastqReader.parse_bytes(sra_dot).n_pairs == 2
    assert FastqReader.parse_bytes(casava_ok).n_pairs == 2
    assert FastqReader.parse_bytes(casava_dup).n_pairs == 0
    assert FastqReader.parse_bytes(sim_dup).n_pairs == 0
    assert FastqReader.parse_bytes(slash_one).n_pairs == 1
    assert FastqReader.parse_bytes(at_qual).n_pairs == 0
    assert FastqReader.parse_bytes(odd_hybrid).n_pairs == 0 and len(FastqReader.parse_bytes(odd_hybrid)) == 5
    with pytest.raises(ValueError, match="interleaved"):
        FastqReader.from_bytes(sra_inter, interleaved="bad")  # type: ignore[arg-type]

    # Paired r2 across BioIO.iter_batches, BioIO.read, and BioIO.open_reader + Bloom sieve
    p1, p2 = tmp_path / "pair_R1.fq.gz", tmp_path / "pair_R2.fq.gz"
    r1_b = b"@p0/1\n" + s1 + b"\n+\n" + q + b"\n@p1/1\n" + s3 + b"\n+\n" + q + b"\n"
    r2_b = b"@p0/2\n" + s2 + b"\n+\n" + q + b"\n@p1/2\n" + s4 + b"\n+\n" + q + b"\n"
    p1.write_bytes(gzip.compress(r1_b))
    p2.write_bytes(gzip.compress(r2_b))
    bf = BloomFilter.from_hashes(
        MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=11, w=1, canonical=True)(
            Seqs.from_parts([b"t"], [s1])
        ).hashes,
        fpr=1e-3,
    )
    pe_chunks = list(BioIO.iter_batches(p1, Reads, r2=p2, batch_size=2, bloom=bf, k=11))
    assert len(pe_chunks) == 1 and pe_chunks[0].n_pairs == 1 and pe_chunks[0].r1.ids.tolist() == [b"p0"]
    assert Reads.concat(BioIO.iter_batches(p1, r2=p2, batch_size=2)).n_pairs == 2
    assert BioIO.read(p1, r2=p2).n_pairs == 2
    with BioIO.open_reader(p1, r2=p2) as rdr_pe:
        assert isinstance(rdr_pe, FastqReader) and rdr_pe.is_paired is True and rdr_pe.load().n_pairs == 2
    with pytest.raises(ValueError, match="BioFormat.FASTQ"):
        list(BioIO.iter_batches(p1, Reads, r2=p2, fmt="fasta"))
    with pytest.raises(ValueError, match="expected Reads or Seqs"):
        list(BioIO.iter_batches(p1, Features, r2=p2))
    with pytest.raises(ValueError, match="interleaved=True"):
        list(BioIO.iter_batches(p1, Reads, r2=p2, interleaved=True))
