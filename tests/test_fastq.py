"""Tests for `FastqReader` seeded/dense Bloom sieving, streaming compression, and parser hardening."""

import gzip
import struct
import zlib
from compression import zstd
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from baclib.coloring import EquivalenceClasses
from baclib.hashing import BloomFilter, SplitMix64
from baclib.io.auto import BioIO
from baclib.io.fastq import FastqReader, FastqWriter
from baclib.io.zstd import SeekableZstdFile
from baclib.math.decomposition import Deconvolver
from baclib.seq.align.mapper import MapIndexer
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers import seeds as ks
from baclib.seq.models import Seqs
from baclib.seq.reads.models import ReadChemistry, ReadInfo, Reads

_DNA = Alphabet.DNA


def _reads(ids: list[bytes], seqs: list[bytes], quals: list[bytes] | None = None, **kw: Any) -> Reads:
    return Reads.from_parts(ids, seqs, quals or [b"I" * len(s) for s in seqs], phred_offset=33, **kw)


def _fq(*recs: tuple[bytes, bytes, bytes]) -> bytes:
    return b"".join(b"@" + h + b"\n" + s + b"\n+\n" + q + b"\n" for h, s, q in recs)


def _wfq(h: bytes, s: bytes, q: bytes) -> bytes:
    m = len(s) // 2
    return b"@" + h + b"\n" + s[:m] + b"\n" + s[m:] + b"\n+\n" + q[:m] + b"\n" + q[m:] + b"\n"


def _make_bgzf_bytes(payload: bytes, block_size: int = 32_768) -> bytes:
    out = bytearray()
    for off in range(0, max(len(payload), 1), block_size):
        if not (chunk := payload[off : off + block_size]) and off > 0:
            break
        co = zlib.compressobj(6, zlib.DEFLATED, -zlib.MAX_WBITS)
        cdata = co.compress(chunk) + co.flush()
        hdr = b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x06\x00BC\x02\x00" + struct.pack("<H", 18 + len(cdata) + 7)
        out.extend(hdr + cdata + struct.pack("<II", zlib.crc32(chunk) & 0xFFFFFFFF, len(chunk) & 0xFFFFFFFF))
    return bytes(out + b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x06\x00BC\x02\x00\x1b\x00\x03" + b"\x00" * 9)


def _kept_ids(reads: Reads, seeder: ks.SeederBase, bf: BloomFilter, n: int) -> list[bytes]:
    qs = seeder(reads)
    hits, off, ln = bf(qs.hashes), qs.offsets, qs.lengths
    return [bytes(reads.ids[i]) for i in range(len(reads)) if int(hits[off[i] : off[i] + ln[i]].sum()) >= n]


class TestBloomSievingAndStreaming:
    @pytest.mark.parametrize(
        ("tag", "seeder", "min_hits"),
        [
            ("min_simd_odd", ks.MinimizerSeeder(alphabet=_DNA, hasher=NtHash2, k=15, w=9, canonical=True), 2),
            ("min_even_win", ks.MinimizerSeeder(alphabet=_DNA, hasher=NtHash2, k=15, w=10, canonical=True), 2),
            ("min_dense_w1", ks.MinimizerSeeder(alphabet=_DNA, hasher=NtHash2, k=15, w=1, canonical=True), 3),
            ("min_splitmix", ks.MinimizerSeeder(alphabet=_DNA, hasher=SplitMix64, k=15, w=7, canonical=True), 2),
            ("sync_canon", ks.SyncmerSeeder(alphabet=_DNA, hasher=NtHash2, k=15, s=7, canonical=True), 2),
            ("sync_simd_fwd", ks.SyncmerSeeder(alphabet=_DNA, hasher=NtHash2, k=15, s=7, canonical=False), 2),
            ("randstrobe", ks.RandstrobeSeeder(alphabet=_DNA, hasher=NtHash2, k=13, s=9, w_min=2, w_max=5), 2),
        ],
    )
    def test_seeded_sieve_matches_explicit_seeder_exact(
        self, tmp_path: Path, tag: str, seeder: ks.SeederBase, min_hits: int
    ) -> None:
        targets = Seqs.random(_DNA, n_seqs=2, length=400, seed=700)
        bf = seeder(targets).bloom_filter(fpr=1e-5)
        t0, t1_rc = targets[0].seq.tobytes(), targets.reverse_complement()[1].seq.tobytes()
        decoys = [d.seq.tobytes() for d in Seqs.random(_DNA, n_seqs=4, length=200, seed=701)]
        seqs = [t0[20:220], t1_rc[30:230], t0[10:28], t0[:60] + b"NNN" + t0[63:180], *decoys]
        batch = _reads([f"r{i}".encode() for i in range(8)], seqs)
        exp = _kept_ids(batch, seeder, bf, min_hits)
        assert len(exp) >= 1

        fq_path = tmp_path / f"{tag}.fastq"
        FastqWriter.to_file(fq_path, batch)
        kw: dict[str, Any] = {"bloom": bf, "seeder": seeder, "min_hits": min_hits}
        assert FastqReader.from_file(fq_path, **kw).load().ids.tolist() == exp
        assert FastqReader.parse_bytes(fq_path.read_bytes(), **kw).ids.tolist() == exp
        assert BioIO.read(fq_path, Reads, **kw).ids.tolist() == exp
        assert Reads.concat(list(BioIO.iter_batches(fq_path, Reads, chunk_size=256, **kw))).ids.tolist() == exp

    def test_dense_union_paired_map_index_and_streaming_deconvolve(self, tmp_path: Path) -> None:
        dense_sd = ks.MinimizerSeeder(alphabet=_DNA, hasher=NtHash2, k=11, w=1, canonical=True)
        kl = Seqs.random(_DNA, n_seqs=1, length=80, seed=11)
        ocl = Seqs.random(_DNA, n_seqs=1, length=80, seed=22)
        bg = Seqs.random(_DNA, n_seqs=2, length=80, seed=33)
        h_kl, h_ocl = dense_sd(kl).hashes, dense_sd(ocl).hashes
        bf_kl = BloomFilter.from_hashes(h_kl, fpr=1e-3, expected_items=200)
        bf_ocl = BloomFilter.from_hashes(h_ocl, fpr=1e-3, expected_items=200)
        bf_or, bf_arrs = bf_kl | bf_ocl, BloomFilter.from_hash_arrays([h_kl, h_ocl], fpr=1e-3)
        assert bf_or == BloomFilter.union([bf_kl, bf_ocl])
        assert all(bool(bf(h_kl).all()) and bool(bf(h_ocl).all()) for bf in (bf_or, bf_arrs))
        with pytest.raises(ValueError, match="mismatched shape"):
            _ = bf_kl | BloomFilter.from_hashes(h_ocl, fpr=1e-3, expected_items=5000)

        s_kl, s_ocl, s_bg0, s_bg1 = bytes(kl[0].seq), bytes(ocl[0].seq), bytes(bg[0].seq), bytes(bg[1].seq)
        q1, q2 = b"I" * 80, b"H" * 80
        r1_fq = _fq((b"p0/1", s_kl, q1), (b"p1 1:N:0:ATCG", s_bg0, q1), (b"p2/1", s_bg1, q1))
        r2_fq = _fq((b"p0/2", s_bg0, q2), (b"p1 2:N:0:ATCG", s_ocl, q2), (b"p2/2", s_bg1, q2))
        full = FastqReader.from_paired(r1_fq, r2_fq, chemistry=ReadChemistry.ILLUMINA, run_name=b"runA").load()
        assert np.allclose(full.mean_quals(), [40.0, 39.0] * 3) and bool((full.expected_errors() > 0).all())
        dkw: dict[str, Any] = {"bloom": bf_arrs, "seeder": None, "hasher": NtHash2.DNA, "k": 11}
        for ext in (".fq", ".fq.gz", ".fq.zst"):
            p1, p2 = tmp_path / f"s_R1{ext}", tmp_path / f"s_R2{ext}"
            FastqWriter.to_paired_files(full, p1, p2)
            assert BioIO.read(p1, Reads, r2=p2, pair_mode="any", **dkw).r1.ids.tolist() == [b"p0", b"p1"]
            assert len(FastqReader.from_paired(p1, p2, pair_mode="both", **dkw).load()) == 0
            with FastqReader.from_paired(p1, p2, chunk_size=128, **dkw) as r_st:
                chunks = list(r_st.iter_batches(batch_size=1))
            assert all(len(c) % 2 == 0 and c.n_pairs == len(c) // 2 for c in chunks)
            assert Reads.concat(chunks).ids.tolist() == [b"p0", b"p0", b"p1", b"p1"]

        with FastqReader.from_bytes(FastqWriter.to_bytes(full), **dkw) as r_int:
            assert r_int.is_paired is True and r_int.load().r1.ids.tolist() == [b"p0", b"p1"]
        w_r1 = _wfq(b"miss/1", s_bg0, q1) + _wfq(b"w0/1", s_kl, q1)
        w_r2 = _wfq(b"miss/2", s_bg1, q2) + _wfq(b"w0/2", s_bg0, q2)
        rw = FastqReader.from_paired(w_r1, w_r2, **dkw).load()
        assert rw.r1.ids.tolist() == [b"w0"] and rw.n_pairs == 1
        assert ReadInfo.PAIR_TAG.extract_array(rw.infos).tolist() == [1, 1]

        # MapIndexer(SyncmerSeeder) seeder=idx.seeder + invalid seeder guard
        refs = Seqs.random(_DNA, n_seqs=2, length=600, seed=702)
        idx = MapIndexer(seeder=ks.SyncmerSeeder(alphabet=_DNA, hasher=NtHash2, k=15, s=7, canonical=True))(refs)
        bf_idx, decoy = idx.bloom_filter(fpr=1e-5), Seqs.random(_DNA, n_seqs=1, length=200, seed=703)[0].seq.tobytes()
        sync_fq = tmp_path / "sync.fq"
        FastqWriter.to_file(sync_fq, _reads([b"hit", b"miss"], [refs[0].seq.tobytes()[100:300], decoy]))
        got_sync = FastqReader.from_file(sync_fq, bloom=bf_idx, seeder=idx.seeder, min_hits=2).load()
        assert got_sync.ids.tolist() == [b"hit"]
        with pytest.raises(TypeError, match="Unsupported FastqReader seeder"):
            FastqReader.from_file(sync_fq, bloom=bf_idx, seeder=cast(Any, "not_a_seeder"))

        # Seeded paired/wrapped sieve + streaming seeder=seeder Pseudoaligner EM deconvolution (70% KL1, 30% KL2)
        ps = [bytes(p.seq) for p in Seqs.random(_DNA, n_seqs=5, length=400, seed=77)]
        rmla, w1s, w2s, w3s, bg_s = ps[0], ps[1][:300], ps[2][:300], ps[3][:300], ps[4]
        loci = Seqs.from_parts([b"KL1", b"KL2", b"KL107"], [rmla + w1s, rmla + w2s, rmla + w3s])
        seeder = ks.MinimizerSeeder(alphabet=_DNA, hasher=NtHash2, k=15, w=3, canonical=True)
        index = ks.SeedColorer(names=loci.ids)(seeder(loci))
        bf_loci = index.bloom_filter(fpr=1e-3)

        sq1 = [rmla[10:150]] * 100 + [bg_s[:120]] * 100
        sq2 = [w1s[20:160]] * 70 + [w2s[20:160]] * 30 + [bg_s[120:240]] * 100
        p_r1, p_r2 = tmp_path / "meta_R1.fq.gz", tmp_path / "meta_R2.fq.gz"
        for path, m, seqs in ((p_r1, "1", sq1), (p_r2, "2", sq2)):
            FastqWriter.to_file(path, _reads([f"r{i}/{m}".encode() for i in range(200)], seqs))

        pipe = seeder | ks.Pseudoaligner(min_fraction=0.8, pair_mode="intersect").bind_targets(index)
        with FastqReader.from_paired(p_r1, p_r2, bloom=bf_loci, seeder=seeder, chunk_size=2048) as rdr:
            merged = EquivalenceClasses.merge(pipe.stream(rdr, batch_size=32))
        res = merged.deconvolve(Deconvolver(bic_prune=True))
        assert merged.n_queries == 100 and merged.n_mapped == 100 and res.n_active == 2
        assert np.allclose(res.proportions, [0.7, 0.3, 0.0], atol=0.02)
        sb = FastqReader.from_paired(p_r1, p_r2, bloom=bf_loci, seeder=seeder, min_hits=2, pair_mode="both").load()
        assert len(sb) == 200
        ws = _wfq(b"w0/1", w1s[20:160], b"I" * 140) + _wfq(b"w1/1", bg_s[:120], b"I" * 120)
        got_w = FastqReader.parse_bytes(ws, interleaved=False, bloom=bf_loci, seeder=seeder, min_hits=2)
        assert got_w.ids.tolist() == [b"w0/1"]

    def test_long_read_compression_formats_and_stateful_limits(self, tmp_path: Path) -> None:
        target = Seqs.random(_DNA, n_seqs=1, length=4_000, seed=704)[0].seq.tobytes()
        seeder = ks.MinimizerSeeder(alphabet=_DNA, hasher=NtHash2, k=15, w=9, canonical=True)
        bf = seeder(Seqs.from_parts([b"t"], [target])).bloom_filter(fpr=1e-5)
        raw_l = [Seqs.random(_DNA, n_seqs=1, length=25_000 + i * 500, seed=710 + i)[0].seq.tobytes() for i in range(12)]
        seqs_l = [s[:10_000] + target[:1_500] + s[11_500:] if i % 3 == 0 else s for i, s in enumerate(raw_l)]
        all_reads = _reads([f"ont_{i}".encode() for i in range(12)], seqs_l)
        raw_fq = FastqWriter.to_bytes(all_reads)
        c1, c2 = len(raw_fq) // 3, (2 * len(raw_fq)) // 3
        paths = [tmp_path / n for n in ("l.fq", "lm.fq.gz", "lb.fq.gz", "ls.fq.zst", "lz.fq.zst", "lmf.fq.zst")]
        paths[0].write_bytes(raw_fq)
        paths[1].write_bytes(gzip.compress(raw_fq[:c1]) + gzip.compress(raw_fq[c1:c2]) + gzip.compress(raw_fq[c2:]))
        paths[2].write_bytes(_make_bgzf_bytes(raw_fq, block_size=24_576))
        with SeekableZstdFile(paths[3], "wb", frame_size=32_768) as zf:
            zf.write(raw_fq)
        paths[4].write_bytes(zstd.compress(raw_fq))
        paths[5].write_bytes(zstd.compress(raw_fq[:c1]) + zstd.compress(raw_fq[c1:c2]) + zstd.compress(raw_fq[c2:]))
        exp = [b"ont_0", b"ont_3", b"ont_6", b"ont_9"]
        assert _kept_ids(all_reads, seeder, bf, 20) == exp
        for path in paths:
            got = FastqReader.from_file(path, bloom=bf, seeder=seeder, min_hits=20).load()
            assert got.ids.tolist() == exp
            with FastqReader.from_file(path, bloom=bf, seeder=seeder, min_hits=20, chunk_size=128_000) as rdr_s:
                assert Reads.concat(list(rdr_s.iter_batches(batch_size=2))) == got
        cap_reads, fq = _reads([f"r{i}".encode() for i in range(10)], [b"ACGT" * 25] * 10), tmp_path / "cap.fastq"
        FastqWriter.to_file(fq, cap_reads)
        for kw, cap in (({"limit": 3}, None), ({"max_bases": 250}, 250)):
            got_ids: list[bytes] = []
            with FastqReader.from_file(fq) as rdr:
                while len(chunk := rdr.load(**kw)) > 0:
                    assert cap is None or int(chunk.lengths.sum()) <= cap
                    got_ids.extend(chunk.ids.tolist())
            assert got_ids == cap_reads.ids.tolist()
        with FastqReader.from_file(fq) as rdr, pytest.raises(OverflowError, match="int32 base limit"):
            rdr.load(max_bases=2_147_483_648)


class TestFastqHardening:
    def test_multiframe_zstd_and_truncated_compressed_streams(self, tmp_path: Path) -> None:
        s1, s2, q = b"ACGTACGTACGTACGT" * 4, b"TGCATGCATGCATGCA" * 4, b"I" * 64
        part_a = _fq((b"m0", s1, q), (b"m1", s2, q), (b"m2", s1, q))
        part_b = _fq((b"m3", s2, q), (b"m4", s1, q), (b"m5", s2, q))
        mf_zst = tmp_path / "multiframe.fq.zst"
        mf_bytes = zstd.compress(part_a) + zstd.compress(part_b)
        mf_zst.write_bytes(mf_bytes)
        expected_ids = [f"m{i}".encode() for i in range(6)]
        assert FastqReader.from_file(mf_zst).load().ids.tolist() == expected_ids
        assert FastqReader.parse_bytes(mf_bytes).ids.tolist() == expected_ids
        with FastqReader.from_file(mf_zst) as rdr:
            assert Reads.concat(list(rdr.iter_batches(batch_size=2))).ids.tolist() == expected_ids

        modes: tuple[FastqReader.InterleavedMode, ...] = (False, "auto")
        trunc_gz = tmp_path / "trunc.fq.gz"
        trunc_gz.write_bytes(gzip.compress(part_a + part_b)[:-6])
        for inter in modes:
            with pytest.raises((EOFError, OSError, zlib.error, ValueError)):
                FastqReader.from_file(trunc_gz, interleaved=inter).load()

        trunc_zst = tmp_path / "trunc.fq.zst"
        trunc_zst.write_bytes(zstd.compress(part_a + part_b)[:-6])
        for inter in modes:
            with pytest.raises((zstd.ZstdError, EOFError, OSError, ValueError)):
                FastqReader.from_file(trunc_zst, interleaved=inter).load()

    def test_malformed_records_unequal_pairs_chunked_limit_interleaved_and_empty_bloom(self, tmp_path: Path) -> None:
        s, q = b"ACGTACGT", b"IIIIIIII"
        # Malformed '@' header, missing '+' separator, truncated quality at EOF, and next '@header' not swallowed
        for bad_raw, pat in (
            (b">r0\nACGTACGT\n+\nIIIIIIII\n", "header"),
            (b"@r0\nACGTACGT\n-\nIIIIIIII\n", "missing '\\+'"),
            (b"@r0\nACGTACGT\n+\nIIII\n", "Truncated FASTQ quality"),
            (b"@r1\nACGTACGT\n+\nIIII\n@r22\nTTTTAAAA\n+\nHHHHHHHH\n", "quality length"),
        ):
            with pytest.raises(ValueError, match=pat):
                FastqReader.parse_bytes(bad_raw, interleaved=False)

        # Unequal R1/R2 read counts raise ValueError in both load() and iter_batches()
        r1_three = _fq((b"p0/1", s, q), (b"p1/1", s, q), (b"p2/1", s, q))
        r2_two = _fq((b"p0/2", s, q), (b"p1/2", s, q))
        f1, f2 = tmp_path / "u1.fq", tmp_path / "u2.fq"
        f1.write_bytes(r1_three)
        f2.write_bytes(r2_two)
        for src1, src2 in ((f1, f2), (f2, f1), (r1_three, r2_two)):
            with FastqReader.from_paired(src1, src2) as rdr, pytest.raises(ValueError, match="unequal"):
                rdr.load()
            with FastqReader.from_paired(src1, src2) as rdr, pytest.raises(ValueError, match="unequal"):
                list(rdr.iter_batches(batch_size=2))

        # Small chunk_size=96 with stateful load(limit=3) followed by remaining load()
        eight = _reads([f"c{i}".encode() for i in range(8)], [b"ACGTACGTACGTACGT"] * 8)
        c_fq = tmp_path / "small_chunk.fq"
        FastqWriter.to_file(c_fq, eight)
        with FastqReader.from_file(c_fq, chunk_size=96) as rdr:
            first = rdr.load(limit=3)
            rest = rdr.load()
            eof_empty = rdr.load()
        assert len(first) == 3 and len(rest) == 5 and len(eof_empty) == 0
        assert Reads.concat([first, rest]) == eight

        # interleaved="auto": <64 KiB truncated odd interleaved input, SRA .1/.2 tags, and 2-read duplicate bare ID
        sra_odd = _fq(
            (b"SRR1.1 1", s, q),
            (b"SRR1.1 2", s, q),
            (b"SRR1.2 1", s, q),
            (b"SRR1.2 2", s, q),
            (b"SRR1.3 1", s, q),
        )
        with FastqReader.from_bytes(sra_odd) as rdr:
            assert rdr.is_paired is True
            with pytest.raises(ValueError, match="unequal"):
                rdr.load()
        sra_dot_se = _fq((b"SRR9.1", s, q), (b"SRR9.2", s, q))
        sra_dot_pe = _fq((b"SRR9.1.1", s, q), (b"SRR9.1.2", s, q), (b"SRR9.2.1", s, q), (b"SRR9.2.2", s, q))
        dup_bare_2 = _fq((b"dup", s, q), (b"dup", s, q))
        distinct_bare_4 = _fq((b"rA", s, q), (b"rA", s, q), (b"rB", s, q), (b"rB", s, q))
        assert FastqReader.parse_bytes(sra_dot_se).n_pairs == 0
        assert FastqReader.parse_bytes(sra_dot_pe).n_pairs == 2
        assert FastqReader.parse_bytes(dup_bare_2).n_pairs == 0
        assert FastqReader.parse_bytes(distinct_bare_4).n_pairs == 2

        # min_hits < 1 raises ValueError; empty BloomFilter returns 0 reads cleanly
        with pytest.raises(ValueError, match="min_hits"):
            FastqReader.from_bytes(sra_dot_se, min_hits=0)
        for empty_bf in (BloomFilter(words=np.empty(0, dtype=np.uint64), k_hashes=4), BloomFilter.from_hashes([])):
            assert len(FastqReader.parse_bytes(FastqWriter.to_bytes(eight), bloom=empty_bf, k=11)) == 0
            assert len(FastqReader.from_file(c_fq, bloom=empty_bf, k=11).load()) == 0
