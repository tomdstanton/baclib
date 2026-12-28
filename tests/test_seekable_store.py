r"""Tests for Seekable Zstandard (`SeekableZstdFile`), streaming `.npy(.zst)`, and `.bacz` v2 streaming/codec contracts."""

import io
import os
import threading
from compression import zstd
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from baclib.hashing import UInt64Index
from baclib.interval import Interval, Intervals, Strand
from baclib.io.array import NpyReader, NpyWriter
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczReader, BaczWriter
from baclib.io.base import BioFormat
from baclib.io.store import BatchStore
from baclib.io.zstd import SeekableZstd, SeekableZstdFile
from baclib.seq.annotated import AnnotatedSeq
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.struct import Struct


class _TeePipeWriter(io.RawIOBase):
    """Binary writer forwarding bytes to an OS pipe while mirroring them into a bytearray."""

    def __init__(self, pipe_fp: Any, sink: bytearray) -> None:
        self._fp = pipe_fp
        self._sink = sink

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        raw = bytes(memoryview(data).cast("B"))
        self._sink.extend(raw)
        return int(self._fp.write(raw))

    def flush(self) -> None:
        if not self._fp.closed:
            self._fp.flush()


class _DummyStdStream:
    def __init__(self, payload: bytes = b"") -> None:
        self.buffer = io.BytesIO(payload)


def test_seekable_zstd_file_random_seek_and_stdlib_interop(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    lines = [f">rec_{i:04d}\n".encode() + rng.choice(list(b"ACGT"), size=97).tobytes() + b"\n" for i in range(220)]
    payload = b"".join(lines)
    zst_path = tmp_path / "multi.fna.zst"

    with SeekableZstdFile(zst_path, "wb", level=3, frame_size=2048) as wf:
        wf.write(payload[:5000])
        wf.flush_frame()
        wf.write(payload[5000:])

    assert zstd.decompress(zst_path.read_bytes()) == payload

    with SeekableZstdFile(zst_path, "rb") as rf:
        assert rf.is_seekable_zstd and rf.n_frames >= 10 and rf.uncompressed_size == len(payload)
        assert rf.peek(16).startswith(b">rec_0000\n")
        assert rf.readline(0) == b""
        first_hdr = lines[0].split(b"\n", 1)[0] + b"\n"
        assert rf.readline(5) == first_hdr[:5]
        assert rf.readline() == first_hdr[5:]
        assert rf.read1(32) == payload[len(first_hdr) : len(first_hdr) + 32]
        assert rf.read1(-1) == payload[len(first_hdr) + 32 : len(first_hdr) + 32 + rf._READ_BUF_BYTES]

        for pos, length in ((0, 128), (2040, 250), (4990, 50), (15_123, 4096), (len(payload) - 73, 200)):
            assert rf.seek(pos, io.SEEK_SET) == pos and rf.read(length) == payload[pos : pos + length]

        with pytest.raises(ValueError, match="Negative seek"):
            rf.seek(-1, io.SEEK_SET)
        with pytest.raises(ValueError, match="Negative seek"):
            rf.seek(-(len(payload) + 1), io.SEEK_END)

        rf.seek(-120, io.SEEK_END)
        assert rf.tell() == len(payload) - 120
        buf = bytearray(60)
        assert rf.readinto(buf) == 60 and bytes(buf) == payload[len(payload) - 120 : len(payload) - 60]
        rf.seek(-30, io.SEEK_CUR)
        assert rf.read() == payload[len(payload) - 90 :]

        offs, lens = [12_000, 10, 2045, 10], [700, 45, 90, 45]
        expected = b"".join(payload[o : o + ln] for o, ln in zip(offs, lens, strict=True))
        assert rf.read_ranges(offs, lens).tobytes() == expected

    assert bytes(SeekableZstd.decompress_file(zst_path)) == payload

    legacy_raw = zstd.compress(payload)
    legacy_path = tmp_path / "legacy.zst"
    legacy_path.write_bytes(legacy_raw)
    assert bytes(SeekableZstd.decompress_file(legacy_path)) == payload
    with SeekableZstdFile(legacy_path, "rb") as lf:
        assert not lf.is_seekable_zstd and lf.read1(64) == payload[:64]
        assert lf.read() == payload[64:]
    with SeekableZstdFile(io.BytesIO(legacy_raw), "rb") as bf:
        assert bf.seekable() and bf.read(256) == payload[:256]

    mem_buf = io.BytesIO()
    with SeekableZstdFile(mem_buf, "wb", frame_size=2048) as mf:
        mf.write(payload)
    mem_buf.seek(0)
    with SeekableZstdFile(mem_buf, "rb") as mrf:
        assert mrf.is_seekable_zstd
        mrf.seek(7777)
        assert mrf.read(333) == payload[7777 : 7777 + 333]
    assert SeekableZstd.decompress(SeekableZstd.compress(payload, frame_size=2048)) == payload

    seqs = Seqs.from_parts([b"s1", b"s2"], [b"ACGT" * 20, b"TTAA" * 25])
    comp_blob = seqs.to_bytes(compress=True)
    assert comp_blob[:4] == b"\x28\xb5\x2f\xfd" and Seqs.from_bytes(comp_blob) == seqs


def test_npy_writer_reader_streaming_and_np_load_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    chunks = [rng.standard_normal((n, 20)).astype(np.float32) for n in (37, 0, 115, 64, 19)]
    expected = np.concatenate([c for c in chunks if len(c) > 0], axis=0)

    for out_path, comp in ((tmp_path / "emb.npy.zst", True), (tmp_path / "emb.npy", False)):
        with NpyWriter(out_path, compress=comp, frame_size=2048) as nw:
            for c in chunks:
                nw.write(c)
        raw_bytes = zstd.decompress(out_path.read_bytes()) if comp else out_path.read_bytes()
        np.testing.assert_array_equal(np.load(io.BytesIO(raw_bytes), allow_pickle=False), expected)

        with NpyReader.open(out_path) as nr:
            assert not isinstance(nr, Struct) and nr.is_compressed is comp
            assert nr.shape == expected.shape and nr.dtype == np.float32 and len(nr) == len(expected)
            np.testing.assert_array_equal(nr[0], expected[0])
            np.testing.assert_array_equal(nr[-1], expected[-1])
            np.testing.assert_array_equal(nr[15:180], expected[15:180])
            np.testing.assert_array_equal(nr[10:210:3], expected[10:210:3])
            fancy = [199, 2, 199, 0, -1, 77]
            np.testing.assert_array_equal(nr[fancy], expected[fancy])
            mask = (np.arange(len(expected)) % 5) == 0
            np.testing.assert_array_equal(nr[mask], expected[mask])
            np.testing.assert_array_equal(np.concatenate(list(nr.iter_chunks(50)), axis=0), expected)
            np.testing.assert_array_equal(nr.to_numpy(), expected)
            with pytest.raises(IndexError):
                _ = nr[len(expected)]

    empty_path = tmp_path / "empty.npy.zst"
    with NpyWriter.open(empty_path, dtype=np.int64, inner_shape=(3,)) as ew:
        assert ew.n_rows == 0
    with NpyReader(empty_path) as er:
        assert not isinstance(er, Struct) and er.shape == (0, 3)


def test_bacz_live_pipe_streaming_and_random_access() -> None:
    seqs = Seqs.from_parts(
        [b"KL1_wzy", b"KL1_wzx", b"KL2_galF", b"OCL1_ugd"],
        [b"ATGTCACTTTCG", b"ATGGCTATCGAC", b"ATGAACAAACCA", b"ATGTCGAATTCT"],
    )
    r_fd, w_fd = os.pipe()
    captured = bytearray()
    with os.fdopen(r_fd, "rb", buffering=0) as r_fp, os.fdopen(w_fd, "wb", buffering=0) as w_fp:
        tee = _TeePipeWriter(w_fp, captured)
        writer = BaczWriter(tee, Seqs, row_group_size=2, frame_size=1024, compress=True)
        writer.write(seqs[:2])
        assert writer.n_row_groups == 1 and not writer.closed

        with BioIO.open(r_fp) as rdr:
            assert isinstance(rdr, BaczReader) and rdr.format is BioFormat.BACZ
            it = rdr.iter_batches(batch_size=4096)
            assert next(it) == seqs[:2] and not writer.closed

            writer.write(seqs[2:])
            writer.close()
            w_fp.close()

            assert next(it) == seqs[2:] and next(it, None) is None

    with BatchStore.from_bytes(bytes(captured), Seqs) as store:
        assert not isinstance(store, Struct) and store.n_row_groups == 2 and len(store) == 4
        assert store.read_column("lengths").tolist() == [12, 12, 12, 12]
        assert store[b"KL2_galF"].seq.tobytes() == b"ATGAACAAACCA" and store[1:3] == seqs[1:3]


def test_bacz_bioio_stdio_coercions_generators_and_struct_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert BioFormat.BACZ == "bacz" and BioFormat.resolve("bacz") is BioFormat.BACZ
    assert BioFormat.from_path("cohort.bacz") is BioFormat.BACZ
    assert BioFormat.BACZ.reader_cls is BaczReader and BioFormat.BACZ.writer_cls is BaczWriter

    seqs = Seqs.from_parts([b"c1", b"c2", b"c3"], [b"ATGCGTAC", b"GCTAGCTA", b"TTAACCGG"])
    bacz_path = tmp_path / "streamed.bacz"
    n_bytes = BioIO.write(bacz_path, (seqs[i : i + 1] for i in range(len(seqs))), row_group_size=2)
    assert n_bytes == bacz_path.stat().st_size and n_bytes > 0
    assert BioIO.sniff(bacz_path) is BioFormat.BACZ
    assert BioIO.read(bacz_path) == seqs and BioIO.read(bacz_path, Seqs, limit=2) == seqs[:2]
    assert [len(c) for c in BioIO.iter_batches(bacz_path, Seqs, batch_size=2)] == [2, 1]

    ivs = Intervals(np.array([10, 50], np.int32), np.array([40, 120], np.int32), np.array([1, -1], np.int8))
    iv_bytes = BioIO.to_bytes(ivs, fmt="bacz")
    assert BioIO.sniff(iv_bytes) is BioFormat.BACZ and BioIO.read(iv_bytes, Intervals) == ivs
    assert list(BioIO.iter_batches(iv_bytes, Intervals, batch_size=1)) == [ivs[:1], ivs[1:]]

    feat = Feature(FeatureKey.CDS, Interval(0, 8, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"wzy"}))
    ann_bacz = BioIO.to_bytes(
        AnnotatedSeq(seqs[0], Features.from_list([feat]), is_circular=True).to_batch(), fmt="bacz"
    )
    assert BioIO.read(ann_bacz, Seqs) == seqs[:1] and len(BioIO.read(ann_bacz, Features)) == 1

    assert all(BioIO.is_stdin(s) and BioFormat.from_path(s) is None for s in ("-", "/dev/stdin", Path("/dev/stdin")))
    assert all(BioIO.is_stdout(s) and BioFormat.from_path(s) is None for s in ("-", "/dev/stdout", Path("/dev/stdout")))
    assert not any(
        BioIO.is_stdin(s) or BioIO.is_stdout(s) for s in ("stdin", "stdout", Path("stdin"), "a.bacz", io.BytesIO())
    )
    with pytest.raises(TypeError, match="Cannot sniff stdin"):
        BioIO.sniff("/dev/stdin")
    with pytest.raises(ValueError, match="both R1 and R2"):
        BioIO.open_reader("-", r2="/dev/stdin")

    fake_in = _DummyStdStream(BioIO.to_bytes(seqs, fmt="bacz"))
    fake_out = _DummyStdStream()
    monkeypatch.setattr("sys.stdin", fake_in)
    monkeypatch.setattr("sys.stdout", fake_out)
    for in_s, out_s in (("-", "-"), ("/dev/stdin", "/dev/stdout")):
        fake_in.buffer.seek(0)
        fake_out.buffer = io.BytesIO()
        with BioIO.open(in_s) as st_in:
            assert st_in.format is BioFormat.BACZ
            from_in = st_in.load()
        assert from_in == seqs and not fake_in.buffer.closed
        BioIO.write(out_s, from_in, fmt="bacz")
        assert not fake_out.buffer.closed and BioIO.read(fake_out.buffer.getvalue(), Seqs) == seqs
    fake_in.buffer.seek(0)
    with BaczReader.from_file("/dev/stdin") as direct_rdr:
        assert direct_rdr.load() == seqs and not fake_in.buffer.closed

    scalar_idx = UInt64Index.build(np.array([11, 22, 33], dtype=np.uint64))
    scalar_blob = scalar_idx.to_bytes()
    assert UInt64Index.from_bytes(scalar_blob) == scalar_idx
    with pytest.raises(TypeError, match="scalar Struct"):
        BioIO.read(scalar_blob)
    with pytest.raises(TypeError, match="scalar Struct"):
        list(BioIO.iter_batches(scalar_blob))
    with pytest.raises(TypeError, match="scalar Struct"):
        BatchStore.from_bytes(scalar_blob)
    with pytest.raises(TypeError, match="scalar Struct"):
        BioIO.write(tmp_path / "bad.bacz", scalar_idx)


def test_bacz_atomic_writes_and_error_cleanup(tmp_path: Path) -> None:
    p = tmp_path / "cohort.bacz"
    orig = Seqs.from_parts([b"KL1"], [b"ATGCGTACGT"])
    other = Seqs.from_parts([b"KL2", b"KL3"], [b"GGGGCCCCAA", b"TTTTAAAACC"])
    orig.save(p)
    assert Seqs.load(p) == orig

    with pytest.raises(RuntimeError, match="boom"):
        with BaczWriter(p, Seqs, row_group_size=1) as w:
            w.write(other[:1])
            raise RuntimeError("boom")

    assert Seqs.load(p) == orig
    assert [f.name for f in tmp_path.iterdir() if f.name.endswith(".tmp")] == []


def test_bacz_pipe_draining_early_exit_and_adaptive_frame_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    small = Seqs.from_parts([b"c1", b"c2"], [b"ATGCGTAC", b"GCTAGCTA"])
    for dest, fs, exp in (
        (tmp_path / "r.bacz", None, 65_536),
        (io.BytesIO(), None, 65_536),
        (tmp_path / "e.bacz", 4096, 4096),
    ):
        with BaczWriter(dest, Seqs, frame_size=fs) as w:
            assert w.frame_size == exp
    for target in ("pipe", "-", "/dev/stdout"):
        r_fd, w_fd = os.pipe()
        with os.fdopen(r_fd, "rb") as r_fp, os.fdopen(w_fd, "wb") as w_fp:
            if target != "pipe":
                monkeypatch.setattr("sys.stdout", type("_Std", (), {"buffer": w_fp})())
            with BaczWriter(w_fp if target == "pipe" else target, Seqs) as w:
                assert w.frame_size == BaczWriter.PIPE_FRAME_SIZE == 1_048_576
                w.write(small)
            w_fp.close()
            if target == "pipe":
                with SeekableZstdFile(r_fp, "rb") as pf:
                    assert not pf.seekable() and BaczReader(pf).load() == small
            else:
                assert BioIO.read(r_fp, Seqs) == small

    rng = np.random.default_rng(7)
    blocks = [rng.choice(list(b"ACGT"), size=10_240).tobytes() for _ in range(8)]
    seqs = Seqs.from_parts([f"s{i}".encode() for i in range(1024)], [blocks[i & 7] for i in range(1024)])

    def _writer(fd: int, errs: list[BaseException]) -> None:
        try:
            with os.fdopen(fd, "wb") as w_fp, BaczWriter(w_fp, Seqs, row_group_size=256, frame_size=1024, level=1) as w:
                w.write(seqs)
        except BaseException as exc:
            errs.append(exc)

    for mode in ("-", "/dev/stdin", "pipe_fh"):
        r_fd, w_fd = os.pipe()
        errors: list[BaseException] = []
        thread = threading.Thread(target=_writer, args=(w_fd, errors), daemon=True)
        thread.start()
        with os.fdopen(r_fd, "rb") as r_fp:
            if mode == "pipe_fh":
                got = BioIO.read(r_fp, Seqs)
                assert r_fp.closed
            else:
                monkeypatch.setattr("sys.stdin", type("_Std", (), {"buffer": r_fp})())
                if mode == "-":
                    got = BioIO.read("-", Seqs)
                else:
                    with BioIO.open_reader("/dev/stdin") as rdr:
                        got = Seqs.concat(list(rdr.iter_batches()))
                assert not r_fp.closed
        thread.join(timeout=30)
        assert not thread.is_alive() and errors == [] and got == seqs

    r_fd, w_fd = os.pipe()
    with os.fdopen(r_fd, "rb") as r_fp, os.fdopen(w_fd, "wb", buffering=0) as w_fp:
        w = BaczWriter(w_fp, Seqs, row_group_size=1, frame_size=1024, level=1)
        w.write(seqs[:1])
        assert BioIO.read(r_fp, Seqs, limit=1) == seqs[:1]
        with pytest.raises(BrokenPipeError):
            w.close()
