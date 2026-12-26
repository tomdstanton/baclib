r"""Tests for zero-copy DLPack ingestion, `to_jax`/`to_torch`/`to_mlx`, `from_tensors`, `Padded`, and `Tokenizer`."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from baclib.graph.models import Graphs
from baclib.interval import Intervals, Strand
from baclib.io.bacz import BaczWriter
from baclib.io.store import BatchStore
from baclib.math.sparse import CSRMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.orf import OrfFinder, Translator
from baclib.seq.tokenize import Tokenizer
from baclib.struct import Padded, PaddedRow, Struct
from baclib.tensor import Tensors
from baclib.types import Types


class _CpuDlpack:
    def __init__(self, arr: np.ndarray[Any, Any]) -> None:
        self._arr = np.ascontiguousarray(arr)

    def __dlpack__(self, **kwargs: Any) -> Any:
        return self._arr.__dlpack__(**kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        return (1, 0)


class _DeviceTensor:
    def __init__(self, arr: np.ndarray[Any, Any], device: str = "cuda") -> None:
        self._arr = np.array(arr, copy=True)
        self.device = device
        self.dtype = self._arr.dtype
        self.shape = self._arr.shape

    def detach(self) -> _DeviceTensor:
        return self

    def cpu(self) -> _DeviceTensor:
        return self

    def to(self, device: Any) -> _DeviceTensor:
        return _DeviceTensor(self._arr, str(device))

    def numpy(self) -> np.ndarray[Any, Any]:
        return self._arr


class _MetaRecord(Struct):
    acc: bytes
    label: str
    strand: Strand
    scores: Types.Float32Array


def _mock_jax(x64: bool) -> ModuleType:
    mod: Any = ModuleType("jax")
    mod.config = SimpleNamespace(jax_enable_x64=x64)

    def device_put(arr: Any, device: Any = None) -> Any:
        out = np.asarray(arr)
        if not x64 and out.dtype == np.float64:
            out = out.astype(np.float32)
        if not x64 and out.dtype == np.int64:
            out = out.astype(np.int32)
        return _CpuDlpack(out)

    mod.device_put = device_put
    return mod


def _mock_torch() -> ModuleType:
    mod: Any = ModuleType("torch")

    class _Dev:
        def __init__(self, spec: Any) -> None:
            self.type = str(spec).split(":", 1)[0]

    def from_numpy(arr: np.ndarray[Any, Any]) -> _DeviceTensor:
        assert arr.flags.writeable, "PyTorch CPU handoff must receive a writable array"
        return _DeviceTensor(arr, device="cpu")

    def tensor(arr: Any, device: Any = None) -> _DeviceTensor:
        return _DeviceTensor(np.asarray(arr), device=str(device or "cpu"))

    mod.device = _Dev
    mod.from_numpy = from_numpy
    mod.tensor = tensor
    return mod


def _mock_mlx() -> tuple[ModuleType, ModuleType]:
    root: Any = ModuleType("mlx")
    core: Any = ModuleType("mlx.core")
    core.array = lambda arr: _CpuDlpack(np.asarray(arr))
    root.core = core
    return root, core


class TestDlpackAndTensorBridge:
    def test_zero_copy_cpu_dlpack_and_device_fallback(self) -> None:
        raw_s = np.array([10, 100], dtype=np.int32)
        raw_e = np.array([50, 250], dtype=np.int32)
        raw_st = np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8)
        iv = Intervals(
            starts=cast(Any, _CpuDlpack(raw_s)),
            ends=cast(Any, _CpuDlpack(raw_e)),
            strands=cast(Any, _DeviceTensor(raw_st)),
        )
        assert np.shares_memory(iv.starts, raw_s)
        assert not iv.starts.flags.writeable
        assert iv.ends.tolist() == [50, 250] and iv.strands.tolist() == [1, -1]

    def test_to_jax_32bit_and_64bit_roundtrip(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "jax", _mock_jax(x64=False))
        seqs = Seqs.from_parts([b"c0", b"dnaA", b"recA", b"c3"], [b"AAAA", b"ACGTACGT", b"GGTT", b"CCCC"])
        sub = seqs[1:3]
        j_sub = sub.to_jax()
        assert type(j_sub) is Tensors.tuple_type(Seqs)
        assert j_sub.ids._arr.dtype == np.uint8 and j_sub.ids._arr.shape == (2, 4)
        assert j_sub.seqs._arr.shape == (12,) and j_sub.offsets._arr.tolist() == [0, 8]
        assert Seqs.from_tensors(j_sub) == sub
        assert Seqs.from_tensors(j_sub._asdict()) == sub

        seeds = MinimizerSeeder(k=5, w=3)(sub)
        j_seeds = seeds.to_jax()
        assert j_seeds.hashes._arr.dtype == np.uint32 and j_seeds.hashes._arr.shape == (seeds.total_elements, 2)
        assert type(seeds).from_tensors(j_seeds) == seeds

        rec = _MetaRecord(
            acc=b"NC_000913.3",
            label="dnaA",
            strand=Strand.REVERSE,
            scores=np.array([1.0, 2.5], dtype=np.float32),
        )
        assert _MetaRecord.from_tensors(rec.to_jax()) == rec

        monkeypatch.setitem(sys.modules, "jax", _mock_jax(x64=True))
        j_seeds64 = seeds.to_jax()
        assert j_seeds64.hashes._arr.dtype == np.uint64 and j_seeds64.hashes._arr.ndim == 1
        assert type(seeds).from_tensors(j_seeds64) == seeds

    def test_to_torch_and_to_mlx_dtype_policies_and_graphs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "torch", _mock_torch())
        mlx_root, mlx_core = _mock_mlx()
        monkeypatch.setitem(sys.modules, "mlx", mlx_root)
        monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)

        seqs = Seqs.from_parts([b"s1", b"s2"], [b"ACGTACGTAC", b"TGCATGCATG"])
        seeds = MinimizerSeeder(k=5, w=3)(seqs)
        t_cpu = seeds.to_torch()
        assert t_cpu.hashes.dtype == np.int64 and t_cpu.positions.dtype == np.int64 and t_cpu.hashes.device == "cpu"
        assert type(seeds).from_tensors(t_cpu) == seeds
        t_gpu = seeds.to_torch(device="cuda")
        assert t_gpu.hashes.device == "cuda" and type(seeds).from_tensors(t_gpu) == seeds

        csr = CSRMatrix.from_coo(2, 2, [0, 1], [1, 0], [1.25, 2.5])
        m_gpu = csr.to_mlx()
        assert m_gpu.values._arr.dtype == np.float32
        assert np.allclose(CSRMatrix.from_tensors(m_gpu).values, csr.values)
        m_cpu = csr.to_mlx(device="cpu")
        assert m_cpu.values._arr.dtype == np.float64 and CSRMatrix.from_tensors(m_cpu) == csr

        g = Graphs.concat(
            [
                Graphs.from_coo(2, [0], [1], directed=True),
                Graphs.from_coo(3, [0, 1], [1, 2], directed=True),
                Graphs.from_coo(2, [0], [1], directed=True),
            ]
        )
        sub_g = g[1:3]
        assert sub_g.graph_indices.tolist() == [0, 0, 0, 1, 1]
        t_g = sub_g.to_torch()
        assert t_g.node_types.shape == (5,) and t_g.node_offsets._arr.tolist() == [0, 3, 5]
        assert Graphs.from_tensors(t_g) == sub_g


class TestPaddedAndTokenizer:
    def test_segment_ids_pad_and_padded_batch(self) -> None:
        seqs = Seqs.from_parts([b"a", b"b", b"c"], [b"ACG", b"", b"TGCA"])
        assert seqs.segment_ids.tolist() == [0, 0, 0, 2, 2, 2, 2]
        assert seqs[1:].segment_ids.tolist() == [1, 1, 1, 1]

        pad = seqs.pad(max_len=3, pad_value=ord("N"))
        assert isinstance(pad, Padded) and pad.width == 3 and len(pad) == 3
        assert pad.lengths.tolist() == [3, 0, 3]
        assert pad.values[0].tobytes() == b"ACG"
        assert pad.values[1].tobytes() == b"NNN" and not pad.mask[1].any()
        assert pad.values[2].tobytes() == b"TGC" and pad.mask[2].all()
        assert len(pad[2]) == 3 and pad[2].values.tobytes() == b"TGC"

        row = PaddedRow(values=np.array([1.5, 2.5, 0.0], dtype=np.float32), length=2)
        assert row.values.dtype == np.float32 and row.mask.tolist() == [True, True, False]

        seeds = MinimizerSeeder(k=4, w=2)(seqs)
        p_u64 = seeds.pad("hashes", max_len=2, pad_value=0)
        assert p_u64.values.dtype == np.uint64 and p_u64.values.shape == (3, 2)
        assert Padded.from_arrow(p_u64) == p_u64

    def test_tokenize_pipeline_and_bacz_store(self, tmp_path: Path) -> None:
        contigs = Seqs.from_parts([b"c1", b"c2"], [b"CCATGGCTGCTGCTGCTTAACC", b"ATGAAAGGGCCCTAG"])
        toks = contigs.tokenize(Alphabet.DNA, max_len=6)
        assert toks.values.dtype == np.uint8 and toks.values.shape == (2, 6)
        assert toks.lengths.tolist() == [6, 6] and toks.mask.all()

        dyn_tok = Tokenizer(alphabet=Alphabet.AMINO)
        assert not dyn_tok.is_streamable
        fixed_tok = Tokenizer(alphabet=Alphabet.AMINO, max_len=8)
        assert fixed_tok.is_streamable

        pipe = OrfFinder(min_length=12, include_partial=False) | Translator(to_stop=True, init_met=True) | fixed_tok
        direct = pipe(contigs)
        assert direct.values.shape == (len(direct), 8) and len(direct) >= 2
        assert int(direct.values[0, int(direct.lengths[0])]) == len(Alphabet.AMINO) + 1

        out_path = tmp_path / "toks.bacz"
        with BaczWriter(out_path, Padded, row_group_size=1) as w:
            w.write(Padded.empty())
            for chunk in pipe.stream([contigs[:1], contigs[1:]]):
                w.write(chunk)
        with BatchStore.open(out_path, Padded) as store:
            assert len(store) == len(direct)
            assert store[:] == direct

    def test_live_jax_if_installed(self) -> None:
        jax = pytest.importorskip("jax")
        iv = Intervals(
            starts=np.array([10, 50], dtype=np.int32),
            ends=np.array([30, 90], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
        )
        fn = jax.jit(lambda x: x._replace(starts=x.starts + 5))
        out = Intervals.from_tensors(fn(iv.to_jax()))
        assert out.starts.tolist() == [15, 55]

    def test_live_torch_if_installed(self) -> None:
        pytest.importorskip("torch")
        iv = Intervals(
            starts=np.array([10, 50], dtype=np.int32),
            ends=np.array([30, 90], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
        )
        t = iv.to_torch()
        assert Intervals.from_tensors(t._replace(starts=t.starts + 5)).starts.tolist() == [15, 55]

    def test_live_mlx_if_installed(self) -> None:
        pytest.importorskip("mlx.core")
        iv = Intervals(
            starts=np.array([10, 50], dtype=np.int32),
            ends=np.array([30, 90], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
        )
        m = iv.to_mlx()
        assert Intervals.from_tensors(m._replace(starts=m.starts + 5)).starts.tolist() == [15, 55]
