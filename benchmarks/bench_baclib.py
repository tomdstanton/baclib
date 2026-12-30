r"""[pytest-benchmark](https://pytest-benchmark.readthedocs.io/) regression suite, zero-copy footprint audit, and `docs/assets/benchmarks/summary.json` exporter for baclib."""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from baclib.graph.clustering import LeidenClusterer, MarkovClusterer
from baclib.graph.matching import SparseFAQ
from baclib.graph.models import Graphs
from baclib.interval import Interval, Intervals, Strand
from baclib.io.bacz import BaczWriter
from baclib.io.bed import BedWriter
from baclib.io.store import BatchStore
from baclib.math.sparse import CSRMatrix
from baclib.phylo.inference import UPGMA
from baclib.phylo.models import DistanceMatrices
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.hmm import HmmAligner, HmmProfiles
from baclib.seq.align.motif import MotifScanner
from baclib.seq.align.pairwise import PairwiseAligner, PairwiseSearcher
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.clustering import AlignerClusterer
from baclib.seq.gene import GeneFinder
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.kmers.sketches import FracMinHashSketcher
from baclib.seq.models import Feature, FeatureKey, Features, Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.reads.models import Reads
from baclib.struct import Struct

BENCHMARK_SUMMARY_PATH = Path(__file__).resolve().parents[1] / "docs" / "assets" / "benchmarks" / "summary.json"


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """Immutable specification of a single pytest-benchmark kernel case."""

    case_id: str
    name: str
    short_name: str
    category: str
    description: str
    work_units: float
    unit_label: str
    max_median_ms: float


@dataclass(frozen=True, slots=True)
class BenchmarkMetric:
    """Immutable statistical summary extracted from pytest-benchmark JSON output."""

    case: BenchmarkCase
    median_ms: float
    iqr_ms: float
    mean_ms: float
    min_ms: float
    p95_ms: float
    ops_per_sec: float
    throughput_str: str


@dataclass(frozen=True, slots=True)
class ArchitectureFootprint:
    """Memory, immutability, and read-only SoA audit entry for a core baclib class."""

    struct_name: str
    module_name: str
    tier: str
    role: str
    size_bytes: int
    is_frozen: bool
    has_slots: bool
    arrays_readonly: bool


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Aggregated benchmark suite report serialized to `docs/assets/benchmarks/summary.json`."""

    python_version: str
    platform_label: str
    cpu_brand: str
    threads: int
    metrics: tuple[BenchmarkMetric, ...]
    footprints: tuple[ArchitectureFootprint, ...]


class BenchmarkSuite:
    """Canonical registry of baclib benchmarks, footprint audits, and summary JSON serialization."""

    CASES: ClassVar[tuple[BenchmarkCase, ...]] = (
        BenchmarkCase(
            case_id="soa_zero_copy_slice",
            name="SoA Slice & View Cursor Sweep",
            short_name="SoA Slice & View Sweep",
            category="SoA & FFI",
            description="Zero-copy `Seqs[100:1100]` slice plus 1,000 `Seq` `View` cursor traversals.",
            work_units=0.001,
            unit_label="M views/s",
            max_median_ms=25.0,
        ),
        BenchmarkCase(
            case_id="minimizer_seeder",
            name="MinimizerSeeder (simd-minimizers)",
            short_name="MinimizerSeeder (5 Mb)",
            category="K-mers & Sketches",
            description="Canonical DNA minimizers (`k=15, w=10`) across 5 x 1 Mb replicons (5 Mb).",
            work_units=5.0,
            unit_label="Mb/s",
            max_median_ms=250.0,
        ),
        BenchmarkCase(
            case_id="fracminhash_filter_pairs",
            name="FracMinHashSketcher & Inverted Index",
            short_name="FracMinHash + Inverted Index",
            category="K-mers & Sketches",
            description="`FracMinHashSketcher` (`k=15, scaled=20`) + `Sketches.filter_pairs(metric='ani')` across 64 x 50 kb contigs (3.2 Mb).",
            work_units=3.2,
            unit_label="Mb/s",
            max_median_ms=250.0,
        ),
        BenchmarkCase(
            case_id="suffix_array_repeats",
            name="SuffixArray (SA-IS) & Supermaximal Repeats",
            short_name="SuffixArray (SA-IS) + Repeats",
            category="Suffix & Exact",
            description="SA-IS + Kasai LCP + BWT construction and `repeats(mode='supermaximal')` across 4 x 50 kb contigs (200 kb).",
            work_units=0.2,
            unit_label="Mb/s",
            max_median_ms=300.0,
        ),
        BenchmarkCase(
            case_id="motif_scanner",
            name="MotifScanner (SimdLut16 + TFM-PVALUE)",
            short_name="MotifScanner (TFM-PVALUE)",
            category="Alignment & HMM",
            description="Two-strand SimdLut16 PWM scan across 10 motifs x 250 kb DNA replicon (2.5 motif-Mb).",
            work_units=2.5,
            unit_label="motif-Mb/s",
            max_median_ms=250.0,
        ),
        BenchmarkCase(
            case_id="pairwise_block_aligner",
            name="PairwiseAligner (block-aligner SIMD)",
            short_name="PairwiseAligner (block-aligner)",
            category="Alignment & HMM",
            description="Adaptive SIMD block-aligner with CIGAR traceback on 100 x 500 bp DNA pairs (~5% divergence).",
            work_units=100.0,
            unit_label="pairs/s",
            max_median_ms=250.0,
        ),
        BenchmarkCase(
            case_id="pairwise_wfa2",
            name="PairwiseAligner (WFA2 Exact)",
            short_name="PairwiseAligner (WFA2 Exact)",
            category="Alignment & HMM",
            description="Exact gap-affine wavefront alignment (WFA2) with CIGAR traceback on 500 x 500 bp DNA pairs (~5% divergence).",
            work_units=500.0,
            unit_label="pairs/s",
            max_median_ms=250.0,
        ),
        BenchmarkCase(
            case_id="pairwise_farrar_search",
            name="PairwiseSearcher (Farrar SIMD)",
            short_name="PairwiseSearcher (Farrar)",
            category="Alignment & HMM",
            description="Striped SIMD BLOSUM62 database search across 10 x 500 proteins (300 aa, 0.45 Gcells).",
            work_units=0.45,
            unit_label="GCUPS",
            max_median_ms=250.0,
        ),
        BenchmarkCase(
            case_id="hmm_aligner_search",
            name="HmmAligner (HMMER 3.4 SIMD)",
            short_name="HmmAligner (HMMER 3.4)",
            category="Alignment & HMM",
            description="Full MSV -> Bias -> Viterbi -> Forward -> Domaindef cascade across 4 HMMs x 250 proteins (250 aa).",
            work_units=1000.0,
            unit_label="cmp/s",
            max_median_ms=350.0,
        ),
        BenchmarkCase(
            case_id="gene_finder_meta",
            name="GeneFinder (Prodigal v2.6.3 Meta)",
            short_name="GeneFinder (Prodigal Meta)",
            category="Gene & Genome",
            description="Vendored Prodigal v2.6.3 SIMD metagenomic ORF prediction across 4 x 25 kb contigs (100 kb).",
            work_units=0.1,
            unit_label="Mb/s",
            max_median_ms=350.0,
        ),
        BenchmarkCase(
            case_id="csr_spgemm_similarity",
            name="CSRMatrix SpGEMM & Jaccard Normalization",
            short_name="CSRMatrix SpGEMM + Jaccard",
            category="Sparse & Graph",
            description="Parallel Gustavson `A @ A.T` + fused `normalize_similarity(metric='jaccard')` on an 800 x 1,600 sparse matrix.",
            work_units=800.0,
            unit_label="rows/s",
            max_median_ms=200.0,
        ),
        BenchmarkCase(
            case_id="sparse_faq_matching",
            name="SparseFAQ Attributed Graph Matching",
            short_name="SparseFAQ Graph Matching",
            category="Sparse & Graph",
            description="Frank-Wolfe sparse QAP matching (`max_iter=20`) across 16 pairs of 32-gene attributed synteny graphs.",
            work_units=16.0,
            unit_label="pairs/s",
            max_median_ms=250.0,
        ),
        BenchmarkCase(
            case_id="leiden_clustering",
            name="LeidenClusterer (Native 3-Phase)",
            short_name="LeidenClusterer (3-Phase)",
            category="Sparse & Graph",
            description="Multi-level Leiden modularity optimization on a 2,000-node sparse undirected graph.",
            work_units=2000.0,
            unit_label="nodes/s",
            max_median_ms=250.0,
        ),
        BenchmarkCase(
            case_id="mcl_clustering",
            name="MarkovClusterer (Sparse MCL)",
            short_name="MarkovClusterer (Sparse MCL)",
            category="Sparse & Graph",
            description="Column-pruned sparse Markov Clustering (`inflation=2.0`) on an 800-node undirected graph.",
            work_units=800.0,
            unit_label="nodes/s",
            max_median_ms=350.0,
        ),
        BenchmarkCase(
            case_id="upgma_kodama",
            name="UPGMA (kodama FastCluster)",
            short_name="UPGMA (kodama FastCluster)",
            category="Phylogenetics",
            description="$O(N^2)$ nearest-neighbor-chain hierarchical clustering on a 500 x 500 distance matrix.",
            work_units=500.0,
            unit_label="taxa/s",
            max_median_ms=150.0,
        ),
        BenchmarkCase(
            case_id="bacz_seekable_store",
            name="Seekable Zstd .bacz Store Round-Trip",
            short_name="Seekable .bacz Store",
            category="Columnar & Bio I/O",
            description="Write 1,000 x 1 kb `Seqs` (1 Mb, 4 Row Groups) via `BaczWriter`, open `BatchStore`, project `lengths`, and slice `store[500:520]`.",
            work_units=1.0,
            unit_label="Mb/s",
            max_median_ms=250.0,
        ),
        BenchmarkCase(
            case_id="tsv_bed_writer",
            name="BedWriter (Rayon TabularWriter)",
            short_name="BedWriter (Rayon TabularWriter)",
            category="Columnar & Bio I/O",
            description="Rayon-parallel `BedWriter.to_bytes` formatting 25,000 genomic intervals to BED3.",
            work_units=25_000.0,
            unit_label="rows/s",
            max_median_ms=150.0,
        ),
    )
    CASE_MAP: ClassVar[dict[str, BenchmarkCase]] = {c.case_id: c for c in CASES}

    @classmethod
    def run_case(cls, benchmark: Any, case_id: str, fn: Callable[[], object]) -> None:
        """Execute a single benchmark under `pytest-benchmark` and assert its hard ceiling budget."""
        case = cls.CASE_MAP[case_id]
        benchmark.group = case.category
        benchmark.extra_info["case_id"] = case.case_id
        benchmark.extra_info["name"] = case.name
        benchmark.extra_info["category"] = case.category
        benchmark.extra_info["description"] = case.description
        benchmark.extra_info["work_units"] = case.work_units
        benchmark.extra_info["unit_label"] = case.unit_label
        benchmark.extra_info["max_median_ms"] = case.max_median_ms
        benchmark(fn)
        if benchmark.stats is not None:
            median_ms = benchmark.stats.stats.median * 1_000.0
            eff_threads = max(int(os.environ.get("BACLIB_THREADS") or os.cpu_count() or 1), 1)
            budget_ms = case.max_median_ms * max(1.0, 4.0 / float(eff_threads))
            assert median_ms <= budget_ms, (
                f"{case.case_id} median {median_ms:.2f} ms exceeded ceiling budget {budget_ms:.0f} ms"
            )

    @staticmethod
    def _all_slot_names(cls: type[Any]) -> tuple[str, ...]:
        seen: list[str] = []
        for base in cls.__mro__:
            raw = base.__dict__.get("__slots__", ())
            names = (raw,) if isinstance(raw, str) else tuple(raw)
            for name in names:
                if name not in seen:
                    seen.append(name)
        return tuple(seen)

    @classmethod
    def _check_arrays_readonly(cls, obj: object) -> bool:
        for name in cls._all_slot_names(type(obj)):
            val = getattr(obj, name, None)
            if isinstance(val, np.ndarray):
                if not val.flags.c_contiguous or val.flags.writeable:
                    return False
            elif isinstance(val, Struct):
                if not cls._check_arrays_readonly(val):
                    return False
        return True

    @classmethod
    def collect_architecture_footprints(cls) -> tuple[ArchitectureFootprint, ...]:
        """Audit representative baclib `Struct`, `Batch`, `View`, and `Tool` objects."""
        seqs = Seqs.from_parts([b"NC_000913.3_dnaA"], [b"ATGTCACTTTCG"])
        reads = Reads.from_seqs(seqs, default_qual=40)
        ivs = Intervals(
            np.array([0], dtype=np.int32),
            np.array([12], dtype=np.int32),
            np.array([int(Strand.FORWARD)], dtype=np.int8),
        )
        feats = Features.from_list([Feature(FeatureKey.CDS, Interval(0, 12, Strand.FORWARD))])
        cigars = Cigars.parse([b"12="])
        csr = CSRMatrix.eye(4)
        graphs = Graphs.from_coo(4, [0, 1], [1, 2], directed=False)
        dms = DistanceMatrices.from_dense(np.zeros((2, 2), dtype=np.float64))

        entries: tuple[tuple[object, str, str, str], ...] = (
            (ivs[0], "baclib.interval", "View Cursor", "Zero-copy 2-slot scalar cursor over `Intervals`"),
            (ivs, "baclib.interval", "SoA Batch / Matrix", "Columnar SoA batch of 0-based half-open genomic intervals"),
            (seqs[0], "baclib.seq.models", "View Cursor", "Zero-copy 2-slot scalar cursor over `Seqs`"),
            (
                seqs,
                "baclib.seq.models",
                "SoA Batch / Matrix",
                "Ragged SoA sequence tape with read-only NumPy buffers",
            ),
            (
                reads,
                "baclib.seq.reads.models",
                "SoA Batch / Matrix",
                "Ragged SoA sequencing reads pairing base tape with Phred qualities",
            ),
            (
                feats,
                "baclib.seq.models",
                "SoA Batch / Matrix",
                "Columnar genomic feature table with ragged byte qualifiers",
            ),
            (
                cigars,
                "baclib.seq.align.cigar",
                "SoA Batch / Matrix",
                "Ragged BAM bit-packed 32-bit `CigarStep` alignment operations",
            ),
            (csr, "baclib.math.sparse", "SoA Batch / Matrix", "Immutable C-contiguous Compressed Sparse Row matrix"),
            (
                graphs,
                "baclib.graph.models",
                "SoA Batch / Matrix",
                "Batched CSR graph container with bit-packed node/edge words",
            ),
            (
                dms,
                "baclib.phylo.models",
                "SoA Batch / Matrix",
                "Batched symmetric CSR/dense pairwise phylogenetic distance matrices",
            ),
            (
                MinimizerSeeder(),
                "baclib.seq.kmers.seeds",
                "Tool / Pipeline Engine",
                "Stateless simd-minimizers positional seed extractor `Tool`",
            ),
            (
                FracMinHashSketcher(),
                "baclib.seq.kmers.sketches",
                "Tool / Pipeline Engine",
                "Stateless coordinate-free FracMinHash sketcher `Tool`",
            ),
            (
                PairwiseAligner(),
                "baclib.seq.align.pairwise",
                "Tool / Pipeline Engine",
                "Stateless SIMD block-aligner / WFA2 / Farrar aligner `Tool`",
            ),
            (
                HmmAligner(),
                "baclib.seq.align.hmm",
                "Tool / Pipeline Engine",
                "Stateless vendored HMMER 3.4 Plan-7 SIMD profile aligner `Tool`",
            ),
            (
                GeneFinder(),
                "baclib.seq.gene",
                "Tool / Pipeline Engine",
                "Stateless vendored Prodigal v2.6.3 prokaryotic ORF finder `Tool`",
            ),
            (
                LeidenClusterer(),
                "baclib.graph.clustering",
                "Tool / Pipeline Engine",
                "Stateless 3-phase multi-level Leiden graph clustering `Tool`",
            ),
            (
                AlignerClusterer(),
                "baclib.seq.clustering",
                "Tool / Pipeline Engine",
                "Cascaded prefilter + alignment sequence clustering `Pipeline`",
            ),
            (
                UPGMA(),
                "baclib.phylo.inference",
                "Tool / Pipeline Engine",
                "Stateless kodama $O(N^2)$ hierarchical tree inference `Tool`",
            ),
        )

        footprints: list[ArchitectureFootprint] = []
        for instance, mod_name, tier, role in entries:
            inst_cls = type(instance)
            slots = cls._all_slot_names(inst_cls)
            has_slots = bool(slots) and not hasattr(instance, "__dict__")
            is_frozen = False
            if slots:
                try:
                    setattr(instance, slots[0], None)
                except FrozenInstanceError, AttributeError:
                    is_frozen = True
            footprints.append(
                ArchitectureFootprint(
                    struct_name=inst_cls.__name__,
                    module_name=mod_name,
                    tier=tier,
                    role=role,
                    size_bytes=sys.getsizeof(instance),
                    is_frozen=is_frozen,
                    has_slots=has_slots,
                    arrays_readonly=cls._check_arrays_readonly(instance),
                )
            )
        return tuple(footprints)

    @classmethod
    def report_from_json(cls, json_path: Path, *, threads: int) -> BenchmarkReport:
        """Construct a `BenchmarkReport` from `pytest-benchmark`'s `--benchmark-json` output."""
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        by_id: dict[str, dict[str, Any]] = {}
        for entry in payload.get("benchmarks", ()):
            extra = entry.get("extra_info") or {}
            case_id = extra.get("case_id")
            if isinstance(case_id, str):
                by_id[case_id] = entry

        metrics: list[BenchmarkMetric] = []
        for case in cls.CASES:
            entry = by_id[case.case_id]
            stats = entry["stats"]
            data = sorted(stats.get("data") or ())
            if data:
                p95_ms = data[min(len(data) - 1, int(len(data) * 0.95))] * 1_000.0
            else:
                p95_ms = (stats["q3"] + stats["stddev"]) * 1_000.0
            median_sec = max(float(stats["median"]), 1e-12)
            median_ms = median_sec * 1_000.0
            iqr_ms = float(stats.get("iqr", 0.0)) * 1_000.0
            rate = case.work_units / median_sec
            rate_str = f"{rate:,.2f} {case.unit_label}" if rate < 10.0 else f"{rate:,.1f} {case.unit_label}"
            metrics.append(
                BenchmarkMetric(
                    case=case,
                    median_ms=median_ms,
                    iqr_ms=iqr_ms,
                    mean_ms=float(stats["mean"]) * 1_000.0,
                    min_ms=float(stats["min"]) * 1_000.0,
                    p95_ms=p95_ms,
                    ops_per_sec=float(stats["ops"]),
                    throughput_str=rate_str,
                )
            )

        cpu_brand = str(payload.get("machine_info", {}).get("cpu", {}).get("brand_raw", "")).strip()
        return BenchmarkReport(
            python_version=f"Python {platform.python_version()} ({platform.python_implementation()})",
            platform_label=f"{platform.system()} {platform.release()} ({platform.machine()})",
            cpu_brand=cpu_brand,
            threads=threads,
            metrics=tuple(metrics),
            footprints=cls.collect_architecture_footprints(),
        )

    @staticmethod
    def to_summary_dict(report: BenchmarkReport) -> dict[str, Any]:
        """Serialize a `BenchmarkReport` into a redacted, deterministic JSON payload."""
        return {
            "python_version": report.python_version,
            "platform_label": report.platform_label,
            "cpu_brand": report.cpu_brand,
            "threads": report.threads,
            "metrics": [
                {
                    "case_id": m.case.case_id,
                    "name": m.case.name,
                    "short_name": m.case.short_name,
                    "category": m.case.category,
                    "description": m.case.description,
                    "median_ms": round(m.median_ms, 4),
                    "iqr_ms": round(m.iqr_ms, 4),
                    "mean_ms": round(m.mean_ms, 4),
                    "p95_ms": round(m.p95_ms, 4),
                    "min_ms": round(m.min_ms, 4),
                    "ops_per_sec": round(m.ops_per_sec, 4),
                    "throughput_str": m.throughput_str,
                    "max_median_ms": m.case.max_median_ms,
                }
                for m in report.metrics
            ],
            "footprints": [
                {
                    "struct_name": fp.struct_name,
                    "module_name": fp.module_name,
                    "tier": fp.tier,
                    "role": fp.role,
                    "size_bytes": fp.size_bytes,
                    "is_frozen": fp.is_frozen,
                    "has_slots": fp.has_slots,
                    "arrays_readonly": fp.arrays_readonly,
                }
                for fp in report.footprints
            ],
        }


class TestBaclibBenchmarks:
    """`pytest-benchmark` regression suite enforcing relative baseline checks and hard ceiling budgets."""

    def test_soa_zero_copy_slice(self, benchmark: Any) -> None:
        seqs = Seqs.random(Alphabet.DNA, n_seqs=2000, length=256, seed=41)

        def _run() -> int:
            sub = seqs[100:1100]
            return sum(len(v) for v in sub)

        BenchmarkSuite.run_case(benchmark, "soa_zero_copy_slice", _run)

    def test_minimizer_seeder(self, benchmark: Any) -> None:
        replicon = Seqs.random(Alphabet.DNA, n_seqs=5, length=1_000_000, seed=42)
        seeder = MinimizerSeeder(alphabet=Alphabet.DNA, k=15, w=10, canonical=True)
        BenchmarkSuite.run_case(benchmark, "minimizer_seeder", lambda: seeder(replicon))

    def test_fracminhash_filter_pairs(self, benchmark: Any) -> None:
        base = Seqs.random(Alphabet.DNA, n_seqs=32, length=50_000, seed=43)
        rng = np.random.default_rng(43)
        mut_buf = base.seqs.copy()
        mut_idx = rng.choice(len(mut_buf), size=len(mut_buf) // 100, replace=False)
        mut_buf[mut_idx] = ord("A")
        mut = Seqs(np.array([f"m{i}".encode("ascii") for i in range(32)]), mut_buf, base.offsets, base.lengths)
        contigs = Seqs.concat((base, mut))
        sketcher = FracMinHashSketcher(k=15, scaled=20)

        def _run() -> tuple[Any, Any, Any]:
            sk = sketcher(contigs)
            return sk.filter_pairs(min_similarity=0.5, min_shared=2, metric="ani", k=15, upper_triangle=True)

        BenchmarkSuite.run_case(benchmark, "fracminhash_filter_pairs", _run)

    def test_suffix_array_repeats(self, benchmark: Any) -> None:
        seqs = Seqs.random(Alphabet.DNA, n_seqs=4, length=50_000, seed=44)

        def _run() -> Any:
            sa = seqs.suffix_array(both_strands=False)
            return sa.repeats(min_length=12, min_occurrences=2, mode="supermaximal")

        BenchmarkSuite.run_case(benchmark, "suffix_array_repeats", _run)

    def test_motif_scanner(self, benchmark: Any) -> None:
        scan_seqs = Seqs.random(Alphabet.DNA, n_seqs=1, length=250_000, seed=45)
        rng = np.random.default_rng(45)
        probs = rng.dirichlet([0.2, 0.2, 0.2, 0.2], size=(120,)).astype(np.float32)
        motifs = Motifs.from_probs(
            [f"M{i:02d}".encode("ascii") for i in range(10)],
            probs,
            offsets=np.arange(0, 120, 12, dtype=np.int32),
            lengths=np.full(10, 12, dtype=np.int32),
            alphabet=Alphabet.DNA,
        )
        scanner = MotifScanner(max_pvalue=1e-5, both_strands=True)
        BenchmarkSuite.run_case(benchmark, "motif_scanner", lambda: scanner(motifs, scan_seqs))

    def test_pairwise_block_aligner(self, benchmark: Any) -> None:
        rng = np.random.default_rng(46)
        t_seqs = Seqs.random(Alphabet.DNA, n_seqs=100, length=500, seed=46)
        q_buf = t_seqs.seqs.copy()
        mut_idx = rng.choice(len(q_buf), size=len(q_buf) // 20, replace=False)
        q_buf[mut_idx] = ord("A")
        q_seqs = Seqs(t_seqs.ids, q_buf, t_seqs.offsets, t_seqs.lengths)
        aligner = PairwiseAligner(matrix=SubstitutionMatrix.DNA, mode="block", emit_cigar=True)
        BenchmarkSuite.run_case(benchmark, "pairwise_block_aligner", lambda: aligner(q_seqs, t_seqs))

    def test_pairwise_wfa2(self, benchmark: Any) -> None:
        rng = np.random.default_rng(46)
        t_seqs = Seqs.random(Alphabet.DNA, n_seqs=500, length=500, seed=46)
        q_buf = t_seqs.seqs.copy()
        mut_idx = rng.choice(len(q_buf), size=len(q_buf) // 20, replace=False)
        q_buf[mut_idx] = ord("A")
        q_seqs = Seqs(t_seqs.ids, q_buf, t_seqs.offsets, t_seqs.lengths)
        aligner = PairwiseAligner(matrix=SubstitutionMatrix.DNA, mode="wfa", emit_cigar=True)
        BenchmarkSuite.run_case(benchmark, "pairwise_wfa2", lambda: aligner(q_seqs, t_seqs))

    def test_pairwise_farrar_search(self, benchmark: Any) -> None:
        sw_q = Seqs.random(Alphabet.AMINO, n_seqs=10, length=300, seed=47)
        sw_t = Seqs.random(Alphabet.AMINO, n_seqs=500, length=300, seed=48)
        searcher = PairwiseSearcher(
            matrix=SubstitutionMatrix.BLOSUM62,
            gap_open=11,
            gap_extend=1,
            min_bitscore=35.0,
            max_hits=3,
        )
        BenchmarkSuite.run_case(
            benchmark,
            "pairwise_farrar_search",
            lambda: searcher(sw_q, sw_t),
        )

    def test_hmm_aligner_search(self, benchmark: Any) -> None:
        prot_db = Seqs.random(Alphabet.AMINO, n_seqs=250, length=250, seed=49)
        hmms = HmmProfiles.from_seqs(prot_db[:4])
        hmm_aln = HmmAligner(max_evalue=1e-3, emit_cigar=False)
        BenchmarkSuite.run_case(benchmark, "hmm_aligner_search", lambda: hmm_aln(hmms, prot_db))

    def test_gene_finder_meta(self, benchmark: Any) -> None:
        draft_ctgs = Seqs.random(Alphabet.DNA, n_seqs=4, length=25_000, seed=50)
        gfinder = GeneFinder(meta=True)
        BenchmarkSuite.run_case(benchmark, "gene_finder_meta", lambda: gfinder(draft_ctgs))

    def test_csr_spgemm_similarity(self, benchmark: Any) -> None:
        rng = np.random.default_rng(51)
        n_rows, n_cols, nnz_per_row = 800, 1600, 24
        rows = np.repeat(np.arange(n_rows, dtype=np.int32), nnz_per_row)
        cols = rng.integers(0, n_cols, size=n_rows * nnz_per_row, dtype=np.int32)
        mat = CSRMatrix.from_coo(n_rows, n_cols, rows, cols, np.ones(len(rows), dtype=np.float64), dup_op="max")
        mat_t = mat.T
        norms = np.diff(mat.indptr).astype(np.float64)

        def _run() -> CSRMatrix:
            return (mat @ mat_t).normalize_similarity(
                row_norms=norms, col_norms=norms, metric="jaccard", threshold=0.05, drop_diagonal=True
            )

        BenchmarkSuite.run_case(benchmark, "csr_spgemm_similarity", _run)

    def test_sparse_faq_matching(self, benchmark: Any) -> None:
        rng = np.random.default_rng(52)
        n_pairs, n_nodes = 16, 32
        q_list: list[Graphs[Any]] = []
        t_list: list[Graphs[Any]] = []
        for _ in range(n_pairs):
            src = np.arange(n_nodes - 1, dtype=np.uint32)
            dst = np.arange(1, n_nodes, dtype=np.uint32)
            labels = rng.integers(1, 16, size=n_nodes, dtype=np.uint32)
            perm = rng.permutation(n_nodes)
            inv_perm = np.argsort(perm).astype(np.uint32)
            q_list.append(Graphs.from_coo(n_nodes, src, dst, node_types=labels, directed=True))
            t_list.append(
                Graphs.from_coo(n_nodes, inv_perm[src], inv_perm[dst], node_types=labels[perm], directed=True)
            )
        q_graphs = Graphs.concat(q_list)
        t_graphs = Graphs.concat(t_list)
        cand = np.arange(n_pairs, dtype=np.uint32)
        matcher = SparseFAQ(max_iter=20)
        BenchmarkSuite.run_case(
            benchmark,
            "sparse_faq_matching",
            lambda: matcher(q_graphs, t_graphs, candidates=(cand, cand)),
        )

    def test_leiden_clustering(self, benchmark: Any) -> None:
        graph = Graphs.random(n_graphs=1, n_nodes=2000, p=0.005, directed=False, seed=53)
        leiden = LeidenClusterer(resolution=1.0, seed=42)
        BenchmarkSuite.run_case(benchmark, "leiden_clustering", lambda: leiden(graph))

    def test_mcl_clustering(self, benchmark: Any) -> None:
        graph = Graphs.random(n_graphs=1, n_nodes=800, p=0.008, directed=False, seed=54)
        mcl = MarkovClusterer(inflation=2.0)
        BenchmarkSuite.run_case(benchmark, "mcl_clustering", lambda: mcl(graph))

    def test_upgma_kodama(self, benchmark: Any) -> None:
        rng = np.random.default_rng(55)
        pts = rng.standard_normal((500, 8))
        dmat = np.sqrt(np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1))
        dms = DistanceMatrices.from_dense(dmat)
        upgma = UPGMA()
        BenchmarkSuite.run_case(benchmark, "upgma_kodama", lambda: upgma(dms))

    def test_bacz_seekable_store(self, benchmark: Any, tmp_path: Path) -> None:
        seqs = Seqs.random(Alphabet.DNA, n_seqs=1000, length=1000, seed=56)
        store_path = tmp_path / "bench_cohort.bacz"

        def _run() -> int:
            with BaczWriter(store_path, Seqs, row_group_size=250) as writer:
                writer.write(seqs)
            with BatchStore.open(store_path, Seqs) as store:
                lens = store.read_column("lengths")
                sub = store[500:520]
            return int(lens.sum()) + len(sub)

        BenchmarkSuite.run_case(benchmark, "bacz_seekable_store", _run)

    def test_tsv_bed_writer(self, benchmark: Any) -> None:
        starts = np.arange(0, 25_000 * 100, 100, dtype=np.int32)
        ivs = Intervals(starts, starts + 80, np.ones(25_000, dtype=np.int8))
        BenchmarkSuite.run_case(benchmark, "tsv_bed_writer", lambda: BedWriter.to_bytes(ivs, bed6=False))

    def test_architecture_footprints(self) -> None:
        footprints = BenchmarkSuite.collect_architecture_footprints()
        assert len(footprints) == 18
        for fp in footprints:
            assert fp.is_frozen and fp.has_slots, f"{fp.module_name}.{fp.struct_name} must be frozen & slotted"
            assert fp.arrays_readonly, f"{fp.module_name}.{fp.struct_name} arrays must be C-contiguous & read-only"
        seqs = Seqs.random(Alphabet.DNA, n_seqs=8, length=64, seed=57)
        assert np.shares_memory(seqs[0].seq, seqs.seqs)


@dataclass(frozen=True, slots=True)
class RunBenchmarks:
    """Run `baclib` `pytest-benchmark` regression gate and optionally export `docs/assets/benchmarks/summary.json`.

    Args:
        save: Record and overwrite the baseline in `storage` without comparing against prior baselines.
        update: Export fresh benchmark summary data to `docs/assets/benchmarks/summary.json`.
        fail_pct: Maximum allowed median regression percentage relative to the saved baseline.
        threads: Optional thread count forwarded via `BACLIB_THREADS` (`None` uses hardware parallelism).
        storage: Directory storing `pytest-benchmark` baseline JSON snapshots.
    """

    save: bool = False
    update: bool = False
    fail_pct: int = 15
    threads: int | None = None
    storage: Path = Path(".benchmarks")

    def __call__(self) -> dict[str, object]:
        """Execute `pytest-benchmark` serially with regression checks and optional docs generation."""
        storage_dir = self.storage.resolve()
        storage_dir.mkdir(parents=True, exist_ok=True)

        env = dict(os.environ)
        if self.threads is not None:
            if self.threads < 1:
                raise ValueError(f"threads must be >= 1, got {self.threads}.")
            env["BACLIB_THREADS"] = str(self.threads)
        eff_threads = self.threads if self.threads is not None else int(env.get("BACLIB_THREADS", os.cpu_count() or 1))

        cmd: list[str] = [
            sys.executable,
            "-m",
            "pytest",
            str(Path(__file__).resolve()),
            "-o",
            "addopts=-q --tb=short",
            "--benchmark-enable",
            "--benchmark-warmup=on",
            "--benchmark-warmup-iterations=2",
            "--benchmark-disable-gc",
            "--benchmark-min-time=0.005",
            "--benchmark-max-time=0.20",
            "--benchmark-min-rounds=7",
            f"--benchmark-storage={storage_dir.as_uri()}",
        ]

        mode = "save"
        if self.save:
            for old in storage_dir.rglob("*_baseline.json"):
                old.unlink()
            cmd.append("--benchmark-save=baseline")
        else:
            baselines = sorted(storage_dir.rglob("*_baseline.json"))
            if baselines:
                baseline_id = baselines[-1].name.split("_", 1)[0]
                cmd.extend(
                    (
                        f"--benchmark-compare={baseline_id}",
                        f"--benchmark-compare-fail=median:{self.fail_pct}%",
                    )
                )
                mode = f"compare:{baseline_id} (median<={self.fail_pct}%)"
            else:
                cmd.append("--benchmark-save=baseline")
                mode = "bootstrap-save"

        with tempfile.TemporaryDirectory() as tmp_dir:
            json_out = Path(tmp_dir) / "bench.json"
            if self.update:
                cmd.append(f"--benchmark-json={json_out}")
            proc = subprocess.run(cmd, env=env, check=False)
            if proc.returncode != 0:
                raise SystemExit(proc.returncode)
            if self.update:
                report = BenchmarkSuite.report_from_json(json_out, threads=eff_threads)
                summary_payload = json.dumps(BenchmarkSuite.to_summary_dict(report), indent=2) + "\n"
                BENCHMARK_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
                BENCHMARK_SUMMARY_PATH.write_text(summary_payload, encoding="utf-8")
                print(f"Updated {BENCHMARK_SUMMARY_PATH}")

        return {"cases": len(BenchmarkSuite.CASES), "mode": mode, "threads": eff_threads, "updated": self.update}


def _parse_args(argv: Sequence[str] | None = None) -> RunBenchmarks:
    parser = argparse.ArgumentParser(
        prog="bench-baclib",
        description="Run baclib pytest-benchmark regression gate and optionally update docs/assets/benchmarks/summary.json.",
    )
    parser.add_argument("-s", "--save", action="store_true", help="Record and overwrite baseline in storage.")
    parser.add_argument(
        "-u", "--update", action="store_true", help="Export docs/assets/benchmarks/summary.json from measurements."
    )
    parser.add_argument(
        "--fail-pct", type=int, default=15, metavar="PCT", help="Max allowed median regression percent (default: 15)."
    )
    parser.add_argument(
        "-t", "--threads", type=int, default=None, metavar="N", help="Pin BACLIB_THREADS for benchmark run."
    )
    parser.add_argument(
        "--storage", type=Path, default=Path(".benchmarks"), help="Baseline storage directory (default: .benchmarks)."
    )
    ns = parser.parse_args(argv)
    return RunBenchmarks(
        save=ns.save,
        update=ns.update,
        fail_pct=ns.fail_pct,
        threads=ns.threads,
        storage=ns.storage,
    )


if __name__ == "__main__":
    _parse_args()()
