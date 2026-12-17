r"""Throughput and latency benchmark suite for `baclib` SIMD & Rust backends.

Benchmarks:
1. `MinimizerSeeder` (`simd-minimizers` canonical DNA `k=15, w=10`) on a synthetic 5 Mb bacterial replicon.
2. `MotifScanner` (`SimdLut16` + exact `TFM-PVALUE`) across 10 motifs x 2 Mb replicon (+ optional `lightmotif` comparison).
3. `PairwiseAligner` (`block-aligner` SIMD vs `WFA2`) on 1,000 divergent 500-bp sequence pairs.
4. `HmmAligner` (vendored `HMMER 3.4` SIMD `MSV -> Bias -> Viterbi -> Forward -> Domaindef`) on 5 HMMs x 400 proteins.
5. `GeneFinder` (vendored `Prodigal v2.6.3` SIMD `meta` mode) across 4 x 50 kb contigs.
6. `LeidenClusterer` (native 3-phase) & `MarkovClusterer` (`MCL`) on a 2,000-vertex sparse graph.
7. `UPGMA` (`kodama` $O(N^2)$ nearest-neighbor chain) on a $500 \times 500$ distance matrix.
"""

import importlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from baclib.graph.clustering import LeidenClusterer, MarkovClusterer
from baclib.graph.models import Graphs
from baclib.phylo.inference import UPGMA
from baclib.phylo.models import DistanceMatrices
from baclib.seq.align.hmm import HmmAligner, HmmProfiles
from baclib.seq.align.motif import MotifScanner
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.gene import GeneFinder
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    name: str
    elapsed_ms: float
    throughput: str


class BaclibBenchmarks:
    @staticmethod
    def _time_best(fn: Callable[[], Any], repeats: int = 3) -> float:
        fn()  # warmup
        best = float("inf")
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            best = min(best, (time.perf_counter() - t0) * 1000.0)
        return best

    @classmethod
    def run_all(cls) -> list[BenchmarkResult]:
        results: list[BenchmarkResult] = []

        # 1. `simd-minimizers` canonical DNA minimizers (5 Mb)
        replicon = Seqs.random(Alphabet.DNA, n_seqs=5, length=1_000_000, rng=42)
        seeder = MinimizerSeeder(alphabet=Alphabet.DNA, k=15, w=10, canonical=True)
        ms_min = cls._time_best(lambda: seeder(replicon))
        results.append(
            BenchmarkResult("MinimizerSeeder (simd-minimizers, 5 Mb)", ms_min, f"{5.0 / (ms_min / 1000.0):.1f} Mb/s")
        )

        # 2. `MotifScanner` (10 motifs x 2 Mb)
        scan_seqs = Seqs.random(Alphabet.DNA, n_seqs=2, length=1_000_000, rng=43)
        rng = np.random.default_rng(43)
        probs = rng.dirichlet([0.2, 0.2, 0.2, 0.2], size=(120,)).astype(np.float32)
        motifs = Motifs.from_probs(
            [f"M{i:02d}".encode("ascii") for i in range(10)],
            probs,
            offsets=np.arange(0, 120, 12, dtype=np.int32),
            lengths=np.full(10, 12, dtype=np.int32),
            alphabet=Alphabet.DNA,
        )
        scanner = MotifScanner(pvalue=1e-5, both_strands=True)
        ms_mot = cls._time_best(lambda: scanner(scan_seqs, motifs))
        total_mb_mot = 2.0 * 10.0
        results.append(
            BenchmarkResult(
                "MotifScanner (SimdLut16, 10x2 Mb)", ms_mot, f"{total_mb_mot / (ms_mot / 1000.0):.1f} motif-Mb/s"
            )
        )

        try:
            lm: Any = importlib.import_module("lightmotif")
            seq_str = scan_seqs[0].seq.tobytes().decode("ascii") + scan_seqs[1].seq.tobytes().decode("ascii")
            enc = lm.stripe(lm.create(seq_str))
            lm_pwms = [
                lm.WeightMatrix(
                    lm.ScoringMatrix(
                        lm.Alphabet.DNA,
                        {sym: motifs[m].log_odds[:, idx].tolist() for idx, sym in enumerate("ACGT")},
                    )
                )
                for m in range(10)
            ]
            ms_lm = cls._time_best(lambda: [lm.scan(pwm, enc, threshold=6.0) for pwm in lm_pwms], repeats=2)
            results.append(
                BenchmarkResult(
                    "lightmotif (10x2 Mb, fwd-only)", ms_lm, f"{total_mb_mot / (ms_lm / 1000.0):.1f} motif-Mb/s"
                )
            )
        except ModuleNotFoundError, AttributeError:
            pass

        # 3. `PairwiseAligner`: `block-aligner` vs `WFA2` (1,000 x 500 bp pairs, ~5% divergence)
        n_pairs = 1000
        t_seqs = Seqs.random(Alphabet.DNA, n_seqs=n_pairs, length=500, rng=44)
        q_buf = t_seqs.seqs.copy()
        mut_idx = rng.choice(len(q_buf), size=len(q_buf) // 20, replace=False)
        q_buf[mut_idx] = ord("A")
        q_seqs = Seqs(t_seqs.ids, q_buf, t_seqs.offsets, t_seqs.lengths)

        ba = PairwiseAligner(matrix=SubstitutionMatrix.DNA, mode="block", emit_cigar=True)
        wfa = PairwiseAligner(matrix=SubstitutionMatrix.DNA, mode="wfa", emit_cigar=True)
        ms_ba = cls._time_best(lambda: ba(q_seqs, t_seqs))
        ms_wfa = cls._time_best(lambda: wfa(q_seqs, t_seqs))
        results.append(
            BenchmarkResult(
                "PairwiseAligner (block-aligner, 1k x 500bp)", ms_ba, f"{n_pairs / (ms_ba / 1000.0):,.0f} pairs/s"
            )
        )
        results.append(
            BenchmarkResult(
                "PairwiseAligner (WFA2 exact, 1k x 500bp)", ms_wfa, f"{n_pairs / (ms_wfa / 1000.0):,.0f} pairs/s"
            )
        )
        sw_q = Seqs.random(Alphabet.AMINO, n_seqs=20, length=350, rng=51)
        sw_t = Seqs.random(Alphabet.AMINO, n_seqs=1000, length=350, rng=52)
        pw_sw = PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62, gap_open=11, gap_extend=1)
        ms_sw = cls._time_best(lambda: pw_sw.search(sw_q, sw_t, min_bitscore=35.0, max_hits=3))
        gcups_sw = (20.0 * 1000.0 * 350.0 * 350.0 / 1e9) / (ms_sw / 1000.0)
        results.append(BenchmarkResult("PairwiseAligner.search (Farrar SIMD, 20x1k)", ms_sw, f"{gcups_sw:.1f} GCUPS"))

        # 4. `HmmAligner` (vendored `HMMER 3.4` SIMD, 5 HMMs x 400 proteins)
        prot_db = Seqs.random(Alphabet.AMINO, n_seqs=400, length=250, rng=45)
        hmms = HmmProfiles.from_seqs(prot_db[:5])
        hmm_aln = HmmAligner(max_evalue=1e-3, emit_cigar=False)
        ms_hmm = cls._time_best(lambda: hmm_aln.search(hmms, prot_db))
        results.append(
            BenchmarkResult("HmmAligner (HMMER 3.4 SIMD, 5x400)", ms_hmm, f"{2000.0 / (ms_hmm / 1000.0):,.0f} cmp/s")
        )

        # 5. `GeneFinder` (vendored `Prodigal v2.6.3` SIMD `meta` mode, 4 x 50 kb contigs)
        draft_ctgs = Seqs.random(Alphabet.DNA, n_seqs=4, length=50_000, rng=47)
        gfinder = GeneFinder(meta=True)
        ms_gene = cls._time_best(lambda: gfinder(draft_ctgs), repeats=2)
        results.append(
            BenchmarkResult(
                "GeneFinder (Prodigal v2.6.3 meta, 200 kb)", ms_gene, f"{0.2 / (ms_gene / 1000.0):.2f} Mb/s"
            )
        )

        # 6. `LeidenClusterer` (native 3-phase) & `MarkovClusterer` (`MCL`) on a 2,000-node sparse graph
        graph = Graphs.random(n_graphs=1, n_nodes=2000, p=0.005, directed=False, rng=46)
        leiden = LeidenClusterer(resolution=1.0, seed=42)
        mcl = MarkovClusterer(inflation=2.0)
        ms_leiden = cls._time_best(lambda: leiden(graph))
        ms_mcl = cls._time_best(lambda: mcl(graph), repeats=2)
        results.append(
            BenchmarkResult(
                "LeidenClusterer (native 3-phase, 2k nodes)", ms_leiden, f"{2000.0 / (ms_leiden / 1000.0):,.0f} nodes/s"
            )
        )
        results.append(
            BenchmarkResult(
                "MarkovClusterer (sparse MCL, 2k nodes)", ms_mcl, f"{2000.0 / (ms_mcl / 1000.0):,.0f} nodes/s"
            )
        )

        # 7. `UPGMA` (`kodama`, 500x500 distance matrix)
        pts = rng.standard_normal((500, 8))
        dmat = np.sqrt(np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1))
        dms = DistanceMatrices.from_dense(dmat)
        upgma = UPGMA()
        ms_upgma = cls._time_best(lambda: upgma(dms))
        results.append(BenchmarkResult("UPGMA (kodama fastcluster, N=500)", ms_upgma, f"{ms_upgma:.2f} ms"))

        return results


if __name__ == "__main__":
    rows = BaclibBenchmarks.run_all()
    print(f"{'Benchmark':<46} {'Best (ms)':>10} {'Throughput':>22}")
    print("-" * 80)
    for r in rows:
        print(f"{r.name:<46} {r.elapsed_ms:>10.2f} {r.throughput:>22}")
