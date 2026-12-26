---
title: Benchmarks
description: "Throughput, latency, and zero-copy Struct/View footprint benchmarks across baclib's Rust SIMD kernels."
author: Tom Stanton
icon: lucide/chart-bar
---

# Performance & Architecture Benchmarks

baclib stores genomic sequences, intervals, graphs, sketches, alignments, and matrices in
immutable, read-only [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) (SoA)
[NumPy](https://numpy.org/) buffers managed by [`Struct`][baclib.struct.Struct] and
[`RaggedBatch`][baclib.struct.RaggedBatch], borrowing them zero-copy across a C-ABI boundary
into compiled [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
(`baclib_core`) and vendored C kernels ([HMMER](http://hmmer.org/) 3.4,
[Prodigal](https://github.com/hyattpd/Prodigal) v2.6.3, [WFA2](https://github.com/smarco/WFA2-lib))
scheduled over a [Rayon](https://github.com/rayon-rs/rayon) work-stealing thread pool.
All timings come from [pytest-benchmark](https://pytest-benchmark.readthedocs.io/)
(`benchmarks/bench_baclib.py`), and every interactive [xy](https://github.com/reflex-dev/xy)
chart and table below is built from `docs/assets/benchmarks/summary.json`.

```python exec="on" session="benchmarks"
import sys
from pathlib import Path

if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))
from benchmarks.charts import BenchmarkCharts

print(BenchmarkCharts.environment_admonition_md())
```

## Zero-Copy Execution Architecture

```mermaid
flowchart LR
    A["Python SoA Batch (Read-Only C-Contiguous NumPy)"] --> B["Zero-Copy C-ABI Borrow (BlSeqsView / BlRaggedView / BlCsrView)"]
    B --> C["baclib_core Rust SIMD & Rayon Pool (AVX2 / NEON)"]
    C --> D["PEP 688 BlBuf Transfer (Zero-Copy NumPy Output Batch)"]
```

## Kernel Throughput & Latency Benchmarks

Kernels span nearly three orders of magnitude, from sub-millisecond sparse graph matching and SoA
cursor sweeps to multi-megabase motif scanning and full dynamic-programming alignment, so latency is
split into sub-10 ms and >=10 ms panels for clear linear comparison. Hover over any bar to inspect
exact values, or click legend entries to show or hide subsystem categories.

```python exec="on" html="1" session="benchmarks"
print(BenchmarkCharts.fast_kernels_html(include_bundle=True))
```

```python exec="on" html="1" session="benchmarks"
print(BenchmarkCharts.heavy_kernels_html())
```

```python exec="on" session="benchmarks"
print(BenchmarkCharts.kernel_table_md())
```

## Zero-Copy Struct & View Footprint Audit

Every container, cursor, and stateless engine in baclib uses `__slots__` and frozen immutability
to eliminate per-instance `__dict__` overhead, while locking every NumPy array field to
C-contiguous, read-only memory (`writeable = False`) for safe zero-copy Rust FFI. Wrapper sizes
remain constant $O(1)$ bytes regardless of backing sequence, graph, or matrix size.

```python exec="on" html="1" session="benchmarks"
print(BenchmarkCharts.footprint_html())
```

```python exec="on" session="benchmarks"
print(BenchmarkCharts.footprint_table_md())
```

## Running & Updating Benchmarks

Run the pytest-benchmark regression gate on demand, pin thread counts via `BACLIB_THREADS`,
refresh your local baseline, or regenerate `docs/assets/benchmarks/summary.json`:

```bash
# Run pytest-benchmark regression gate (auto-saves baseline on first run; fails on >15% median regression)
just bench

# Refresh local baseline after intentional performance changes
just bench --save

# Profile single-threaded SIMD performance without Rayon scheduler noise
just bench --threads 1

# Export fresh measurements to docs/assets/benchmarks/summary.json
just bench --update

# Preview the interactive documentation site locally with live reload
just docs-serve
```
