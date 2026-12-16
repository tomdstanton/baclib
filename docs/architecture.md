---
title: Architecture
subtitle: Structure-of-Arrays & Rust C-ABI SIMD Engine
description: Architectural overview of baclib's Structure-of-Arrays containers and zero-copy Rust C-ABI SIMD kernels.
author: Tom Stanton
icon: lucide/cpu
---

# Architecture

`baclib` pairs immutable Python 3.14 **Structure-of-Arrays (SoA)** containers (`Struct`, `Batch`, `RaggedBatch`, `View`, `BitPacked`, and zero-copy Apache Arrow C Data Stream exchange) with **`baclib-core`**, an ABI-agnostic Rust 2024 `cdylib` (`aarch64` NEON + `x86_64` AVX2/SSE4.1, `rayon`, `simd-minimizers`, `block-aligner`, `kodama`, plus vendored `Prodigal v2.6.3` and Easel-free `HMMER 3.4` SIMD C kernels) bound via zero-copy PEP 688 `BlBuf` ownership transfer.

- **Sole Python Runtime Dependency**: `numpy>=2.4` (zero `numba`, `llvmlite`, or `scipy`).
- **Binary-First SoA Storage**: Identifiers, sequences, qualities, qualifiers, CIGARs, and profile tensors live in contiguous `uint8` / fixed-stride buffers with zero Python object loops on hot paths.
- **1-to-1 Subsystem Mirroring**: `src/baclib/{io,seq,graph,math,phylo,client,_native}` mirrors `rust/src/{soa,hash,io,seq,graph,math,phylo}`.
