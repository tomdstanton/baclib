# Contributing to `baclib`

Contributions to **`baclib`** are welcome — from bug reports and documentation refinements to Rust SIMD kernels (`rust/src/`), Structure-of-Arrays (SoA) containers (`src/baclib/`), and biological repository clients!

## Local Development Setup

`baclib` requires Python 3.14+, [`uv`](https://docs.astral.sh/uv/), and the Rust toolchain pinned in `rust-toolchain.toml`.

```bash
git clone https://github.com/tomdstanton/baclib.git
cd baclib
uv sync
```

## Quality Checks & Testing

Before opening a pull request, run the full Rust and Python verification gates via [`just`](https://github.com/casey/just):

```bash
just fmt-check
just lint
just test
just audit
just py-lint
just py-test
```

## Architectural Guidelines

- Keep hot-path data in contiguous Structure-of-Arrays (SoA) NumPy buffers (`Batch`, `RaggedBatch`, `View`, `BitPacked`).
- Implement compute-intensive kernels in Rust (`rust/src/`) exposed through `@final class Native*` wrappers in `src/baclib/_native/` (`numpy>=2.4` is the sole Python runtime dependency).
- Keep all `__init__.py` files empty (`0` bytes), use Rust 2024 `parent.rs` + `parent/child.rs` layout (`0` `mod.rs` files), and enforce file-size caps via `just arch` (`rust/src/**/*.rs <= 1,000` LOC, `src/baclib/**/*.py <= 1,100` LOC, `tests/*.py <= 350` LOC, and `ast-grep scan` via `sgconfig.yml`).
