# Contributing to baclib

Contributions to baclib are welcome, from bug reports and documentation refinements to [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) kernels (`rust/src/`), [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) containers (`src/baclib/`), and biological repository clients!

## Local Development Setup

baclib requires Python 3.14+, [uv](https://docs.astral.sh/uv/), and the Rust toolchain pinned in `rust-toolchain.toml`.

```bash
git clone https://github.com/tomdstanton/baclib.git
cd baclib
uv sync
```

### Agent Skill

To expose the repository-tracked `baclib` coding-agent skill (`skills/baclib/`) globally to local agents, run:

```bash
just skill-install
```

This idempotently symlinks `skills/baclib` to `~/.agents/skills/baclib` without overwriting an existing non-symlink directory.

## Quality Checks & Testing

Before opening a pull request, run the full Rust and Python verification gates via [just](https://github.com/casey/just):

```bash
just fmt-check
just lint
just test
just audit
just py-lint
just arch
just docs-check
just py-test
```

## Architectural Guidelines

- Keep hot-path data in contiguous Structure of Arrays [NumPy](https://numpy.org/) buffers (`Batch`, `RaggedBatch`, `View`, `BitPacked`).
- Implement compute-intensive kernels in Rust (`rust/src/`) exposed through `@final class Native*` wrappers in `src/baclib/_native/` (NumPy >= 2.4 is the sole Python runtime dependency).
- Keep all `__init__.py` files empty (0 bytes), use Rust 2024 `parent.rs` + `parent/child.rs` layout (zero `mod.rs` files), and enforce file-size caps via `just arch` (`rust/src/**/*.rs` <= 1,000 LOC, `src/baclib/**/*.py` <= 1,100 LOC, `tests/*.py` <= 350 LOC, and `ast-grep scan` via `sgconfig.yml`).
- Update `skills/baclib/` in the same change whenever renaming, moving, or removing any public `baclib` module, class, or method (enforced by `tests/test_skill_examples.py`).
