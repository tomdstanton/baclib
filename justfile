# `baclib` Modern Rust (`baclib_simd`) + Python 3.14 Task Runner (`just`)
# Bypasses `sccache` so Cargo incremental compilation works seamlessly on host and in agent sandboxes.

export RUSTC_WRAPPER := ""
export CARGO_TERM_COLOR := "never"

# Default: compact Rust + Python formatting, lint, typecheck, architecture, and dependency hygiene
default: fmt-check lint audit py-lint arch

# Fast 1-line-per-diagnostic Rust typecheck
check:
    cargo qcheck

# Strict Rust Clippy (`-D warnings`, curated perf + high-signal lints, 1-line diagnostics)
lint:
    cargo qlint

# Run `baclib_simd` Rust test suite via `cargo-nextest` (`agent` profile: 1 line when green)
test *ARGS:
    cargo nextest run --manifest-path rust/Cargo.toml --profile agent --cargo-quiet --cargo-message-format=short {{ARGS}}

# Compile Rust test binaries without executing them
test-build:
    cargo nextest run --manifest-path rust/Cargo.toml --no-run --cargo-quiet --cargo-message-format=short

# Interactive developer Rust test run with progress & pass rows
test-dev *ARGS:
    CARGO_TERM_COLOR=always cargo nextest run --manifest-path rust/Cargo.toml {{ARGS}}

# Rust format check / apply
fmt-check:
    cargo fmt --manifest-path rust/Cargo.toml --all -- --check

fmt:
    cargo fmt --manifest-path rust/Cargo.toml --all

# Sub-second unused-dependency (`cargo-shear`) and license/ban (`cargo-deny`) checks
audit:
    cd rust && cargo shear
    cargo deny --manifest-path rust/Cargo.toml -L error check --hide-inclusion-graph licenses bans sources

# Build release `cdylib` and install atomically into `src/baclib/native/`
build-simd:
    cargo build --release --manifest-path rust/Cargo.toml --quiet --message-format=short
    cp rust/target/release/libbaclib_simd.dylib src/baclib/native/_baclib_simd.dylib.tmp
    mv -f src/baclib/native/_baclib_simd.dylib.tmp src/baclib/native/_baclib_simd.dylib

# Python formatting, lint (`ruff`), and typecheck (`ty`)
py-lint:
    .venv/bin/ruff format --check --no-cache
    .venv/bin/ruff check --no-cache
    .venv/bin/ty check src tests benchmarks scripts

# File-size budgets, Rust 2024 module layout, and `ast-grep` structural AST rules
arch:
    .venv/bin/python scripts/check_architecture.py

# Python `pytest` suite
py-test *ARGS:
    .venv/bin/python -m pytest {{ARGS}}

# Full Rust + Python CI verification gate
ci: fmt-check lint test audit build-simd py-lint arch py-test

# Launch interactive `bacon` watcher (writes `.bacon-locations` automatically)
bacon job="clippy-all":
    CARGO_TERM_COLOR=always bacon {{job}}

# Install required CLI tools & stable Rust components on macOS
bootstrap:
    rustup show active-toolchain
    command -v cargo-binstall >/dev/null || brew install cargo-binstall
    command -v bacon >/dev/null || brew install bacon
    command -v cargo-deny >/dev/null || brew install cargo-deny
    command -v rtk >/dev/null || brew install rtk
    command -v ast-grep >/dev/null || brew install ast-grep
    command -v cargo-nextest >/dev/null || cargo binstall --no-confirm cargo-nextest
    command -v cargo-shear >/dev/null || cargo binstall --no-confirm cargo-shear
