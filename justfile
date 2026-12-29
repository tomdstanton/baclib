# `baclib` Modern Rust (`baclib-core`) + Python 3.14 Task Runner (`just`)
# Bypasses `sccache` so Cargo incremental compilation works seamlessly on host and in agent sandboxes.

export RUSTC_WRAPPER := ""
export CARGO_TERM_COLOR := "never"

# Default: compact Rust + Python formatting, lint, typecheck, architecture, and dependency hygiene
default: fmt-check lint audit py-lint arch

# Fast 1-line-per-diagnostic Rust typecheck
check:
    cargo qcheck

# Strict Rust Clippy (`-D warnings`, curated perf + high-signal lints, 1-line diagnostics; cross-checks `x86_64` on Apple Silicon)
lint:
    cargo qlint
    [ "$(uname -s)-$(uname -m)" != "Darwin-arm64" ] || cargo clippy --manifest-path rust/Cargo.toml --target x86_64-apple-darwin --all-targets --quiet --message-format=short -- -D warnings

# Run `baclib-core` Rust test suite via `cargo-nextest` (`agent` profile: 1 line when green)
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

# Build release `cdylib` and install atomically into `src/baclib/_native/`
build-simd:
    cargo build --release --manifest-path rust/Cargo.toml --quiet --message-format=short
    if [ "$(uname -s)" = "Darwin" ]; then \
        cp rust/target/release/libbaclib_core.dylib src/baclib/_native/_baclib_core.dylib.tmp && \
        mv -f src/baclib/_native/_baclib_core.dylib.tmp src/baclib/_native/_baclib_core.dylib; \
    else \
        cp rust/target/release/libbaclib_core.so src/baclib/_native/_baclib_core.so.tmp && \
        mv -f src/baclib/_native/_baclib_core.so.tmp src/baclib/_native/_baclib_core.so; \
    fi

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

# Run pytest-benchmark regression gate (`--save` refreshes baseline, `--update` refreshes `docs/assets/benchmarks/summary.json`)
bench *ARGS:
    .venv/bin/python benchmarks/bench_baclib.py {{ARGS}}

# Build clean wheel + sdist distributions into `dist/`
dist:
    rm -rf dist
    uv build

# Test the packaged wheel (`dist/*.whl`) in an isolated non-editable environment (`3.14` or `3.14t`)
test-wheel py="3.14" *ARGS:
    test -n "$(ls dist/*.whl 2>/dev/null)" || just dist
    BACLIB_REQUIRE_WHEEL=1 uv run --isolated --no-project --python {{py}} \
        --with dist/*.whl \
        --with "pytest>=8.4.0" --with "pytest-xdist>=3.6.0" \
        pytest {{ARGS}}

# Test the packaged wheel against lowest direct dependency bounds (`numpy==2.4.0`)
test-lowest *ARGS:
    test -n "$(ls dist/*.whl 2>/dev/null)" || just dist
    BACLIB_REQUIRE_WHEEL=1 uv run --isolated --no-project --python 3.14 --resolution lowest-direct \
        --with dist/*.whl \
        --with "pytest>=8.4.0" --with "pytest-xdist>=3.6.0" \
        pytest {{ARGS}}

# Verify zero-copy `__arrow_c_stream__` against real `pyarrow` and `polars` without adding project deps
test-interop:
    test -n "$(ls dist/*.whl 2>/dev/null)" || just dist
    BACLIB_REQUIRE_WHEEL=1 BACLIB_REQUIRE_INTEROP=1 uv run --isolated --no-project --python 3.14 \
        --with dist/*.whl \
        --with "pytest>=8.4.0" --with pyarrow --with polars \
        pytest -o addopts="-q --tb=short" tests/test_arrow_interop.py

# Verify `sdist` (`dist/*.tar.gz`) compiles from source and passes core FFI tests in isolation
test-sdist:
    test -n "$(ls dist/*.tar.gz 2>/dev/null)" || just dist
    BACLIB_REQUIRE_WHEEL=1 uv run --isolated --no-project --python 3.14 \
        --with dist/*.tar.gz \
        --with "pytest>=8.4.0" \
        pytest -o addopts="-q --tb=short" tests/test_core_and_soa.py

# Full local `uv`-native production matrix (`3.14`, `3.14t`, `lowest-direct`, `pyarrow`/`polars` interop, `sdist`)
test-matrix: dist
    just test-wheel 3.14
    just test-wheel 3.14t
    just test-lowest
    just test-interop
    just test-sdist

# Build strict Zensical Python API site + strict `rustdoc` into `site/rust/`
docs-check:
    .venv/bin/zensical build --clean --strict
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --manifest-path rust/Cargo.toml --quiet
    rm -rf site/rust
    cp -R rust/target/doc site/rust
    printf '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=baclib_core/index.html"><title>baclib_core Rust API</title>\n' > site/rust/index.html

# Live-reload local Zensical documentation server
docs-serve *ARGS:
    .venv/bin/zensical serve {{ARGS}}

# Full Rust + Python + Docs CI verification gate
ci: fmt-check lint test audit build-simd py-lint arch docs-check py-test

# Prepend a git-cliff release entry to CHANGELOG.md and sync fallback/Cargo versions (no commit or tag)
changelog version:
    #!/usr/bin/env bash
    set -euo pipefail
    ver="{{version}}"
    ver="${ver#v}"
    if [[ ! "$ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]]; then
        echo "ERROR: Invalid semantic version '$ver'." >&2
        exit 1
    fi
    if grep -Eq "^## \[${ver//./\\.}\]" CHANGELOG.md; then
        echo "ERROR: CHANGELOG.md already contains a section for '[$ver]'." >&2
        exit 1
    fi
    python3 - "$ver" <<'PY'
    import re, sys
    from pathlib import Path

    ver = sys.argv[1]
    pyp = Path("pyproject.toml")
    text, n = re.subn(
        r'^(fallback-version\s*=\s*")[^"]+(")',
        rf'\g<1>{ver}\g<2>',
        pyp.read_text(encoding="utf-8"),
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        sys.exit("ERROR: Expected one fallback-version entry in pyproject.toml.")
    pyp.write_text(text, encoding="utf-8")

    cargo = Path("rust/Cargo.toml")
    if cargo.is_file():
        ctext, cn = re.subn(
            r'^(version\s*=\s*")[^"]+(")',
            rf'\g<1>{ver}\g<2>',
            cargo.read_text(encoding="utf-8"),
            count=1,
            flags=re.MULTILINE,
        )
        if cn != 1:
            sys.exit("ERROR: Expected a package version entry in rust/Cargo.toml.")
        cargo.write_text(ctext, encoding="utf-8")
    PY
    if [ -f rust/Cargo.toml ]; then
        cargo metadata --manifest-path rust/Cargo.toml --format-version 1 >/dev/null
    fi
    uvx git-cliff --config cliff.toml --unreleased --tag "v$ver" --prepend CHANGELOG.md
    python3 - "$ver" <<'PY'
    import re, sys
    from pathlib import Path

    ver = sys.argv[1]
    text = Path("CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(
        rf"^## \[{re.escape(ver)}\][^\n]*\n(.*?)(?=^## \[|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    if m is None or not m.group(1).strip():
        sys.exit(f"ERROR: git-cliff produced no entries for '## [{ver}]'. Ensure unreleased conventional commits exist.")
    if not text.endswith("\n"):
        Path("CHANGELOG.md").write_text(text + "\n", encoding="utf-8")
    PY

# Validate CHANGELOG.md, commit chore(release): v<version>, and create annotated tag v<version> locally (no push)
release version:
    #!/usr/bin/env bash
    set -euo pipefail
    ver="{{version}}"
    ver="${ver#v}"
    if [[ ! "$ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]]; then
        echo "ERROR: Invalid semantic version '$ver'." >&2
        exit 1
    fi
    if git rev-parse -q --verify "refs/tags/v$ver" >/dev/null; then
        echo "ERROR: Git tag 'v$ver' already exists." >&2
        exit 1
    fi
    python3 - <<'PY'
    import subprocess, sys

    allowed = {"CHANGELOG.md", "pyproject.toml", "rust/Cargo.toml", "rust/Cargo.lock"}
    out = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True)
    dirty = [line[3:].strip() for line in out.splitlines() if line.strip() and line[3:].strip() not in allowed]
    if dirty:
        sys.exit(f"ERROR: Working tree has unrelated modified tracked files: {', '.join(dirty)}")
    PY
    if ! grep -Eq "^## \[${ver//./\\.}\]" CHANGELOG.md; then
        just changelog "$ver"
    else
        python3 - "$ver" <<'PY'
    import re, sys
    from pathlib import Path

    ver = sys.argv[1]
    pyp = Path("pyproject.toml")
    text, n = re.subn(
        r'^(fallback-version\s*=\s*")[^"]+(")',
        rf'\g<1>{ver}\g<2>',
        pyp.read_text(encoding="utf-8"),
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        sys.exit("ERROR: Expected one fallback-version entry in pyproject.toml.")
    pyp.write_text(text, encoding="utf-8")

    cargo = Path("rust/Cargo.toml")
    if cargo.is_file():
        ctext, cn = re.subn(
            r'^(version\s*=\s*")[^"]+(")',
            rf'\g<1>{ver}\g<2>',
            cargo.read_text(encoding="utf-8"),
            count=1,
            flags=re.MULTILINE,
        )
        if cn != 1:
            sys.exit("ERROR: Expected a package version entry in rust/Cargo.toml.")
        cargo.write_text(ctext, encoding="utf-8")
    PY
        if [ -f rust/Cargo.toml ]; then
            cargo metadata --manifest-path rust/Cargo.toml --format-version 1 >/dev/null
        fi
    fi
    python3 - "$ver" <<'PY'
    import re, sys
    from pathlib import Path

    ver = sys.argv[1]
    text = Path("CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(
        rf"^## \[{re.escape(ver)}\][^\n]*\n(.*?)(?=^## \[|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    if m is None or not m.group(1).strip():
        sys.exit(f"ERROR: CHANGELOG.md is missing a non-empty '## [{ver}]' section.")
    PY
    files=(CHANGELOG.md pyproject.toml)
    [ -f rust/Cargo.toml ] && files+=(rust/Cargo.toml)
    [ -f rust/Cargo.lock ] && files+=(rust/Cargo.lock)
    git add "${files[@]}"
    if ! git diff --cached --quiet; then
        git commit -m "chore(release): v$ver"
    fi
    git tag -a "v$ver" -m "Release v$ver"
    echo "Created commit and tag v$ver. Review with 'git show v$ver', then publish with 'git push origin main --follow-tags'."

# Launch interactive `bacon` watcher (writes `.bacon-locations` automatically)
bacon job="clippy-all":
    CARGO_TERM_COLOR=always bacon {{job}}

# Symlink `skills/baclib` into `~/.agents/skills/baclib` for local coding agents
skill-install:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p "$HOME/.agents/skills"
    target="$HOME/.agents/skills/baclib"
    src="$PWD/skills/baclib"
    if [ -e "$target" ] && [ ! -L "$target" ]; then
        echo "ERROR: '$target' already exists and is not a symlink; refusing to overwrite." >&2
        exit 1
    fi
    ln -sfn "$src" "$target"
    echo "Linked $target -> $src"

# Install required CLI tools & stable Rust components on macOS
bootstrap:
    rustup update stable && rustup show active-toolchain
    rustup target add x86_64-apple-darwin
    command -v cargo-binstall >/dev/null || brew install cargo-binstall
    command -v bacon >/dev/null || brew install bacon
    command -v cargo-deny >/dev/null || brew install cargo-deny
    command -v rtk >/dev/null || brew install rtk
    command -v ast-grep >/dev/null || brew install ast-grep
    command -v cargo-nextest >/dev/null || cargo binstall --no-confirm cargo-nextest
    command -v cargo-shear >/dev/null || cargo binstall --no-confirm cargo-shear
    uv sync
    .venv/bin/prek install
