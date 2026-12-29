---
trigger: always_on
description: Strict baclib 100% class-encapsulated SoA, View/Batch, BitPacked, Types, Arrow, and Rust baclib-core FFI architectural invariants.
---

# baclib Architectural Invariants

- **100% class-encapsulated modules — zero floating functions or module globals**:
  - Every function, kernel, helper, lookup table, and constant in `src/baclib/` (excluding `hatch-vcs` `_version.py`) MUST live inside a class (`Struct`, `Batch`, `RaggedBatch`, `View`, `BitPacked`, or a `@final` static namespace class like `Types`, `Arrow`, `LinAlg`, `Native*`).
  - Never emit module-level `def`s (`def _init_*`, `def _build_*`, `def export_*`), module-level variables/LUTs (`_CHAR_LUT`, `_RBS_LUT`, `_LIVE_EXPORTS`), or `global`-mutating callback hooks (`set_*_hook`) to work around circular/split modules.
  - Own static lookup tables as `ClassVar[Types.*Array]` directly on the owning class (locked via `.flags.writeable = False` and passed as explicit kernel arguments from Python methods), or as `field(init=False)` arrays populated and locked in `__post_init__`.
- **Use `Types.*` directly everywhere — never re-alias array types**:
  - Annotate fields, parameters, and return types directly with `Types.UInt8Array`, `Types.Int32Array`, `Types.UInt32Array`, `Types.UInt64Array`, `Types.Float64Array[int, int]`, `Types.BytesArray`, etc.
  - Never define module-local shorthand aliases such as `type _U8 = Types.UInt8Array` or `type _I32 = Types.Int32Array`.
- **Never duplicate `Batch` / `RaggedBatch` with ad-hoc container dataclasses**:
  - Variable-length byte/element tapes belong in `RaggedBatch` subclasses (e.g. `Seqs`, `Cigars`), never standalone pseudo-batches (`ArrowVarBytes`) re-implementing `offsets` / `lengths` slicing and conversions.
- **Use `BitPacked` + `BitField` for all bit-packed integer words**:
  - Subclass `BitPacked` (or `Node` / `Edge`) with `BitField(shift=..., width=...)` descriptors for every packed 32/64-bit primitive (`Atom`, `Bond`, `CigarStep`, etc.).
  - Never hand-roll raw `<<` / `&` `pack`/`unpack` static methods on `IntEnum`s or scatter magic shift/mask literals across Python methods; use `BitField.extract`, `encode`, and `pack`, and keep matching bit-layout constants synchronized in `rust/src/`.
- **`Struct` (`@dataclass_transform`) C-ABI bridge & standalone `View` cursors**:
  - `Struct` automatically synthesizes `@dataclass(frozen=True, slots=True)` and normalizes/locks every `Types.*Array` field (native-endian, C-contiguous, `ndim`-checked, `writeable = False`) across `Struct`, `Batch`, and `RaggedBatch` subclasses.
  - Never decorate any `Struct`, `Batch`, or `RaggedBatch` subclass (in `src/` or `tests/`) with `@dataclass`, and never hand-write `np.ascontiguousarray` / `.flags.writeable = False` / `_freeze_arrays` boilerplate in `__post_init__` for annotated array fields.
  - `View` is a standalone sibling cursor `(_batch, _index)` — never inherit `View` from `Struct`, and never add speculative uncalled convenience properties to `View` subclasses.
- **Compiled kernels live in Rust (`rust/src/`) via `@final class Native*` FFI — zero Numba / `llvmlite`**:
  - baclib's sole runtime Python dependency is `numpy>=2.4`. Never import `numba` or `llvmlite` anywhere in `src/baclib/` or `tests/`.
  - Implement all compute-intensive, parallel, and SIMD kernels in Rust (`rust/src/`) with strictly `cargo-deny`-gated, minimal `default-features = false` numerical/concurrency crates (`rayon`, `faer`, `statrs`; banning `rand`, `nalgebra`, and `serde`), using the `pool::parallel_for` / `pool::install` Rayon work-stealing pool and `BlBuf` zero-copy ownership transfer.
  - Expose every `extern "C" fn bl_*` symbol strictly through a `@final class Native*` static namespace in `src/baclib/_native/` using `Native.bind_lazy`, canonical `#[repr(C)]` borrow views (`BlSeqsView`, `BlRaggedView`, `BlIntervalsView`, `BlCsrView`), and field-aligned `Native.take_struct` ($\to$ `Struct._from_native`) / `Native.take_array`.
  - Domain modules outside `src/baclib/_native/` must never touch `ctypes` or `Native.ptr(...)`. Zero dead `bl_*` exports or `Native*` methods are permitted (`just arch`).
- **Strict `View` cursor purity & `Tool[In, Out]` / `Pipeline[In, Out]` engine boundaries**:
  - `View` subclasses expose **only** `__init__`, zero-copy slice properties, and `Column` descriptors — zero compiled kernels, zero multi-record factories, and zero `self.to_batch().<op>()[0]` wrappers.
  - Subclass `Tool[In, Out]` or `Pipeline[In, Out]` from `baclib.pipeline` (where `In` is a concrete `Batch` or 2-tuple of `Batch`es and `Out: Batch[Any]`) for all configured `Batch`-to-`Batch` algorithm engines and multi-tool workflows (`kw_only=True` by default, auto-bound `input_type`/`output_type`, `.bind_queries()`/`.bind_targets()` $\to$ `BoundTool`, `t1 | t2` $\to$ `ChainPipeline`, out-of-core `.stream()`/`.to_store()`, and `__call__` as the sole canonical primary entrypoint — zero redundant `<verb>()` aliases like `.find`/`.scan`/`.extract`/`.sketch`/`.cluster`/`.infer`). Keep non-`Batch` helpers (`AlphabetSniffer`, static `HasherBase`) directly on `Struct`.
- **Canonical domain & IO module placement**:
  - Place all file formats, array streamers, compression codecs, and on-disk stores (`BatchStore`, `NpyReader`/`NpyWriter`, `SeekableZstd*`) under `src/baclib/io/` (`rust/src/io/`), and extend canonical domain registries (e.g. `Alphabet` / `GeneticCode` in `seq/alphabet.py`) rather than creating local duplicate singletons.
- **Module DAG, structural linting, & file budgets**:
  - Keep all `__init__.py` files `0` bytes (zero `__all__`, shims, or re-exports), zero `if TYPE_CHECKING:` blocks, zero function-local imports, and zero `mod.rs` files in `rust/src/` (use Rust 2024 `parent.rs` + `parent/child.rs` layout).
  - Keep every `rust/src/**/*.rs <= 1,000` non-doc-comment LOC (after `cargo fmt`, excluding `rust/vendor/**`), every `src/baclib/**/*.py <= 1,100` non-docstring LOC, and every `tests/*.py <= 350` total LOC (after `ruff format`), and provide Google-style docstrings on every concrete `Tool`/`Pipeline.__call__`.
  - Enforce all file budgets, FFI liveness, and `sgconfig.yml` AST rules via `just arch` (`scripts/check_architecture.py` + `ast-grep scan`).
  - Update `skills/baclib/` whenever renaming, moving, or removing any public `baclib` module, class, or method (enforced by `tests/test_skill_examples.py`).
