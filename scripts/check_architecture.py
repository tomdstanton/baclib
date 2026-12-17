"""Mechanical enforcement of `baclib` LOC budgets, module layout, bidirectional FFI liveness, and `ast-grep` rules."""

import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

RUST_MAX_LOC = 1000
PYTHON_MAX_LOC = 1100
TEST_MAX_LOC = 350

_RUST_EXTERN_RE = re.compile(r'extern\s+"C"\s+fn\s+(bl_[a-z0-9_]+)\b')


def _count_lines(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for _ in fh)


def _count_python_code_lines(path: Path) -> int:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    doc_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                doc_lines.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return len(source.splitlines()) - len(doc_lines)


def _count_rust_code_lines(path: Path) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    code_lines = 0
    in_block_doc = False
    for line in lines:
        stripped = line.strip()
        if in_block_doc:
            if "*/" in stripped:
                in_block_doc = False
                if stripped.split("*/", 1)[1].strip():
                    code_lines += 1
            continue
        if stripped.startswith(("///", "//!")):
            continue
        if (stripped.startswith("/**") and not stripped.startswith("/**/")) or stripped.startswith("/*!"):
            body = stripped[3:]
            if "*/" in body:
                if body.split("*/", 1)[1].strip():
                    code_lines += 1
            else:
                in_block_doc = True
            continue
        code_lines += 1
    return code_lines


def _base_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Subscript):
        return _base_name(node.value)
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _extract_returned_type_names(expr: ast.expr | None) -> set[str]:
    if expr is None:
        return set()
    if isinstance(expr, ast.Name):
        return {expr.id}
    if isinstance(expr, ast.Attribute):
        return {expr.attr}
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        try:
            parsed = ast.parse(expr.value, mode="eval").body
        except SyntaxError:
            return {expr.value}
        return _extract_returned_type_names(parsed)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        return _extract_returned_type_names(expr.left) | _extract_returned_type_names(expr.right)
    if isinstance(expr, ast.Subscript):
        base = _base_name(expr.value)
        if base in ("Optional", "Union", "tuple", "Tuple"):
            if isinstance(expr.slice, ast.Tuple):
                out: set[str] = set()
                for elt in expr.slice.elts:
                    if not (isinstance(elt, ast.Constant) and elt.value is Ellipsis):
                        out |= _extract_returned_type_names(elt)
                return out
            return _extract_returned_type_names(expr.slice)
        if base == "Annotated" and isinstance(expr.slice, ast.Tuple) and expr.slice.elts:
            return _extract_returned_type_names(expr.slice.elts[0])
        return {base} if base is not None else set()
    return set()


def _has_dataclass_decorator(cls_node: ast.ClassDef) -> bool:
    for dec in cls_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if (isinstance(target, ast.Name) and target.id == "dataclass") or (
            isinstance(target, ast.Attribute) and target.attr == "dataclass"
        ):
            return True
    return False


def _check_ffi_and_struct_invariants(root: Path, errors: list[str]) -> None:
    rust_exports: dict[str, Path] = {}
    for rs_file in sorted((root / "rust/src").rglob("*.rs")):
        text = rs_file.read_text(encoding="utf-8")
        for match in _RUST_EXTERN_RE.finditer(text):
            rust_exports[match.group(1)] = rs_file

    native_bl_calls: set[str] = set()
    native_bl_specs: dict[str, Path] = {}
    native_methods: list[tuple[Path, str, str, int]] = []
    all_attr_refs: set[str] = set()
    class_defs: list[tuple[Path, str, tuple[str, ...], bool, int]] = []
    src_class_nodes: list[tuple[Path, ast.ClassDef]] = []

    for py_file in sorted((root / "src/baclib").rglob("*.py")):
        if py_file.name in ("_version.py", "__init__.py"):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        is_native = py_file.parent == (root / "src/baclib/_native")

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                all_attr_refs.add(node.attr)
                if is_native and node.attr.startswith("bl_"):
                    native_bl_calls.add(node.attr)
            elif is_native and isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.startswith("bl_"):
                    native_bl_specs[node.value] = py_file

        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            bases = tuple(b for base in node.bases if (b := _base_name(base)) is not None)
            class_defs.append((py_file, node.name, bases, _has_dataclass_decorator(node), node.lineno))
            src_class_nodes.append((py_file, node))
            if is_native and node.name.startswith("Native"):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                        native_methods.append((py_file, node.name, item.name, item.lineno))

    for test_file in sorted((root / "tests").rglob("*.py")):
        tree = ast.parse(test_file.read_text(encoding="utf-8"), filename=str(test_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = tuple(b for base in node.bases if (b := _base_name(base)) is not None)
                class_defs.append((test_file, node.name, bases, _has_dataclass_decorator(node), node.lineno))

    for sym, rs_file in sorted(rust_exports.items()):
        if sym not in native_bl_calls:
            errors.append(f"{rs_file}: Rust FFI export `{sym}` has 0 callers in `src/baclib/_native/*.py`")

    for sym, py_file in sorted(native_bl_specs.items()):
        if sym not in rust_exports:
            errors.append(f"{py_file}: bound C-ABI symbol `{sym}` does not exist in `rust/src/**/*.rs`")
        elif sym not in native_bl_calls:
            errors.append(f"{py_file}: bound C-ABI symbol `{sym}` is never invoked in `src/baclib/_native/*.py`")

    for py_file, cls_name, method_name, lineno in native_methods:
        if method_name not in all_attr_refs:
            errors.append(f"{py_file}:{lineno}: `{cls_name}.{method_name}` has 0 callers across `src/baclib/`")

    struct_classes: set[str] = {"Struct", "Batch", "RaggedBatch", "Tool", "Pipeline", "BoundTool", "ChainPipeline"}
    changed = True
    while changed:
        changed = False
        for _pf, cname, bases, _has_dc, _ln in class_defs:
            if cname not in struct_classes and any(b in struct_classes for b in bases):
                struct_classes.add(cname)
                changed = True

    for py_file, cname, _bases, has_dc, lineno in class_defs:
        if has_dc and cname in struct_classes:
            errors.append(f"{py_file}:{lineno}: `{cname}` inherits from `Struct` and must not carry `@dataclass`")

    view_classes: set[str] = {"View"}
    changed = True
    while changed:
        changed = False
        for _pf, cname, bases, _has_dc, _ln in class_defs:
            if cname not in view_classes and any(b in view_classes for b in bases):
                view_classes.add(cname)
                changed = True

    allowed_cursor_methods = frozenset({"__getitem__", "__next__", "_get_view"})
    for py_file, cls_node in src_class_nodes:
        if cls_node.name in view_classes:
            continue
        for item in cls_node.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if item.name in allowed_cursor_methods:
                continue
            if bad := sorted(_extract_returned_type_names(item.returns) & view_classes):
                errors.append(
                    f"{py_file}:{item.lineno}: `{cls_node.name}.{item.name}` returns View cursor {bad}; "
                    "return a `Batch`/`Struct` container instead"
                )

    engine_classes: set[str] = {"Tool", "Pipeline"}
    engine_bases: dict[str, tuple[str, ...]] = {}
    engine_calls: dict[str, ast.FunctionDef | None] = {}
    changed = True
    while changed:
        changed = False
        for _pf, cname, bases, _has_dc, _ln in class_defs:
            if cname not in engine_classes and any(b in engine_classes for b in bases):
                engine_classes.add(cname)
                changed = True

    forbidden_tool_verbs = frozenset({"find", "scan", "extract", "sketch", "cluster", "infer"})
    for py_file, cls_node in src_class_nodes:
        if cls_node.name not in engine_classes or cls_node.name in ("Tool", "Pipeline"):
            continue
        bases = tuple(b for base in cls_node.bases if (b := _base_name(base)) is not None)
        engine_bases[cls_node.name] = bases
        call_def: ast.FunctionDef | None = None
        for item in cls_node.body:
            if not isinstance(item, ast.FunctionDef):
                continue
            if item.name in forbidden_tool_verbs:
                errors.append(
                    f"{py_file}:{item.lineno}: `Tool`/`Pipeline` subclass `{cls_node.name}` must not define redundant "
                    f"primary verb method `{item.name}`; use `__call__` directly"
                )
            elif item.name == "__call__":
                is_abstract = any(
                    (isinstance(d, ast.Name) and d.id == "abstractmethod")
                    or (isinstance(d, ast.Attribute) and d.attr == "abstractmethod")
                    for d in item.decorator_list
                )
                if not is_abstract:
                    call_def = item
        engine_calls[cls_node.name] = call_def

    for py_file, cls_node in src_class_nodes:
        if cls_node.name not in engine_classes or cls_node.name in ("Tool", "Pipeline"):
            continue
        if "ABC" in engine_bases.get(cls_node.name, ()):
            continue
        eff_call = engine_calls.get(cls_node.name)
        queue = list(engine_bases.get(cls_node.name, ()))
        seen: set[str] = {cls_node.name}
        while eff_call is None and queue:
            anc = queue.pop(0)
            if anc in seen:
                continue
            seen.add(anc)
            eff_call = engine_calls.get(anc)
            queue.extend(engine_bases.get(anc, ()))
        if eff_call is None:
            errors.append(
                f"{py_file}:{cls_node.lineno}: concrete `Tool`/`Pipeline` subclass `{cls_node.name}` must implement `__call__`"
            )
        else:
            if eff_call.returns is None:
                errors.append(
                    f"{py_file}:{eff_call.lineno}: `{cls_node.name}.__call__` must annotate its `Batch` return type"
                )
            if not ast.get_docstring(eff_call):
                errors.append(
                    f"{py_file}:{eff_call.lineno}: `{cls_node.name}.__call__` must have a Google-style docstring"
                )


def check_architecture(root: Path = Path(".")) -> int:
    """Validate LOC caps, zero-byte `__init__.py`, Rust 2024 layout, FFI liveness, and `ast-grep scan` rules."""
    errors: list[str] = []

    for mod_rs in sorted((root / "rust/src").rglob("mod.rs")):
        errors.append(f"{mod_rs}: `mod.rs` is forbidden; use Rust 2024 `parent.rs` + `parent/child.rs` layout")

    for rs_file in sorted((root / "rust/src").rglob("*.rs")):
        loc = _count_rust_code_lines(rs_file)
        if loc > RUST_MAX_LOC:
            errors.append(f"{rs_file}: {loc} code LOC exceeds Rust limit ({RUST_MAX_LOC} LOC)")

    for py_file in sorted((root / "src/baclib").rglob("*.py")):
        if py_file.name == "_version.py":
            continue
        if py_file.name == "__init__.py":
            size = py_file.stat().st_size
            if size != 0:
                errors.append(f"{py_file}: `__init__.py` must be 0 bytes (found {size} bytes)")
            continue
        loc = _count_python_code_lines(py_file)
        if loc > PYTHON_MAX_LOC:
            errors.append(f"{py_file}: {loc} code LOC exceeds Python module limit ({PYTHON_MAX_LOC} LOC)")

    for test_file in sorted((root / "tests").rglob("*.py")):
        loc = _count_lines(test_file)
        if loc > TEST_MAX_LOC:
            errors.append(f"{test_file}: {loc} LOC exceeds test module limit ({TEST_MAX_LOC} LOC)")

    _check_ffi_and_struct_invariants(root, errors)

    ast_grep = shutil.which("ast-grep")
    if ast_grep is None:
        errors.append("ast-grep CLI not found on PATH; install `ast-grep` to verify AST invariants")
    else:
        proc = subprocess.run([ast_grep, "scan"], cwd=root, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            diag = (proc.stdout + proc.stderr).strip()
            errors.append(f"`ast-grep scan` failed:\n{diag}")

    if errors:
        for err in errors:
            print(f"arch-error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(check_architecture())
