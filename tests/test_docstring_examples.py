"""Mechanically verify every fenced ```` ```python ```` docstring example across all public `baclib` modules."""

import ast
import importlib
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _ROOT / "src" / "baclib"
_OPEN_FENCE_RE = re.compile(r"^[ \t]*```python[ \t]*$")
_CLOSE_FENCE_RE = re.compile(r"^[ \t]*```[ \t]*$")


@dataclass(frozen=True, slots=True)
class _ExampleBlock:
    block_id: str
    rel_path: str
    code: str
    live_network: bool


def _public_module_paths() -> list[Path]:
    paths: list[Path] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        if path.name in ("__init__.py", "_version.py"):
            continue
        if "_native" in path.relative_to(_SRC_ROOT).parts:
            continue
        paths.append(path)
    return paths


def _extract_blocks(docstring: str, rel_path: str, qualname: str) -> list[_ExampleBlock]:
    blocks: list[_ExampleBlock] = []
    lines = docstring.splitlines()
    prev_nonempty = ""
    i = 0
    block_idx = 0
    while i < len(lines):
        line = lines[i]
        if _OPEN_FENCE_RE.match(line):
            live_network = prev_nonempty == "<!-- live-network -->"
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not _CLOSE_FENCE_RE.match(lines[i]):
                code_lines.append(lines[i])
                i += 1
            code = textwrap.dedent("\n".join(code_lines)).strip()
            if code:
                block_idx += 1
                blocks.append(
                    _ExampleBlock(
                        block_id=f"{rel_path}:{qualname}#block{block_idx}",
                        rel_path=rel_path,
                        code=code,
                        live_network=live_network,
                    )
                )
            prev_nonempty = ""
        elif stripped := line.strip():
            prev_nonempty = stripped
        i += 1
    return blocks


def _walk_docstring_nodes(
    node: ast.AST,
    rel_path: str,
    prefix: str,
    out: list[_ExampleBlock],
) -> None:
    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        qualname = "<module>" if isinstance(node, ast.Module) else (f"{prefix}.{node.name}" if prefix else node.name)
        doc = ast.get_docstring(node, clean=True)
        if doc:
            out.extend(_extract_blocks(doc, rel_path, qualname))
        next_prefix = "" if isinstance(node, ast.Module) else qualname
        for child in node.body:
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                _walk_docstring_nodes(child, rel_path, next_prefix, out)


def _collect_all_examples() -> tuple[list[str], dict[str, int], list[_ExampleBlock]]:
    rel_paths: list[str] = []
    counts: dict[str, int] = {}
    blocks: list[_ExampleBlock] = []
    for path in _public_module_paths():
        rel_path = path.relative_to(_ROOT).as_posix()
        rel_paths.append(rel_path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel_path)
        mod_blocks: list[_ExampleBlock] = []
        _walk_docstring_nodes(tree, rel_path, "", mod_blocks)
        counts[rel_path] = len(mod_blocks)
        blocks.extend(mod_blocks)
    return rel_paths, counts, blocks


_PUBLIC_MODULES, _MODULE_EXAMPLE_COUNTS, _EXAMPLE_BLOCKS = _collect_all_examples()


def _validate_live_network_block(code: str, block_id: str) -> None:
    compile(code, block_id, "exec")
    tree = ast.parse(code, filename=block_id)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                importlib.import_module(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mod = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name != "*" and not hasattr(mod, alias.name):
                    try:
                        importlib.import_module(f"{node.module}.{alias.name}")
                    except ModuleNotFoundError as exc:
                        raise AssertionError(
                            f"{block_id}: imported symbol `{alias.name}` not found in `{node.module}`"
                        ) from exc


@pytest.mark.parametrize("rel_path", _PUBLIC_MODULES, ids=_PUBLIC_MODULES)
def test_public_module_has_docstring_example(rel_path: str) -> None:
    assert _MODULE_EXAMPLE_COUNTS[rel_path] >= 1, (
        f"{rel_path}: public module must contain at least one fenced ```python docstring example"
    )


@pytest.mark.parametrize("block", _EXAMPLE_BLOCKS, ids=[b.block_id for b in _EXAMPLE_BLOCKS])
def test_docstring_example_executes(block: _ExampleBlock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if block.live_network:
        _validate_live_network_block(block.code, block.block_id)
        return
    monkeypatch.chdir(tmp_path)
    exec(compile(block.code, block.block_id, "exec"), {"__name__": "__main__"})
