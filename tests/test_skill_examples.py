"""Mechanically verify `skills/baclib/` frontmatter, links, import map symbols, and Python examples."""

import ast
import importlib
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SKILL_DIR = _ROOT / "skills" / "baclib"
_SKILL_MD = _SKILL_DIR / "SKILL.md"
_REFS_DIR = _SKILL_DIR / "references"
_EXPECTED_REFS = (
    "io-and-bacz.md",
    "seq-and-reads.md",
    "align-and-mapping.md",
    "kmers-and-sketches.md",
    "graphs-and-assembly.md",
    "phylo-and-math.md",
    "clients.md",
    "extending-baclib.md",
    "ml-and-tensors.md",
)

_OPEN_FENCE_RE = re.compile(r"^[ \t]*```([A-Za-z0-9_-]*)[ \t]*$")
_CLOSE_FENCE_RE = re.compile(r"^[ \t]*```[ \t]*$")
_REF_LINK_RE = re.compile(r"\(\./references/([A-Za-z0-9_.-]+\.md)\)")
_SYMBOL_RE = re.compile(r"`(baclib(?:\.[A-Za-z_][A-Za-z0-9_]*)+)(?:\(\))?`")
_FORBIDDEN_DASHES = ("\u2013", "\u2014")


@dataclass(frozen=True, slots=True)
class _SkillExample:
    block_id: str
    rel_path: str
    code: str
    live_network: bool


def _skill_markdown_files() -> list[Path]:
    files = [_SKILL_MD]
    if _REFS_DIR.is_dir():
        files.extend(sorted(_REFS_DIR.glob("*.md")))
    return files


def _strip_fenced_blocks(text: str) -> str:
    kept: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if not in_fence and _OPEN_FENCE_RE.match(line):
            in_fence = True
            continue
        if in_fence:
            if _CLOSE_FENCE_RE.match(line):
                in_fence = False
            continue
        kept.append(line)
    return "\n".join(kept)


def _extract_python_blocks(path: Path) -> list[_SkillExample]:
    rel_path = path.relative_to(_ROOT).as_posix()
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[_SkillExample] = []
    prev_nonempty = ""
    i = 0
    block_idx = 0
    while i < len(lines):
        m = _OPEN_FENCE_RE.match(lines[i])
        if m:
            lang = m.group(1)
            live_network = prev_nonempty == "<!-- live-network -->"
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not _CLOSE_FENCE_RE.match(lines[i]):
                code_lines.append(lines[i])
                i += 1
            if lang == "python":
                code = textwrap.dedent("\n".join(code_lines)).strip()
                if code:
                    block_idx += 1
                    blocks.append(
                        _SkillExample(
                            block_id=f"{rel_path}#block{block_idx}",
                            rel_path=rel_path,
                            code=code,
                            live_network=live_network,
                        )
                    )
            prev_nonempty = ""
        elif stripped := lines[i].strip():
            prev_nonempty = stripped
        i += 1
    return blocks


def _extract_backticked_symbols(path: Path) -> list[str]:
    prose = _strip_fenced_blocks(path.read_text(encoding="utf-8"))
    seen: dict[str, None] = {}
    for match in _SYMBOL_RE.finditer(prose):
        seen[match.group(1)] = None
    return list(seen)


def _resolve_dotted_symbol(dotted: str) -> object:
    parts = dotted.split(".")
    for split in range(len(parts), 0, -1):
        mod_name = ".".join(parts[:split])
        try:
            obj: object = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        attrs = parts[split:]
        for attr in attrs:
            if not hasattr(obj, attr):
                raise AssertionError(f"Symbol `{dotted}` missing attribute `{attr}` on `{mod_name}`")
            obj = getattr(obj, attr)
        return obj
    raise AssertionError(f"Could not import any module prefix for `{dotted}`")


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


_ALL_MD_FILES = _skill_markdown_files()
_ALL_EXAMPLES = [blk for md in _ALL_MD_FILES for blk in _extract_python_blocks(md)]
_ALL_SYMBOL_CHECKS = [
    (md.relative_to(_ROOT).as_posix(), sym) for md in _ALL_MD_FILES for sym in _extract_backticked_symbols(md)
]


def test_skill_frontmatter_and_reference_links() -> None:
    assert _SKILL_MD.is_file(), "skills/baclib/SKILL.md is missing"
    text = _SKILL_MD.read_text(encoding="utf-8")
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    _, frontmatter, body = text.split("---\n", 2)
    assert re.search(r"^name:\s*baclib\s*$", frontmatter, flags=re.MULTILINE), "frontmatter must set `name: baclib`"
    desc_match = re.search(r"^description:\s*(.+)$", frontmatter, flags=re.MULTILINE)
    assert desc_match is not None and desc_match.group(1).strip(), "frontmatter must set non-empty `description`"
    assert body.strip(), "SKILL.md body must not be empty"

    actual_refs = sorted(p.name for p in _REFS_DIR.glob("*.md"))
    assert actual_refs == sorted(_EXPECTED_REFS), f"Unexpected reference files: {actual_refs}"

    linked_refs = set(_REF_LINK_RE.findall(body))
    assert linked_refs == set(actual_refs), f"SKILL.md links {sorted(linked_refs)} != disk refs {actual_refs}"
    for name in linked_refs:
        assert (_REFS_DIR / name).is_file()


def test_skill_import_map_minimum_coverage() -> None:
    skill_symbols = _extract_backticked_symbols(_SKILL_MD)
    assert len(skill_symbols) >= 50, f"Expected >= 50 distinct baclib.* symbols in SKILL.md, got {len(skill_symbols)}"


@pytest.mark.parametrize(
    "path",
    [*_ALL_MD_FILES, Path(__file__)],
    ids=[p.relative_to(_ROOT).as_posix() for p in [*_ALL_MD_FILES, Path(__file__)]],
)
def test_no_em_or_en_dashes(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for ch in _FORBIDDEN_DASHES:
        assert ch not in text, f"{path.relative_to(_ROOT).as_posix()} contains forbidden Unicode dash U+{ord(ch):04X}"


@pytest.mark.parametrize("path", _ALL_MD_FILES, ids=[p.relative_to(_ROOT).as_posix() for p in _ALL_MD_FILES])
def test_each_skill_doc_has_python_example(path: Path) -> None:
    blocks = _extract_python_blocks(path)
    assert len(blocks) >= 1, f"{path.relative_to(_ROOT).as_posix()} must contain at least one ```python example"


@pytest.mark.parametrize(
    ("rel_path", "symbol"),
    _ALL_SYMBOL_CHECKS,
    ids=[f"{rel}:{sym}" for rel, sym in _ALL_SYMBOL_CHECKS],
)
def test_backticked_baclib_symbol_resolves(rel_path: str, symbol: str) -> None:
    assert _resolve_dotted_symbol(symbol) is not None, f"{rel_path}: failed to resolve `{symbol}`"


@pytest.mark.parametrize("block", _ALL_EXAMPLES, ids=[b.block_id for b in _ALL_EXAMPLES])
def test_skill_python_example_executes(block: _SkillExample, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if block.live_network:
        _validate_live_network_block(block.code, block.block_id)
        return
    monkeypatch.chdir(tmp_path)
    exec(compile(block.code, block.block_id, "exec"), {"__name__": "__main__"})
