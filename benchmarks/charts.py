"""Build interactive [xy](https://github.com/reflex-dev/xy) charts and Markdown tables from `docs/assets/benchmarks/summary.json`."""

import base64
import html
import importlib.resources
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, final

import xy


@final
class BenchmarkCharts:
    """Interactive WebGL2 [xy](https://github.com/reflex-dev/xy) chart and table builders consumed by `docs/benchmarks.md`."""

    SUMMARY_PATH: ClassVar[Path] = (
        Path(__file__).resolve().parents[1] / "docs" / "assets" / "benchmarks" / "summary.json"
    )
    _CATEGORY_ORDER: ClassVar[tuple[tuple[str, str], ...]] = (
        ("SoA & FFI", "#06b6d4"),
        ("K-mers & Sketches", "#0ea5e9"),
        ("Suffix & Exact", "#14b8a6"),
        ("Alignment & HMM", "#2563eb"),
        ("Gene & Genome", "#6366f1"),
        ("Sparse & Graph", "#8b5cf6"),
        ("Phylogenetics", "#ec4899"),
        ("Columnar & Bio I/O", "#f59e0b"),
    )
    _TIER_ORDER: ClassVar[tuple[tuple[str, str], ...]] = (
        ("View Cursor", "#06b6d4"),
        ("SoA Batch / Matrix", "#2563eb"),
        ("Tool / Pipeline Engine", "#8b5cf6"),
    )
    _SCRIPT_CLOSE_RE: ClassVar[re.Pattern[str]] = re.compile(r"</script", re.IGNORECASE)
    _CARD_CSS: ClassVar[str] = (
        ":root,[data-md-color-scheme='default']{"
        "--baclib-chart-bg:#ffffff;--baclib-chart-plot:#f8fafc;--baclib-chart-grid:#e2e8f0;"
        "--baclib-chart-axis:#cbd5e1;--baclib-chart-text:#1e293b;--baclib-chart-border:#e2e8f0;}"
        "[data-md-color-scheme='slate']{"
        "--baclib-chart-bg:#0f172a;--baclib-chart-plot:#1e293b;--baclib-chart-grid:#334155;"
        "--baclib-chart-axis:#475569;--baclib-chart-text:#e2e8f0;--baclib-chart-border:#1e293b;}"
        ".baclib-xy-card{margin:1.15rem 0;padding:0.75rem 0.9rem;border-radius:0.65rem;"
        "border:1px solid var(--baclib-chart-border,#e2e8f0);"
        "background:var(--baclib-chart-bg,#ffffff);box-shadow:0 1px 3px rgba(15,23,42,0.05);}"
    )

    @classmethod
    def _load_summary(cls, summary_path: Path | None = None) -> dict[str, Any]:
        path = cls.SUMMARY_PATH if summary_path is None else summary_path
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _live_theme() -> Any:
        return xy.theme(
            background="var(--baclib-chart-bg, #ffffff)",
            plot_background="var(--baclib-chart-plot, #f8fafc)",
            grid_color="var(--baclib-chart-grid, #e2e8f0)",
            axis_color="var(--baclib-chart-axis, #cbd5e1)",
            text_color="var(--baclib-chart-text, #1e293b)",
        )

    @classmethod
    def runtime_script_html(cls) -> str:
        """Return card theme styles and an inline script loading the [xy](https://github.com/reflex-dev/xy) standalone bundle once."""
        bundle_js = importlib.resources.files("xy").joinpath("static/standalone.js").read_text(encoding="utf-8")
        safe_js = cls._SCRIPT_CLOSE_RE.sub(r"<\\/script", bundle_js)
        return (
            f'<style data-baclib-xy-style="1">{cls._CARD_CSS}</style>\n'
            '<script data-baclib-xy-runtime="1">'
            f"if(!window.xy){{{safe_js};window.xy=xy;}}"
            "if(window.__baclibSyncXyCharts){window.__baclibSyncXyCharts();}"
            "</script>"
        )

    @classmethod
    def _render_card(cls, chart: Any, chart_id: str, *, include_bundle: bool = False) -> str:
        spec, blob = chart.figure().build_payload()
        escaped_spec = html.escape(json.dumps(spec, separators=(",", ":")), quote=True)
        b64_blob = base64.b64encode(blob).decode("ascii")
        card = (
            '<div class="baclib-xy-card">'
            f'<div id="{chart_id}" class="baclib-xy-chart" '
            f'data-xy-spec="{escaped_spec}" data-xy-blob="{b64_blob}"></div>'
            "</div>"
        )
        return f"{card}\n{cls.runtime_script_html()}" if include_bundle else card

    @staticmethod
    def _md_table(
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        alignments: Sequence[str] | None = None,
    ) -> str:
        align_map = {"left": ":---", "center": ":---:", "right": "---:"}
        specs = alignments or ("left",) * len(headers)
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(align_map[a] for a in specs) + " |",
        ]
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    @classmethod
    def environment_admonition_md(cls, summary_path: Path | None = None) -> str:
        """Render the benchmark environment admonition from committed summary metadata."""
        summary = cls._load_summary(summary_path)
        lines = [
            '!!! info "Benchmark Environment"',
            f"    - **Runtime**: {summary['python_version']}",
            f"    - **Platform**: {summary['platform_label']}",
        ]
        cpu_brand = str(summary.get("cpu_brand", "")).strip()
        if cpu_brand:
            lines.append(f"    - **CPU**: {cpu_brand}")
        lines.append(
            f"    - **Threads**: {summary['threads']} (`BACLIB_THREADS` / [Rayon](https://github.com/rayon-rs/rayon) pool)"
        )
        lines.append(
            "    - **Suite**: `benchmarks/bench_baclib.py` ([pytest-benchmark](https://pytest-benchmark.readthedocs.io/) regression gate via `just bench`)"
        )
        return "\n".join(lines)

    @classmethod
    def _latency_bar_chart_html(
        cls,
        rows: Sequence[dict[str, Any]],
        *,
        chart_id: str,
        title: str,
        height: int,
        include_bundle: bool,
    ) -> str:
        # Descending order puts the fastest kernel at the top of the horizontal bar chart.
        ordered = sorted(rows, key=lambda r: float(r["median_ms"]), reverse=True)
        labels = [str(r["short_name"]) for r in ordered]
        medians = [round(float(r["median_ms"]), 3) for r in ordered]
        half_iqrs = [round(0.5 * float(r.get("iqr_ms", 0.0)), 3) for r in ordered]
        present_cats = [
            (cat, color) for cat, color in cls._CATEGORY_ORDER if any(str(r["category"]) == cat for r in ordered)
        ]
        matrix = [
            [round(float(r["median_ms"]), 3) if str(r["category"]) == cat else 0.0 for r in ordered]
            for cat, _ in present_cats
        ]
        x_max = max((m + err for m, err in zip(medians, half_iqrs, strict=True)), default=1.0)

        chart = xy.bar_chart(
            xy.bar(
                labels,
                matrix,
                orientation="horizontal",
                mode="stacked",
                series=[cat for cat, _ in present_cats],
                colors=[color for _, color in present_cats],
                width=0.66,
                corner_radius=3.5,
                opacity=0.9,
            ),
            xy.errorbar(
                medians,
                labels,
                xerr=half_iqrs,
                name="IQR (±0.5 IQR)",
                color="#64748b",
                width=1.4,
                cap_size=0.18,
            ),
            xy.x_axis(label="Median Runtime (ms, lower is better)", domain=(0.0, max(x_max * 1.14, 0.5))),
            xy.y_axis(grid=False),
            xy.legend(loc="outside top", ncols=min(len(present_cats) + 1, 4)),
            xy.tooltip(show=True),
            xy.modebar(show=False),
            cls._live_theme(),
            title=title,
            width="100%",
            height=height,
            navigation=False,
        )
        return cls._render_card(chart, chart_id, include_bundle=include_bundle)

    @classmethod
    def fast_kernels_html(cls, *, include_bundle: bool = True, summary_path: Path | None = None) -> str:
        """Render the sub-10 ms horizontal kernel latency chart with IQR whiskers."""
        metrics = list(cls._load_summary(summary_path)["metrics"])
        fast = [m for m in metrics if float(m["median_ms"]) < 10.0]
        if not fast:
            ordered = sorted(metrics, key=lambda m: float(m["median_ms"]))
            fast = ordered[: max(1, len(ordered) // 2)]
        return cls._latency_bar_chart_html(
            fast,
            chart_id="baclib-chart-fast-kernels",
            title="Sub-10 ms Micro- & Millisecond Kernels (Median ms ± 0.5 IQR)",
            height=max(320, 34 * len(fast) + 90),
            include_bundle=include_bundle,
        )

    @classmethod
    def heavy_kernels_html(cls, *, include_bundle: bool = False, summary_path: Path | None = None) -> str:
        """Render the >=10 ms whole-replicon and full-DP horizontal kernel latency chart."""
        metrics = list(cls._load_summary(summary_path)["metrics"])
        heavy = [m for m in metrics if float(m["median_ms"]) >= 10.0]
        if not heavy:
            ordered = sorted(metrics, key=lambda m: float(m["median_ms"]))
            heavy = ordered[len(ordered) // 2 :]
        return cls._latency_bar_chart_html(
            heavy,
            chart_id="baclib-chart-heavy-kernels",
            title="Multi-Megabase & Full-DP Kernels (Median ms ± 0.5 IQR)",
            height=max(300, 36 * len(heavy) + 90),
            include_bundle=include_bundle,
        )

    @classmethod
    def footprint_html(cls, *, include_bundle: bool = False, summary_path: Path | None = None) -> str:
        """Render the shallow Python wrapper footprint column chart grouped by architectural tier."""
        tier_rank = {tier: idx for idx, (tier, _) in enumerate(cls._TIER_ORDER)}
        footprints = sorted(
            cls._load_summary(summary_path)["footprints"],
            key=lambda fp: (
                tier_rank.get(str(fp["tier"]), len(tier_rank)),
                int(fp["size_bytes"]),
                str(fp["struct_name"]),
            ),
        )
        names = [str(fp["struct_name"]) for fp in footprints]
        present_tiers = [
            (tier, color) for tier, color in cls._TIER_ORDER if any(str(fp["tier"]) == tier for fp in footprints)
        ]
        tier_matrix = [
            [float(int(fp["size_bytes"])) if str(fp["tier"]) == tier else 0.0 for fp in footprints]
            for tier, _ in present_tiers
        ]
        max_bytes = max((int(fp["size_bytes"]) for fp in footprints), default=168)

        chart = xy.column_chart(
            xy.column(
                names,
                tier_matrix,
                mode="stacked",
                series=[tier for tier, _ in present_tiers],
                colors=[color for _, color in present_tiers],
                width=0.68,
                corner_radius=3.5,
                opacity=0.9,
            ),
            xy.hline(
                152.0,
                text="Empty dict-backed Python object (~152 B)",
                color="#94a3b8",
                width=1.4,
                opacity=0.85,
            ),
            xy.x_axis(tick_label_angle=-32.0, tick_label_anchor="end", grid=False),
            xy.y_axis(
                label="Shallow Wrapper Size (Bytes, O(1) constant)",
                domain=(0.0, max(float(max_bytes) * 1.22, 180.0)),
            ),
            xy.legend(loc="outside top", ncols=3),
            xy.tooltip(show=True),
            xy.modebar(show=False),
            cls._live_theme(),
            title="Zero-Copy Struct, Batch, View & Tool Shallow Footprint (Bytes)",
            width="100%",
            height=390,
            navigation=False,
        )
        return cls._render_card(chart, "baclib-chart-footprints", include_bundle=include_bundle)

    @classmethod
    def kernel_table_md(cls, summary_path: Path | None = None) -> str:
        """Render the complete kernel throughput and latency table as GFM Markdown."""
        metrics = cls._load_summary(summary_path)["metrics"]
        rows = [
            (
                f"**{m['name']}**<br><small>{m['description']}</small>",
                str(m["category"]),
                f"{float(m['median_ms']):.2f}",
                f"{float(m.get('iqr_ms', 0.0)):.2f}",
                f"{float(m['p95_ms']):.2f}",
                f"{float(m['min_ms']):.2f}",
                str(m["throughput_str"]),
                f"<= {float(m['max_median_ms']):.0f}",
            )
            for m in metrics
        ]
        return cls._md_table(
            (
                "Benchmark",
                "Category",
                "Median (ms)",
                "IQR (ms)",
                "P95 (ms)",
                "Min (ms)",
                "Throughput",
                "Budget (ms)",
            ),
            rows,
            alignments=("left", "left", "right", "right", "right", "right", "right", "right"),
        )

    @classmethod
    def footprint_table_md(cls, summary_path: Path | None = None) -> str:
        """Render the zero-copy `Struct`/`Batch`/`View`/`Tool` audit table as GFM Markdown."""
        footprints = cls._load_summary(summary_path)["footprints"]
        rows = [
            (
                f"[`{fp['struct_name']}`][{fp['module_name']}.{fp['struct_name']}]",
                str(fp["tier"]),
                f"{int(fp['size_bytes'])}",
                "Yes" if fp["is_frozen"] else "No",
                "Yes" if fp["has_slots"] else "No",
                "Yes" if fp["arrays_readonly"] else "No",
                str(fp["role"]),
            )
            for fp in footprints
        ]
        return cls._md_table(
            (
                "Class",
                "Tier",
                "Shallow Size (Bytes)",
                "Frozen",
                "Slotted",
                "Read-Only Arrays",
                "Architectural Role",
            ),
            rows,
            alignments=("left", "left", "right", "center", "center", "center", "left"),
        )
