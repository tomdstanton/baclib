"""Opt-in isolated tests verifying packaged wheel installation and real `pyarrow` / `polars` Arrow C Stream interop."""

import importlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from baclib.interval import Interval, Intervals, Strand
from baclib.seq.assembly import Assemblies
from baclib.seq.genome import Genomes
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.variants import Variant, Variants


def _load_interop(name: str) -> Any:
    if os.environ.get("BACLIB_REQUIRE_INTEROP") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


def _sample_batches() -> tuple[Intervals, Seqs[Any], Variants, Features]:
    ivs = Intervals(
        starts=np.array([10, 120, 300], dtype=np.int32),
        ends=np.array([95, 240, 410], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.REVERSE, Strand.UNSTRANDED], dtype=np.int8),
    )
    seqs = Seqs.from_parts(
        [b"NC_000913.3_dnaA", b"NC_000913.3_recA"],
        [b"ATGTCACTTTCGCTTTGGCAGCAG", b"ATGGCTATCGACGAAAACAAACAG"],
    )
    variants = Variants.from_list(
        [
            Variant(0, 5, b"C", b"T", qual=90.0, frequency=1.0, depth=30, alt_depth=30),
            Variant(0, 12, b"GT", b"", qual=85.0, frequency=0.5, depth=20, alt_depth=10, haplotype_id=1),
        ]
    )
    feats = Features.from_list(
        [
            Feature(
                FeatureKey.CDS,
                Interval(10, 95, Strand.FORWARD),
                Qualifiers.from_mapping({b"locus_tag": b"b0001", b"gene": b"dnaA"}),
            ),
            Feature(
                FeatureKey.CDS,
                Interval(120, 240, Strand.REVERSE),
                Qualifiers.from_mapping({b"locus_tag": b"b0002", b"gene": b"recA"}),
            ),
        ]
    )
    return ivs, seqs, variants, feats


def test_installed_wheel_origin_when_required() -> None:
    if os.environ.get("BACLIB_REQUIRE_WHEEL") != "1":
        pytest.skip("Editable checkout allowed unless BACLIB_REQUIRE_WHEEL=1")
    mod_file = importlib.import_module("baclib.interval").__file__
    assert mod_file is not None
    parts = Path(mod_file).resolve().parts
    assert "site-packages" in parts, f"Expected baclib loaded from installed wheel, got {mod_file}"


def test_pyarrow_c_stream_roundtrip() -> None:
    pa = _load_interop("pyarrow")
    ivs, seqs, variants, feats = _sample_batches()
    asm = Assemblies.from_seqs(seqs)
    genomes = Genomes.from_features(feats, key=None, contig_indices=[0, 0], contig_lengths=[500])

    for batch in (ivs, seqs, variants, feats, asm, genomes):
        tbl = pa.table(batch)
        assert tbl.num_rows == len(batch)
        assert type(batch).from_arrow(tbl) == batch


def test_polars_c_stream_roundtrip() -> None:
    pl = _load_interop("polars")
    ivs, seqs, variants, _ = _sample_batches()

    for batch in (ivs, seqs, variants):
        df = pl.from_arrow(batch)
        assert len(df) == len(batch)
        assert type(batch).from_arrow(df) == batch
