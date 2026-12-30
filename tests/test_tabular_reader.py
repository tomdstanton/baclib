"""Tests for Rust-accelerated TabularReader, custom subclasses, BedReader, and PafReader."""

from typing import Any, ClassVar

import numpy as np
import pytest

from baclib.interval import Interval, Intervals, Strand
from baclib.io.bed import BedReader
from baclib.io.paf import PafReader
from baclib.io.tabular import TabularReader, TabularSpec
from baclib.seq.align.cigar import Cigars
from baclib.seq.models import FeatureKey, Seqs
from baclib.types import Types


class _CsvIntervalReader(TabularReader[Interval, Intervals]):
    """Custom CSV TabularReader subclass exercising streaming and declarative SPECS."""

    SEP: ClassVar[bytes] = b","
    SKIP_HEADER: ClassVar[bool] = True
    MIN_COLS: ClassVar[int] = 3
    SPECS: ClassVar[tuple[TabularSpec, ...]] = (
        TabularSpec.col(0, np.int32),
        TabularSpec.col(1, np.int32),
        TabularSpec.col(2, np.int8),
    )

    def _build_batch(self, raw_u8: Types.UInt8Array, n_rows: int, cols: tuple[Any, ...]) -> Intervals:
        del raw_u8
        if n_rows == 0:
            return Intervals.empty()
        starts, ends, strands = cols
        return Intervals(starts=starts, ends=ends, strands=strands)


class TestTabularReaderCore:
    def test_parse_columns_positional_optional_prefix_tags_and_spans(self) -> None:
        raw = (
            b"# comment line\n"
            b"id\tcount\tscore\tflag\tseq\n"
            b"a1\t10;20\t1.5\ttrue\tacgt\tNM:i:2\tAS:i:45\tcg:Z:10=\n"
            b"a2\t.\tNA\tfalse\tggcc\tAS:i:0\n"
        )
        specs = (
            TabularSpec.col(0, bytes),
            TabularSpec.col(1, np.int32, optional=True, default_int=-1, first_token=True),
            TabularSpec.col(2, np.float32, optional=True),
            TabularSpec.col(3, bool),
            TabularSpec.col(4, TabularSpec.RAGGED, upper=True),
            TabularSpec.tag(b"NM:i:", np.int32, start_col=5, default_int=-1),
            TabularSpec.tag(b"AS:i:", np.int32, start_col=5, default_int=0, track_present=True),
            TabularSpec.tag(b"cg:Z:", TabularSpec.SPANS, start_col=5),
        )
        n_rows, raw_u8, cols = TabularReader.parse_columns(raw, specs, skip_header=True, min_cols=5)
        assert n_rows == 2
        ids, counts, scores, flags, (s_tape, s_offs, s_lens), nm, (as_v, has_as), (cg_s, cg_e) = cols
        assert ids.tolist() == [b"a1", b"a2"]
        assert counts.tolist() == [10, -1]
        assert np.isclose(scores[0], 1.5) and np.isnan(scores[1])
        assert flags.tolist() == [True, False]
        assert bytes(s_tape) == b"ACGTGGCC" and s_offs.tolist() == [0, 4] and s_lens.tolist() == [4, 4]
        assert nm.tolist() == [2, -1]
        assert as_v.tolist() == [45, 0] and has_as.tolist() == [True, True]
        cigs = Cigars.parse_spans(raw_u8, cg_s, cg_e)
        assert cigs.to_bytes_list() == [b"10=", b"*"]

        with pytest.raises(ValueError, match="fewer than 5"):
            TabularReader.parse_columns(b"only\ttwo\n", specs[:2], min_cols=5)
        with pytest.raises(ValueError, match="single byte"):
            TabularReader.parse_columns(raw, specs[:1], sep=b"\t\t")

    def test_parse_grid_bytes_and_float64(self) -> None:
        tsv_grid = b"# comment\nST\tadk\tfumC\tcc\n1\t10\t20\tCC1\n2\t11\t\tCC2\n"
        hdrs, rids, vals = TabularReader.parse_grid(tsv_grid, sep=b"\t", as_float=False)
        assert hdrs.tolist() == [b"adk", b"fumC", b"cc"]
        assert rids.tolist() == [b"1", b"2"]
        assert vals.shape == (2, 3)
        assert vals[0].tolist() == [b"10", b"20", b"CC1"] and vals[1].tolist() == [b"11", b"", b"CC2"]

        csv_mat = b",1001,1002\n1001,0,2.5\n1002,2.5,0\n"
        m_hdrs, m_rids, mat = TabularReader.parse_grid(csv_mat, sep=b",", comment_prefix=b"", as_float=True)
        assert m_hdrs.tolist() == [b"1001", b"1002"] and m_rids.tolist() == [b"1001", b"1002"]
        np.testing.assert_allclose(mat, np.array([[0.0, 2.5], [2.5, 0.0]], dtype=np.float64))

    def test_custom_subclass_streaming_and_bed_paf_readers(self) -> None:
        csv_buf = b"start,end,strand\n0,10,1\n20,50,-1\n60,90,0\n"
        with _CsvIntervalReader.from_bytes(csv_buf, chunk_size=16) as rdr:
            loaded = rdr.load()
        assert loaded.starts.tolist() == [0, 20, 60] and loaded.strands.tolist() == [1, -1, 0]

        bed = (
            b"track name=islands\n"
            b"browser position NC_000913.3:1-500\n"
            b"NC_000913.3\t10\t90\tCDS\t95\t+\n"
            b"NC_000913.3\t120\t200\tcustom_id\t.\t-\n"
            b"NC_000913.3\t250\t300\n"
        )
        feats, chroms = BedReader.parse_with_chroms(bed)
        assert len(feats) == 3 and chroms.tolist() == [b"NC_000913.3"] * 3
        assert int(feats.keys[0]) == int(FeatureKey.CDS) and int(feats.keys[1]) == int(FeatureKey.REGION)
        assert feats[0].qualifiers.get(b"ID") == b"CDS" and feats[0].qualifiers.get(b"score") == b"95"
        assert feats[1].qualifiers.get(b"ID") == b"custom_id" and feats[1].qualifiers.get(b"score") is None
        assert feats.intervals.strands.tolist() == [int(Strand.FORWARD), int(Strand.REVERSE), int(Strand.UNSTRANDED)]
        ivs = BedReader.parse_intervals(bed, limit=2)
        assert len(ivs) == 2 and ivs.ends.tolist() == [90, 200]
        with pytest.raises(ValueError, match="Invalid 0-based BED"):
            BedReader.parse_intervals(b"ctg1\t50\t10\n")

        paf = (
            b"# paf header\n"
            b"r2\t100\t0\t80\t-\tNC_000913.3\t1000\t100\t180\t75\t80\t60\tNM:i:5\tAS:i:140\tcg:Z:75=5X\n"
            b"r1\t50\t0\t50\t+\tNC_000913.3\t1000\t200\t250\t48\t50\t40\n"
        )
        alns, q_ids, q_lens, t_ids, t_lens = PafReader.parse_with_names(paf)
        assert q_ids.tolist() == [b"r2", b"r1"] and q_lens.tolist() == [100, 50]
        assert t_ids.tolist() == [b"NC_000913.3"] and t_lens.tolist() == [1000]
        assert alns.scores.tolist() == [140, 48] and alns.mismatches.tolist() == [5, 2]
        assert alns.cigars.to_bytes_list() == [b"75=5X", b"*"]

        q_seqs = Seqs.from_parts([b"r1", b"r2"], [b"A" * 50, b"C" * 100])
        t_seqs = Seqs.from_parts([b"NC_000913.3"], [b"G" * 1000])
        mapped = PafReader.parse_bytes(paf, queries=q_seqs, targets=t_seqs)
        assert mapped.query_indices.tolist() == [1, 0] and mapped.target_indices.tolist() == [0, 0]
