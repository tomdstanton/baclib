r"""Pairwise mApping Format (`PAF`) streaming and Structure-of-Arrays `PairwiseAlignments` I/O."""

from collections.abc import Buffer, Iterator, Sequence
from io import BufferedIOBase, BytesIO, RawIOBase
from typing import IO, Any, ClassVar

import numpy as np

from baclib.interval import Intervals, Strand
from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.pairwise import PairwiseAlignment, PairwiseAlignments
from baclib.seq.models import Seqs
from baclib.types import Types


class _BasePaf:
    r"""Shared `PAF` format constants."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.PAF
    __slots__ = ()


class PafReader(_BasePaf, BaseReader[PairwiseAlignment, PairwiseAlignments]):
    r"""Streaming and batch `PAF` (`minimap2`) reader yielding [`PairwiseAlignment`][baclib.seq.align.pairwise.PairwiseAlignment] records."""

    __slots__ = ("_queries", "_targets")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        self._queries = queries
        self._targets = targets
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Return `True` when `peek` matches the 12-column `PAF` tab-delimited grammar."""
        checked = 0
        for raw_ln in peek[:8192].splitlines()[:32]:
            ln = raw_ln.strip()
            if not ln or ln.startswith(b"#"):
                continue
            cols = ln.split(b"\t")
            if len(cols) < 12 or cols[4] not in (b"+", b"-"):
                return False
            if not (
                cols[1].isdigit()
                and cols[2].isdigit()
                and cols[3].isdigit()
                and cols[6].isdigit()
                and cols[7].isdigit()
                and cols[8].isdigit()
                and cols[9].isdigit()
                and cols[10].isdigit()
                and cols[11].isdigit()
            ):
                return False
            qlen, qs, qe = int(cols[1]), int(cols[2]), int(cols[3])
            tlen, ts, te = int(cols[6]), int(cols[7]), int(cols[8])
            mq = int(cols[11])
            if not (0 <= qs <= qe <= qlen and 0 <= ts <= te <= tlen and 0 <= mq <= 255):
                return False
            for extra in cols[12:]:
                if len(extra) < 5 or extra[2] != 58 or extra[4] != 58:
                    return False
            checked += 1
            if checked >= 4:
                return True
        return checked > 0

    @classmethod
    def parse_with_names(
        cls,
        raw: Buffer,
        *,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        limit: int | None = None,
    ) -> tuple[PairwiseAlignments, Types.BytesArray, Types.Int32Array, Types.BytesArray, Types.Int32Array]:
        r"""Parse `PAF` bytes into `(alignments, query_ids, query_lengths, target_ids, target_lengths)`."""
        if limit is not None and limit <= 0:
            return (
                PairwiseAlignments.empty(),
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
            )

        text = bytes(raw)
        if not text.strip():
            return (
                PairwiseAlignments.empty(),
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
            )

        q_map: dict[bytes, int] = {}
        t_map: dict[bytes, int] = {}
        q_names: list[bytes] = []
        q_seq_lens: list[int] = []
        t_names: list[bytes] = []
        t_seq_lens: list[int] = []

        raw_qnames: list[bytes] = []
        raw_tnames: list[bytes] = []
        q_idx_list: list[int] = []
        t_idx_list: list[int] = []
        qs_list: list[int] = []
        qe_list: list[int] = []
        qst_list: list[int] = []
        ts_list: list[int] = []
        te_list: list[int] = []
        matches_list: list[int] = []
        alen_list: list[int] = []
        mapq_list: list[int] = []
        nm_list: list[int] = []
        as_list: list[int] = []
        has_as_list: list[bool] = []
        cigar_strs: list[bytes] = []
        any_cigar = False

        for raw_ln in text.splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith(b"#"):
                continue
            cols = ln.split(b"\t")
            if len(cols) < 12:
                raise ValueError(f"Malformed PAF line with {len(cols)} columns (expected >= 12).")
            qname, qlen_b, qs_b, qe_b, strand_b = cols[0], cols[1], cols[2], cols[3], cols[4]
            tname, tlen_b, ts_b, te_b, nmatch_b, alen_b, mq_b = (
                cols[5],
                cols[6],
                cols[7],
                cols[8],
                cols[9],
                cols[10],
                cols[11],
            )
            if queries is not None:
                raw_qnames.append(qname)
            else:
                qi_opt = q_map.get(qname)
                if qi_opt is None:
                    qi = len(q_names)
                    q_map[qname] = qi
                    q_names.append(qname)
                    q_seq_lens.append(int(qlen_b))
                else:
                    qi = qi_opt
                q_idx_list.append(qi)

            if targets is not None:
                raw_tnames.append(tname)
            else:
                ti_opt = t_map.get(tname)
                if ti_opt is None:
                    ti = len(t_names)
                    t_map[tname] = ti
                    t_names.append(tname)
                    t_seq_lens.append(int(tlen_b))
                else:
                    ti = ti_opt
                t_idx_list.append(ti)

            qs, qe = int(qs_b), int(qe_b)
            ts, te = int(ts_b), int(te_b)
            nmatch, alen = int(nmatch_b), int(alen_b)
            mq = max(0, min(255, int(mq_b)))
            st_i = int(Strand.REVERSE) if strand_b == b"-" else int(Strand.FORWARD)

            nm_val = -1
            as_val = 0
            has_as = False
            cg_val = b"*"
            for tag in cols[12:]:
                if tag.startswith(b"cg:Z:"):
                    cg_val = tag[5:] or b"*"
                    if cg_val != b"*":
                        any_cigar = True
                elif tag.startswith(b"NM:i:"):
                    nm_val = int(tag[5:])
                elif tag.startswith(b"AS:i:"):
                    as_val = int(tag[5:])
                    has_as = True

            qs_list.append(qs)
            qe_list.append(qe)
            qst_list.append(st_i)
            ts_list.append(ts)
            te_list.append(te)
            matches_list.append(nmatch)
            alen_list.append(alen)
            mapq_list.append(mq)
            nm_list.append(nm_val)
            as_list.append(as_val)
            has_as_list.append(has_as)
            cigar_strs.append(cg_val)

            if limit is not None and len(qs_list) >= limit:
                break

        n = len(qs_list)
        if n == 0:
            return (
                PairwiseAlignments.empty(),
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
            )

        q_indices = (
            queries.index(raw_qnames).astype(np.uint32)
            if queries is not None
            else np.array(q_idx_list, dtype=np.uint32)
        )
        t_indices = (
            targets.index(raw_tnames).astype(np.uint32)
            if targets is not None
            else np.array(t_idx_list, dtype=np.uint32)
        )

        qs_arr = np.array(qs_list, dtype=np.int32)
        qe_arr = np.array(qe_list, dtype=np.int32)
        ts_arr = np.array(ts_list, dtype=np.int32)
        te_arr = np.array(te_list, dtype=np.int32)
        matches_arr = np.array(matches_list, dtype=np.int32)
        alen_arr = np.array(alen_list, dtype=np.int32)
        nm_arr = np.array(nm_list, dtype=np.int32)
        as_arr = np.array(as_list, dtype=np.int32)
        has_as_arr = np.array(has_as_list, dtype=np.bool_)

        cigars = Cigars.parse(cigar_strs) if any_cigar else Cigars.unannotated(n)
        q_span = qe_arr - qs_arr
        t_span = te_arr - ts_arr
        geom_gaps = np.maximum(0, 2 * alen_arr - q_span - t_span)
        if any_cigar:
            has_cig = cigars.lengths > 0
            cig_aln = cigars.alignment_lengths
            cig_gaps = np.maximum(0, 2 * cig_aln - cigars.query_lengths - cigars.target_lengths)
            gaps_arr = np.where(has_cig, cig_gaps, geom_gaps).astype(np.int32)
        else:
            gaps_arr = geom_gaps.astype(np.int32)

        mm_from_alen = np.maximum(0, alen_arr - gaps_arr - matches_arr)
        mismatches_arr = np.where(nm_arr >= 0, np.maximum(0, nm_arr - gaps_arr), mm_from_alen).astype(np.int32)
        scores_arr = np.where(has_as_arr, as_arr, matches_arr).astype(np.int32)

        alns = PairwiseAlignments(
            query_indices=q_indices,
            target_indices=t_indices,
            scores=scores_arr,
            matches=matches_arr,
            mismatches=mismatches_arr,
            gaps=gaps_arr,
            mapq=np.array(mapq_list, dtype=np.uint8),
            query_intervals=Intervals(qs_arr, qe_arr, np.array(qst_list, dtype=np.int8)),
            target_intervals=Intervals(ts_arr, te_arr, np.full(n, int(Strand.FORWARD), dtype=np.int8)),
            cigars=cigars,
        )

        out_q_ids = (
            queries.ids if queries is not None else (np.array(q_names, dtype="S") if q_names else Types.EMPTY_BYTES)
        )
        out_q_lens = queries.lengths if queries is not None else np.array(q_seq_lens, dtype=np.int32)
        out_t_ids = (
            targets.ids if targets is not None else (np.array(t_names, dtype="S") if t_names else Types.EMPTY_BYTES)
        )
        out_t_lens = targets.lengths if targets is not None else np.array(t_seq_lens, dtype=np.int32)
        return alns, out_q_ids, out_q_lens, out_t_ids, out_t_lens

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        limit: int | None = None,
    ) -> PairwiseAlignments:
        r"""Parse an in-memory `PAF` buffer directly into [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments]."""
        return cls.parse_with_names(raw, queries=queries, targets=targets, limit=limit)[0]

    def _iter_records(self) -> Iterator[PairwiseAlignment]:
        if self._queries is None and self._targets is None:
            yield from self.load()
            return
        for block in self._iter_line_chunks():
            yield from self.parse_bytes(block, queries=self._queries, targets=self._targets)

    def load(self, limit: int | None = None) -> PairwiseAlignments:
        r"""Load the `PAF` stream into a contiguous `PairwiseAlignments` SoA batch."""
        if limit is not None and limit <= 0:
            return PairwiseAlignments.empty()
        if (
            limit is None
            or self._raw_bytes is not None
            or isinstance(self._handle, BytesIO)
            or (self._queries is None and self._targets is None)
        ):
            return self.parse_bytes(self._read_all_bytes(), queries=self._queries, targets=self._targets, limit=limit)
        return super().load(limit=limit)


class PafWriter(_BasePaf, BaseWriter[PairwiseAlignment, PairwiseAlignments]):
    r"""Serializer for [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] into 12-column `PAF` + `NM`/`AS`/`cg` tags."""

    __slots__ = ("_q_ids", "_q_lens", "_t_ids", "_t_lens", "_emit_tags")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        *,
        query_ids: Sequence[bytes | str] | Types.BytesArray | None = None,
        query_lengths: Sequence[int] | Types.Int32Array | None = None,
        target_ids: Sequence[bytes | str] | Types.BytesArray | None = None,
        target_lengths: Sequence[int] | Types.Int32Array | None = None,
        emit_tags: bool = True,
    ) -> None:
        super().__init__(handle)
        self._q_ids: Types.BytesArray | None = (
            queries.ids
            if queries is not None
            else (np.array([self._norm_bytes(x) for x in query_ids], dtype="S") if query_ids is not None else None)
        )
        self._q_lens: Types.Int32Array | None = (
            queries.lengths
            if queries is not None
            else (np.asarray(query_lengths, dtype=np.int32) if query_lengths is not None else None)
        )
        self._t_ids: Types.BytesArray | None = (
            targets.ids
            if targets is not None
            else (np.array([self._norm_bytes(x) for x in target_ids], dtype="S") if target_ids is not None else None)
        )
        self._t_lens: Types.Int32Array | None = (
            targets.lengths
            if targets is not None
            else (np.asarray(target_lengths, dtype=np.int32) if target_lengths is not None else None)
        )
        self._emit_tags = bool(emit_tags)

    def _format_batch(self, batch: PairwiseAlignments) -> bytes:
        n = len(batch)
        if n == 0:
            return b""
        cig_strs = batch.cigars.to_bytes_list() if (self._emit_tags and batch.has_cigars) else None
        q_ivs = batch.query_intervals
        t_ivs = batch.target_intervals
        lines: list[bytes] = []

        for i in range(n):
            qi = int(batch.query_indices[i])
            ti = int(batch.target_indices[i])
            qs, qe = int(q_ivs.starts[i]), int(q_ivs.ends[i])
            ts, te = int(t_ivs.starts[i]), int(t_ivs.ends[i])
            q_st = int(q_ivs.strands[i])
            t_st = int(t_ivs.strands[i])
            strand_b = b"-" if (q_st < 0) ^ (t_st < 0) else b"+"

            qname = bytes(self._q_ids[qi]) if (self._q_ids is not None and qi < len(self._q_ids)) else (b"q%d" % qi)
            qlen = int(self._q_lens[qi]) if (self._q_lens is not None and qi < len(self._q_lens)) else qe
            tname = bytes(self._t_ids[ti]) if (self._t_ids is not None and ti < len(self._t_ids)) else (b"t%d" % ti)
            tlen = int(self._t_lens[ti]) if (self._t_lens is not None and ti < len(self._t_lens)) else te

            m = int(batch.matches[i])
            mm = int(batch.mismatches[i])
            g = int(batch.gaps[i])
            alen = max(m + mm + g, qe - qs, te - ts)
            mq = int(batch.mapq[i])
            sc = int(batch.scores[i])

            base = b"%s\t%d\t%d\t%d\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d" % (
                qname,
                qlen,
                qs,
                qe,
                strand_b,
                tname,
                tlen,
                ts,
                te,
                m,
                alen,
                mq,
            )
            if self._emit_tags:
                nm = mm + g
                if cig_strs is not None and cig_strs[i] and cig_strs[i] != b"*":
                    lines.append(b"%s\tNM:i:%d\tAS:i:%d\tcg:Z:%s\n" % (base, nm, sc, cig_strs[i]))
                else:
                    lines.append(b"%s\tNM:i:%d\tAS:i:%d\n" % (base, nm, sc))
            else:
                lines.append(base + b"\n")
        return b"".join(lines)

    def _format_scalar(self, item: PairwiseAlignment) -> bytes:
        return self._format_batch(item.to_batch())
