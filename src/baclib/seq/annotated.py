r"""Annotated genomic sequence containers with origin-spanning feature extraction and multi-table translation.

Pairs nucleotide replicon [`Seqs`][baclib.seq.models.Seqs], per-record circularity flags, and
ragged [`Features`][baclib.seq.models.Features] annotations loaded from
[GenBank](https://www.ncbi.nlm.nih.gov/genbank/) or
[GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) files (or
assembled in memory) in a [`RaggedBatch`][baclib.struct.RaggedBatch] layout.

Circular replicons (`circular[i] == True`) support origin-spanning feature coordinates
$0 \le s < L < e$ wrapped modulo sequence length $L$ across both strands during
[`AnnotatedSeqs.translate`][baclib.seq.annotated.AnnotatedSeqs.translate] and
[`AnnotatedSeqs.to_genomes`][baclib.seq.annotated.AnnotatedSeqs.to_genomes]. Translation honors
`/translation` qualifiers, `/codon_start` phase shifts (1, 2, 3), per-feature `/transl_table`
[NCBI genetic code tables](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
(1, 4, 11), N-terminal initiator methionine patching on 5'-complete CDSs, and readthrough
conceptual translation of pseudogenes and frameshifted coding sequences.

Examples:
    Build a circular replicon with an origin-spanning CDS, translate proteins, and compile a
    synteny graph in `Genomes`:

    ```python
    from baclib.interval import Interval, Strand
    from baclib.seq.annotated import AnnotatedSeqs
    from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs

    # 30 bp circular mini-replicon: dnaA at [3, 15, +], cirA spanning origin [21, 33, +]
    circ_dna = b"TAA" + b"ATGGCTGCTTAA" + b"CCCCCC" + b"ATGTTTTTT"
    feats = Features.from_list(
        [
            Feature(FeatureKey.CDS, Interval(3, 15, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"dnaA"})),
            Feature(FeatureKey.CDS, Interval(21, 33, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"cirA"})),
        ]
    )
    ann = AnnotatedSeqs.from_parts(Seqs.from_parts([b"NC_000913.3"], [circ_dna]), [feats], circular=True)
    prots = ann.translate()
    assert [bytes(prots[i].seq) for i in range(len(prots))] == [b"MAA", b"MFF"]

    genomes = ann.to_genomes()
    assert len(genomes) == 1
    assert genomes[0].is_circular is True
    assert genomes.sense_edges()[0].nnz == 2
    ```
"""

from collections.abc import Sequence
from typing import Any, ClassVar, Self

import numpy as np

from baclib._native.loader import Native
from baclib.arrow import Arrow
from baclib.interval import Intervals
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.genome import Genomes
from baclib.seq.models import Feature, FeatureKey, Features, Seq, Seqs
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types


# Annotated Sequence Containers ----------------------------------------------------------------------------------------
class AnnotatedSeq(View["AnnotatedSeqs"]):
    r"""Zero-copy scalar cursor pairing one [`Seq`][baclib.seq.models.Seq], circularity flag, and [`Features`][baclib.seq.models.Features] slice in [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs].

    Attributes:
        seq: Nucleotide [`Seq`][baclib.seq.models.Seq] cursor for this replicon or contig.
        is_circular: Whether this sequence represents a closed circular replicon.
    """

    __slots__ = ()
    _batch: AnnotatedSeqs
    seq: Column[Seq] = Column("seqs")
    is_circular: Column[bool] = Column("circular", bool)

    def __init__(
        self, seq: Seq, features: Features | Sequence[Feature] | None = None, *, is_circular: bool = False
    ) -> None:
        feats = (
            Features.empty()
            if features is None
            else (features if isinstance(features, Features) else Features.from_list(features))
        )
        self._bind_batch(
            AnnotatedSeqs(
                seq.to_batch(),
                np.array([bool(is_circular)], dtype=np.bool_),
                feats,
                np.zeros(1, dtype=np.int32),
                np.array([len(feats)], dtype=np.int32),
            ),
            0,
        )

    @property
    def features(self) -> Features:
        r"""Zero-copy [`Features`][baclib.seq.models.Features] slice belonging to this annotated sequence."""
        off = int(self._batch.offsets[self._index])
        return self._batch.features[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the nucleotide sequence length of this record in base pairs."""
        return int(self._batch.seqs.lengths[self._index])


class AnnotatedSeqs(RaggedBatch[AnnotatedSeq]):
    r"""Ragged Structure-of-Arrays (SoA) batch pairing genomic [`Seqs`][baclib.seq.models.Seqs], circularity flags, and [`Features`][baclib.seq.models.Features].

    In-memory representation of annotated microbial replicons parsed from
    [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) or
    [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) files.
    Feature intervals $[s, e)$ on circular sequences (`circular[i] == True`) may span the linear
    coordinate origin with $0 \le s < L < e$; both
    [`translate`][baclib.seq.annotated.AnnotatedSeqs.translate] and
    [`to_genomes`][baclib.seq.annotated.AnnotatedSeqs.to_genomes] extract wrapped nucleotide slices
    modulo $L$ on either strand.

    Attributes:
        ID_QUALIFIER_PRIORITY: Qualifier key lookup order (locus_tag, gene, ID, protein_id) used
            to name extracted feature sequences in `to_genomes`.
        PROT_ID_PRIORITY: Qualifier key lookup order (protein_id, locus_tag, gene, ID) used to
            name translated proteins in `translate`.
        seqs: Underlying nucleotide [`Seqs`][baclib.seq.models.Seqs] batch of replicons/contigs.
        circular: Boolean mask marking circular replicons (`len(circular) == len(seqs)`).
        features: Flat [`Features`][baclib.seq.models.Features] batch concatenated across all
            records.
        offsets: Start offsets per sequence into `features`.
        lengths: Feature counts per sequence.

    Examples:
        Pair a circular plasmid with CDS annotations, translate it, and compile a synteny graph:

        ```python
        from baclib.interval import Interval, Strand
        from baclib.seq.annotated import AnnotatedSeqs
        from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs

        seqs = Seqs.from_parts([b"pZ2491"], [b"ATGGCTGCTTTTTAA"])
        feats = Features.from_list(
            [Feature(FeatureKey.CDS, Interval(0, 15, Strand.FORWARD), Qualifiers.from_mapping({b"locus_tag": b"NMA0001"}))]
        )
        ann = AnnotatedSeqs.from_parts(seqs, [feats], circular=True)
        prots = ann.translate()
        assert prots.ids.tolist() == [b"NMA0001"]
        assert bytes(prots[0].seq) == b"MAAF"
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("features",)
    ID_QUALIFIER_PRIORITY: ClassVar[tuple[bytes, ...]] = (b"locus_tag", b"gene", b"ID", b"protein_id")
    PROT_ID_PRIORITY: ClassVar[tuple[bytes, ...]] = (b"protein_id", b"locus_tag", b"gene", b"ID")

    seqs: Seqs
    circular: Types.BoolArray
    features: Features
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @classmethod
    def from_unpacked(cls, unpacked: tuple[Any, ...]) -> Self:
        r"""Construct an `AnnotatedSeqs` batch from a `NativeIO` 23-tuple unpacked annotation buffer."""
        _, n_seqs, max_id, seq_ids, seq_u8, seq_offs, seq_lens, circ, f_offs, f_lens, *_ = unpacked
        if n_seqs == 0:
            return cls.empty()
        seqs = Seqs(ids=seq_ids.view(f"|S{max_id}"), seqs=seq_u8, offsets=seq_offs, lengths=seq_lens)
        return cls(
            seqs=seqs,
            circular=circ,
            features=Features.from_unpacked(unpacked),
            offsets=f_offs,
            lengths=f_lens,
        )

    @classmethod
    def from_parts(
        cls,
        seqs: Seqs,
        features_list: Sequence[Features] | None = None,
        *,
        circular: bool | Sequence[bool] | np.ndarray[Any, Any] = False,
    ) -> Self:
        r"""Assemble an [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] batch from nucleotide [`Seqs`][baclib.seq.models.Seqs] and per-record [`Features`][baclib.seq.models.Features].

        Args:
            seqs: Nucleotide replicon or contig sequences.
            features_list: Sequence of length `len(seqs)` giving one
                [`Features`][baclib.seq.models.Features] batch per record (`None` attaches zero
                features to every sequence).
            circular: Flag or per-record boolean sequence marking closed circular replicons.

        Returns:
            A contiguous [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] batch.

        Raises:
            ValueError: If `circular` or `features_list` has a length that does not match
                `len(seqs)`.
        """
        if (n := len(seqs)) == 0:
            return cls.empty()
        circ_arr = (
            np.full(n, bool(circular), dtype=np.bool_)
            if isinstance(circular, (bool, np.bool_))
            else np.ascontiguousarray(circular, dtype=np.bool_).ravel()
        )
        if len(circ_arr) != n:
            raise ValueError(f"circular length ({len(circ_arr)}) must match len(seqs) ({n}).")
        if features_list is None:
            z = np.zeros(n, dtype=np.int32)
            return cls(seqs, circ_arr, Features.empty(), z, z.copy())
        if len(features_list) != n:
            raise ValueError(f"features_list length ({len(features_list)}) must match len(seqs) ({n}).")
        lens = np.fromiter((len(f) for f in features_list), dtype=np.int32, count=n)
        return cls(seqs, circ_arr, Features.concat(features_list), cls.lengths_to_offsets(lens), lens)

    def _active_features(self) -> tuple[Features, Types.UInt32Array]:
        s, e = self.active_bounds
        if len(self) == 0 or s >= e:
            return Features.empty(), Types.EMPTY_U32
        feats = self.features if (s == 0 and e == len(self.features)) else self.features[s:e]
        return feats, self.segment_ids

    @classmethod
    def _codon_start_shifts(cls, feats: Features) -> Types.UInt8Array:
        shifts = np.zeros(len(feats), dtype=np.uint8)
        if len(feats) == 0:
            return shifts
        cs_q = feats.first_qualifier_indices((b"codon_start",))
        if len(cs_locs := np.flatnonzero(cs_q >= 0)) > 0:
            parsed = feats.qualifiers.parse_uint(cs_q[cs_locs])
            if np.any(valid := (parsed == 2) | (parsed == 3)):
                shifts[cs_locs[valid]] = (parsed[valid] - np.int32(1)).astype(np.uint8)
        return shifts

    def csq_tables(self, *, emit_prot_ids: bool = False) -> tuple[Any, ...]:
        r"""Materialize flattened sequence, topology, feature, phase-shift, and optional protein ID tables for `Variants.csq`."""
        circ_u8 = np.ascontiguousarray(self.circular, dtype=np.uint8)
        feats, rec_idx = self._active_features()
        if len(feats) == 0:
            return self.seqs, circ_u8, Types.EMPTY_I32, Types.EMPTY_U8, None, Types.EMPTY_U8, Types.EMPTY_BYTES
        pids = self._resolve_feature_ids(feats, rec_idx, self.PROT_ID_PRIORITY) if emit_prot_ids else Types.EMPTY_BYTES
        return (
            self.seqs,
            circ_u8,
            rec_idx.astype(np.int32),
            feats.keys,
            feats.intervals,
            self._codon_start_shifts(feats),
            pids,
        )

    def select_features(
        self, key: FeatureKey | int | None, include_pseudo: bool
    ) -> tuple[Features, Types.UInt32Array, Types.BoolArray, Types.Int64Array]:
        r"""Filter active features by `key` and pseudogene policy, returning `(features, rec_idx, is_pseudo, contig_offsets)`."""
        n_recs = len(self)
        active_feats, rec_idx = self._active_features()
        if len(active_feats) == 0:
            return Features.empty(), Types.EMPTY_U32, Types.EMPTY_BOOL, np.zeros(n_recs + 1, dtype=np.int64)
        pseudo_all = Genomes.is_pseudo_mask(active_feats)
        mask = np.ones(len(active_feats), dtype=np.bool_)
        if key is not None:
            mask &= active_feats.keys == np.uint8(int(FeatureKey(int(key))))
        if not include_pseudo:
            mask &= ~pseudo_all
        if not np.all(mask):
            active_feats = active_feats[mask]
            rec_idx = rec_idx[mask]
            pseudo_all = pseudo_all[mask]
        c_offs = np.zeros(n_recs + 1, dtype=np.int64)
        np.cumsum(np.bincount(rec_idx, minlength=n_recs), out=c_offs[1:])
        return active_feats, rec_idx, pseudo_all, c_offs

    def _resolve_feature_ids(
        self, feats: Features, rec_idx: Types.UInt32Array, priority: tuple[bytes, ...]
    ) -> Types.BytesArray:
        if (m := len(feats)) == 0:
            return Types.EMPTY_BYTES
        chosen_q = feats.first_qualifier_indices(priority)
        has_q = chosen_q >= 0
        quals = feats.qualifiers
        if np.all(has_q):
            return Arrow.pack_bytes(quals.offsets[chosen_q], quals.lengths[chosen_q], quals.values)
        miss = np.flatnonzero(~has_q)
        n_miss = len(miss)
        suf = Native.format_prefixed_ids(b"_", m, pad_width=4, start=1)[miss]
        if len(self.seqs.ids) > 0:
            pref = self.seqs.ids[rec_idx[miss]]
            empty_p = pref == b""
            if np.any(empty_p):
                pref = pref.astype(f"|S{max(pref.dtype.itemsize, 3)}", copy=True)
                pref[empty_p] = b"seq"
        else:
            pref = np.full(n_miss, b"seq", dtype="|S3")
        _, p_lens, _ = Native.arrow_unpack_fixed_bytes(pref)
        wp = pref.dtype.itemsize
        ws = suf.dtype.itemsize
        out_mat = np.zeros((n_miss, wp + ws), dtype=np.uint8)
        out_mat[:, :wp] = pref.view(np.uint8).reshape(n_miss, wp)
        rows = np.arange(n_miss)[:, None]
        cols = p_lens[:, None] + np.arange(ws)[None, :]
        out_mat[rows, cols] = suf.view(np.uint8).reshape(n_miss, ws)
        fb = out_mat.view(f"|S{wp + ws}").reshape(n_miss)
        if not np.any(has_q):
            return fb
        found = Arrow.pack_bytes(quals.offsets[chosen_q[has_q]], quals.lengths[chosen_q[has_q]], quals.values)
        out = np.empty(m, dtype=f"|S{max(found.dtype.itemsize, fb.dtype.itemsize)}")
        out[has_q] = found
        out[~has_q] = fb
        return out

    @staticmethod
    def _translate_readthrough_seqs(nt_seqs: Seqs, code: GeneticCode) -> Seqs:
        full_aa = nt_seqs.translate(code=code, to_stop=False)
        if len(full_aa) == 0 or len(full_aa.seqs) == 0:
            return full_aa
        stop_b = np.uint8(GeneticCode.STOP_BYTE)
        buf = full_aa.seqs.copy()
        offs = full_aa.offsets
        lens = full_aa.lengths
        non_empty = lens > 0
        last_pos = offs[non_empty] + lens[non_empty] - 1
        term_stops = last_pos[buf[last_pos] == stop_b]
        buf[buf == stop_b] = np.uint8(ord("X"))
        if len(term_stops) == 0:
            return Seqs(ids=full_aa.ids, seqs=buf, offsets=offs, lengths=lens)
        keep = np.ones(len(buf), dtype=np.bool_)
        keep[term_stops] = False
        new_buf, new_offs, new_lens = Native.ragged_compress(buf, offs, lens, keep, compact_mask=False)
        return Seqs(ids=full_aa.ids, seqs=new_buf, offsets=new_offs, lengths=new_lens)

    def _infer_partial_5p(
        self,
        feats: Features,
        fb_arr: Types.Int32Array,
        rec_fb: Types.Int32Array,
        starts_fb: Types.Int32Array,
        ends_fb: Types.Int32Array,
        strands_fb: Types.Int8Array,
        nt_seqs: Seqs,
        part_fb: Types.BoolArray,
        start_mask_64: Types.UInt8Array,
        stop_mask_64: Types.UInt8Array,
    ) -> Types.BoolArray:
        if not bool(np.any(part_fb)):
            return part_fb
        part_5p = part_fb.copy()
        p_idx = np.flatnonzero(part_fb)
        quals = feats.qualifiers
        resolved = np.zeros(len(p_idx), dtype=np.bool_)
        if len(quals) > 0:
            pq = feats.first_qualifier_indices((b"partial",))[fb_arr[p_idx]]
            has_2 = (pq >= 0) & (quals.lengths[np.maximum(pq, 0)] == 2)
            if bool(np.any(has_2)):
                pos2 = np.flatnonzero(has_2)
                q2 = pq[pos2]
                off2 = quals.offsets[q2]
                c0 = quals.values[off2]
                c1 = quals.values[off2 + 1]
                is_01 = (c0 == ord("0")) & (c1 == ord("1"))
                is_1x = (c0 == ord("1")) & ((c1 == ord("0")) | (c1 == ord("1")))
                if bool(np.any(is_01)):
                    part_5p[p_idx[pos2[is_01]]] = False
                    resolved[pos2[is_01]] = True
                if bool(np.any(is_1x)):
                    resolved[pos2[is_1x]] = True
        rem = np.flatnonzero(~resolved)
        if len(rem) == 0:
            return part_5p
        rem_idx = p_idx[rem]
        lens = nt_seqs.lengths[rem_idx]
        offs = nt_seqs.offsets[rem_idx]
        lut = Alphabet.DNA.kmer_lut
        has_stop = np.zeros(len(rem_idx), dtype=np.bool_)
        full3 = (lens >= 3) & ((lens % 3) == 0)
        if bool(np.any(full3)):
            f_pos = np.flatnonzero(full3)
            last_off = offs[f_pos] + lens[f_pos] - 3
            b0 = lut[nt_seqs.seqs[last_off]].astype(np.int32)
            b1 = lut[nt_seqs.seqs[last_off + 1]].astype(np.int32)
            b2 = lut[nt_seqs.seqs[last_off + 2]].astype(np.int32)
            ok3 = (b0 < 4) & (b1 < 4) & (b2 < 4)
            if bool(np.any(ok3)):
                has_stop[f_pos[ok3]] = stop_mask_64[(b0[ok3] << 4) | (b1[ok3] << 2) | b2[ok3]] != 0
        has_start = np.zeros(len(rem_idx), dtype=np.bool_)
        has3 = lens >= 3
        if bool(np.any(has3)):
            s_pos = np.flatnonzero(has3)
            first_off = offs[s_pos]
            sb0 = lut[nt_seqs.seqs[first_off]].astype(np.int32)
            sb1 = lut[nt_seqs.seqs[first_off + 1]].astype(np.int32)
            sb2 = lut[nt_seqs.seqs[first_off + 2]].astype(np.int32)
            ok_s = (sb0 < 4) & (sb1 < 4) & (sb2 < 4)
            if bool(np.any(ok_s)):
                has_start[s_pos[ok_s]] = start_mask_64[(sb0[ok_s] << 4) | (sb1[ok_s] << 2) | sb2[ok_s]] != 0
        fwd_3p = (strands_fb[rem_idx] >= 0) & (starts_fb[rem_idx] > 0)
        rev_3p = (strands_fb[rem_idx] < 0) & (ends_fb[rem_idx] < self.seqs.lengths[rec_fb[rem_idx]]) & has_start
        part_5p[rem_idx[(~has_stop) & (fwd_3p | rev_3p)]] = False
        return part_5p

    def translate(
        self,
        *,
        include_pseudo: bool = True,
        conceptual_pseudo: bool = True,
        code: GeneticCode | None = None,
        init_met: bool = True,
    ) -> Seqs:
        r"""Extract or translate CDS protein sequences across all annotated records.

        Follows [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) /
        [INSDC](https://www.insdc.org/) semantics in priority order:

        1. If a CDS carries a /translation qualifier, emits that amino-acid sequence verbatim.
        2. Otherwise extracts the CDS DNA interval (wrapping modulo $L$ for origin-spanning
           circular coordinates and applying /codon_start phase shifts 2 or 3) and translates it
           using `code` or the per-feature /transl_table qualifier
           ([NCBI genetic code tables](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
           1, 4, or default 11). When `init_met=True`, patches non-5'-partial CDSs with
           `codon_start == 1` beginning at an alternative start codon (such as GTG or TTG) to
           initiator methionine (M).
        3. Pseudogenes and frameshifted CDSs lacking /translation undergo readthrough translation
           (internal stop codons mapped to X, terminal stop stripped) when
           `conceptual_pseudo=True`, or emit zero-length placeholders when `False`.

        Args:
            include_pseudo: Whether to include CDS features flagged as pseudogenes.
            conceptual_pseudo: If `True`, conceptually translate pseudogenes lacking a
                /translation qualifier with internal stops masked as X; if `False`, emit empty
                sequences for those records.
            code: Explicit [`GeneticCode`][baclib.seq.alphabet.GeneticCode] overriding
                per-feature /transl_table qualifiers (`None` dispatches per feature with
                bacterial table 11 default).
            init_met: If `True`, rewrite N-terminal residues of 5'-complete alternative initiator
                codons with `codon_start == 1` to M.

        Returns:
            A [`Seqs`][baclib.seq.models.Seqs] batch of protein sequences named via
            `PROT_ID_PRIORITY` (falling back to sequence ID plus a 4-digit index when qualifiers
            are absent).

        Examples:
            Honor codon_start 2 phase shift when translating an incomplete CDS:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.seq.annotated import AnnotatedSeqs
            from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs

            seqs = Seqs.from_parts([b"ctg1"], [b"CATGGCTGCTTAA"])
            feats = Features.from_list(
                [
                    Feature(
                        FeatureKey.CDS,
                        Interval(0, 13, Strand.FORWARD),
                        Qualifiers.from_mapping({b"protein_id": b"WP_0001", b"codon_start": b"2"}),
                    )
                ]
            )
            prots = AnnotatedSeqs.from_parts(seqs, [feats]).translate()
            assert prots.ids.tolist() == [b"WP_0001"]
            assert bytes(prots[0].seq) == b"MAA"
            ```
        """
        feats, rec_idx, pseudo_mask, _ = self.select_features(FeatureKey.CDS, include_pseudo)
        if (m := len(feats)) == 0:
            return Seqs.empty()
        ids = self._resolve_feature_ids(feats, rec_idx, self.PROT_ID_PRIORITY)
        part_mask, fs_mask, _, _ = Genomes.infer_feature_flags(feats)
        quals = feats.qualifiers
        tr_q = feats.first_qualifier_indices((b"translation",))
        has_tr = tr_q >= 0
        fb_mask = ~has_tr & (~pseudo_mask | bool(conceptual_pseudo))

        blocks: list[tuple[Types.Int32Array, Seqs]] = []
        if np.any(has_tr):
            tr_f = np.flatnonzero(has_tr).astype(np.int32)
            q_sel = tr_q[tr_f]
            tr_lens = quals.lengths[q_sel].astype(np.int32, copy=False)
            tr_offs = RaggedBatch.lengths_to_offsets(tr_lens)
            tr_tot = int(tr_offs[-1] + tr_lens[-1]) if len(tr_lens) > 0 else 0
            tr_buf = Native.ragged_gather(quals.values, quals.offsets, tr_offs, tr_lens, q_sel, tr_tot)
            blocks.append((tr_f, Seqs(ids=ids[tr_f], seqs=tr_buf, offsets=tr_offs, lengths=tr_lens)))

        if np.any(~has_tr & ~fb_mask):
            emp_f = np.flatnonzero(~has_tr & ~fb_mask).astype(np.int32)
            z = np.zeros(len(emp_f), dtype=np.int32)
            blocks.append((emp_f, Seqs(ids=ids[emp_f], seqs=Types.EMPTY_U8, offsets=z, lengths=z)))

        if np.any(fb_mask):
            fb_arr = np.flatnonzero(fb_mask).astype(np.int32)
            ivs = feats.intervals
            starts_fb = ivs.starts[fb_arr].copy()
            ends_fb = ivs.ends[fb_arr].copy()
            strands_fb = ivs.strands[fb_arr]
            shifts_fb = self._codon_start_shifts(feats)[fb_arr]
            sh_locs = np.flatnonzero(shifts_fb > 0)
            if len(sh_locs) > 0:
                sh = shifts_fb[sh_locs].astype(np.int32)
                rev = strands_fb[sh_locs] < 0
                ends_fb[sh_locs] = np.where(
                    rev, np.maximum(starts_fb[sh_locs], ends_fb[sh_locs] - sh), ends_fb[sh_locs]
                )
                starts_fb[sh_locs] = np.where(
                    rev, starts_fb[sh_locs], np.minimum(ends_fb[sh_locs], starts_fb[sh_locs] + sh)
                )

            rec_fb = rec_idx[fb_arr].astype(np.int32)
            nt_seqs = self.seqs.extract(
                rec_fb, starts_fb, ends_fb, strands_fb, new_ids=ids[fb_arr], alphabet=Alphabet.DNA
            )
            rep_mask = pseudo_mask[fb_arr] | fs_mask[fb_arr]
            part_fb = part_mask[fb_arr]

            if code is not None:
                tbl_ids = np.full(len(fb_arr), code.table_id, dtype=np.int32)
            else:
                tbl_ids = np.full(len(fb_arr), 11, dtype=np.int32)
                tt_q = feats.first_qualifier_indices((b"transl_table",))[fb_arr]
                tt_locs = np.flatnonzero(tt_q >= 0)
                if len(tt_locs) > 0:
                    parsed_tt = quals.parse_uint(tt_q[tt_locs])
                    ok_tt = (parsed_tt == 1) | (parsed_tt == 4) | (parsed_tt == 11)
                    tbl_ids[tt_locs[ok_tt]] = parsed_tt[ok_tt]

            for tbl in np.unique(tbl_ids):
                t_code = code if code is not None else GeneticCode.from_table(int(tbl))
                t_mask = tbl_ids == tbl
                skip_patch = (
                    self._infer_partial_5p(
                        feats,
                        fb_arr,
                        rec_fb,
                        starts_fb,
                        ends_fb,
                        strands_fb,
                        nt_seqs,
                        part_fb,
                        t_code.start_mask_64,
                        t_code.stop_mask_64,
                    )
                    | (shifts_fb > 0)
                    if init_met
                    else None
                )
                if len(rep_idx := np.flatnonzero(t_mask & rep_mask).astype(np.int32)) > 0:
                    sub_nt = nt_seqs[rep_idx]
                    sub_aa = self._translate_readthrough_seqs(sub_nt, t_code)
                    if skip_patch is not None:
                        sub_aa = t_code.patch_initiator_met(sub_nt, sub_aa, skip_patch[rep_idx])
                    blocks.append((fb_arr[rep_idx], sub_aa))
                if len(clean_idx := np.flatnonzero(t_mask & ~rep_mask).astype(np.int32)) > 0:
                    sub_nt = nt_seqs[clean_idx]
                    sub_aa = sub_nt.translate(code=t_code, to_stop=True)
                    if skip_patch is not None:
                        sub_aa = t_code.patch_initiator_met(sub_nt, sub_aa, skip_patch[clean_idx])
                    blocks.append((fb_arr[clean_idx], sub_aa))

        if len(blocks) == 1 and len(blocks[0][0]) == m and np.array_equal(blocks[0][0], np.arange(m, dtype=np.int32)):
            b_seq = blocks[0][1]
            return Seqs(ids=ids, seqs=b_seq.seqs, offsets=b_seq.offsets, lengths=b_seq.lengths)
        order = np.concatenate([b[0] for b in blocks])
        merged = Seqs.concat([b[1] for b in blocks])[np.argsort(order).astype(np.int32)]
        return Seqs(ids=ids, seqs=merged.seqs, offsets=merged.offsets, lengths=merged.lengths)

    def extract_feature_seqs(self, feats: Features, rec_idx: Types.UInt32Array) -> Seqs | None:
        r"""Extract strand-oriented (and circularly wrapped) nucleotide sequences for `feats` from `self.seqs`."""
        if len(feats) == 0 or len(self.seqs.seqs) == 0:
            return None
        ivs = feats.intervals
        ids = self._resolve_feature_ids(feats, rec_idx, self.ID_QUALIFIER_PRIORITY)
        return self.seqs.extract(rec_idx.astype(np.int32), ivs.starts, ivs.ends, ivs.strands, new_ids=ids)

    def to_genomes(
        self,
        *,
        key: FeatureKey | int | None = FeatureKey.CDS,
        include_pseudo: bool = True,
        per_record: bool = True,
        ids: Any | None = None,
        genome_offsets: Sequence[int] | np.ndarray[Any, Any] | None = None,
        expand_twins: bool = True,
    ) -> Genomes:
        r"""Compile annotated replicons into a [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) [`Genomes`][baclib.seq.genome.Genomes] synteny graph batch.

        Selects features matching `key`, extracts strand-corrected (and circularly wrapped)
        nucleotide sequences named via `ID_QUALIFIER_PRIORITY`, infers partial/frameshift/
        split/pseudo flags from qualifiers, and builds bidirected intra-contig and circular
        origin-wrap synteny edges.

        Args:
            key: [`FeatureKey`][baclib.seq.models.FeatureKey] filter (`None` retains all feature
                types such as rRNA, tRNA, and CDS together).
            include_pseudo: Whether to include features annotated as pseudogenes.
            per_record: If `True` (and `genome_offsets` is `None`), create one
                [`Genome`][baclib.seq.genome.Genome] graph per sequence record; if `False`,
                combine all records as contigs of a single multi-contig genome.
            ids: Integer sequence or [`Clusters`][baclib.math.clustering.Clusters] populating
                [`GeneNode.ID`][baclib.seq.genome.GeneNode] cluster labels.
            genome_offsets: Explicit feature offsets partitioning records into custom multi-contig
                genomes.
            expand_twins: If `True`, store symmetric reverse-complement twin synteny arcs.

        Returns:
            A CSR [`Genomes`][baclib.seq.genome.Genomes] batch carrying node-aligned `features`,
            `intervals`, `seqs`, and circular/linear synteny edges.

        Examples:
            Extract both CDS and tRNA features from a linear contig into one `Genome`:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.seq.annotated import AnnotatedSeqs
            from baclib.seq.models import Feature, FeatureKey, Features, Seqs

            seqs = Seqs.from_parts([b"ctg1"], [b"A" * 200])
            feats = Features.from_list(
                [
                    Feature(FeatureKey.CDS, Interval(10, 100, Strand.FORWARD)),
                    Feature(FeatureKey.TRNA, Interval(115, 190, Strand.FORWARD)),
                ]
            )
            g = AnnotatedSeqs.from_parts(seqs, [feats]).to_genomes(key=None)
            assert g[0].num_nodes == 2
            assert g.sense_edges().edge_gaps.tolist() == [15]
            ```
        """
        if len(self) == 0:
            return Genomes.empty()
        feats, rec_idx, _, c_offs = self.select_features(key, include_pseudo)
        total_v = len(feats)
        g_offs = (
            np.ascontiguousarray(genome_offsets, dtype=np.uint32).ravel()
            if genome_offsets is not None
            else (c_offs.astype(np.uint32) if per_record else np.array([0, total_v], dtype=np.uint32))
        )
        if total_v == 0:
            return Genomes.from_linear_inputs(
                Intervals.empty(),
                None,
                names=self.seqs.ids,
                contig_offsets=c_offs,
                genome_offsets=g_offs,
                circular=self.circular,
                contig_lengths=self.seqs.lengths,
                expand_twins=expand_twins,
            )
        return Genomes.from_features(
            feats,
            key=None,
            seqs=self.extract_feature_seqs(feats, rec_idx),
            names=self.seqs.ids,
            ids=ids,
            contig_indices=rec_idx if (genome_offsets is None and not per_record) else None,
            contig_offsets=c_offs,
            genome_offsets=g_offs,
            circular=self.circular,
            contig_lengths=self.seqs.lengths,
            expand_twins=expand_twins,
        )
