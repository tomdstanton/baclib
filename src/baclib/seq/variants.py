r"""Genomic `Variant` / `Variants` containers, deterministic CIGAR variant extraction, and `bcftools csq` `Consequences`."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntFlag
from typing import Any, ClassVar, Self

import numpy as np

from baclib.native.loader import Native
from baclib.native.variants import NativeVariants
from baclib.seq.align.pairwise import PairwiseAlignments
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.genome import AnnotatedSeqs
from baclib.seq.models import FeatureKey, Reads, Seq, Seqs
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class ConsequenceKind(IntFlag):
    r"""Bitmask of functional coding and non-coding variant consequences (`bcftools csq` ontology)."""

    SYNONYMOUS = 1 << 0
    MISSENSE = 1 << 1
    INFRAME_INS = 1 << 2
    INFRAME_DEL = 1 << 3
    FRAMESHIFT = 1 << 4
    STOP_GAINED = 1 << 5
    STOP_LOST = 1 << 6
    START_LOST = 1 << 7
    START_RETAINED = 1 << 8
    FEATURE_ABLATION = 1 << 9
    NON_CODING = 1 << 10
    INTERGENIC = 1 << 11

    LOSS_OF_FUNCTION = FRAMESHIFT | STOP_GAINED | START_LOST | FEATURE_ABLATION


# Variable-Length Byte-Span Container ----------------------------------------------------------------------------------
class Allele(View["Alleles"]):
    r"""Immutable zero-copy cursor over a variable-length nucleotide or amino-acid byte span."""

    __slots__ = ()
    _batch: Alleles

    def __init__(self, values: Types.UInt8Array | bytes = b"") -> None:
        arr = Seq._coerce_u8(values)
        self._bind_batch(
            Alleles(
                values=arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(arr)], dtype=np.int32),
            ),
            0,
        )

    @property
    def values(self) -> Types.UInt8Array:
        r"""Zero-copy 1D `uint8` slice for this allele/residue span."""
        off = int(self._batch.offsets[self._index])
        return self._batch.values[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Length of the allele span in bytes/residues."""
        return int(self._batch.lengths[self._index])


@dataclass(frozen=True, slots=True)
class Alleles(RaggedBatch[Allele]):
    r"""Ragged Structure-of-Arrays (SoA) batch of variable-length `uint8` allele or residue spans."""

    _ragged_fields: ClassVar[tuple[str, ...]] = ("values",)

    values: Types.UInt8Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @classmethod
    def from_parts(cls, parts: Sequence[bytes | Types.UInt8Array]) -> Self:
        r"""Pack a sequence of `bytes` or `uint8` arrays into a contiguous `Alleles` batch."""
        n = len(parts)
        if n == 0:
            return cls.empty()
        raw_list = [
            bytes(p) if isinstance(p, (bytes, bytearray, memoryview)) else np.asarray(p, dtype=np.uint8).tobytes()
            for p in parts
        ]
        lens = np.fromiter((len(b) for b in raw_list), dtype=np.int32, count=n)
        offs = cls.lengths_to_offsets(lens)
        joined = b"".join(raw_list)
        vals = np.frombuffer(joined, dtype=np.uint8).copy() if joined else np.empty(0, dtype=np.uint8)
        return cls(values=vals, offsets=offs, lengths=lens)


# Functional Consequence Containers ------------------------------------------------------------------------------------
class Consequence(View["Consequences"]):
    r"""Immutable zero-copy cursor for a compound or standalone functional variant consequence."""

    __slots__ = ()
    _batch: Consequences
    feature_index: Column[int] = Column("feature_indices", int)
    haplotype_id: Column[int] = Column("haplotype_ids", int)
    kind: Column[ConsequenceKind] = Column("kinds", lambda v: ConsequenceKind(int(v)))
    aa_pos: Column[int] = Column("aa_positions", int)
    wt_length_aa: Column[int] = Column("wt_lengths_aa", int)
    mut_length_aa: Column[int] = Column("mut_lengths_aa", int)
    retained_fraction: Column[float] = Column("retained_fractions", float)

    def __init__(
        self,
        feature_index: int,
        kind: ConsequenceKind | int,
        aa_pos: int = -1,
        ref_aa: Types.UInt8Array | bytes = b"",
        alt_aa: Types.UInt8Array | bytes = b"",
        wt_length_aa: int = 0,
        mut_length_aa: int = 0,
        retained_fraction: float = 1.0,
        variant_indices: Types.Int32Array | Sequence[int] = (),
        haplotype_id: int = -1,
    ) -> None:
        vi_arr = np.asarray(variant_indices, dtype=np.int32)
        self._bind_batch(
            Consequences(
                feature_indices=np.array([feature_index], dtype=np.int32),
                haplotype_ids=np.array([haplotype_id], dtype=np.int32),
                kinds=np.array([int(kind)], dtype=np.uint32),
                aa_positions=np.array([aa_pos], dtype=np.int32),
                wt_lengths_aa=np.array([wt_length_aa], dtype=np.int32),
                mut_lengths_aa=np.array([mut_length_aa], dtype=np.int32),
                retained_fractions=np.array([retained_fraction], dtype=np.float32),
                ref_aa=Allele(ref_aa).to_batch(),
                alt_aa=Allele(alt_aa).to_batch(),
                variant_indices=vi_arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(vi_arr)], dtype=np.int32),
            ),
            0,
        )

    @property
    def ref_aa(self) -> Types.UInt8Array:
        r"""Zero-copy wild-type amino-acid span altered by this consequence."""
        return self._batch.ref_aa[self._index].values

    @property
    def alt_aa(self) -> Types.UInt8Array:
        r"""Zero-copy mutant amino-acid span produced by this consequence."""
        return self._batch.alt_aa[self._index].values

    @property
    def variant_indices(self) -> Types.Int32Array:
        r"""Zero-copy 1D `int32` indices into the source `Variants` batch contributing to this consequence."""
        off = int(self._batch.offsets[self._index])
        return self._batch.variant_indices[off : off + int(self._batch.lengths[self._index])]


@dataclass(frozen=True, slots=True)
class Consequences(RaggedBatch[Consequence]):
    r"""Ragged Structure-of-Arrays (SoA) batch of `bcftools csq`-style functional consequences."""

    _ragged_fields: ClassVar[tuple[str, ...]] = ("variant_indices",)

    feature_indices: Types.Int32Array
    haplotype_ids: Types.Int32Array
    kinds: Types.UInt32Array
    aa_positions: Types.Int32Array
    wt_lengths_aa: Types.Int32Array
    mut_lengths_aa: Types.Int32Array
    retained_fractions: Types.Float32Array
    ref_aa: Alleles
    alt_aa: Alleles
    variant_indices: Types.Int32Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @property
    def is_lof(self) -> Types.BoolArray:
        r"""Boolean mask flagging predicted loss-of-function consequences (`FRAMESHIFT | STOP_GAINED | START_LOST | FEATURE_ABLATION`)."""
        return (self.kinds & np.uint32(int(ConsequenceKind.LOSS_OF_FUNCTION))) != np.uint32(0)

    @property
    def is_frameshift(self) -> Types.BoolArray:
        r"""Boolean mask flagging consequences containing at least one frameshift indel step."""
        return (self.kinds & np.uint32(int(ConsequenceKind.FRAMESHIFT))) != np.uint32(0)

    @property
    def is_missense(self) -> Types.BoolArray:
        r"""Boolean mask flagging amino-acid-altering in-frame missense consequences."""
        return (self.kinds & np.uint32(int(ConsequenceKind.MISSENSE))) != np.uint32(0)

    @property
    def is_synonymous(self) -> Types.BoolArray:
        r"""Boolean mask flagging silent synonymous coding consequences."""
        return (self.kinds & np.uint32(int(ConsequenceKind.SYNONYMOUS))) != np.uint32(0)


# Variant Containers ---------------------------------------------------------------------------------------------------
class Variant(View["Variants"]):
    r"""Immutable zero-copy cursor for a SNP, MNV, or canonical left-normalized indel."""

    __slots__ = ()
    _batch: Variants
    seq_index: Column[int] = Column("seq_indices", int)
    pos: Column[int] = Column("positions", int)
    ref_allele: Column[Allele] = Column("refs")
    alt_allele: Column[Allele] = Column("alts")
    qual: Column[float] = Column("qualities", float)
    frequency: Column[float] = Column("frequencies", float)
    depth: Column[int] = Column("depths", int)
    alt_depth: Column[int] = Column("alt_depths", int)
    haplotype_id: Column[int] = Column("haplotype_ids", int)

    def __init__(
        self,
        seq_index: int,
        pos: int,
        ref_allele: Types.UInt8Array | bytes | Allele,
        alt_allele: Types.UInt8Array | bytes | Allele,
        *,
        qual: float = 100.0,
        frequency: float = 1.0,
        depth: int = 1,
        alt_depth: int = 1,
        haplotype_id: int = -1,
    ) -> None:
        ref_b = (ref_allele if isinstance(ref_allele, Allele) else Allele(ref_allele)).to_batch()
        alt_b = (alt_allele if isinstance(alt_allele, Allele) else Allele(alt_allele)).to_batch()
        self._bind_row(
            seq_index=seq_index,
            pos=pos,
            refs=ref_b,
            alts=alt_b,
            qual=qual,
            frequency=frequency,
            depth=depth,
            alt_depth=alt_depth,
            haplotype_id=haplotype_id,
        )


@dataclass(frozen=True, slots=True)
class Variants(Batch[Variant]):
    r"""Structure-of-Arrays (SoA) batch of genomic variants with symmetrical `refs`/`alts`, frequencies, depths, and haplotype IDs."""

    seq_indices: Types.UInt32Array
    positions: Types.Int32Array
    refs: Alleles
    alts: Alleles
    qualities: Types.Float32Array
    frequencies: Types.Float32Array
    depths: Types.UInt32Array
    alt_depths: Types.UInt32Array
    haplotype_ids: Types.Int32Array

    @property
    def is_snp(self) -> Types.BoolArray:
        r"""Boolean mask of single-nucleotide substitutions (`refs.lengths == 1 & alts.lengths == 1`)."""
        return (self.refs.lengths == 1) & (self.alts.lengths == 1)

    @property
    def is_indel(self) -> Types.BoolArray:
        r"""Boolean mask of insertion/deletion variants (`refs.lengths != alts.lengths`)."""
        return self.refs.lengths != self.alts.lengths

    @classmethod
    def from_alignments(
        cls,
        queries: Seqs[Any],
        targets: Seqs[Any],
        alignments: PairwiseAlignments,
        *,
        alphabet: Alphabet = Alphabet.DNA,
        min_baseq: int = 0,
        default_qual: int = 30,
        min_alt_count: int = 1,
        min_af: float = 0.0,
        assign_haplotypes: bool = False,
    ) -> Self:
        r"""Extract exact SNPs and left-normalized indels directly from CIGAR `alignments`."""
        if len(targets) == 0 or len(alignments) == 0 or not alignments.has_cigars:
            return cls.empty()
        if np.any(alignments.query_intervals.strands < 0) and not alphabet.supports_canonical:
            raise ValueError(
                f"Reverse-strand variant extraction requires a complement-capable alphabet, got {alphabet}."
            )
        quals = queries.quals if isinstance(queries, Reads) else None
        (
            seq_idx,
            pos,
            ref_b,
            ref_o,
            ref_l,
            alt_b,
            alt_o,
            alt_l,
            quals_out,
            freqs,
            depths,
            alt_depths,
            hap_ids,
        ) = NativeVariants.variants_from_alignments(
            queries,
            quals,
            targets,
            alignments.cigars,
            alignments.query_indices,
            alignments.target_indices,
            alignments.query_intervals.starts,
            alignments.query_intervals.ends,
            alignments.query_intervals.strands,
            alignments.target_intervals.starts,
            alignments.target_intervals.ends,
            alphabet,
            min_baseq,
            default_qual,
            min_alt_count,
            min_af,
            assign_haplotypes,
        )
        if len(seq_idx) == 0:
            return cls.empty()
        return cls(
            seq_indices=seq_idx,
            positions=pos,
            refs=Alleles(values=ref_b, offsets=ref_o, lengths=ref_l),
            alts=Alleles(values=alt_b, offsets=alt_o, lengths=alt_l),
            qualities=quals_out,
            frequencies=freqs,
            depths=depths,
            alt_depths=alt_depths,
            haplotype_ids=hap_ids,
        )

    @staticmethod
    def _prepare_annotation_tables(
        annotated_seqs: AnnotatedSeqs,
    ) -> tuple[
        Any,
        Types.UInt8Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.UInt8Array,
    ]:
        contigs = annotated_seqs.seqs
        circ_u8 = np.ascontiguousarray(annotated_seqs.circular, dtype=np.uint8)
        s, e = annotated_seqs.active_bounds
        if len(annotated_seqs) == 0 or s >= e:
            return (
                contigs,
                circ_u8,
                Types.EMPTY_I32,
                Types.EMPTY_U8,
                Types.EMPTY_I32,
                Types.EMPTY_I32,
                Types.EMPTY_I8,
                Types.EMPTY_U8,
            )

        feats = (
            annotated_seqs.features if (s == 0 and e == len(annotated_seqs.features)) else annotated_seqs.features[s:e]
        )
        f_seq = RaggedBatch.expand_offsets_u32(annotated_seqs.offsets, annotated_seqs.lengths).astype(np.int32)
        n_f = len(feats)
        shifts = np.zeros(n_f, dtype=np.uint8)
        qs, qe = feats.active_bounds
        if qe > qs and len(feats.qualifiers) > 0:
            cs_rel = np.flatnonzero(feats.qualifiers.keys[qs:qe] == b"codon_start").astype(np.int32)
            if len(cs_rel) > 0:
                parsed = AnnotatedSeqs._parse_uint_qualifiers(feats.qualifiers, np.int32(qs) + cs_rel)
                valid = (parsed == 2) | (parsed == 3)
                if np.any(valid):
                    q_owner = RaggedBatch.expand_offsets_u32(feats.offsets, feats.lengths)
                    shifts[q_owner[cs_rel[valid]]] = (parsed[valid] - np.int32(1)).astype(np.uint8)
        ivs = feats.intervals
        return contigs, circ_u8, f_seq, feats.keys, ivs.starts, ivs.ends, ivs.strands, shifts

    def _eval_csq(
        self,
        annotated_seqs: AnnotatedSeqs,
        alphabet: Alphabet,
        code: GeneticCode,
        readthrough_bp: int,
        emit_proteins: bool,
    ) -> tuple[Consequences, tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]]:
        if len(self) == 0:
            return Consequences.empty(), (Types.EMPTY_U8, Types.EMPTY_I32, Types.EMPTY_I32)
        if not alphabet.supports_canonical:
            raise ValueError(f"Variants.csq requires a complement-capable nucleotide alphabet, got {alphabet}.")
        contigs, circ_u8, f_seq, f_keys, f_starts, f_ends, f_strands, f_shifts = self._prepare_annotation_tables(
            annotated_seqs
        )
        start_mask, _ = code.codon_masks_64(alphabet)
        (
            feat_idx,
            hap_ids,
            kinds,
            aa_pos,
            wt_lens,
            mut_lens,
            ret_fracs,
            ref_aa_b,
            ref_aa_o,
            ref_aa_l,
            alt_aa_b,
            alt_aa_o,
            alt_aa_l,
            var_idx,
            var_o,
            var_l,
            p_seqs,
            p_offs,
            p_lens,
        ) = NativeVariants.variants_csq(
            contigs,
            circ_u8,
            f_seq,
            f_keys,
            f_starts,
            f_ends,
            f_strands,
            f_shifts,
            int(FeatureKey.CDS),
            self,
            alphabet,
            code,
            start_mask,
            readthrough_bp,
            emit_proteins,
        )
        csq = Consequences(
            feature_indices=feat_idx,
            haplotype_ids=hap_ids,
            kinds=kinds,
            aa_positions=aa_pos,
            wt_lengths_aa=wt_lens,
            mut_lengths_aa=mut_lens,
            retained_fractions=ret_fracs,
            ref_aa=Alleles(values=ref_aa_b, offsets=ref_aa_o, lengths=ref_aa_l),
            alt_aa=Alleles(values=alt_aa_b, offsets=alt_aa_o, lengths=alt_aa_l),
            variant_indices=var_idx,
            offsets=var_o,
            lengths=var_l,
        )
        return csq, (p_seqs, p_offs, p_lens)

    def csq(
        self,
        annotated_seqs: AnnotatedSeqs,
        *,
        alphabet: Alphabet = Alphabet.DNA,
        code: GeneticCode = GeneticCode.BACTERIAL,
        readthrough_bp: int = 300,
    ) -> Consequences:
        r"""Evaluate `bcftools csq`-style haplotype-aware compound consequences across `annotated_seqs`."""
        csq_batch, _ = self._eval_csq(annotated_seqs, alphabet, code, readthrough_bp, emit_proteins=False)
        return csq_batch

    def mutated_proteins(
        self,
        annotated_seqs: AnnotatedSeqs,
        *,
        alphabet: Alphabet = Alphabet.DNA,
        code: GeneticCode = GeneticCode.BACTERIAL,
        readthrough_bp: int = 300,
    ) -> tuple[Consequences, Seqs]:
        r"""Evaluate compound `Consequences` and materialize 1-to-1 translated mutant protein `Seqs`."""
        if len(self) == 0:
            return Consequences.empty(), Seqs.empty()
        csq_batch, (p_seqs, p_offs, p_lens) = self._eval_csq(
            annotated_seqs, alphabet, code, readthrough_bp, emit_proteins=True
        )
        n_rec = len(csq_batch)
        if n_rec == 0:
            return csq_batch, Seqs.empty()

        s, e = annotated_seqs.active_bounds
        feats = (
            annotated_seqs.features if (s == 0 and e == len(annotated_seqs.features)) else annotated_seqs.features[s:e]
        )
        f_rec = (
            RaggedBatch.expand_offsets_u32(annotated_seqs.offsets, annotated_seqs.lengths) if e > s else Types.EMPTY_U32
        )
        feat_ids = (
            annotated_seqs._resolve_feature_ids(feats, f_rec, AnnotatedSeqs.PROT_ID_PRIORITY)
            if len(feats) > 0
            else Types.EMPTY_BYTES
        )

        f_idx = csq_batch.feature_indices
        in_bounds = (f_idx >= 0) & (f_idx < len(feat_ids))
        if np.all(in_bounds):
            base_ids = feat_ids[f_idx]
        elif not np.any(in_bounds):
            base_ids = np.full(n_rec, b"intergenic", dtype="|S10")
        else:
            w = max(feat_ids.dtype.itemsize if len(feat_ids) > 0 else 1, 10)
            base_ids = np.full(n_rec, b"intergenic", dtype=f"|S{w}")
            base_ids[in_bounds] = feat_ids[f_idx[in_bounds]]

        hap_ids = csq_batch.haplotype_ids
        if bool(np.all(hap_ids < 0)):
            return csq_batch, Seqs(ids=base_ids, seqs=p_seqs, offsets=p_offs, lengths=p_lens)

        ph_idx = np.flatnonzero(hap_ids >= 0)
        ph_haps = hap_ids[ph_idx]
        max_h = int(np.max(ph_haps))
        if max_h < 65536:
            suf = Native.format_prefixed_ids(b"#h", max_h + 1, pad_width=0, start=0)[ph_haps]
        else:
            u_haps, inv = np.unique(ph_haps, return_inverse=True)
            u_suf = np.strings.mod(np.asarray(b"#h%d"), u_haps)
            suf = u_suf[inv]
        ph_pref = base_ids[ph_idx]
        _, p_lens, _ = Native.arrow_unpack_fixed_bytes(ph_pref)
        wp, ws = ph_pref.dtype.itemsize, suf.dtype.itemsize
        mat = np.zeros((len(ph_idx), wp + ws), dtype=np.uint8)
        mat[:, :wp] = ph_pref.view(np.uint8).reshape(len(ph_idx), wp)
        mat[np.arange(len(ph_idx))[:, None], p_lens[:, None] + np.arange(ws)[None, :]] = suf.view(np.uint8).reshape(
            len(ph_idx), ws
        )
        ph_ids = mat.view(f"|S{wp + ws}").reshape(len(ph_idx))
        if len(ph_idx) == n_rec:
            out_ids = ph_ids
        else:
            out_ids = base_ids.astype(f"|S{max(base_ids.dtype.itemsize, wp + ws)}", copy=True)
            out_ids[ph_idx] = ph_ids
        return csq_batch, Seqs(ids=out_ids, seqs=p_seqs, offsets=p_offs, lengths=p_lens)
