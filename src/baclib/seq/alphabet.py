r"""ASCII-based biological alphabets, physicochemical residue scales, translation tables, and genetic codes.

This module provides high-performance ASCII alphabet definitions ([`Alphabet`][baclib.seq.alphabet.Alphabet])
with pre-computed 256-byte lookup tables for instant $O(1)$ k-mer bit-packing and reduced alphabet
transformations, physicochemical residue property scales ([`ResidueScale`][baclib.seq.alphabet.ResidueScale]),
and translation tables ([`GeneticCode`][baclib.seq.alphabet.GeneticCode]) for vectorised parallel protein translation.

Classes:
    [`Alphabet`][baclib.seq.alphabet.Alphabet]: ASCII biological alphabet representation with dual LUTs.
    [`AlphabetSniffer`][baclib.seq.alphabet.AlphabetSniffer]: Vectorized 256-byte LUT engine inferring `DNA`, `RNA`, or `AMINO`.
    [`ResidueScale`][baclib.seq.alphabet.ResidueScale]: Immutable physicochemical residue property scale with 256-byte `float64` LUT.
    [`GeneticCode`][baclib.seq.alphabet.GeneticCode]: Translation table and genetic code representation.
"""

from collections.abc import Buffer
from dataclasses import field
from typing import Any, ClassVar

import numpy as np

from baclib._native.seq import NativeSeq
from baclib.struct import Struct
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
class Alphabet(Struct, eq=False):
    r"""Predefined ASCII biological alphabet with pre-computed 256-byte lookup tables.

    Provides pre-computed 256-element `uint8` lookup tables:
    - `kmer_lut`: Maps ASCII byte values to dense $[0 \dots K-1]$ integers (with unknown bytes mapped to $K$)
      for on-the-fly rolling k-mer, minimizer, and syncmer bit-packing in L1 cache.
    - `complement_lut`: 256-element ASCII byte translation table for nucleotide complementation (or empty if
      the alphabet does not have a complement).
    """

    symbols: Types.UInt8Array
    complement: Types.UInt8Array = field(default_factory=lambda: np.empty(0, dtype=np.uint8))
    aliases: Types.UInt8Array[int, int] = field(default_factory=lambda: np.empty((0, 2), dtype=np.uint8))
    default_k: int = 0
    bits_per_char: int = field(init=False, default=0)
    kmer_lut: Types.UInt8Array = field(init=False, repr=False)
    complement_lut: Types.UInt8Array = field(init=False, repr=False)
    comp_kmer_lut: Types.UInt8Array = field(init=False, repr=False)

    DNA: ClassVar[Alphabet]
    RNA: ClassVar[Alphabet]
    AMINO: ClassVar[Alphabet]
    DAYHOFF: ClassVar[Alphabet]
    MURPHY: ClassVar[Alphabet]
    MMSEQS: ClassVar[Alphabet]

    @staticmethod
    def _init_amino_background() -> Types.Float64Array:
        bg = np.array(
            [
                0.0787945,
                0.0151600,
                0.0535222,
                0.0668298,
                0.0397062,
                0.0695071,
                0.0229198,
                0.0512952,
                0.0580071,
                0.0901919,
                0.0231728,
                0.0448742,
                0.0484058,
                0.0395639,
                0.0540978,
                0.0683364,
                0.0562830,
                0.0673464,
                0.0127202,
                0.0322659,
            ],
            dtype=np.float64,
        )
        bg /= float(bg.sum())
        bg.flags.writeable = False
        return bg

    AMINO_BACKGROUND: ClassVar[Types.Float64Array] = _init_amino_background()

    @staticmethod
    def _populate_lut(
        lut: np.ndarray[Any, Any],
        syms: Types.UInt8Array,
        aliases: Types.UInt8Array[int, int],
        symbol_values: np.ndarray[Any, Any],
    ) -> None:
        r"""Populate `lut` in-place for `syms` (case-insensitively) and propagate `aliases`."""
        lut[syms] = symbol_values
        lut[syms | 0x20] = symbol_values
        if len(aliases) > 0:
            src = aliases[:, 0]
            dst = aliases[:, 1]
            lut[src] = lut[dst]
            lut[src | 0x20] = lut[dst]

    def build_lut(
        self,
        symbol_values: np.ndarray[Any, Any],
        *,
        default: Any,
        wildcard_value: Any = None,
    ) -> np.ndarray[Any, Any]:
        r"""Build a read-only 256-entry case-insensitive, alias-aware ASCII lookup table for `symbol_values`."""
        lut = np.full(256, default, dtype=symbol_values.dtype)
        self._populate_lut(lut, self.symbols, self.aliases, symbol_values)
        if wildcard_value is not None:
            wc = self.wildcard_byte
            lut[wc] = wildcard_value
            lut[wc | 0x20] = wildcard_value
        lut.flags.writeable = False
        return lut

    def __post_init__(self) -> None:
        r"""Build and lock lookup tables and derived bit-depth metadata."""
        n_syms = len(self.symbols)
        if len(self.complement) > 0 and len(self.complement) != n_syms:
            raise ValueError(
                f"Alphabet.complement length ({len(self.complement)}) must match symbols ({n_syms}) when non-empty."
            )
        bits_per_char = (n_syms - 1).bit_length()
        default_k = self.default_k if self.default_k > 0 else (21 if bits_per_char <= 2 else 7)

        # 1. Build kmer_lut (ASCII byte -> 0..K-1 dense index; unknowns -> K)
        kmer_lut = np.full(256, n_syms, dtype=np.uint8)
        self._populate_lut(kmer_lut, self.symbols, self.aliases, np.arange(n_syms, dtype=np.uint8))

        # 2. Build complement_lut & comp_kmer_lut (non-empty only when complement is provided)
        if len(self.complement) > 0:
            comp_lut = np.full(256, ord("N"), dtype=np.uint8)
            comp_lut[ord("n")] = ord("n")
            comp_lut[self.symbols] = self.complement
            comp_lut[self.symbols | 0x20] = self.complement | 0x20
            if len(self.aliases) > 0:
                src = self.aliases[:, 0]
                dst = self.aliases[:, 1]
                comp_lut[src] = comp_lut[dst]
                comp_lut[src | 0x20] = comp_lut[dst | 0x20]
            comp_kmer_lut = kmer_lut[comp_lut]
        else:
            comp_lut = np.empty(0, dtype=np.uint8)
            comp_kmer_lut = np.empty(0, dtype=np.uint8)

        object.__setattr__(self, "bits_per_char", bits_per_char)
        object.__setattr__(self, "default_k", default_k)
        object.__setattr__(self, "kmer_lut", kmer_lut)
        object.__setattr__(self, "complement_lut", comp_lut)
        object.__setattr__(self, "comp_kmer_lut", comp_kmer_lut)

    @property
    def supports_canonical(self) -> bool:
        r"""Whether this alphabet supports reverse-complement canonicalization."""
        return len(self.complement_lut) > 0

    @property
    def wildcard_byte(self) -> int:
        r"""Canonical uppercase ASCII wildcard byte (`ord('N')` for complementary alphabets, else `ord('X')`)."""
        return ord("N") if self.supports_canonical else ord("X")

    def __len__(self) -> int:
        r"""Return the number of primary symbols in the alphabet."""
        return len(self.symbols)

    def __contains__(self, item: int) -> bool:
        r"""Check if an ASCII byte integer value is a valid member of this alphabet."""
        return 0 <= item < 256 and bool(self.kmer_lut[item] < len(self.symbols))


# Predefined Alphabet Singletons ---------------------------------------------------------------------------------------
Alphabet.DNA = Alphabet(
    symbols=np.frombuffer(b"ACGT", dtype=np.uint8),
    complement=np.frombuffer(b"TGCA", dtype=np.uint8),
    aliases=np.frombuffer(b"UT", dtype=np.uint8).reshape(-1, 2),
    default_k=21,
)

Alphabet.RNA = Alphabet(
    symbols=np.frombuffer(b"ACGU", dtype=np.uint8),
    complement=np.frombuffer(b"UGCA", dtype=np.uint8),
    aliases=np.frombuffer(b"TU", dtype=np.uint8).reshape(-1, 2),
    default_k=21,
)

Alphabet.AMINO = Alphabet(
    symbols=np.frombuffer(b"ACDEFGHIKLMNPQRSTVWY", dtype=np.uint8),
    aliases=np.frombuffer(b"UCOKBDZEJL", dtype=np.uint8).reshape(-1, 2),
    default_k=7,
)

Alphabet.DAYHOFF = Alphabet(
    symbols=np.frombuffer(b"ADKLFC", dtype=np.uint8),
    aliases=np.frombuffer(b"GAPASATAEDNDQDBDZDHKRKOKILMLVLJLWFYFUC", dtype=np.uint8).reshape(-1, 2),
    default_k=7,
)

Alphabet.MURPHY = Alphabet(
    symbols=np.frombuffer(b"LFAGSPCEKH", dtype=np.uint8),
    aliases=np.frombuffer(b"VLILMLJLYFWFTSUCDENEQEBEZERKOK", dtype=np.uint8).reshape(-1, 2),
    default_k=7,
)

Alphabet.MMSEQS = Alphabet(
    symbols=np.frombuffer(b"ALIKENFCGHPW", dtype=np.uint8),
    aliases=np.frombuffer(b"SATAMLVIRKQEDNYFBNZEJLUCOK", dtype=np.uint8).reshape(-1, 2),
    default_k=7,
)


# Sequence Alphabet Sniffing -------------------------------------------------------------------------------------------
class AlphabetSniffer(Struct, eq=False):
    r"""Vectorized 256-byte LUT engine inferring [`Alphabet.DNA`][baclib.seq.alphabet.Alphabet], `RNA`, or `AMINO`.

    Classifies up to `max_bytes` of raw ASCII sequence bytes into 6 disjoint classes via a locked 256-byte LUT:
    - `1`: shared core bases (`A, C, G`),
    - `2`: `T` (DNA primary base; ~5.5% Threonine in proteins),
    - `3`: `U` (RNA primary base; rare Selenocysteine in proteins),
    - `4`: strict protein-only residues (`E, F, I, L, P, Q, Z, J, O` — disjoint from all 15 IUPAC nucleotide symbols),
    - `5`: IUPAC degenerate nucleotide codes shared with canonical amino acids (`D, H, K, M, R, S, V, W, Y, B`),
    - `0`: neutral/ignored bytes (`N, X, -, ., *, ?`, whitespace, digits).
    """

    max_bytes: int = 65536
    amino_ambig_threshold: float = 0.20
    default: Alphabet = Alphabet.DNA
    lut: Types.UInt8Array = field(init=False, repr=False)

    DEFAULT: ClassVar[AlphabetSniffer]

    def __post_init__(self) -> None:
        if self.max_bytes < 1:
            raise ValueError(f"max_bytes must be >= 1, got {self.max_bytes}.")
        if not (0.0 <= self.amino_ambig_threshold <= 1.0):
            raise ValueError(f"amino_ambig_threshold must be in [0.0, 1.0], got {self.amino_ambig_threshold}.")
        lut = np.zeros(256, dtype=np.uint8)
        for cls_id, chars in (
            (1, b"ACG"),
            (2, b"T"),
            (3, b"U"),
            (4, b"EFILPQZJO"),
            (5, b"DHKMRSVWYB"),
        ):
            arr = np.frombuffer(chars, dtype=np.uint8)
            lut[arr] = cls_id
            lut[arr | 0x20] = cls_id
        object.__setattr__(self, "lut", lut)

    def sniff(self, data: Buffer | Types.UInt8Array | Any) -> Alphabet:
        r"""Infer [`Alphabet.DNA`][baclib.seq.alphabet.Alphabet], `Alphabet.RNA`, or `Alphabet.AMINO` from `data`."""
        seqs_attr: Any = getattr(data, "seqs", None)
        bounds_attr: Any = getattr(data, "active_bounds", None)
        seq_attr: Any = getattr(data, "seq", None)
        if seqs_attr is not None and bounds_attr is not None:
            s, e = bounds_attr
            u8 = np.asarray(seqs_attr[s : min(e, s + self.max_bytes)], dtype=np.uint8).ravel()
        elif seq_attr is not None:
            u8 = np.asarray(seq_attr[: self.max_bytes], dtype=np.uint8).ravel()
        elif isinstance(data, np.ndarray):
            raw = data.ravel()
            u8 = raw.view(np.uint8)[: self.max_bytes]
        else:
            mv = memoryview(data).cast("B")[: self.max_bytes]
            u8 = np.frombuffer(mv, dtype=np.uint8)

        if len(u8) == 0:
            return self.default
        counts = np.bincount(self.lut[u8], minlength=6)
        if int(counts[4]) > 0:
            return Alphabet.AMINO
        informative = int(counts[1] + counts[2] + counts[3] + counts[5])
        if informative == 0:
            return self.default
        if float(counts[5]) > self.amino_ambig_threshold * float(informative):
            return Alphabet.AMINO
        return Alphabet.RNA if int(counts[3]) > int(counts[2]) else Alphabet.DNA

    def __call__(self, data: Buffer | Types.UInt8Array | Any) -> Alphabet:
        r"""Alias for [`sniff`][baclib.seq.alphabet.AlphabetSniffer.sniff]."""
        return self.sniff(data)


AlphabetSniffer.DEFAULT = AlphabetSniffer()


# Physicochemical Residue Scales ---------------------------------------------------------------------------------------
class ResidueScale(Struct, eq=False):
    r"""Immutable physicochemical residue property scale with a pre-computed 256-entry `float64` ASCII lookup table.

    Maps each valid ASCII character byte in `alphabet` (including lowercase bytes and chemical `alphabet.aliases`)
    to its `float64` property value in $O(1)$ time, while mapping wildcard characters (`X` for proteins, `N` for
    nucleotides) and out-of-alphabet bytes to `unknown_value`.

    Attributes:
        alphabet (Alphabet): Underlying biological [`Alphabet`][baclib.seq.alphabet.Alphabet].
        values (Types.Float64Array): 1D `(len(alphabet),)` `float64` property values ordered by `alphabet.symbols`.
        unknown_value (float): Value assigned to wildcard (`X`/`N`) and out-of-alphabet bytes. Defaults to `0.0`.
        lut (Types.Float64Array): Read-only 256-entry `float64` ASCII lookup table.
    """

    alphabet: Alphabet
    values: Types.Float64Array
    unknown_value: float = 0.0
    lut: Types.Float64Array = field(init=False, repr=False)

    KYTE_DOOLITTLE: ClassVar[ResidueScale]
    CHARGE: ClassVar[ResidueScale]
    AROMATICITY: ClassVar[ResidueScale]
    LENGTH: ClassVar[ResidueScale]
    WIDTH: ClassVar[ResidueScale]

    def __post_init__(self) -> None:
        r"""Validate `values` length and populate the read-only 256-entry `float64` lookup table."""
        syms = self.alphabet.symbols
        if len(self.values) != len(syms):
            raise ValueError(
                f"ResidueScale.values must be a 1D array of length {len(syms)} matching alphabet.symbols, got shape {self.values.shape}."
            )

        unk = float(self.unknown_value)
        object.__setattr__(self, "lut", self.alphabet.build_lut(self.values, default=unk, wildcard_value=unk))

    def __len__(self) -> int:
        r"""Number of primary symbols in the underlying alphabet."""
        return len(self.values)

    def __getitem__(self, item: int | bytes) -> float:
        r"""Return the `float64` scale value for a single ASCII byte integer (`0..255`) or 1-byte `bytes`."""
        match item:
            case bytes():
                if len(item) != 1:
                    raise ValueError(f"Expected single-byte bytes key, got length {len(item)}.")
                idx = item[0]
            case _ if 0 <= (idx := int(item)) < 256:
                pass
            case _:
                raise IndexError(f"ASCII byte index must be in [0, 255], got {idx}.")
        return float(self.lut[idx])

    def map_bytes(self, seq_bytes: Types.UInt8Array) -> Types.Float64Array:
        r"""Map an array of ASCII sequence bytes to `float64` property values via vectorized LUT indexing."""
        return self.lut[seq_bytes]


# Ordered by Alphabet.AMINO.symbols: b"ACDEFGHIKLMNPQRSTVWY"
ResidueScale.KYTE_DOOLITTLE = ResidueScale(
    alphabet=Alphabet.AMINO,
    values=np.array(
        [
            1.8,
            2.5,
            -3.5,
            -3.5,
            2.8,
            -0.4,
            -3.2,
            4.5,
            -3.9,
            3.8,
            1.9,
            -3.5,
            -1.6,
            -3.5,
            -4.5,
            -0.8,
            -0.7,
            4.2,
            -0.9,
            -1.3,
        ],
        dtype=np.float64,
    ),
    unknown_value=0.0,
)

ResidueScale.CHARGE = ResidueScale(
    alphabet=Alphabet.AMINO,
    values=np.array(
        [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.25, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float64,
    ),
    unknown_value=0.0,
)

ResidueScale.AROMATICITY = ResidueScale(
    alphabet=Alphabet.AMINO,
    values=np.array(
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        dtype=np.float64,
    ),
    unknown_value=0.0,
)

ResidueScale.LENGTH = ResidueScale(
    alphabet=Alphabet.AMINO,
    values=np.array(
        [
            5.5,  # A - Alanine
            6.4,  # C - Cysteine
            6.5,  # D - Aspartic acid
            8.0,  # E - Glutamic acid
            9.7,  # F - Phenylalanine
            3.9,  # G - Glycine
            8.5,  # H - Histidine
            8.5,  # I - Isoleucine
            11.3,  # K - Lysine
            8.5,  # L - Leucine
            10.3,  # M - Methionine
            7.5,  # N - Asparagine
            6.2,  # P - Proline
            9.0,  # Q - Glutamine
            11.0,  # R - Arginine
            6.1,  # S - Serine
            6.1,  # T - Threonine
            7.0,  # V - Valine
            10.9,  # W - Tryptophan
            10.4,  # Y - Tyrosine
        ],
        dtype=np.float64,
    ),
    unknown_value=0.0,
)

ResidueScale.WIDTH = ResidueScale(
    alphabet=Alphabet.AMINO,
    values=np.array(
        [
            3.3,  # A - Alanine
            3.7,  # C - Cysteine
            3.5,  # D - Aspartic acid
            3.5,  # E - Glutamic acid
            4.7,  # F - Phenylalanine
            3.5,  # G - Glycine
            6.1,  # H - Histidine
            5.0,  # I - Isoleucine
            3.5,  # K - Lysine
            5.0,  # L - Leucine
            3.5,  # M - Methionine
            3.5,  # N - Asparagine
            5.1,  # P - Proline
            3.5,  # Q - Glutamine
            4.7,  # R - Arginine
            3.5,  # S - Serine
            5.0,  # T - Threonine
            5.0,  # V - Valine
            5.6,  # W - Tryptophan
            4.7,  # Y - Tyrosine
        ],
        dtype=np.float64,
    ),
    unknown_value=0.0,
)


# Genetic Code Class ---------------------------------------------------------------------------------------------------
class GeneticCode(Struct, eq=False):
    r"""Predefined genetic code table for parallel codon translation and ORF boundary scoring.

    Attributes:
        codons (Types.UInt8Array[int, int]): `(64, 4)` `uint8` matrix where each row `[b1, b2, b3, aa]` maps a
            3-base ASCII nucleotide triplet to its translated ASCII amino acid character (`*` for stop codons).
        starts (Types.UInt8Array[int, int]): `(N, 3)` `uint8` matrix of valid start codon ASCII triplets.
    """

    @staticmethod
    def _locked[A: np.ndarray[Any, Any]](arr: A) -> A:
        arr.flags.writeable = False
        return arr

    STOP_BYTE: ClassVar[np.uint8] = np.uint8(ord("*"))
    DEFAULT_START_CODONS: ClassVar[Types.UInt8Array[int, int]] = _locked(
        np.frombuffer(b"ATGGTGTTG", dtype=np.uint8).reshape(-1, 3)
    )
    STANDARD_CODONS: ClassVar[Types.UInt8Array[int, int]] = _locked(
        np.frombuffer(
            b"TTTFTTCFTTALTTGLTCTSTCCSTCASTCGSTATYTACYTAA*TAG*TGTCTGCCTGA*TGGW"
            b"CTTLCTCLCTALCTGLCCTPCCCPCCAPCCGPCATHCACHCAAQCAGQCGTRCGCRCGARCGGR"
            b"ATTIATCIATAIATGMACTTACCTACATACGTAATNAACNAAAKAAGKAGTSAGCSAGARAGGR"
            b"GTTVGTCVGTAVGTGVGCTAGCCAGCAAGCGAGATDGACDGAAEGAGEGGTGGGCGGGAGGGGG",
            dtype=np.uint8,
        ).reshape(-1, 4)
    )

    codons: Types.UInt8Array[int, int]
    starts: Types.UInt8Array[int, int]
    table_id: int = 11
    primary_starts: Types.UInt8Array[int, int] = field(default_factory=lambda: GeneticCode.DEFAULT_START_CODONS)
    codon_map: Types.UInt8Array = field(init=False, repr=False)
    start_mask_64: Types.UInt8Array = field(init=False, repr=False)
    primary_start_mask_64: Types.UInt8Array = field(init=False, repr=False)
    stop_mask_64: Types.UInt8Array = field(init=False, repr=False)

    STANDARD: ClassVar[GeneticCode]
    MYCOPLASMA: ClassVar[GeneticCode]
    BACTERIAL: ClassVar[GeneticCode]

    @staticmethod
    def _triplet_indices_64(
        triplets: Types.UInt8Array[int, int],
        char_map: Types.UInt8Array,
    ) -> Types.Int32Array:
        r"""Compute 64-entry `(4x4x4)` LUT indices for `(N, 3)` ASCII codon triplets (`-1` if out-of-alphabet)."""
        if len(triplets) == 0:
            return Types.EMPTY_I32
        b0 = char_map[triplets[:, 0]].astype(np.int32)
        b1 = char_map[triplets[:, 1]].astype(np.int32)
        b2 = char_map[triplets[:, 2]].astype(np.int32)
        valid = (b0 < 4) & (b1 < 4) & (b2 < 4)
        return np.where(valid, (b0 << 4) | (b1 << 2) | b2, -1).astype(np.int32, copy=False)

    def __post_init__(self) -> None:
        r"""Build and lock the 125-entry translation LUT and 64-entry start/stop codon masks."""
        char_map = Alphabet.DNA.kmer_lut

        # 1. Build 5x5x5 = 125-entry codon translation table (unknowns -> ord('X'))
        codon_map = np.full(125, ord("X"), dtype=np.uint8)
        c0 = char_map[self.codons[:, 0]].astype(np.int32)
        c1 = char_map[self.codons[:, 1]].astype(np.int32)
        c2 = char_map[self.codons[:, 2]].astype(np.int32)
        valid_c = (c0 < 5) & (c1 < 5) & (c2 < 5)
        codon_map[c0[valid_c] * 25 + c1[valid_c] * 5 + c2[valid_c]] = self.codons[valid_c, 3]

        # 2. Build 64-entry (4x4x4) trinucleotide start/stop masks for all configured starts & stops
        start_mask_64 = np.zeros(64, dtype=np.uint8)
        start_idx = self._triplet_indices_64(self.starts, char_map)
        start_mask_64[start_idx[start_idx >= 0]] = 1

        primary_mask_64 = np.zeros(64, dtype=np.uint8)
        prim_idx = self._triplet_indices_64(self.primary_starts, char_map)
        primary_mask_64[prim_idx[prim_idx >= 0]] = 1

        stop_mask_64 = np.zeros(64, dtype=np.uint8)
        stops = self.codons[self.codons[:, 3] == self.STOP_BYTE, :3]
        stop_idx = self._triplet_indices_64(stops, char_map)
        stop_mask_64[stop_idx[stop_idx >= 0]] = 1

        object.__setattr__(self, "codon_map", codon_map)
        object.__setattr__(self, "start_mask_64", start_mask_64)
        object.__setattr__(self, "primary_start_mask_64", primary_mask_64)
        object.__setattr__(self, "stop_mask_64", stop_mask_64)

    def codon_masks_64(
        self,
        alphabet: Alphabet = Alphabet.DNA,
        *,
        primary_only: bool = False,
    ) -> tuple[Types.UInt8Array, Types.UInt8Array]:
        r"""Return `(start_mask_64, stop_mask_64)` (`uint8` `0`/`1` arrays of length 64) mapped through `alphabet`."""
        if alphabet is Alphabet.DNA:
            return (self.primary_start_mask_64 if primary_only else self.start_mask_64), self.stop_mask_64
        start_mask = np.zeros(64, dtype=np.uint8)
        stop_mask = np.zeros(64, dtype=np.uint8)
        src_starts = self.primary_starts if primary_only else self.starts
        s_idx = self._triplet_indices_64(src_starts, alphabet.kmer_lut)
        start_mask[s_idx[s_idx >= 0]] = 1
        stops = self.codons[self.codons[:, 3] == self.STOP_BYTE, :3]
        t_idx = self._triplet_indices_64(stops, alphabet.kmer_lut)
        stop_mask[t_idx[t_idx >= 0]] = 1
        return self._locked(start_mask), self._locked(stop_mask)

    @classmethod
    def from_table(cls, table_id: int) -> GeneticCode:
        r"""Resolve an NCBI translation table ID (`1`, `4`, or `11`) to its canonical `GeneticCode` singleton."""
        match int(table_id):
            case 1:
                return cls.STANDARD
            case 4:
                return cls.MYCOPLASMA
            case 11:
                return cls.BACTERIAL
            case _:
                raise ValueError(f"Unsupported NCBI translation table: {table_id}")

    def translate(
        self,
        seqs: Types.UInt8Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        frames: Types.Int8Array | None = None,
        to_stop: bool = False,
    ) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        r"""Translate a ragged batch of nucleotide sequences in parallel via Rust SIMD."""
        if len(offsets) == 0:
            return Types.EMPTY_U8, Types.EMPTY_I32, Types.EMPTY_I32
        return NativeSeq.seqs_translate(
            seqs,
            offsets,
            lengths,
            frames,
            Alphabet.DNA.kmer_lut,
            self.codon_map,
            int(self.STOP_BYTE),
            bool(to_stop),
        )

    def patch_initiator_met(
        self,
        cds_seqs: Any,
        prots: Any,
        partial_5p: Types.BoolArray | None = None,
    ) -> Any:
        r"""Patch 5'-complete alternative initiator codons (e.g. `GTG`/`TTG`) in `prots` to N-terminal `M`."""
        if len(prots) == 0 or len(prots.seqs) == 0:
            return prots
        base_ok = (cds_seqs.lengths >= 3) & (prots.lengths >= 1)
        cand = np.flatnonzero((~partial_5p) & base_ok) if partial_5p is not None else np.flatnonzero(base_ok)
        if len(cand) == 0:
            return prots
        cand = cand[prots.seqs[prots.offsets[cand]] != ord("M")]
        if len(cand) == 0:
            return prots
        s_offs = cds_seqs.offsets[cand]
        kmer_lut = Alphabet.DNA.kmer_lut
        b0 = kmer_lut[cds_seqs.seqs[s_offs]].astype(np.int32)
        b1 = kmer_lut[cds_seqs.seqs[s_offs + 1]].astype(np.int32)
        b2 = kmer_lut[cds_seqs.seqs[s_offs + 2]].astype(np.int32)
        valid = (b0 < 4) & (b1 < 4) & (b2 < 4)
        if not bool(np.any(valid)):
            return prots
        codon_idx = (b0[valid] << 4) | (b1[valid] << 2) | b2[valid]
        patch_rows = cand[valid][self.start_mask_64[codon_idx] != 0]
        if len(patch_rows) == 0:
            return prots
        patched_buf = prots.seqs.copy()
        patched_buf[prots.offsets[patch_rows]] = ord("M")
        return type(prots)(ids=prots.ids, seqs=patched_buf, offsets=prots.offsets, lengths=prots.lengths)


# Predefined Genetic Code Singletons (NCBI Tables 1, 4, 11) ------------------------------------------------------------
GeneticCode.STANDARD = GeneticCode(
    codons=GeneticCode.STANDARD_CODONS,
    starts=np.frombuffer(b"TTGCTGATG", dtype=np.uint8).reshape(-1, 3),
    table_id=1,
    primary_starts=np.frombuffer(b"ATG", dtype=np.uint8).reshape(-1, 3),
)

GeneticCode.MYCOPLASMA = GeneticCode(
    codons=np.frombuffer(
        bytes(GeneticCode.STANDARD_CODONS.tobytes()).replace(b"TGA*", b"TGAW"),
        dtype=np.uint8,
    ).reshape(-1, 4),
    starts=np.frombuffer(b"ATGGTGTTGCTGATTATCATA", dtype=np.uint8).reshape(-1, 3),
    table_id=4,
)

GeneticCode.BACTERIAL = GeneticCode(
    codons=GeneticCode.STANDARD_CODONS,
    starts=np.frombuffer(b"TTGCTGATTATCATAATGGTG", dtype=np.uint8).reshape(-1, 3),
    table_id=11,
)
