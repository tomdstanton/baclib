r"""ASCII biological alphabets, 256-byte lookup tables, physicochemical residue scales, and genetic codes.

This module bridges low-level systems engineering and microbial genomics by compiling biological
alphabets, amino-acid property scales, and NCBI translation tables into compact, read-only 256-byte
lookup tables (LUTs) that stay resident in L1 CPU cache. Every ASCII byte maps in $O(1)$ time with
zero branching for 2-bit/5-bit $k$-mer bit-packing, SIMD reverse complementation, reduced-alphabet
protein seeding, and vectorized 6-frame translation.

In bacterial, archaeal, and plastid genomes, coding sequences frequently initiate at alternative start
codons (`GTG`, `TTG`, and more rarely `CTG`, `ATT`, `ATC`, `ATA`) that are translated as N-terminal
formylmethionine (`M`) under NCBI Translation Table 11 (`GeneticCode.BACTERIAL`), while Mollicutes
lineages reassign `TGA` from a stop codon (`*`) to tryptophan (`W`) under NCBI Translation Table 4
(`GeneticCode.MYCOPLASMA`).

Coordinate and LUT layout:
    - `Alphabet.kmer_lut`: 256-entry `uint8` table mapping primary symbols (case-insensitively, plus
      chemical aliases such as `U` $\to$ `T` in `DNA`) to dense codes $c \in \{0, \dots, K - 1\}$ and
      all unknown/wildcard bytes (`N`, `X`, gaps) to sentinel $K$.
    - `Alphabet.complement_lut`: 256-entry `uint8` ASCII complementation table preserving letter case
      for complement-capable nucleotide alphabets (`DNA`, `RNA`).
    - `GeneticCode.codon_map`: $5 \times 5 \times 5 = 125$-entry `uint8` LUT indexed by
      $25 b_0 + 5 b_1 + b_2$ where $b_j \in \{0, 1, 2, 3\}$ encodes `{A, C, G, T}` and $b_j = 4$
      encodes any ambiguous byte (mapping directly to `X`).
    - `GeneticCode.start_mask_64` / `stop_mask_64`: 64-entry $(4 \times 4 \times 4)$ binary masks
      indexed by $(b_0 \ll 4) \mid (b_1 \ll 2) \mid b_2$ for branchless ORF boundary scanning.

Examples:
    Inspect dense alphabet LUTs, sniff unknown sequence bytes, and compare bacterial Table 11 against
    Mollicutes Table 4 translation:

    ```python
    import numpy as np
    from baclib.seq.alphabet import Alphabet, AlphabetSniffer, GeneticCode, ResidueScale
    from baclib.seq.models import Seqs

    # Case-insensitive and U->T alias lookup in O(1)
    assert Alphabet.DNA.kmer_lut[ord("a")] == Alphabet.DNA.kmer_lut[ord("A")] == 0
    assert Alphabet.DNA.kmer_lut[ord("U")] == Alphabet.DNA.kmer_lut[ord("T")] == 3
    assert Alphabet.DNA.complement_lut[ord("G")] == ord("C")

    # Vectorized alphabet sniffing across DNA, RNA, and amino-acid bytes
    assert AlphabetSniffer.DEFAULT.sniff(b"ATGGCCCGTTAA") is Alphabet.DNA
    assert AlphabetSniffer.DEFAULT.sniff(b"AUGGCCCGUUAA") is Alphabet.RNA
    assert AlphabetSniffer.DEFAULT.sniff(b"MKQLEDKVEELLSKNYHLENEVARLKKLV") is Alphabet.AMINO

    # Table 11 treats TGA as stop (*), whereas Table 4 translates TGA as tryptophan (W)
    cds = Seqs.from_parts([b"orf_1"], [b"GTGTGAGCTTAA"])
    p11 = cds.translate(GeneticCode.BACTERIAL)
    p4 = cds.translate(GeneticCode.MYCOPLASMA)
    assert bytes(p11[0].seq) == b"V*A*"
    assert bytes(p4[0].seq) == b"VWA*"
    assert bytes(GeneticCode.BACTERIAL.patch_initiator_met(cds, p11)[0].seq) == b"M*A*"

    # Physicochemical projection via L1-resident float64 LUT
    hydro = ResidueScale.KYTE_DOOLITTLE.map_bytes(np.frombuffer(b"AILV", dtype=np.uint8))
    assert float(hydro.mean()) > 3.0
    ```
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
    r"""Immutable ASCII biological alphabet with pre-computed 256-byte lookup tables.

    Compiles a primary symbol set of size $K$, optional Watson-Crick complements, and symbol aliases
    into read-only 256-entry `uint8` lookup tables (`kmer_lut`, `complement_lut`, `comp_kmer_lut`).
    Each primary symbol requires $\lceil \log_2 K \rceil$ bits (`bits_per_char`), allowing up to
    $\lfloor 64 / \lceil \log_2 K \rceil \rfloor$ symbols to be bit-packed into a 64-bit integer word
    (e.g., 32 bases at 2 bits/base for `DNA`/`RNA`, or 12 residues at 5 bits/residue for `AMINO`).

    Predefined class singletons:
        - `Alphabet.DNA`: 4-symbol `{A, C, G, T}` with `TGCA` complements and alias `U -> T` (`default_k=21`).
        - `Alphabet.RNA`: 4-symbol `{A, C, G, U}` with `UGCA` complements and alias `T -> U` (`default_k=21`).
        - `Alphabet.AMINO`: 20 canonical amino acids with aliases `U -> C`, `O -> K`, `B -> D`, `Z -> E`,
          `J -> L` (`default_k=7`).
        - `Alphabet.DAYHOFF`: 6-group Dayhoff physicochemical reduction (`ADKLFC`) for distant protein seeding.
        - `Alphabet.MURPHY`: 10-group Murphy amino-acid reduction (`LFAGSPCEKH`) for sensitive homology search.
        - `Alphabet.MMSEQS`: 12-group MMseqs2 linclust reduction (`ALIKENFCGHPW`) for fast protein clustering.
        - `Alphabet.AMINO_BACKGROUND`: Normalized 20-element `float64` Robinson-Robinson amino-acid background
          frequencies aligned to `Alphabet.AMINO.symbols`.

    Attributes:
        symbols: 1D `uint8` array of $K$ uppercase primary ASCII symbol bytes.
        complement: Optional 1D `uint8` array of $K$ Watson-Crick complement bytes aligned with `symbols`
            (empty for non-complementary alphabets such as proteins).
        aliases: Optional `(M, 2)` `uint8` array of `(source, target)` ASCII byte alias pairs mapped to
            the same dense index and complement as `target`.
        default_k: Recommended default $k$-mer length for sketching and indexing (`21` for nucleotides,
            `7` for amino-acid alphabets when omitted).
        bits_per_char: Minimum bit-width $\lceil \log_2 K \rceil$ required to encode one primary symbol.
        kmer_lut: Read-only 256-entry `uint8` LUT mapping ASCII bytes (case-insensitively, including
            aliases) to dense codes $0 \dots K - 1$, and all other bytes to sentinel $K$.
        complement_lut: Read-only 256-entry `uint8` ASCII complementation table preserving letter case
            (maps unknowns to `N`/`n`), or empty if `complement` is empty.
        comp_kmer_lut: Read-only 256-entry `uint8` LUT equal to `kmer_lut[complement_lut]`, fusing
            complementation and dense encoding into a single $O(1)$ lookup (empty if non-complementary).

    References:
        - Dayhoff, M. O., Schwartz, R. M., & Orcutt, B. C. (1978). A model of evolutionary change in
          proteins. *Atlas of Protein Sequence and Structure*, 5(3), 345–352.
        - Robinson, A. B., & Robinson, L. R. (1991). Distribution of glutamine and asparagine residues
          and their near neighbors in peptides and proteins. *PNAS*, 88(20), 8880–8884.
        - Murphy, L. R., Wallqvist, A., & Levy, R. M. (2000). Simplified amino acid alphabets for
          protein fold recognition and implications for folding. *Protein Engineering*, 13(3), 149–152.
        - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence searching for
          the analysis of massive data sets. *Nature Biotechnology*, 35(11), 1026–1028.

    Examples:
        Verify bit-width, dense encoding, and reduced-alphabet clustering across `DNA` and `MURPHY`:

        ```python
        from baclib.seq.alphabet import Alphabet

        assert Alphabet.DNA.bits_per_char == 2
        assert Alphabet.AMINO.bits_per_char == 5
        assert Alphabet.DNA.supports_canonical and not Alphabet.AMINO.supports_canonical
        assert ord("g") in Alphabet.DNA and ord("N") not in Alphabet.DNA
        # Hydrophobic branched residues I, L, V collapse to the same bin in Alphabet.MURPHY
        assert Alphabet.MURPHY.kmer_lut[ord("I")] == Alphabet.MURPHY.kmer_lut[ord("L")]
        assert Alphabet.MURPHY.kmer_lut[ord("V")] == Alphabet.MURPHY.kmer_lut[ord("L")]
        ```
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
        r"""Build a read-only 256-entry case-insensitive, alias-aware ASCII lookup table.

        Maps every primary symbol in `self.symbols` (both uppercase and lowercase) and every configured
        alias pair in `self.aliases` to the corresponding entry in `symbol_values` in $O(K + |\text{aliases}|)$
        time, leaving all remaining byte positions set to `default`.

        Args:
            symbol_values: 1D array of length $K$ (`len(self)`) whose $i$-th entry corresponds to
                `self.symbols[i]`.
            default: Scalar fill value assigned to out-of-alphabet ASCII bytes.
            wildcard_value: Optional override assigned to uppercase and lowercase `self.wildcard_byte`
                (`N`/`n` for complementary alphabets, `X`/`x` otherwise). Defaults to `None` (keeps `default`).

        Returns:
            Read-only 256-element NumPy array with the same dtype as `symbol_values`.

        Examples:
            Build a 256-byte GC indicator table for `Alphabet.DNA`:

            ```python
            import numpy as np
            from baclib.seq.alphabet import Alphabet

            gc_lut = Alphabet.DNA.build_lut(np.array([0, 1, 1, 0], dtype=np.uint8), default=np.uint8(0))
            assert gc_lut[ord("G")] == 1 and gc_lut[ord("c")] == 1
            assert gc_lut[ord("A")] == 0 and gc_lut[ord("N")] == 0
            ```
        """
        lut = np.full(256, default, dtype=symbol_values.dtype)
        self._populate_lut(lut, self.symbols, self.aliases, symbol_values)
        if wildcard_value is not None:
            wc = self.wildcard_byte
            lut[wc] = wildcard_value
            lut[wc | 0x20] = wildcard_value
        lut.flags.writeable = False
        return lut

    def __post_init__(self) -> None:
        r"""Validate `complement` length and populate read-only lookup tables and bit-depth metadata.

        Raises:
            ValueError: If `complement` is non-empty and its length differs from `len(symbols)`.
        """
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
        r"""Whether this alphabet defines Watson-Crick complements and supports canonical reverse complementation."""
        return len(self.complement_lut) > 0

    @property
    def wildcard_byte(self) -> int:
        r"""Canonical uppercase ASCII wildcard byte (`ord('N')` for complementary alphabets, else `ord('X')`)."""
        return ord("N") if self.supports_canonical else ord("X")

    def __len__(self) -> int:
        r"""Return the number of primary symbols in the alphabet."""
        return len(self.symbols)

    def __contains__(self, item: int) -> bool:
        r"""Return whether an integer ASCII byte value belongs to this alphabet (case-insensitively, including aliases).

        Args:
            item: Integer ASCII byte code in `[0, 255]`.

        Returns:
            `True` if `item` maps to a primary symbol index `< len(self)`, otherwise `False`.
        """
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
    r"""Vectorized 256-byte LUT engine inferring `Alphabet.DNA`, `Alphabet.RNA`, or `Alphabet.AMINO`.

    Distinguishes nucleotide contigs (which may include IUPAC ambiguity codes such as `R`, `Y`, `S`, `W`,
    `K`, `M`, `B`, `D`, `H`, `V`, and `N`) from bacterial protein sequences in $O(\min(N, \text{max\_bytes}))$
    time without string decoding or regex scanning. Each sampled byte is classified via a locked 256-entry
    `uint8` LUT into 6 disjoint classes and aggregated with `np.bincount`:

    - `1`: shared core bases (`A, C, G`),
    - `2`: `T` (DNA primary base; ~5.5% threonine in proteins),
    - `3`: `U` (RNA primary base; rare selenocysteine in proteins),
    - `4`: strict protein-only residues (`E, F, I, L, P, Q, Z, J, O` ,  disjoint from all 15 IUPAC nucleotide codes),
    - `5`: IUPAC degenerate nucleotide codes overlapping canonical amino acids (`D, H, K, M, R, S, V, W, Y, B`),
    - `0`: neutral/ignored bytes (`N, X, -, ., *, ?`, whitespace, digits).

    If any class-4 residue occurs, or if class-5 bytes exceed `amino_ambig_threshold` of all informative
    bytes (classes 1, 2, 3, and 5), the input is classified as [`Alphabet.AMINO`][baclib.seq.alphabet.Alphabet];
    otherwise `U` vs `T` counts select `Alphabet.RNA` or `Alphabet.DNA`.

    Attributes:
        max_bytes: Maximum prefix length in bytes inspected per call (`>= 1`). Defaults to `65536`.
        amino_ambig_threshold: Maximum fraction of shared IUPAC/amino-acid letters (`D, H, K, M, R, S, V, W, Y, B`)
            tolerated before classifying a sequence without class-4 residues as `AMINO`. Defaults to `0.20`.
        default: Fallback [`Alphabet`][baclib.seq.alphabet.Alphabet] returned for empty or all-wildcard
            (`N`/`X`/gap) inputs. Defaults to `Alphabet.DNA`.
        lut: Read-only 256-entry `uint8` byte-classification LUT built in `__post_init__`.

    Examples:
        Sniff IUPAC-ambiguous bacterial DNA, RNA, and short peptides:

        ```python
        from baclib.seq.alphabet import Alphabet, AlphabetSniffer

        sniffer = AlphabetSniffer.DEFAULT
        assert sniffer.sniff(b"ATGRYNNACGTACGT") is Alphabet.DNA
        assert sniffer.sniff(b"AUGCGAUUACCG") is Alphabet.RNA
        assert sniffer.sniff(b"MKKLLVAG") is Alphabet.AMINO
        assert sniffer(b"NNNNN") is Alphabet.DNA
        ```
    """

    max_bytes: int = 65536
    amino_ambig_threshold: float = 0.20
    default: Alphabet = Alphabet.DNA
    lut: Types.UInt8Array = field(init=False, repr=False)

    DEFAULT: ClassVar[AlphabetSniffer]

    def __post_init__(self) -> None:
        r"""Validate `max_bytes` and `amino_ambig_threshold` and populate the read-only 256-byte LUT.

        Raises:
            ValueError: If `max_bytes < 1` or `amino_ambig_threshold` lies outside `[0.0, 1.0]`.
        """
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
        r"""Infer `Alphabet.DNA`, `Alphabet.RNA`, or `Alphabet.AMINO` from raw bytes or a sequence container.

        Inspects at most `self.max_bytes` active bytes in $O(\min(N, \text{max\_bytes}))$ time. Accepts
        `Seqs`, `Seq`, NumPy arrays, or any Python `Buffer` (`bytes`, `bytearray`, `memoryview`).

        Args:
            data: Input sequence buffer, NumPy byte array, [`Seq`][baclib.seq.models.Seq], or
                [`Seqs`][baclib.seq.models.Seqs] container to classify.

        Returns:
            Inferred [`Alphabet`][baclib.seq.alphabet.Alphabet] singleton (`Alphabet.DNA`,
            `Alphabet.RNA`, or `Alphabet.AMINO`), or `self.default` if no informative bytes are present.
        """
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
        r"""Infer the biological alphabet of `data` by delegating to [`sniff`][baclib.seq.alphabet.AlphabetSniffer.sniff].

        Args:
            data: Input sequence buffer, NumPy array, or sequence container.

        Returns:
            Inferred [`Alphabet`][baclib.seq.alphabet.Alphabet] singleton.
        """
        return self.sniff(data)


AlphabetSniffer.DEFAULT = AlphabetSniffer()


# Physicochemical Residue Scales ---------------------------------------------------------------------------------------
class ResidueScale(Struct, eq=False):
    r"""Immutable physicochemical residue property scale with a pre-computed 256-entry `float64` LUT.

    Projects every valid ASCII byte in `alphabet` (case-insensitively, propagating chemical aliases
    such as `U -> C` and `O -> K` in `Alphabet.AMINO`) to a scalar `float64` property value in $O(1)$
    time via a 2 KiB L1-resident lookup table, while mapping wildcard bytes (`X`/`N`) and out-of-alphabet
    characters to `unknown_value`. Useful for sliding-window bacterial transmembrane-helix hydropathy,
    signal-peptide charge profiling, and structural property tracks across entire proteomes.

    Predefined class singletons (ordered by `Alphabet.AMINO.symbols`):
        - `ResidueScale.KYTE_DOOLITTLE`: Kyte-Doolittle hydropathy index (`[-4.5, +4.5]`).
        - `ResidueScale.CHARGE`: Net side-chain charge near physiological pH (`D`/`E` $= -1.0$,
          `K`/`R` $= +1.0$, `H` $= +0.25$).
        - `ResidueScale.AROMATICITY`: Binary aromatic side-chain indicator (`F`, `W`, `Y` $= 1.0$).
        - `ResidueScale.LENGTH`: Side-chain steric length in ångströms.
        - `ResidueScale.WIDTH`: Side-chain steric width in ångströms.

    Attributes:
        alphabet: Underlying biological [`Alphabet`][baclib.seq.alphabet.Alphabet].
        values: 1D `float64` array of length `len(alphabet)` ordered by `alphabet.symbols`.
        unknown_value: Value assigned to wildcard (`X`/`N`) and out-of-alphabet bytes. Defaults to `0.0`.
        lut: Read-only 256-entry `float64` ASCII lookup table built in `__post_init__`.

    References:
        - Kyte, J., & Doolittle, R. F. (1982). A simple method for displaying the hydropathic character
          of a protein. *Journal of Molecular Biology*, 157(1), 105–132.

    Examples:
        Evaluate mean hydropathy and net charge of hydrophobic vs. basic peptide motifs:

        ```python
        import numpy as np
        from baclib.seq.alphabet import ResidueScale

        tm_helix = np.frombuffer(b"AILVFFIILV", dtype=np.uint8)
        basic_tail = np.frombuffer(b"KKRRK", dtype=np.uint8)
        assert float(ResidueScale.KYTE_DOOLITTLE.map_bytes(tm_helix).mean()) > 3.0
        assert float(ResidueScale.CHARGE.map_bytes(basic_tail).sum()) == 5.0
        assert ResidueScale.AROMATICITY[b"W"] == 1.0
        ```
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
        r"""Validate `values` length and build the read-only 256-entry `float64` lookup table.

        Raises:
            ValueError: If `len(self.values) != len(self.alphabet.symbols)`.
        """
        syms = self.alphabet.symbols
        if len(self.values) != len(syms):
            raise ValueError(
                f"ResidueScale.values must be a 1D array of length {len(syms)} matching alphabet.symbols, got shape {self.values.shape}."
            )

        unk = float(self.unknown_value)
        object.__setattr__(self, "lut", self.alphabet.build_lut(self.values, default=unk, wildcard_value=unk))

    def __len__(self) -> int:
        r"""Return the number of primary symbols defined in this scale."""
        return len(self.values)

    def __getitem__(self, item: int | bytes) -> float:
        r"""Return the `float64` scale value for a single ASCII byte integer (`0..255`) or 1-byte `bytes` key.

        Args:
            item: Integer ASCII code in `[0, 255]` or a 1-byte `bytes` character (e.g., `b"W"`).

        Returns:
            Scalar `float` property value from `self.lut`.

        Raises:
            ValueError: If `item` is a `bytes` object whose length is not `1`.
            IndexError: If an integer `item` lies outside `[0, 255]`.
        """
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
        r"""Map an array of ASCII sequence bytes to `float64` property values via vectorized LUT indexing.

        Runs in $O(N)$ time with a single contiguous gather `self.lut[seq_bytes]`.

        Args:
            seq_bytes: 1D `uint8` array of ASCII sequence bytes.

        Returns:
            1D `float64` array of residue property values aligned element-wise with `seq_bytes`.
        """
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
    r"""Predefined NCBI genetic code table for parallel SIMD codon translation and ORF boundary scanning.

    Compiles a 64-codon translation mapping and start-codon set into two compact read-only lookup
    structures for branchless Rust SIMD kernels:

    - A $5 \times 5 \times 5 = 125$-entry `codon_map` indexed by $i_{125} = 25 b_0 + 5 b_1 + b_2$,
      where $b_j \in \{0, 1, 2, 3\}$ encodes `{A, C, G, T}` (with `U` aliased to `T`) and $b_j = 4$
      encodes any ambiguous/out-of-alphabet byte, directly producing `ord("X")` without extra branches.
    - Three 64-entry $(4 \times 4 \times 4)$ binary masks indexed by
      $i_{64} = (b_0 \ll 4) \mid (b_1 \ll 2) \mid b_2$ (`start_mask_64`, `primary_start_mask_64`,
      `stop_mask_64`) for deterministic 6-frame ORF boundary detection.

    In microbial genomics, bacterial, archaeal, and plastid genomes follow NCBI Translation Table 11
    (`GeneticCode.BACTERIAL`), where alternative initiator codons `GTG` and `TTG` (plus rarer
    `CTG`/`ATT`/`ATC`/`ATA`) encode N-terminal formylmethionine (`M`) at translation initiation even
    though they decode internally as `V`, `L`, or `I`. Mollicutes lineages (`Mycoplasma`, `Spiroplasma`)
    follow NCBI Translation Table 4 (`GeneticCode.MYCOPLASMA`), reassigning `TGA` from stop (`*`) to
    tryptophan (`W`).

    Predefined class singletons:
        - `GeneticCode.STANDARD`: NCBI Table 1 (universal nuclear code; primary start `ATG`).
        - `GeneticCode.MYCOPLASMA`: NCBI Table 4 (`TGA -> W`; primary starts `ATG`/`GTG`/`TTG`).
        - `GeneticCode.BACTERIAL`: NCBI Table 11 (bacterial, archaeal, and plant plastid code;
          primary starts `ATG`/`GTG`/`TTG`, extended starts `TTG`/`CTG`/`ATT`/`ATC`/`ATA`/`ATG`/`GTG`).

    Attributes:
        codons: `(64, 4)` `uint8` matrix where each row `[b0, b1, b2, aa]` maps an uppercase ASCII
            nucleotide triplet to its translated ASCII amino-acid byte (`*` for stop codons).
        starts: `(N, 3)` `uint8` matrix of all valid NCBI start-codon ASCII triplets for this table.
        table_id: NCBI translation table identifier (`1`, `4`, or `11`). Defaults to `11`.
        primary_starts: `(M, 3)` `uint8` matrix of primary initiator triplets used when alternative
            rare starts are disabled (defaults to `ATG`, `GTG`, `TTG`).
        codon_map: Read-only 125-entry `uint8` $(5 \times 5 \times 5)$ codon translation LUT.
        start_mask_64: Read-only 64-entry `uint8` binary mask (`1` for all triplets in `starts`).
        primary_start_mask_64: Read-only 64-entry `uint8` binary mask (`1` for `primary_starts`).
        stop_mask_64: Read-only 64-entry `uint8` binary mask (`1` for stop codons translating to `*`).

    References:
        - Elzanowski, A., & Ostell, J. The Genetic Codes. National Center for Biotechnology Information
          (NCBI Taxonomy).

    Examples:
        Resolve NCBI tables by integer ID, inspect start/stop codon masks, and translate a bacterial
        `TTG`-initiated coding sequence with N-terminal formylmethionine patching:

        ```python
        from baclib.seq.alphabet import Alphabet, GeneticCode
        from baclib.seq.models import Seqs

        bact = GeneticCode.from_table(11)
        myco = GeneticCode.from_table(4)
        start_mask, stop_mask = bact.codon_masks_64(Alphabet.DNA, primary_only=True)
        assert int(start_mask.sum()) == 3  # ATG, GTG, TTG
        assert int(stop_mask.sum()) == 3   # TAA, TAG, TGA

        _, myco_stops = myco.codon_masks_64(Alphabet.DNA)
        assert int(myco_stops.sum()) == 2  # TAA, TAG only (TGA encodes W)

        cds = Seqs.from_parts([b"recA_frag"], [b"TTGGCTGAATAA"])
        raw_prot = cds.translate(bact, to_stop=True)
        assert bytes(raw_prot[0].seq) == b"LAE"
        patched = bact.patch_initiator_met(cds, raw_prot)
        assert bytes(patched[0].seq) == b"MAE"
        ```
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
        r"""Return 64-entry `(4x4x4)` start and stop codon masks indexed under `alphabet.kmer_lut`.

        Returns pre-computed locked masks in $O(1)$ when `alphabet is Alphabet.DNA`, or remaps the
        start and stop triplets through `alphabet.kmer_lut` for custom 4-symbol nucleotide alphabets.

        Args:
            alphabet: 4-base nucleotide [`Alphabet`][baclib.seq.alphabet.Alphabet] defining dense base
                indices $0 \dots 3$. Defaults to `Alphabet.DNA`.
            primary_only: If `True`, return masks over `self.primary_starts` (`ATG`/`GTG`/`TTG` for
                Table 11 and Table 4; `ATG` for Table 1) instead of all NCBI `self.starts`.
                Defaults to `False`.

        Returns:
            Tuple `(start_mask_64, stop_mask_64)` of read-only 64-element `uint8` arrays containing
            `1` at valid start/stop codon indices and `0` elsewhere.
        """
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
        r"""Resolve an NCBI translation table ID (`1`, `4`, or `11`) to its canonical `GeneticCode` singleton.

        Args:
            table_id: Integer NCBI genetic code table identifier (`1` = standard, `4` = Mycoplasma/Spiroplasma,
                `11` = bacterial/archaeal/plant plastid).

        Returns:
            Canonical [`GeneticCode`][baclib.seq.alphabet.GeneticCode] singleton matching `table_id`.

        Raises:
            ValueError: If `table_id` is not one of `1`, `4`, or `11`.
        """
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
        r"""Translate a ragged batch of nucleotide sequences into amino-acid bytes in parallel via Rust SIMD.

        Processes 16 codons per SIMD iteration across Rayon worker threads in $O(\sum_i L_i / P)$ time.
        Each codon triplet `(b0, b1, b2)` is looked up in `self.codon_map[25 * c0 + 5 * c1 + c2]`,
        translating any codon containing an ambiguous base (`N`, IUPAC degenerate symbol) to `X`.

        Args:
            seqs: Flat concatenated `uint8` nucleotide byte buffer.
            offsets: 1D `int32` start offsets into `seqs` for each record.
            lengths: 1D `int32` nucleotide lengths for each record.
            frames: Optional 1D `int8` reading-frame offset (`0`, `1`, or `2`) per sequence.
                Defaults to `None` (frame `0` for all sequences).
            to_stop: If `True`, terminate each sequence's translation before the first stop codon (`*`).
                Defaults to `False`.

        Returns:
            Tuple `(prot_seqs, prot_offsets, prot_lengths)` forming the ragged `uint8` amino-acid
            output buffer aligned 1-to-1 with the input sequences.
        """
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
        r"""Rewrite N-terminal residues of 5'-complete alternative start codons (`GTG`, `TTG`, etc.) to `M`.

        In prokaryotes, alternative start codons listed in `self.starts` pair with initiator
        fMet-tRNA during translation initiation and produce N-terminal methionine (`M`) despite
        translating as `V`, `L`, or `I` internally. Sequences flagged as 5'-partial in `partial_5p`
        are left unmodified because their true start codon lies upstream of the contig boundary.

        Args:
            cds_seqs: [`Seqs`][baclib.seq.models.Seqs] batch of oriented coding nucleotide sequences.
            prots: 1-to-1 translated protein [`Seqs`][baclib.seq.models.Seqs] batch produced from `cds_seqs`.
            partial_5p: Optional 1D boolean array flagging sequences that are truncated at their 5' end
                and must not be patched. Defaults to `None` (all records treated as 5'-complete).

        Returns:
            Protein [`Seqs`][baclib.seq.models.Seqs] batch with qualifying N-terminal residues patched to
            `M` (returns `prots` unchanged if no records require patching).
        """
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
