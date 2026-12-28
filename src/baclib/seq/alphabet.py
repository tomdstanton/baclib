r"""ASCII biological alphabets, 256-byte lookup tables, physicochemical residue scales, and genetic codes.

Compiles biological alphabets, amino-acid property scales, and [NCBI genetic code tables](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
into compact, read-only 256-byte [lookup tables](https://en.wikipedia.org/wiki/Lookup_table) (LUTs)
for $O(1)$ [k-mer](https://en.wikipedia.org/wiki/K-mer) bit-packing, [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
reverse complementation, reduced-alphabet protein seeding, and 6-frame translation.

In bacterial, archaeal, and plastid genomes, coding sequences often initiate at alternative start
codons (GTG, TTG, and more rarely CTG, ATT, ATC, ATA) translated as N-terminal formylmethionine (M)
under NCBI Translation Table 11 (`GeneticCode.BACTERIAL`), while Mollicutes lineages reassign TGA
from a stop codon (*) to tryptophan (W) under Table 4 (`GeneticCode.MYCOPLASMA`).

Coordinate and LUT layout:
    - `Alphabet.kmer_lut`: 256-entry table mapping primary symbols (case-insensitively, plus aliases
      such as U to T in DNA) to dense codes $0 \dots K - 1$ and unknown/wildcard bytes (N, X, gaps)
      to sentinel $K$.
    - `Alphabet.complement_lut`: 256-entry ASCII complementation table preserving letter case for
      complementary nucleotide alphabets (DNA, RNA).
    - `GeneticCode.codon_map`: 125-entry ($5 \times 5 \times 5$) LUT indexed by $25 b_0 + 5 b_1 + b_2$,
      where $b_j \in \{0, 1, 2, 3\}$ encodes A, C, G, T and $b_j = 4$ encodes any ambiguous byte
      (mapping directly to X).
    - `GeneticCode.start_mask_64` and `GeneticCode.stop_mask_64`: 64-entry ($4 \times 4 \times 4$)
      binary masks indexed by $(b_0 \ll 4) \mid (b_1 \ll 2) \mid b_2$ for ORF boundary scanning.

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
    assert AlphabetSniffer.DEFAULT(b"ATGGCCCGTTAA") is Alphabet.DNA
    assert AlphabetSniffer.DEFAULT(b"AUGGCCCGUUAA") is Alphabet.RNA
    assert AlphabetSniffer.DEFAULT(b"MKQLEDKVEELLSKNYHLENEVARLKKLV") is Alphabet.AMINO

    # Table 11 treats TGA as stop (*), whereas Table 4 translates TGA as tryptophan (W)
    cds = Seqs.from_parts([b"orf_1"], [b"GTGTGAGCTTAA"])
    p11 = cds.translate(GeneticCode.BACTERIAL)
    p4 = cds.translate(GeneticCode.MYCOPLASMA)
    assert bytes(p11[0].seq) == b"V*A*"
    assert bytes(p4[0].seq) == b"VWA*"
    assert bytes(GeneticCode.BACTERIAL.patch_initiator_met(cds, p11)[0].seq) == b"M*A*"

    # Physicochemical projection via float64 LUT
    hydro = ResidueScale.KYTE_DOOLITTLE(b"AILV")
    assert float(hydro.mean()) > 3.0
    ```
"""

from collections.abc import Buffer, Callable, Mapping
from dataclasses import field
from typing import Any, ClassVar

import numpy as np

from baclib._native.loader import Native
from baclib.arrow import Arrow
from baclib.struct import Struct
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
class Alphabet(Struct, eq=False):
    r"""Immutable ASCII biological alphabet with pre-computed 256-byte [lookup tables](https://en.wikipedia.org/wiki/Lookup_table).

    Compiles a primary symbol set of size $K$, optional Watson-Crick complements, and symbol aliases
    into read-only 256-entry lookup tables (`kmer_lut`, `complement_lut`, `comp_kmer_lut`). Each
    primary symbol requires $\lceil \log_2 K \rceil$ bits (`bits_per_char`), allowing up to
    $\lfloor 64 / \lceil \log_2 K \rceil \rfloor$ symbols to be bit-packed into a 64-bit word
    (for example, 32 bases at 2 bits per base for DNA/RNA, or 12 residues at 5 bits per residue for
    canonical amino acids).

    Attributes:
        symbols: Uppercase primary ASCII symbol bytes of length $K$.
        complement: Watson-Crick complement bytes aligned with `symbols` (empty for
            non-complementary alphabets such as proteins).
        aliases: 2D array of (source, target) ASCII byte alias pairs mapped to the same dense index
            and complement as the target symbol.
        default_k: Recommended default $k$-mer length for sketching and indexing (inferred from
            `bits_per_char` when 0).
        bits_per_char: Minimum bit-width $\lceil \log_2 K \rceil$ needed to encode one primary symbol.
        kmer_lut: Read-only 256-entry LUT mapping ASCII bytes (case-insensitively, including aliases)
            to dense codes $0 \dots K - 1$, and all other bytes to sentinel $K$.
        complement_lut: Read-only 256-entry ASCII complementation table preserving letter case (maps
            unknowns to N/n), or empty if `complement` is empty.
        comp_kmer_lut: Read-only 256-entry LUT equal to `kmer_lut[complement_lut]`, fusing
            complementation and dense encoding into a single $O(1)$ lookup.
        DNA: Canonical 4-base DNA alphabet (A, C, G, T with U aliased to T).
        RNA: Canonical 4-base RNA alphabet (A, C, G, U with T aliased to U).
        AMINO: Canonical 20-residue amino-acid alphabet with standard ambiguity/non-standard aliases.
        DAYHOFF: 6-group Dayhoff physicochemical amino-acid reduction for distant protein seeding.
        MURPHY: 10-group Murphy amino-acid reduction for sensitive homology search.
        MMSEQS: 12-group [MMseqs2](https://github.com/soedinglab/MMseqs2) linclust reduction for
            fast protein clustering.
        AMINO_BACKGROUND: Normalized 20-element HMMER3 Swiss-Prot 50.8 `p7_bg` amino-acid
            background frequencies aligned to `Alphabet.AMINO.symbols`.

    References:
        - Dayhoff, M. O., Schwartz, R. M., & Orcutt, B. C. (1978). A model of evolutionary change in
          proteins. *Atlas of Protein Sequence and Structure*, 5(3), 345-352.
        - Murphy, L. R., Wallqvist, A., & Levy, R. M. (2000). Simplified amino acid alphabets for
          protein fold recognition and implications for folding. *Protein Engineering*, 13(3), 149-152.
        - Eddy, S. R. (2011). Accelerated Profile HMM Searches. *PLoS Computational Biology*,
          7(10), e1002195.
        - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence searching for
          the analysis of massive data sets. *Nature Biotechnology*, 35(11), 1026-1028.

    Examples:
        Verify bit-width, dense encoding, and reduced-alphabet clustering across `Alphabet.DNA` and `Alphabet.MURPHY`:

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
        # HMMER3 Swiss-Prot 50.8 p7_bg frequencies aligned to Alphabet.AMINO.symbols (ACDEFGHIKLMNPQRSTVWY)
        bg = np.array(
            [
                0.0787945,
                0.0151600,
                0.0535222,
                0.0668298,
                0.0397062,
                0.0695071,
                0.0229198,
                0.0590092,
                0.0594422,
                0.0963728,
                0.0237718,
                0.0414386,
                0.0482904,
                0.0395639,
                0.0540978,
                0.0683364,
                0.0540687,
                0.0673417,
                0.0114135,
                0.0304133,
            ],
            dtype=np.float64,
        )
        bg /= float(bg.sum())
        return Types.locked(bg)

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
        r"""Build a read-only 256-entry case-insensitive, alias-aware ASCII [lookup table](https://en.wikipedia.org/wiki/Lookup_table).

        Maps every primary symbol in `self.symbols` (both uppercase and lowercase) and every alias
        pair in `self.aliases` to the matching entry in `symbol_values` in $O(K + |\text{aliases}|)$
        time, filling all remaining positions with `default`.

        Args:
            symbol_values: Array of length `len(self)` aligned with `self.symbols`.
            default: Scalar fill value assigned to out-of-alphabet ASCII bytes.
            wildcard_value: Optional override assigned to uppercase and lowercase `self.wildcard_byte`
                (N/n for complementary alphabets, X/x otherwise); when `None`, keeps `default`.

        Returns:
            Read-only 256-element [NumPy](https://numpy.org/) array with the same dtype as `symbol_values`.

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
        r"""Validate `symbols` and `complement`, and populate read-only lookup tables and bit-depth metadata.

        Raises:
            ValueError: If `len(symbols)` is outside [2, 255], `symbols` contains duplicate bytes,
                or `complement` is non-empty and its length differs from `len(symbols)`.
        """
        n_syms = len(self.symbols)
        if not (2 <= n_syms <= 255):
            raise ValueError(f"Alphabet.symbols length must be in [2, 255], got {n_syms}.")
        if len(np.unique(self.symbols)) != n_syms:
            raise ValueError("Alphabet.symbols must contain unique bytes.")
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
            item: Integer ASCII byte code in [0, 255].

        Returns:
            `True` if `item` maps to a primary symbol index below `len(self)`, otherwise `False`.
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
    r"""256-byte [lookup table](https://en.wikipedia.org/wiki/Lookup_table) classifier inferring `Alphabet.DNA`, `Alphabet.RNA`, or `Alphabet.AMINO`.

    Distinguishes nucleotide contigs (including [IUPAC nucleotide codes](https://en.wikipedia.org/wiki/Nucleic_acid_notation)
    such as R, Y, S, W, K, M, B, D, H, V, and N) from protein sequences in $O(\min(N, \text{max\_bytes}))$
    time without string decoding. Each sampled byte is classified via a 256-entry LUT into 6 disjoint
    classes and counted with `np.bincount`:

    - 1: shared core bases (A, C, G),
    - 2: T (DNA primary base; ~5.5% threonine in proteins),
    - 3: U (RNA primary base; rare selenocysteine in proteins),
    - 4: strict protein-only residues (E, F, I, L, P, Q, Z, J, O, disjoint from all 15 IUPAC nucleotide codes),
    - 5: IUPAC degenerate nucleotide codes overlapping canonical amino acids (D, H, K, M, R, S, V, W, Y, B),
    - 0: neutral/ignored bytes (N, X, -, ., *, ?, whitespace, digits).

    If any class-4 residue occurs, or if class-5 bytes exceed `amino_ambig_threshold` of all informative
    bytes (classes 1, 2, 3, and 5), the input is classified as `Alphabet.AMINO`; otherwise U vs T counts
    select `Alphabet.RNA` or `Alphabet.DNA`.

    Attributes:
        max_bytes: Maximum prefix length in bytes inspected per call (>= 1).
        amino_ambig_threshold: Maximum fraction of shared IUPAC/amino-acid letters tolerated before
            classifying a sequence without class-4 residues as `Alphabet.AMINO`.
        default: Fallback [`Alphabet`][baclib.seq.alphabet.Alphabet] returned for empty or
            all-wildcard (N, X, gap) inputs.
        lut: Read-only 256-entry byte-classification LUT built in `__post_init__`.
        DEFAULT: Pre-configured default `AlphabetSniffer` singleton.

    Examples:
        Sniff IUPAC-ambiguous bacterial DNA, RNA, and short peptides:

        ```python
        from baclib.seq.alphabet import Alphabet, AlphabetSniffer

        sniffer = AlphabetSniffer.DEFAULT
        assert sniffer(b"ATGRYNNACGTACGT") is Alphabet.DNA
        assert sniffer(b"AUGCGAUUACCG") is Alphabet.RNA
        assert sniffer(b"MKKLLVAG") is Alphabet.AMINO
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
            ValueError: If `max_bytes < 1` or `amino_ambig_threshold` lies outside [0.0, 1.0].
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

    def __call__(self, data: Buffer | Types.UInt8Array | Any) -> Alphabet:
        r"""Infer `Alphabet.DNA`, `Alphabet.RNA`, or `Alphabet.AMINO` from raw bytes or a sequence container.

        Inspects at most `self.max_bytes` active bytes in $O(\min(N, \text{max\_bytes}))$ time. Accepts
        `Seqs`, `Seq`, [NumPy](https://numpy.org/) arrays, or any Python `Buffer` (`bytes`, `bytearray`,
        `memoryview`).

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


AlphabetSniffer.DEFAULT = AlphabetSniffer()


# Physicochemical Residue Scales ---------------------------------------------------------------------------------------
class ResidueScale(Struct, eq=False):
    r"""Immutable physicochemical residue property scale with a pre-computed 256-entry [lookup table](https://en.wikipedia.org/wiki/Lookup_table).

    Projects every valid ASCII byte in `alphabet` (case-insensitively, propagating aliases such as
    U to C and O to K in `Alphabet.AMINO`) to a scalar 64-bit float property value in $O(1)$ time,
    while mapping wildcard bytes (X, N) and out-of-alphabet characters to `unknown_value`.

    Attributes:
        alphabet: Underlying biological [`Alphabet`][baclib.seq.alphabet.Alphabet].
        values: 1D property array of length `len(alphabet)` ordered by `alphabet.symbols`.
        unknown_value: Value assigned to wildcard (X, N) and out-of-alphabet bytes.
        lut: Read-only 256-entry ASCII lookup table built in `__post_init__`.
        KYTE_DOOLITTLE: Kyte-Doolittle hydropathy index (range -4.5 to +4.5).
        CHARGE: Net side-chain charge near physiological pH (D/E = -1.0, K/R = +1.0, H = +0.25).
        AROMATICITY: Binary aromatic side-chain indicator (F, W, Y = 1.0).
        LENGTH: Side-chain steric length in angstroms.
        WIDTH: Side-chain steric width in angstroms.

    References:
        - Kyte, J., & Doolittle, R. F. (1982). A simple method for displaying the hydropathic character
          of a protein. *Journal of Molecular Biology*, 157(1), 105-132.

    Examples:
        Evaluate mean hydropathy and net charge of hydrophobic vs. basic peptide motifs:

        ```python
        import numpy as np
        from baclib.seq.alphabet import ResidueScale

        tm_helix = b"AILVFFIILV"
        basic_tail = b"KKRRK"
        assert float(ResidueScale.KYTE_DOOLITTLE(tm_helix).mean()) > 3.0
        assert float(ResidueScale.CHARGE(basic_tail).sum()) == 5.0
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
        r"""Validate `values` length and build the read-only 256-entry lookup table.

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
        r"""Return the scale value for a single ASCII byte integer (0..255) or 1-byte `bytes` key.

        Args:
            item: Integer ASCII code in [0, 255] or a 1-byte `bytes` character (such as `b"W"`).

        Returns:
            Scalar property value from `self.lut`.

        Raises:
            ValueError: If `item` is a `bytes` object whose length is not 1.
            IndexError: If an integer `item` lies outside [0, 255].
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

    def __call__(self, seq_bytes: Buffer | Types.UInt8Array | Any) -> Types.Float64Array:
        r"""Map ASCII sequence bytes (or a `Seq` cursor / `Buffer`) to property values via LUT indexing.

        Runs in $O(N)$ time with a single contiguous gather `self.lut[u8]`.

        Args:
            seq_bytes: [NumPy](https://numpy.org/) byte array, Python `Buffer` (`bytes`, `bytearray`,
                `memoryview`), or sequence cursor exposing `.seq`.

        Returns:
            1D array of residue property values aligned element-wise with `seq_bytes`.
        """
        seq_attr: Any = getattr(seq_bytes, "seq", None)
        if seq_attr is not None:
            u8 = np.asarray(seq_attr, dtype=np.uint8)
        elif isinstance(seq_bytes, np.ndarray):
            u8 = seq_bytes if seq_bytes.dtype == np.uint8 else seq_bytes.view(np.uint8)
        else:
            u8 = np.frombuffer(memoryview(seq_bytes).cast("B"), dtype=np.uint8)
        return self.lut[u8]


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
    r"""Predefined [NCBI genetic code table](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/) for parallel [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) codon translation and [ORF](https://en.wikipedia.org/wiki/Open_reading_frame) boundary scanning.

    Compiles a 64-codon translation mapping and start-codon set into two compact read-only lookup
    structures for [Rust](https://www.rust-lang.org/) SIMD kernels:

    - A 125-entry ($5 \times 5 \times 5$) `codon_map` indexed by $25 b_0 + 5 b_1 + b_2$, where
      $b_j \in \{0, 1, 2, 3\}$ encodes A, C, G, T (with U aliased to T) and $b_j = 4$ encodes any
      ambiguous or out-of-alphabet byte, mapping directly to `ord("X")`.
    - Three 64-entry ($4 \times 4 \times 4$) binary masks (`start_mask_64`, `primary_start_mask_64`,
      `stop_mask_64`) indexed by $(b_0 \ll 4) \mid (b_1 \ll 2) \mid b_2$ for 6-frame ORF boundary
      detection.

    Attributes:
        codons: 64 x 4 matrix where each row maps an uppercase ASCII nucleotide triplet to its
            translated ASCII amino-acid byte (* for stop codons).
        starts: Matrix of valid NCBI start-codon ASCII triplets for this table.
        table_id: [NCBI translation table identifier](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/).
        primary_starts: Matrix of primary initiator triplets used when alternative rare starts are
            disabled.
        codon_map: Read-only 125-entry codon translation LUT.
        start_mask_64: Read-only 64-entry binary mask (1 for all triplets in `starts`).
        primary_start_mask_64: Read-only 64-entry binary mask (1 for `primary_starts`).
        stop_mask_64: Read-only 64-entry binary mask (1 for stop codons translating to *).
        STANDARD: NCBI Table 1 (universal nuclear code).
        MYCOPLASMA: NCBI Table 4 (Mollicutes code reassigning TGA to W).
        BACTERIAL: NCBI Table 11 (bacterial, archaeal, and plant plastid code).

    References:
        - Elzanowski, A., & Ostell, J. The Genetic Codes. National Center for Biotechnology Information
          (NCBI Taxonomy).

    Examples:
        Resolve NCBI tables by integer ID, inspect start/stop codon masks, and translate a bacterial
        TTG-initiated coding sequence with N-terminal formylmethionine patching:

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

    STOP_BYTE: ClassVar[np.uint8] = np.uint8(ord("*"))
    DEFAULT_START_CODONS: ClassVar[Types.UInt8Array[int, int]] = Types.locked(
        np.frombuffer(b"ATGGTGTTG", dtype=np.uint8).reshape(-1, 3)
    )
    STANDARD_CODONS: ClassVar[Types.UInt8Array[int, int]] = Types.locked(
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
        r"""Compute 64-entry (4 x 4 x 4) LUT indices for N x 3 ASCII codon triplets (-1 if out of alphabet)."""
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
        r"""Return 64-entry (4 x 4 x 4) start and stop codon masks indexed under `alphabet.kmer_lut`.

        Returns pre-computed locked masks in $O(1)$ when `alphabet is Alphabet.DNA`, or remaps the
        start and stop triplets through `alphabet.kmer_lut` for custom 4-symbol nucleotide alphabets.

        Args:
            alphabet: 4-base nucleotide [`Alphabet`][baclib.seq.alphabet.Alphabet] defining dense base
                indices 0 to 3.
            primary_only: If `True`, return masks over `self.primary_starts` instead of all
                `self.starts`.

        Returns:
            Tuple `(start_mask_64, stop_mask_64)` of read-only 64-element binary arrays containing
            1 at valid start/stop codon indices and 0 elsewhere.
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
        return Types.locked(start_mask), Types.locked(stop_mask)

    @classmethod
    def from_table(cls, table_id: int) -> GeneticCode:
        r"""Resolve an [NCBI translation table ID](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/) to its canonical `GeneticCode` singleton.

        Args:
            table_id: [NCBI genetic code table identifier](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/).

        Returns:
            Canonical [`GeneticCode`][baclib.seq.alphabet.GeneticCode] singleton matching `table_id`.

        Raises:
            ValueError: If `table_id` is not a supported NCBI translation table.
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

    @classmethod
    def resolve(cls, code_or_table: GeneticCode | int) -> GeneticCode:
        r"""Normalize a [`GeneticCode`][baclib.seq.alphabet.GeneticCode] or NCBI table ID to a `GeneticCode`."""
        return code_or_table if isinstance(code_or_table, GeneticCode) else cls.from_table(int(code_or_table))

    def same_as(self, other: GeneticCode) -> bool:
        r"""Return `True` if `other` has identical codon translation and start-codon tables."""
        return self is other or (
            np.array_equal(self.codons, other.codons) and np.array_equal(self.starts, other.starts)
        )

    def pack_arrow_columns(self, n_rows: int, prefix: str = "") -> dict[str, Any]:
        r"""Pack this genetic code's tables as wrapped shared Arrow columns for `Orfs` and `CodonDeltas`."""
        return {
            f"{prefix}_code_codons": Arrow.wrap_shared_column(n_rows, self.codons),
            f"{prefix}_code_starts": Arrow.wrap_shared_column(n_rows, self.starts),
            f"{prefix}_code_table_id": Arrow.wrap_shared_column(n_rows, np.array([self.table_id], dtype=np.int32)),
        }

    @classmethod
    def unpack_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> GeneticCode | None:
        r"""Unpack a `GeneticCode` from wrapped shared Arrow columns (returning `None` if absent or empty)."""
        tid_k, cod_k, st_k = f"{prefix}_code_table_id", f"{prefix}_code_codons", f"{prefix}_code_starts"
        if tid_k not in cols:
            return None
        raw_tid = cols[tid_k]
        tid_arr = Arrow.coerce_column(
            raw_tid.values if isinstance(raw_tid, Arrow.Column) and not raw_tid.binary else raw_tid,
            np.dtype(np.int32),
        )
        if len(tid_arr) == 0:
            return None
        tid = int(tid_arr[0])
        cod_arr = (
            Arrow.coerce_column(
                cols[cod_k].values if isinstance(cols[cod_k], Arrow.Column) and not cols[cod_k].binary else cols[cod_k],
                np.dtype(np.uint8),
            )
            if cod_k in cols
            else None
        )
        st_arr = (
            Arrow.coerce_column(
                cols[st_k].values if isinstance(cols[st_k], Arrow.Column) and not cols[st_k].binary else cols[st_k],
                np.dtype(np.uint8),
            )
            if st_k in cols
            else None
        )
        if tid in (1, 4, 11):
            canon = cls.from_table(tid)
            if cod_arr is None or (
                np.array_equal(cod_arr, canon.codons) and (st_arr is None or np.array_equal(st_arr, canon.starts))
            ):
                return canon
        if cod_arr is not None and len(cod_arr) > 0:
            starts = st_arr if (st_arr is not None and len(st_arr) > 0) else cls.DEFAULT_START_CODONS
            return cls(codons=cod_arr, starts=starts, table_id=tid)
        return None

    @staticmethod
    def parse_transl_tables(feats: Any, default_table: int = 11) -> Types.Int32Array:
        r"""Parse per-feature `b"transl_table"` qualifiers (supporting NCBI tables 1, 4, 11; fallback `default_table`)."""
        n = len(feats)
        tbl_ids = np.full(n, int(default_table), dtype=np.int32)
        if n == 0 or len(feats.qualifiers) == 0:
            return tbl_ids
        tt_q = feats.first_qualifier_indices((b"transl_table",))
        tt_locs = np.flatnonzero(tt_q >= 0)
        if len(tt_locs) > 0:
            parsed = feats.qualifiers.parse_uint(tt_q[tt_locs])
            ok = (parsed == 1) | (parsed == 4) | (parsed == 11)
            tbl_ids[tt_locs[ok]] = parsed[ok]
        return tbl_ids

    def infer_partial_5p(
        self,
        nt_seqs: Any,
        is_partial: Types.BoolArray,
        starts: Types.Int32Array,
        ends: Types.Int32Array,
        strands: Types.Int8Array,
        *,
        contig_lengths: Types.Int32Array | None = None,
        feats: Any = None,
        feat_indices: Types.Int32Array | None = None,
    ) -> Types.BoolArray:
        r"""Infer 5'-partial CDS flags from Prodigal `b"partial"` qualifiers, terminal stop/start codons, and coordinates."""
        if not bool(np.any(is_partial)):
            return is_partial
        part_5p = is_partial.copy()
        p_idx = np.flatnonzero(is_partial)
        resolved = np.zeros(len(p_idx), dtype=np.bool_)
        if feats is not None and len(quals := feats.qualifiers) > 0:
            sel = p_idx if feat_indices is None else feat_indices[p_idx]
            pq = feats.first_qualifier_indices((b"partial",))[sel]
            has_2 = (pq >= 0) & (quals.lengths[np.maximum(pq, 0)] == 2)
            if bool(np.any(has_2)):
                pos2 = np.flatnonzero(has_2)
                off2 = quals.offsets[pq[pos2]]
                c0, c1 = quals.values[off2], quals.values[off2 + 1]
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
        lens, offs = nt_seqs.lengths[rem_idx], nt_seqs.offsets[rem_idx]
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
                has_stop[f_pos[ok3]] = self.stop_mask_64[(b0[ok3] << 4) | (b1[ok3] << 2) | b2[ok3]] != 0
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
                has_start[s_pos[ok_s]] = self.start_mask_64[(sb0[ok_s] << 4) | (sb1[ok_s] << 2) | sb2[ok_s]] != 0
        fwd_3p = (strands[rem_idx] >= 0) & (starts[rem_idx] > 0)
        rev_ok = (ends[rem_idx] < contig_lengths[rem_idx]) if contig_lengths is not None else True
        rev_3p = (strands[rem_idx] < 0) & rev_ok & has_start
        part_5p[rem_idx[(~has_stop) & (fwd_3p | rev_3p)]] = False
        return part_5p

    def translate_readthrough(self, nt_seqs: Any) -> Any:
        r"""Translate pseudogene/frameshifted nucleotide sequences with internal stops masked as `X` and terminal stop stripped."""
        full_aa = nt_seqs.translate(self, to_stop=False)
        if len(full_aa) == 0 or len(full_aa.seqs) == 0:
            return full_aa
        stop_b = np.uint8(self.STOP_BYTE)
        buf, offs, lens = full_aa.seqs.copy(), full_aa.offsets, full_aa.lengths
        non_empty = lens > 0
        last_pos = offs[non_empty] + lens[non_empty] - 1
        term_stops = last_pos[buf[last_pos] == stop_b]
        buf[buf == stop_b] = np.uint8(ord("X"))
        if len(term_stops) == 0:
            return type(full_aa)(ids=full_aa.ids, seqs=buf, offsets=offs, lengths=lens)
        keep = np.ones(len(buf), dtype=np.bool_)
        keep[term_stops] = False
        new_buf, new_offs, new_lens = Native.ragged_compress(buf, offs, lens, keep, compact_mask=False)
        return type(full_aa)(ids=full_aa.ids, seqs=new_buf, offsets=new_offs, lengths=new_lens)

    @classmethod
    def translate_by_tables(
        cls,
        nt_seqs: Any,
        table_ids: Types.Int32Array | Types.UInt8Array | None = None,
        *,
        code: GeneticCode | None = None,
        fallback: GeneticCode | None = None,
        to_stop: bool = True,
        init_met: bool = True,
        partial_5p: Types.BoolArray | Callable[[GeneticCode], Types.BoolArray] | None = None,
        readthrough_mask: Types.BoolArray | None = None,
    ) -> Any:
        r"""Translate coding `nt_seqs` grouped by per-record `table_ids` with optional initiator-Met patching and readthrough."""
        if len(nt_seqs) == 0:
            return type(nt_seqs).empty()
        fb_code = cls.BACTERIAL if fallback is None else fallback

        def resolve_p5p(tc: GeneticCode) -> Types.BoolArray | None:
            if not init_met or partial_5p is None:
                return None
            if isinstance(partial_5p, np.ndarray):
                return partial_5p
            return partial_5p(tc)

        def finish(sub_nt: Any, tc: GeneticCode, p5p_sub: Types.BoolArray | None, readthrough: bool) -> Any:
            sub_aa = tc.translate_readthrough(sub_nt) if readthrough else sub_nt.translate(tc, to_stop=to_stop)
            return tc.patch_initiator_met(sub_nt, sub_aa, p5p_sub) if init_met else sub_aa

        has_rt = readthrough_mask is not None and bool(np.any(readthrough_mask))
        uniq = np.unique(table_ids) if (code is None and table_ids is not None) else None
        if uniq is None or len(uniq) <= 1:
            if code is not None:
                eff = code
            elif uniq is not None and len(uniq) == 1 and int(uniq[0]) in (1, 4, 11):
                eff = cls.from_table(int(uniq[0]))
            else:
                eff = fb_code
            p5p = resolve_p5p(eff)
            if not has_rt:
                return finish(nt_seqs, eff, p5p, False)
            assert readthrough_mask is not None
            if bool(np.all(readthrough_mask)):
                return finish(nt_seqs, eff, p5p, True)
            rep_idx = np.flatnonzero(readthrough_mask).astype(np.int32)
            cln_idx = np.flatnonzero(~readthrough_mask).astype(np.int32)
            blocks = [
                (rep_idx, finish(nt_seqs[rep_idx], eff, None if p5p is None else p5p[rep_idx], True)),
                (cln_idx, finish(nt_seqs[cln_idx], eff, None if p5p is None else p5p[cln_idx], False)),
            ]
        else:
            assert table_ids is not None
            blocks = []
            for tbl_val in uniq:
                tbl = int(tbl_val)
                t_code = cls.from_table(tbl) if tbl in (1, 4, 11) else fb_code
                t_mask = table_ids == tbl_val
                p5p_all = resolve_p5p(t_code)
                if has_rt:
                    assert readthrough_mask is not None
                    if len(rep_idx := np.flatnonzero(t_mask & readthrough_mask).astype(np.int32)) > 0:
                        blocks.append(
                            (
                                rep_idx,
                                finish(nt_seqs[rep_idx], t_code, None if p5p_all is None else p5p_all[rep_idx], True),
                            )
                        )
                    if len(cln_idx := np.flatnonzero(t_mask & ~readthrough_mask).astype(np.int32)) > 0:
                        blocks.append(
                            (
                                cln_idx,
                                finish(nt_seqs[cln_idx], t_code, None if p5p_all is None else p5p_all[cln_idx], False),
                            )
                        )
                else:
                    idx = np.flatnonzero(t_mask).astype(np.int32)
                    blocks.append((idx, finish(nt_seqs[idx], t_code, None if p5p_all is None else p5p_all[idx], False)))

        order = np.concatenate([b[0] for b in blocks])
        merged = type(nt_seqs).concat([b[1] for b in blocks])[np.argsort(order).astype(np.int32)]
        return type(nt_seqs)(ids=nt_seqs.ids, seqs=merged.seqs, offsets=merged.offsets, lengths=merged.lengths)

    def patch_initiator_met(
        self,
        cds_seqs: Any,
        prots: Any,
        partial_5p: Types.BoolArray | None = None,
    ) -> Any:
        r"""Rewrite N-terminal residues of 5'-complete alternative start codons (GTG, TTG, etc.) to M.

        In prokaryotes, alternative start codons listed in `self.starts` pair with initiator
        fMet-tRNA during translation initiation and produce N-terminal methionine (M) despite
        translating as V, L, or I internally. Sequences flagged as 5'-partial in `partial_5p`
        are left unmodified because their true start codon lies upstream of the contig boundary.

        Args:
            cds_seqs: [`Seqs`][baclib.seq.models.Seqs] batch of oriented coding nucleotide sequences.
            prots: 1-to-1 translated protein [`Seqs`][baclib.seq.models.Seqs] batch produced from `cds_seqs`.
            partial_5p: Optional boolean array flagging sequences truncated at their 5' end that
                must not be patched (when `None`, all records are treated as 5'-complete).

        Returns:
            Protein [`Seqs`][baclib.seq.models.Seqs] batch with qualifying N-terminal residues patched to
            M (returns `prots` unchanged if no records require patching).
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
