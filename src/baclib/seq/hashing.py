r"""Recursive split-rotation (`srol`) rolling hashers for nucleotide and protein sequences.

Fixed bit-packing inside a 64-bit machine word limits 2-bit DNA $k$-mers to $k \le 32$ and 5-bit
amino-acid $k$-mers to $k \le 12$. This module provides stateless, table-driven rolling hashers
([`NtHash2`][baclib.seq.hashing.NtHash2] and [`AAHash`][baclib.seq.hashing.AAHash]) that lift that
limit by evaluating 64-bit cyclic hashes in $O(1)$ amortized bitwise operations per sliding base
via an L1-resident 256-entry seed lookup table (`seed_lut`).

In microbial genomics, draft bacterial assemblies consist of unoriented contigs and circular
chromosomes/plasmids whose genes appear on either strand. Canonical rolling hashing maps any
$k$-mer $w$ and its reverse complement $\bar{w}$ to the exact same 64-bit digest, enabling
strand-agnostic MinHash/FracMinHash sketching, Bloom-filter containment queries, and minimizer
indexing across thousands of assemblies. For protein homology search across divergent bacterial
genera, multi-level [`AAHash`][baclib.seq.hashing.AAHash] merges evolutionarily conservative
amino-acid substitutions into shared seed equivalence classes before hashing.

Mathematical foundation:
    - **Coprime split-rotation** $\operatorname{srol}_1(x)$ splits a 64-bit word into a 33-bit
      low lane and a 31-bit high lane and rotates each left by 1 bit independently, yielding period
      $\operatorname{lcm}(33, 31) = 1023$ without 64-base rotational collisions.
    - **Forward rolling recurrence** over $k$-mer $S[j \dots j + k - 1]$ with byte seeds $s(\cdot)$:

      $$
      h_{\mathrm{fwd}}(j) = \operatorname{srol}_1\!\bigl(h_{\mathrm{fwd}}(j - 1)\bigr) \oplus \operatorname{srol}_k\!\bigl(s(S_{j-1})\bigr) \oplus s(S_{j+k-1})
      $$

    - **Canonical nucleotide hash** (Kazemi et al., 2022) combines forward and reverse-complement
      rolling hashes via 64-bit modular addition:

      $$
      h_{\mathrm{can}}(w) = \bigl(h_{\mathrm{fwd}}(w) + h_{\mathrm{rev}}(w)\bigr) \bmod 2^{64}
      $$

      unlike XOR, modular addition avoids self-cancellation on palindromic restriction-modification
      recognition sites while remaining strictly invariant to reverse complementation; strand
      orientation is determined by comparing $h_{\mathrm{fwd}}$ against $h_{\mathrm{rev}}$ (whereas
      fixed bit-packed integer hashers canonicalize via $h_{\mathrm{can}}(w) = \min(h(w), h(\bar{w}))$).
    - Wildcard or out-of-alphabet bytes (`N`, `X`, gaps) map to seed `0`, allowing a single-branch
      zero test in the Rust inner loop to skip ambiguous $k$-mers cleanly.

Examples:
    Validate rolling hash parameters for long bacterial $k$-mers ($k = 51 > 32$) and inspect
    canonical nucleotide and multi-level amino-acid seed tables:

    ```python
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.hashing import AAHash, NtHash2, SeqHasherBase

    # NtHash2 supports k > 32 without 64-bit bit-packing overflow
    k, canonical, seq_hasher, _ = SeqHasherBase.validate_kmer_params(
        Alphabet.DNA, NtHash2.DNA, k=51, canonical=True
    )
    assert k == 51 and canonical and seq_hasher is NtHash2.DNA

    # Complement seed table aligns Watson-Crick pairs and masks wildcards to 0
    assert NtHash2.DNA.comp_seed_lut[ord("A")] == NtHash2.DNA.seed_lut[ord("T")]
    assert NtHash2.DNA.seed_lut[ord("N")] == 0

    # AAHash Level 2 collapses conservative BLOSUM62 substitutions (e.g. I/L/V) to shared seeds
    assert AAHash.LEVEL1.seed_lut[ord("I")] != AAHash.LEVEL1.seed_lut[ord("L")]
    assert AAHash.LEVEL2.seed_lut[ord("I")] == AAHash.LEVEL2.seed_lut[ord("L")]
    ```
"""

from abc import ABC, abstractmethod
from dataclasses import field
from typing import ClassVar

import numpy as np

from baclib._native.hash import NativeHash
from baclib.hashing import HasherBase, RollingHasherBase, SplitMix64
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
class SeqHasherBase(RollingHasherBase, ABC, eq=False):
    r"""Abstract base class for stateless, table-driven recursive sequence rolling hashers.

    Compiles a subclass's per-symbol 64-bit seeds into read-only 256-entry lookup tables (`seed_lut`
    and, for complement-capable alphabets, `comp_seed_lut`) via `target_alphabet.build_lut`. Lowercase
    letters and alphabet aliases (such as `U -> T` in `Alphabet.DNA`) automatically inherit their
    canonical symbol's seed, while wildcards (`N`, `X`) and non-alphabet bytes map to `0` so Rust
    rolling-window loops detect invalid symbols with a single zero check in $O(1)$ time.

    Attributes:
        seed_lut: Read-only 256-entry `uint64` forward seed lookup table (`0` for invalid/wildcard bytes).
        comp_seed_lut: Read-only 256-entry `uint64` Watson-Crick complement seed lookup table when
            `target_alphabet.supports_canonical` is `True`, or empty `uint64` array otherwise.
    """

    seed_lut: Types.UInt64Array = field(init=False, repr=False)
    comp_seed_lut: Types.UInt64Array = field(init=False, repr=False)

    @property
    @abstractmethod
    def target_alphabet(self) -> Alphabet:
        r"""Underlying biological [`Alphabet`][baclib.seq.alphabet.Alphabet] hashed by this rolling hasher."""
        ...

    @abstractmethod
    def _build_symbol_seeds(self) -> Types.UInt64Array:
        r"""Return a 1D `uint64` array of non-zero seeds ordered by `self.target_alphabet.symbols`."""
        ...

    def __post_init__(self) -> None:
        r"""Build and lock the 256-entry `seed_lut` and `comp_seed_lut` tables from `_build_symbol_seeds`."""
        alph = self.target_alphabet
        sym_seeds = np.ascontiguousarray(self._build_symbol_seeds(), dtype=np.uint64)
        seed_lut = alph.build_lut(sym_seeds, default=np.uint64(0))
        if alph.supports_canonical:
            comp_seed_lut = alph.build_lut(seed_lut[alph.complement], default=np.uint64(0))
        else:
            comp_seed_lut = Types.EMPTY_U64

        object.__setattr__(self, "seed_lut", seed_lut)
        object.__setattr__(self, "comp_seed_lut", comp_seed_lut)

    @staticmethod
    def resolve(
        hasher: type[HasherBase] | SeqHasherBase,
        alphabet: Alphabet,
    ) -> tuple[SeqHasherBase | None, type[HasherBase]]:
        r"""Resolve a hasher class or instance into a `(seq_hasher, int_hasher_cls)` pair for `alphabet`.

        Instantiates [`NtHash2`][baclib.seq.hashing.NtHash2] with `alphabet` or other
        [`SeqHasherBase`][baclib.seq.hashing.SeqHasherBase] subclasses when passed as classes, while
        passing plain integer [`HasherBase`][baclib.hashing.HasherBase] subclasses (such as
        `SplitMix64` or `Wang64`) through with `seq_hasher=None`.

        Args:
            hasher: Either a [`SeqHasherBase`][baclib.seq.hashing.SeqHasherBase] instance or a
                [`HasherBase`][baclib.hashing.HasherBase] subclass.
            alphabet: Target biological [`Alphabet`][baclib.seq.alphabet.Alphabet] used when
                instantiating `NtHash2`.

        Returns:
            Tuple `(seq_hasher, int_hasher_cls)` where `seq_hasher` is a configured `SeqHasherBase`
            instance (or `None` for integer bit-packed hashers) and `int_hasher_cls` is the concrete
            `HasherBase` class.

        Raises:
            TypeError: If `hasher` is neither a `SeqHasherBase` instance nor a `HasherBase` subclass.
        """
        match hasher:
            case SeqHasherBase() as inst:
                return inst, type(inst)
            case type() as cls if issubclass(cls, NtHash2):
                inst = cls(alphabet=alphabet)
                return inst, cls
            case type() as cls if issubclass(cls, SeqHasherBase):
                inst = cls()
                return inst, cls
            case type() as cls if issubclass(cls, HasherBase):
                return None, cls
            case _:
                raise TypeError(f"Expected HasherBase subclass or SeqHasherBase instance, got {hasher!r}.")

    @classmethod
    def validate_kmer_params(
        cls,
        alphabet: Alphabet,
        hasher: type[HasherBase] | SeqHasherBase,
        k: int | None,
        canonical: bool | None = False,
    ) -> tuple[int, bool, SeqHasherBase | None, type[HasherBase]]:
        r"""Validate and resolve $k$-mer length, strand canonicalization, and hasher configuration.

        Resolves default $k$ (`alphabet.default_k`) and default canonicalization
        (`alphabet.supports_canonical`), verifies that `canonical=True` is only requested on
        complement-capable alphabets, and enforces the 64-bit word capacity bound
        $k \cdot \lceil \log_2 |\Sigma| \rceil \le 64$ when using non-rolling integer hashers.

        Args:
            alphabet: Target biological [`Alphabet`][baclib.seq.alphabet.Alphabet].
            hasher: Rolling [`SeqHasherBase`][baclib.seq.hashing.SeqHasherBase] instance/class or
                integer [`HasherBase`][baclib.hashing.HasherBase] subclass.
            k: Requested $k$-mer length (`>= 1`), or `None` to adopt `alphabet.default_k`.
            canonical: Whether to compute strand-agnostic canonical $k$-mer hashes, or `None` to
                default to `alphabet.supports_canonical`. Defaults to `False`.

        Returns:
            Four-tuple `(resolved_k, resolved_canonical, seq_hasher, int_hasher_cls)` ready for
            Rust $k$-mer extraction and sketching kernels.

        Raises:
            ValueError: If `k < 1`, if `canonical=True` on a non-complementary alphabet, or if
                `k * alphabet.bits_per_char > 64` for a non-rolling integer hasher.
            TypeError: If `hasher` is not a valid `HasherBase` subclass or `SeqHasherBase` instance.

        Examples:
            Confirm bit-packing capacity enforcement for `SplitMix64` vs. unbounded `k` for `NtHash2`:

            ```python
            from baclib.hashing import SplitMix64
            from baclib.seq.alphabet import Alphabet
            from baclib.seq.hashing import NtHash2, SeqHasherBase

            k1, can1, sh1, cls1 = SeqHasherBase.validate_kmer_params(
                Alphabet.DNA, SplitMix64, k=31, canonical=None
            )
            assert k1 == 31 and can1 and sh1 is None and cls1 is SplitMix64

            k2, can2, sh2, cls2 = SeqHasherBase.validate_kmer_params(
                Alphabet.DNA, NtHash2, k=61, canonical=True
            )
            assert k2 == 61 and can2 and isinstance(sh2, NtHash2) and cls2 is NtHash2
            ```
        """
        resolved_k = alphabet.default_k if k is None else int(k)
        if resolved_k < 1:
            raise ValueError(f"k must be >= 1; got {resolved_k}.")
        resolved_canonical = alphabet.supports_canonical if canonical is None else bool(canonical)
        if resolved_canonical and not alphabet.supports_canonical:
            raise ValueError(f"Canonical k-mers are not supported for alphabet {alphabet}.")
        seq_hasher, int_hasher_cls = cls.resolve(hasher, alphabet)
        if seq_hasher is None:
            bits = alphabet.bits_per_char
            if resolved_k * bits > 64:
                raise ValueError(f"k-mer size ({resolved_k}) with {bits} bits/char exceeds 64-bit integer capacity.")
        return resolved_k, resolved_canonical, seq_hasher, int_hasher_cls

    @classmethod
    def _kernel(cls, x: np.uint64) -> np.uint64:
        r"""Stateless 64-bit integer mixer combining 1-bit `(33, 31)` split-rotation with SplitMix64 mixing."""
        return SplitMix64._kernel(cls._srol1_kernel(x))

    @classmethod
    def _hash_array(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        if len(keys) == 0:
            return Types.EMPTY_U64
        return NativeHash.splitmix64_batch(cls._srol1_array(keys))


class NtHash2(SeqHasherBase, eq=False):
    r"""Recursive split-rotation (`srol`) rolling nucleotide hasher (`ntHash2`).

    Implements the `ntHash2` 64-bit rolling hash algorithm for 4-base complementary nucleotide
    alphabets ([`Alphabet.DNA`][baclib.seq.alphabet.Alphabet] and `Alphabet.RNA`). Using coprime
    `(33, 31)` split-rotations ($\operatorname{lcm}(33, 31) = 1023$) over four fixed 64-bit base
    seeds (`SEEDS`), it updates forward and reverse-complement hashes in $O(1)$ per nucleotide after
    $O(k)$ window initialization, and combines strands via modular addition
    $h_{\mathrm{can}} = (h_{\mathrm{fwd}} + h_{\mathrm{rev}}) \bmod 2^{64}$ to stay invariant under
    reverse complementation across unoriented bacterial contigs without palindrome cancellation.

    Predefined class singletons:
        - `NtHash2.DNA`: Configured for `Alphabet.DNA` (with `U` aliased to `T`).
        - `NtHash2.RNA`: Configured for `Alphabet.RNA` (with `T` aliased to `U`).

    Attributes:
        alphabet: 4-base complementary nucleotide [`Alphabet`][baclib.seq.alphabet.Alphabet]
            (`Alphabet.DNA` or `Alphabet.RNA`). Defaults to `Alphabet.DNA`.

    References:
        - Kazemi, P., Wong, J., Mohamadi, H., Mohammadi, S., Coombe, L., Warren, R. L., & Birol, I.
          (2022). ntHash2: recursive spaced seed hashing for nucleotide sequences. *Bioinformatics*,
          38(20), 4812–4813.

    Examples:
        Verify case-insensitive, alias-aware, and complement-aligned nucleotide seed tables:

        ```python
        from baclib.seq.hashing import NtHash2

        h = NtHash2.DNA
        assert h.seed_lut[ord("a")] == h.seed_lut[ord("A")] == int(NtHash2.SEEDS[0])
        assert h.seed_lut[ord("U")] == h.seed_lut[ord("T")]
        assert h.comp_seed_lut[ord("G")] == h.seed_lut[ord("C")]
        assert h.seed_lut[ord("N")] == 0
        ```
    """

    SEEDS: ClassVar[Types.UInt64Array] = Types._locked(
        np.array(
            [
                0x3C8BFBB395C60474,  # A
                0x3193C18562A02B4C,  # C
                0x20323ED082572324,  # G
                0x295549F54BE24456,  # T / U
            ],
            dtype=np.uint64,
        )
    )

    alphabet: Alphabet = field(default_factory=lambda: Alphabet.DNA)

    DNA: ClassVar[NtHash2]
    RNA: ClassVar[NtHash2]

    @property
    def target_alphabet(self) -> Alphabet:
        r"""Underlying 4-base nucleotide alphabet (`Alphabet.DNA` or `Alphabet.RNA`)."""
        return self.alphabet

    def _build_symbol_seeds(self) -> Types.UInt64Array:
        if len(self.alphabet.symbols) != 4 or not self.alphabet.supports_canonical:
            raise ValueError(
                "NtHash2 requires a 4-base complementary nucleotide alphabet (Alphabet.DNA or Alphabet.RNA)."
            )
        return self.SEEDS.copy()


class AAHash(SeqHasherBase, eq=False):
    r"""Multi-level substitution-aware recursive amino-acid rolling hasher (`aaHash`).

    Extends split-rotation rolling hashing to protein sequences by collapsing biochemically similar
    amino acids into shared 64-bit seed equivalence classes derived via deterministic complete-linkage
    clustering of `matrix.scores` (defaulting to BLOSUM62). Across bacterial pan-genomes and divergent
    orthologous proteins, higher levels trade slight specificity for substantially higher seed recall
    across conservative amino-acid substitutions while keeping $O(1)$ per-residue rolling evaluation:

    - `level=1` (`AAHash.LEVEL1`): Exact identity ,  all 20 canonical amino acids keep distinct seeds.
    - `level=2` (`AAHash.LEVEL2`): Conservative clusters ,  every pair $(a, b)$ within a cluster
      satisfies $M_{a,b} \ge 1$ (e.g., `{I, L, V, M}`, `{D, E}`, `{K, R}`, `{F, Y}` under BLOSUM62).
    - `level=3` (`AAHash.LEVEL3`): Broad physicochemical clusters ,  every pair $(a, b)$ within a
      cluster satisfies $M_{a,b} \ge 0$.

    Predefined class singletons:
        - `AAHash.LEVEL1`: Exact 20-residue BLOSUM62 `aaHash`.
        - `AAHash.LEVEL2`: Conservative BLOSUM62 substitution-tolerant `aaHash`.
        - `AAHash.LEVEL3`: Broad BLOSUM62 substitution-tolerant `aaHash`.

    Attributes:
        matrix: [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] defining the target
            protein alphabet and pairwise similarity scores used to cluster residues at levels 2 and 3.
            Defaults to `SubstitutionMatrix.BLOSUM62`.
        level: Sensitivity tier (`1`, `2`, or `3`). Defaults to `1`.

    References:
        - Wong, J., Coombe, L., Nikolić, V., Zhang, E., Nip, K. M., Sidhu, P., Warren, R. L., &
          Birol, I. (2023). aaHash: recursive amino acid sequence hashing. *Bioinformatics Advances*,
          3(1), vbad162.

    Examples:
        Compare seed collisions across exact (`LEVEL1`), conservative (`LEVEL2`), and broad (`LEVEL3`)
        BLOSUM62 tiers:

        ```python
        from baclib.seq.hashing import AAHash

        # Level 1 separates all 20 canonical amino acids
        assert AAHash.LEVEL1.seed_lut[ord("D")] != AAHash.LEVEL1.seed_lut[ord("E")]
        # Level 2 merges acidic pair (D, E) and basic pair (K, R)
        assert AAHash.LEVEL2.seed_lut[ord("D")] == AAHash.LEVEL2.seed_lut[ord("E")]
        assert AAHash.LEVEL2.seed_lut[ord("K")] == AAHash.LEVEL2.seed_lut[ord("R")]
        # Wildcard 'X' always maps to sentinel 0
        assert AAHash.LEVEL3.seed_lut[ord("X")] == 0
        ```
    """

    BASE_SEEDS: ClassVar[Types.UInt64Array] = Types._locked(
        np.array(
            [
                0x9E3779B97F4A7C15,  # A
                0xF39CC0605CEDC834,  # C
                0x1082276BF3A27251,  # D
                0xF86C6A11D0C18E95,  # E
                0x2767F0B153D27B7F,  # F
                0x0347045B5BF1827F,  # G
                0x01886F0928403002,  # H
                0xC1D64BA40F335E36,  # I
                0xF06AD7AE9717877E,  # K
                0x85839D6EFFBD7DC6,  # L
                0x64D325D1C5371682,  # M
                0xCADD0CCFDFFE1A47,  # N
                0xD24F8B9083B8E8E9,  # P
                0x4768E62D86F3C0A5,  # Q
                0xB67AE8584CAA73B2,  # R
                0x3C6EF372FE94F82B,  # S
                0xA54FF53A5F1D36F1,  # T
                0x510E527FADE682D1,  # V
                0x9B05688C2B3E6C1F,  # W
                0x1F83D9ABFB41BD6B,  # Y
            ],
            dtype=np.uint64,
        )
    )

    matrix: SubstitutionMatrix = field(default_factory=lambda: SubstitutionMatrix.BLOSUM62)
    level: int = 1

    LEVEL1: ClassVar[AAHash]
    LEVEL2: ClassVar[AAHash]
    LEVEL3: ClassVar[AAHash]

    @property
    def target_alphabet(self) -> Alphabet:
        r"""Underlying amino-acid alphabet (`self.matrix.alphabet`)."""
        return self.matrix.alphabet

    @classmethod
    def _cluster_substitution_groups(
        cls,
        scores: Types.Int8Array[int, int],
        min_score: int,
    ) -> list[list[int]]:
        r"""Partition symbols via complete-linkage clustering where all pairs in a group have `score >= min_score`."""
        n = scores.shape[0]
        clusters: list[list[int]] = [[i] for i in range(n)]
        cluster_of = list(range(n))

        pairs = [
            (sc, int(scores[i, i]) + int(scores[j, j]), i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if (sc := int(scores[i, j])) >= min_score
        ]
        pairs.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))

        for _, _, u, v in pairs:
            if (cu := cluster_of[u]) == (cv := cluster_of[v]):
                continue
            if all(int(scores[a, b]) >= min_score for a in clusters[cu] for b in clusters[cv]):
                target, source = (cu, cv) if cu < cv else (cv, cu)
                clusters[target].extend(clusters[source])
                clusters[target].sort()
                for member in clusters[source]:
                    cluster_of[member] = target
                clusters[source] = []

        return [c for c in clusters if c]

    def _build_symbol_seeds(self) -> Types.UInt64Array:
        match self.level:
            case 1 | 2 | 3:
                pass
            case _:
                raise ValueError(f"AAHash level must be 1, 2, or 3; got {self.level}.")
        alph = self.matrix.alphabet
        n_syms = len(alph.symbols)
        if n_syms == len(self.BASE_SEEDS):
            base_seeds = self.BASE_SEEDS.copy()
        else:
            base_seeds = SplitMix64.hash(np.arange(1, n_syms + 1, dtype=np.uint64))

        match self.level:
            case 1:
                clusters = [[i] for i in range(n_syms)]
            case 2:
                clusters = self._cluster_substitution_groups(self.matrix.scores, 1)
            case _:
                clusters = self._cluster_substitution_groups(self.matrix.scores, 0)

        sym_seeds = np.empty(n_syms, dtype=np.uint64)
        for cluster in clusters:
            rep_seed = base_seeds[cluster[0]]
            for idx in cluster:
                sym_seeds[idx] = rep_seed
        return sym_seeds


# Predefined Singletons ------------------------------------------------------------------------------------------------
NtHash2.DNA = NtHash2(alphabet=Alphabet.DNA)
NtHash2.RNA = NtHash2(alphabet=Alphabet.RNA)

AAHash.LEVEL1 = AAHash(matrix=SubstitutionMatrix.BLOSUM62, level=1)
AAHash.LEVEL2 = AAHash(matrix=SubstitutionMatrix.BLOSUM62, level=2)
AAHash.LEVEL3 = AAHash(matrix=SubstitutionMatrix.BLOSUM62, level=3)
