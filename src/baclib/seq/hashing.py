r"""Sequence-specific recursive split-rotation (`srol`) rolling hashers (`SeqHasherBase`, `NtHash2`, `AAHash`)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from baclib.hashing import HasherBase, RollingHasherBase, SplitMix64
from baclib.native.hash import NativeHash
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, eq=False)
class SeqHasherBase(RollingHasherBase, ABC):
    r"""Abstract base class for stateless, table-driven recursive sequence rolling hashers (`NtHash2`, `AAHash`).

    Maps each valid ASCII character byte (including lowercase and alphabet aliases) to a non-zero 64-bit
    seed in `seed_lut` (and its reverse-complement seed in `comp_seed_lut` when `alphabet.supports_canonical`),
    while mapping unknown/wildcard characters to `0` for single-instruction validity checks.

    Attributes:
        seed_lut (Types.UInt64Array): Read-only 256-entry `uint64` forward seed lookup table.
        comp_seed_lut (Types.UInt64Array): Read-only 256-entry `uint64` complement seed lookup table (or empty).
    """

    seed_lut: Types.UInt64Array = field(init=False, repr=False)
    comp_seed_lut: Types.UInt64Array = field(init=False, repr=False)

    @property
    @abstractmethod
    def target_alphabet(self) -> Alphabet:
        r"""Underlying biological [`Alphabet`][baclib.seq.alphabet.Alphabet] hashed by this instance."""
        ...

    @abstractmethod
    def _build_symbol_seeds(self) -> Types.UInt64Array:
        r"""Return a 1D `uint64` array of non-zero seeds ordered by `self.target_alphabet.symbols`."""
        ...

    def __post_init__(self) -> None:
        r"""Populate and lock the 256-entry `seed_lut` and `comp_seed_lut` tables."""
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
        r"""Resolve `hasher` into `(seq_hasher, int_hasher_cls)` for `alphabet`."""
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
        r"""Validate and resolve `(k, canonical, seq_hasher, int_hasher_cls)` against `alphabet`."""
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


@dataclass(frozen=True, slots=True, eq=False)
class NtHash2(SeqHasherBase):
    r"""Recursive split-rotation (`srol`) nucleotide rolling hasher (`ntHash2`; Kazemi et al., 2022)."""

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
        r"""Underlying nucleotide alphabet (`Alphabet.DNA` or `Alphabet.RNA`)."""
        return self.alphabet

    def _build_symbol_seeds(self) -> Types.UInt64Array:
        if len(self.alphabet.symbols) != 4 or not self.alphabet.supports_canonical:
            raise ValueError(
                "NtHash2 requires a 4-base complementary nucleotide alphabet (Alphabet.DNA or Alphabet.RNA)."
            )
        return self.SEEDS.copy()


@dataclass(frozen=True, slots=True, eq=False)
class AAHash(SeqHasherBase):
    r"""Multi-level substitution-aware recursive amino acid rolling hasher (`aaHash`; Wong et al., 2023)."""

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
        r"""Underlying amino acid alphabet (`self.matrix.alphabet`)."""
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
