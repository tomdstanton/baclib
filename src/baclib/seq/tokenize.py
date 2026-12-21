r"""Composable SIMD sequence tokenizer `Tool` producing static-shape `Padded` batches for ML models.

Provides [`Tokenizer`][baclib.seq.tokenize.Tokenizer], a streamable
[`Tool[Seqs, Padded]`][baclib.pipeline.Tool] engine that converts bacterial DNA, RNA, or protein
[`Seqs`][baclib.seq.models.Seqs] batches into fixed-width 2D `uint8` token IDs and boolean
attention masks ([`Padded`][baclib.struct.Padded]) in a single fused Rust NEON/AVX2 + Rayon pass.
Because `Tokenizer` is a `Tool`, it composes directly with `|` onto upstream genomic engines
(`GeneFinder(meta=True) | Translator() | Tokenizer(alphabet=Alphabet.AMINO, max_len=512)`) and
streams cohorts larger than RAM straight into a `.bacz` [`BatchStore`][baclib.io.store.BatchStore]
or `.to_jax()` / `.to_torch()` / `.to_mlx()` training loops.

Examples:
    Chain ORF prediction, translation, and fixed-width tokenization into one pipeline:

    ```python
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.models import Seqs
    from baclib.seq.orf import OrfFinder, Translator
    from baclib.seq.tokenize import Tokenizer

    contigs = Seqs.from_parts([b"ctg1"], [b"CCATGGCTGCTGCTGCTTAACC"])
    pipe = (
        OrfFinder(min_length=15, include_partial=False)
        | Translator(to_stop=True, init_met=True)
        | Tokenizer(alphabet=Alphabet.AMINO, max_len=8)
    )
    toks = pipe(contigs)
    assert toks.values.shape == (1, 8) and toks.lengths.tolist() == [5]
    assert toks.mask[0, :5].all() and not toks.mask[0, 5:].any()
    ```
"""

from typing import Any

from baclib.pipeline import Tool
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.struct import Padded


class Tokenizer(Tool[Seqs, Padded]):
    r"""Configured SIMD sequence tokenizer mapping [`Seqs`][baclib.seq.models.Seqs] to [`Padded`][baclib.struct.Padded].

    Maps canonical symbols in `alphabet` to dense indices `0 .. len(alphabet) - 1`, unknown or
    ambiguous residues (`N`, `X`) to `len(alphabet)`, and right-padded positions to `pad_value`
    (defaulting to `len(alphabet) + 1`, i.e., `5` for DNA/RNA and `21` for proteins). Streamable
    across `.stream()` and `.to_store()` whenever a fixed `max_len` is specified.

    Attributes:
        alphabet: Target [`Alphabet`][baclib.seq.alphabet.Alphabet], or `None` to infer per batch.
        max_len: Static target width `>= 0`, or `None` to pad dynamically to each batch's maximum
            sequence length (disables out-of-core `.stream()` / `.to_store()`).
        pad_value: Optional byte value in `[0, 255]` written into padded columns (defaults to
            `len(alphabet) + 1`).
    """

    alphabet: Alphabet | None = None
    max_len: int | None = None
    pad_value: int | None = None

    def __post_init__(self) -> None:
        if self.max_len is not None and int(self.max_len) < 0:
            raise ValueError(f"Tokenizer.max_len must be >= 0, got {self.max_len}.")
        if self.pad_value is not None and not (0 <= int(self.pad_value) <= 255):
            raise ValueError(f"Tokenizer.pad_value must be in [0, 255], got {self.pad_value}.")

    @property
    def is_streamable(self) -> bool:
        r"""Whether `max_len` is fixed so every emitted chunk shares identical 2D width."""
        return self.max_len is not None and super().is_streamable

    def __call__(self, seqs: Seqs[Any], /) -> Padded:
        r"""Tokenize `seqs` into a dense 2D `Padded` batch of `uint8` token IDs and boolean masks.

        Args:
            seqs: Input [`Seqs`][baclib.seq.models.Seqs] batch of nucleotide or protein sequences.

        Returns:
            Immutable [`Padded`][baclib.struct.Padded] batch of shape `(len(seqs), width)`.
        """
        return seqs.tokenize(self.alphabet, max_len=self.max_len, pad_value=self.pad_value)
