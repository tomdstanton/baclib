r"""Authenticated client for the [SeqHub](https://seqhub.org/) protein annotation API (`SeqHubClient`, `ProteinAnnotations`).

Submits protein [`Seqs`][baclib.seq.models.Seqs] batches to SeqHub's
[gLM2](https://docs.seqhub.org/introduction) embedding-based annotation endpoint
(`POST /api/v1/protein-annotations`), returning 1-to-1 aligned
[`ProteinAnnotations`][baclib.client.seqhub.ProteinAnnotations] batches keyed by `query_ids` with
[Swiss-Prot](https://www.uniprot.org/) accessions, functional descriptions, embedding similarity
scores, fractional sequence identities (`fidents`), and fractional query coverages
(`query_coverages`).

To protect SeqHub's 1,000 requests per 7 days rate limit and 128-sequence per-request cap,
[`SeqHubClient.annotate_proteins`][baclib.client.seqhub.SeqHubClient.annotate_proteins] validates
residue alphabets and length bounds upfront in vectorized [NumPy](https://numpy.org/) passes,
strips trailing stop characters (`*`), maps rare IUPAC residues (`O`, `J`) to `X`, deduplicates
identical protein sequences via [`Seqs.deduplicate`][baclib.seq.models.Seqs.deduplicate], and
scatters the deduplicated responses back to all input rows in original order.

Examples:
    Parse SeqHub annotation records offline and look up a protein by `query_id`:

    ```python
    import numpy as np
    from baclib.client.seqhub import ProteinAnnotations

    anns = ProteinAnnotations.from_dicts(
        [
            {
                "id": "P0A6F5",
                "description": "Chaperonin GroEL",
                "score": 0.954,
                "percentIdentity": 98.2,
                "queryCoverage": 100.0,
            }
        ],
        query_ids=np.array([b"groL"]),
    )
    assert anns[b"groL"].accession == b"P0A6F5"
    assert np.isclose(anns[b"groL"].fident, 0.982, atol=1e-4)
    assert np.isclose(anns[b"groL"].query_coverage, 1.0, atol=1e-4)
    ```
"""

import json
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar, Self
from urllib.error import HTTPError

import numpy as np

from baclib.client.base import Client
from baclib.hashing import KeyedBase
from baclib.seq.models import Seqs
from baclib.struct import Batch, Column, View
from baclib.types import Types


class ProteinAnnotation(View["ProteinAnnotations"]):
    r"""Row cursor for a single functional protein annotation in [`ProteinAnnotations`][baclib.client.seqhub.ProteinAnnotations].

    Attributes:
        query_id: Input query sequence identifier.
        accession: Matched [Swiss-Prot](https://www.uniprot.org/) accession (for example `b"P0A6F5"`).
        description: Functional product description of the matched entry.
        score: Embedding similarity score reported by [SeqHub](https://seqhub.org/).
        fident: Fractional sequence identity in 0 to 1 (`NaN` when unavailable).
        query_coverage: Fractional query alignment coverage in 0 to 1 (`NaN` when unavailable).
    """

    __slots__ = ()
    _batch: ProteinAnnotations

    query_id: Column[bytes] = Column("query_ids", bytes)
    accession: Column[bytes] = Column("accessions", bytes)
    description: Column[bytes] = Column("descriptions", bytes)
    score: Column[float] = Column("scores", float)
    fident: Column[float] = Column("fidents", float)
    query_coverage: Column[float] = Column("query_coverages", float)

    def __init__(
        self,
        accession: bytes = b"",
        description: bytes = b"",
        *,
        query_id: bytes = b"",
        score: float = float("nan"),
        fident: float = float("nan"),
        query_coverage: float = float("nan"),
    ) -> None:
        self._bind_row(
            query_ids=query_id,
            accessions=accession,
            descriptions=description,
            scores=float(score),
            fidents=float(fident),
            query_coverages=float(query_coverage),
        )


class ProteinAnnotations(Batch[ProteinAnnotation], KeyedBase):
    r"""Columnar batch of functional protein annotations keyed by `query_ids`.

    Stores 1-to-1 aligned [Swiss-Prot](https://www.uniprot.org/) functional matches returned by
    [`SeqHubClient.annotate_proteins`][baclib.client.seqhub.SeqHubClient.annotate_proteins],
    scaling API percentage fields (`percentIdentity`, `queryCoverage`) into `[0.0, 1.0]`
    fractional columns (`fidents`, `query_coverages`) with `NaN` for missing values.

    Attributes:
        query_ids: Query sequence identifiers matching input `Seqs.ids`.
        accessions: Matched Swiss-Prot accessions.
        descriptions: Functional descriptions.
        scores: Embedding similarity scores.
        fidents: Fractional sequence identities in `[0.0, 1.0]` (`NaN` when absent).
        query_coverages: Fractional query coverages in `[0.0, 1.0]` (`NaN` when absent).
    """

    _key_field: ClassVar[str] = "query_ids"
    _key_skip_empty: ClassVar[bool] = True

    query_ids: Types.BytesArray
    accessions: Types.BytesArray
    descriptions: Types.BytesArray
    scores: Types.Float32Array
    fidents: Types.Float32Array
    query_coverages: Types.Float32Array

    @classmethod
    def from_dicts(
        cls,
        items: Iterable[Mapping[str, Any]],
        *,
        query_ids: Types.BytesArray | None = None,
    ) -> Self:
        r"""Pack [SeqHub](https://seqhub.org/) `Annotation` JSON dictionaries into `ProteinAnnotations`.

        Converts `percentIdentity` and `queryCoverage` from 0 to 100 percentages into 0 to 1
        fractions (`NaN` when `null`).

        Args:
            items: Iterable of SeqHub `Annotation` dictionaries (`id`, `description`, `score`,
                and optional `percentIdentity`, `queryCoverage`).
            query_ids: Optional 1D `BytesArray` of query identifiers aligned 1-to-1 with `items`
                (overrides any inline `queryId` / `query_id` field).

        Returns:
            Contiguous [`ProteinAnnotations`][baclib.client.seqhub.ProteinAnnotations] batch.

        Raises:
            TypeError: If `query_ids` is provided and is not a 1D `BytesArray`.
            ValueError: If `query_ids` length does not match the number of records in `items`.
        """
        if query_ids is not None and not (
            isinstance(query_ids, np.ndarray) and query_ids.ndim == 1 and query_ids.dtype.kind == "S"
        ):
            raise TypeError(f"query_ids must be a 1D NumPy BytesArray, got {type(query_ids).__name__}.")

        q_list: list[bytes] = []
        acc_list: list[bytes] = []
        desc_list: list[bytes] = []
        scores: list[float] = []
        raw_fid: list[float] = []
        raw_qcov: list[float] = []
        for item in items:
            if query_ids is None:
                q_list.append(Client.clean_bytes(item.get("queryId") or item.get("query_id")))
            acc_list.append(Client.clean_bytes(item.get("id")))
            desc_list.append(Client.clean_bytes(item.get("description")))
            scores.append(Client.clean_float(item.get("score")))
            raw_fid.append(Client.clean_float(item.get("percentIdentity")))
            raw_qcov.append(Client.clean_float(item.get("queryCoverage")))

        n = len(acc_list)
        if n == 0:
            if query_ids is not None and len(query_ids) > 0:
                raise ValueError(f"query_ids length ({len(query_ids)}) must match items length (0).")
            return cls.empty()

        q_arr = np.array(q_list, dtype="S") if query_ids is None else query_ids
        if len(q_arr) != n:
            raise ValueError(f"query_ids length ({len(q_arr)}) must match items length ({n}).")

        scale = np.float32(0.01)
        zero, one = np.float32(0.0), np.float32(1.0)
        fidents = np.clip(np.array(raw_fid, dtype=np.float32) * scale, zero, one)
        qcovs = np.clip(np.array(raw_qcov, dtype=np.float32) * scale, zero, one)
        return cls(
            query_ids=q_arr,
            accessions=np.array(acc_list, dtype="S"),
            descriptions=np.array(desc_list, dtype="S"),
            scores=np.array(scores, dtype=np.float32),
            fidents=fidents,
            query_coverages=qcovs,
        )


class SeqHubClient(Client):
    r"""Authenticated HTTP client for the [SeqHub](https://docs.seqhub.org/introduction) Public API.

    Authenticates with a personal access token (resolved from `api_key`, `SEQHUB_TOKEN`, or
    `SEQHUB_API_KEY`) sent via `Authorization: Bearer <token>` and normalizes `base_url` to
    `/api/v1`.

    Attributes:
        DEFAULT_BASE_URL: Default SeqHub API v1 root URL.
        MAX_BATCH_SIZE: Maximum protein sequences accepted per `POST /api/v1/protein-annotations`
            request.
        MAX_SEQ_LENGTH: Maximum amino acid length accepted per sequence by SeqHub.

    Examples:
        <!-- live-network -->
        ```python
        from baclib.client.seqhub import SeqHubClient
        from baclib.seq.models import Seqs

        prots = Seqs.from_parts([b"p1"], [b"MKVLAAGIVGLLLAAPAQAE"])
        with SeqHubClient() as client:
            anns = client.annotate_proteins(prots)
            assert len(anns) == 1
        ```
    """

    DEFAULT_BASE_URL: ClassVar[str] = "https://api.seqhub.org/api/v1"
    DEFAULT_USER_AGENT: ClassVar[str] = "baclib-seqhub-client/0.1"
    DEFAULT_MAX_CONCURRENCY: ClassVar[int] = 4
    DEFAULT_HEADERS: ClassVar[dict[str, str]] = {"Accept": "application/json"}
    API_KEY_HEADER: ClassVar[str | None] = "Authorization"
    API_KEY_ENV_VARS: ClassVar[tuple[str, ...]] = ("SEQHUB_TOKEN", "SEQHUB_API_KEY")
    MAX_BATCH_SIZE: ClassVar[int] = 128
    MAX_SEQ_LENGTH: ClassVar[int] = 15_000

    @staticmethod
    def _init_residue_lut() -> Types.UInt8Array:
        lut = np.zeros(256, dtype=np.uint8)
        for ch in b"ACDEFGHIKLMNPQRSTVWYBXZU":
            lut[ch] = lut[ch | 32] = ch
        for ch in b"OJ":
            lut[ch] = lut[ch | 32] = ord("X")
        return Types.locked(lut)

    _RESIDUE_LUT: ClassVar[Types.UInt8Array] = _init_residue_lut()

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> None:
        raw_key = self._resolve_api_key(api_key)
        clean_token = raw_key[7:].strip() if (raw_key and raw_key.lower().startswith("bearer ")) else (raw_key or "")
        if not clean_token:
            raise ValueError("A non-empty SeqHub personal access token is required (pass api_key or set SEQHUB_TOKEN).")
        raw_base = self.DEFAULT_BASE_URL if base_url is None else base_url
        root = raw_base.rstrip("/").removesuffix("/v1").removesuffix("/api")
        super().__init__(base_url=f"{root}/api/v1", api_key=f"Bearer {clean_token}", **kwargs)
        self._api_key = clean_token

    @staticmethod
    def _extract_problem_detail(exc: HTTPError) -> str:
        if exc.fp is None:
            return ""
        try:
            raw = exc.fp.read()
        except Exception:
            return ""
        if not raw:
            return ""
        try:
            data = json.loads(raw)
        except Exception:
            return ""
        if not isinstance(data, Mapping):
            return ""
        parts: list[str] = []
        if detail := data.get("detail"):
            parts.append(str(detail))
        if isinstance(errs := data.get("errors"), list):
            for err in errs:
                if isinstance(err, Mapping) and (ed := err.get("detail")):
                    loc = err.get("location")
                    parts.append(f"{loc}: {ed}" if loc else str(ed))
        return "; ".join(parts)

    async def _post_annotation_chunk(self, chunk: tuple[bytes, int]) -> list[Mapping[str, Any]]:
        body, expected = chunk
        try:
            payload = await self.apost_json(
                "protein-annotations",
                content=body,
                headers={"Content-Type": "application/json"},
            )
        except HTTPError as exc:
            if detail := self._extract_problem_detail(exc):
                exc.msg = f"{exc.msg}: {detail}"
            raise
        if not isinstance(payload, Mapping) or not isinstance(anns := payload.get("annotations"), list):
            raise ValueError("Unexpected SeqHub protein-annotations response: missing 'annotations' list.")
        if len(anns) != expected:
            raise ValueError(f"SeqHub protein-annotations returned {len(anns)} annotations for {expected} sequences.")
        return anns

    def annotate_proteins(self, seqs: Seqs[Any], *, batch_size: int = MAX_BATCH_SIZE) -> ProteinAnnotations:
        r"""Annotate protein sequences against [Swiss-Prot](https://www.uniprot.org/) via SeqHub embeddings.

        Vectorizes trailing stop (`*`) stripping, ASCII uppercasing, rare IUPAC (`O`, `J` to `X`)
        mapping, and length/character validation before making any HTTP calls. Identical
        normalized protein sequences are deduplicated via
        [`Seqs.deduplicate`][baclib.seq.models.Seqs.deduplicate], dispatched in chunks of up to
        `batch_size` sequences, and gathered back 1-to-1 in input `seqs` order.

        Args:
            seqs: Input protein [`Seqs`][baclib.seq.models.Seqs] batch.
            batch_size: Sequences per HTTP request in `[1, 128]`.

        Returns:
            [`ProteinAnnotations`][baclib.client.seqhub.ProteinAnnotations] batch aligned 1-to-1
            with `seqs` (`query_ids == seqs.ids`).

        Raises:
            TypeError: If `seqs` is not a [`Seqs`][baclib.seq.models.Seqs] batch.
            ValueError: If `batch_size` is outside `[1, 128]`, any sequence is empty (or becomes
                empty after stripping trailing `*`), exceeds 15,000 residues, contains invalid
                residues or internal stop codons (`*`), or the server returns a mismatched payload.
            urllib.error.HTTPError: On HTTP 401/422 or other unrecovered server errors.
        """
        if not isinstance(seqs, Seqs):
            raise TypeError(f"annotate_proteins expects a Seqs batch, got {type(seqs).__name__}.")
        b_sz = int(batch_size)
        if not (1 <= b_sz <= self.MAX_BATCH_SIZE):
            raise ValueError(f"batch_size must be in [1, {self.MAX_BATCH_SIZE}], got {batch_size}.")
        if len(seqs) == 0:
            return ProteinAnnotations.empty()

        s = int(seqs.offsets.min())
        e = int((seqs.offsets + seqs.lengths).max())
        tape = seqs.seqs[s:e]
        if len(tape) == 0:
            raise ValueError("Protein sequences must be non-empty.")

        offs = seqs.offsets - np.int32(s)
        eff_lens = seqs.lengths
        while bool(np.any(star := (eff_lens > 0) & (tape[np.maximum(offs + eff_lens - 1, 0)] == 42))):
            eff_lens = eff_lens - star.astype(np.int32)
        if bool(np.any(eff_lens <= 0)):
            raise ValueError("Protein sequences must be non-empty after stripping trailing '*'.")
        if bool(np.any(eff_lens > self.MAX_SEQ_LENGTH)):
            raise ValueError(f"Protein sequence length exceeds SeqHub maximum ({self.MAX_SEQ_LENGTH} residues).")

        mapped = self._RESIDUE_LUT[tape]
        unique_seqs, inv, _ = Seqs(ids=seqs.ids, seqs=mapped, offsets=offs, lengths=eff_lens).deduplicate(
            uppercase=False
        )
        if bool(np.any(unique_seqs.seqs == 0)):
            raise ValueError("Protein sequences contain invalid amino acid residues or internal stop codons ('*').")

        buf = memoryview(unique_seqs.seqs)
        u_offs = unique_seqs.offsets.tolist()
        u_lens = unique_seqs.lengths.tolist()
        n_unique = len(u_offs)
        chunk_payloads = [
            (
                b'{"sequences":["'
                + b'","'.join(buf[u_offs[j] : u_offs[j] + u_lens[j]] for j in range(i, min(i + b_sz, n_unique)))
                + b'"]}',
                min(i + b_sz, n_unique) - i,
            )
            for i in range(0, n_unique, b_sz)
        ]
        chunks = self.map_concurrent(self._post_annotation_chunk, chunk_payloads)
        flat_items = [item for chunk in chunks for item in chunk]
        unique_anns = ProteinAnnotations.from_dicts(flat_items)
        return unique_anns[inv.astype(np.int32, copy=False)].replace(query_ids=seqs.ids)
