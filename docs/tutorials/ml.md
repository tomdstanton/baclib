---
title: Machine Learning
subtitle: ML Workflows with JAX, PyTorch, and Apple MLX
description: Zero-copy tensor bridges, SIMD sequence tokenization, strobemer bags, synteny GNNs, and sparse matrices across JAX, PyTorch, and MLX.
author: Tom Stanton
icon: lucide/brain
---

baclib keeps [NumPy](https://numpy.org/) as its only runtime dependency, yet every [`Struct`](../reference/baclib/struct/#baclib.struct.Struct), [`Batch`](../reference/baclib/struct/#baclib.struct.Batch), and [`RaggedBatch`](../reference/baclib/struct/#baclib.struct.RaggedBatch) crosses cleanly into [JAX](https://docs.jax.dev/), [PyTorch](https://pytorch.org/), and [Apple MLX](https://ml-explore.github.io/mlx/) via `.to_jax()`, `.to_torch()`, `.to_mlx()`, and `Cls.from_tensors(...)`.

## Core Tensor Bridge (`to_jax`, `to_torch`, `to_mlx`, `from_tensors`)

Calling `.to_jax()`, `.to_torch()`, or `.to_mlx()` on any `Struct` or `Batch` returns a cached `NamedTuple` PyTree mirroring every field (`batch.starts`, `batch.offsets`, `batch.intervals.starts`), while automatically compacting sliced ragged or graph tapes and bridging framework-specific dtypes losslessly:

- **Fixed-width byte columns (such as `Seqs.ids`)** view zero-copy as 8-bit unsigned integer tensors with a trailing width axis and reverse back to fixed-width byte strings in `Cls.from_tensors(...)`.
- **64-bit hashes in 32-bit JAX (`jax_enable_x64=False`)** view zero-copy as paired 32-bit unsigned integer words instead of truncating the upper 32 bits.
- **Unsigned integers in PyTorch** widen 16-bit unsigned integers to signed 32-bit, widen 32-bit unsigned integers to signed 64-bit (ready for indexing and `scatter_add_`), and bit-preserve 64-bit unsigned integers as signed 64-bit without triggering read-only NumPy warnings.
- **64-bit floats in Apple MLX** downcast to 32-bit floats by default for Metal GPU compatibility (pass `device="cpu"` to keep 64-bit precision).
- **Zero-copy CPU DLPack return:** `Cls.from_tensors(tree)` (and direct `Struct(...)` construction) uses NumPy's built-in `np.from_dlpack` over [DLPack](https://dmlc.github.io/dlpack/latest/) on CPU tensors to wrap read-only memory without copying, falling back automatically to host transfer for GPU, TPU, or MPS tensors.

=== ":lucide-lambda: JAX"

    ```python
    import jax
    import numpy as np
    from baclib.interval import Intervals, Strand

    iv = Intervals(
        starts=np.array([100, 500], dtype=np.int32),
        ends=np.array([400, 900], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    )


    # Cached NamedTuple PyTree works natively inside @jax.jit, jax.vmap, and jax.tree.map
    @jax.jit
    def shift_intervals(batch, delta):
        return batch._replace(starts=batch.starts + delta, ends=batch.ends + delta)


    shifted_jax = shift_intervals(iv.to_jax(), 50)
    shifted = Intervals.from_tensors(shifted_jax)
    assert shifted.starts.tolist() == [150, 550]
    ```

=== ":lucide-flame: PyTorch"

    ```python
    import numpy as np
    import torch
    from baclib.interval import Intervals, Strand

    iv = Intervals(
        starts=np.array([100, 500], dtype=np.int32),
        ends=np.array([400, 900], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_iv = iv.to_torch(device=device)
    shifted_t = t_iv._replace(starts=t_iv.starts + 50, ends=t_iv.ends + 50)
    shifted = Intervals.from_tensors(shifted_t)
    assert shifted.starts.tolist() == [150, 550]
    ```

=== ":lucide-apple: MLX"

    ```python
    import mlx.core as mx
    import numpy as np
    from baclib.interval import Intervals, Strand

    iv = Intervals(
        starts=np.array([100, 500], dtype=np.int32),
        ends=np.array([400, 900], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    )

    m_iv = iv.to_mlx()
    shifted_m = m_iv._replace(starts=m_iv.starts + 50, ends=m_iv.ends + 50)
    shifted = Intervals.from_tensors(shifted_m)
    assert shifted.starts.tolist() == [150, 550]
    ```

## Out-of-Core Sequence Transformer / CNN DataLoader (`Tokenizer` + `BatchStore`)

[`Tokenizer`](../reference/baclib/seq/tokenize/#baclib.seq.tokenize.Tokenizer) runs hardware [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) (`NEON` / `AVX2`) and [Rayon](https://github.com/rayon-rs/rayon) tokenization and right-padding directly into a [`Padded`](../reference/baclib/struct/#baclib.struct.Padded) batch (`values`, `mask`, `lengths`), where 0 through 19 are canonical amino acids, 20 is unknown, and 21 is pad. Because it is a streamable `Tool`, you can pipe gene prediction, translation, and tokenization straight into a `.bacz` `BatchStore` once and train over it at NVMe speed:

```python
from baclib.io.auto import BioIO
from baclib.seq.alphabet import Alphabet
from baclib.seq.gene import GeneFinder
from baclib.seq.models import Seqs
from baclib.seq.orf import Translator
from baclib.seq.tokenize import Tokenizer

pipe = GeneFinder(meta=True) | Translator() | Tokenizer(alphabet=Alphabet.AMINO, max_len=512)
with pipe.to_store(BioIO.iter_batches("metagenome.fna.gz", Seqs, batch_size=256), "proteins_tok.bacz") as store:
    print(f"Indexed {len(store)} tokenized proteins")
```

=== ":lucide-lambda: JAX"

    ```python
    import jax
    import jax.numpy as jnp
    from baclib.io.store import BatchStore
    from baclib.struct import Padded


    @jax.jit
    def forward_pooled(batch, embed_w: jax.Array) -> jax.Array:
        x = embed_w[batch.values] * batch.mask[..., None]  # (B, 512, D)
        return x.sum(axis=1) / jnp.maximum(batch.lengths[:, None], 1)


    with BatchStore.open("proteins_tok.bacz", Padded) as store:
        w = jax.random.normal(jax.random.key(0), (22, 128))
        for padded_batch in store.iter_batches(batch_size=256):
            reps = forward_pooled(padded_batch.to_jax(), w)
    ```

=== ":lucide-flame: PyTorch"

    ```python
    import torch
    from baclib.io.store import BatchStore
    from baclib.struct import Padded

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed = torch.nn.Embedding(22, 128, padding_idx=21, device=device)

    with BatchStore.open("proteins_tok.bacz", Padded) as store:
        for padded_batch in store.iter_batches(batch_size=256):
            batch = padded_batch.to_torch(device=device)
            x = embed(batch.values.long()) * batch.mask.unsqueeze(-1)
            reps = x.sum(dim=1) / batch.lengths.clamp(min=1).unsqueeze(-1)
    ```

=== ":lucide-apple: MLX"

    ```python
    import mlx.core as mx
    import mlx.nn as nn
    from baclib.io.store import BatchStore
    from baclib.struct import Padded

    embed = nn.Embedding(22, 128)


    @mx.compile
    def forward_pooled(values: mx.array, mask: mx.array, lengths: mx.array) -> mx.array:
        x = embed(values) * mask[..., None]
        return x.sum(axis=1) / mx.maximum(lengths[:, None], 1)


    with BatchStore.open("proteins_tok.bacz", Padded) as store:
        for padded_batch in store.iter_batches(batch_size=256):
            batch = padded_batch.to_mlx()
            reps = forward_pooled(batch.values, batch.mask, batch.lengths)
    ```

## Padding-Free Ragged Strobemer / Syncmer Classifier (`segment_ids`)

Every `RaggedBatch` exposes a Rust-computed `.segment_ids` property mapping each active tape element to its 0-based record index (0 to $B - 1$), making padding-free hashed feature bags straightforward across all three backends:

```python
import numpy as np
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.seeds import RandstrobeSeeder
from baclib.seq.models import Seqs

seeder = RandstrobeSeeder(alphabet=Alphabet.MMSEQS, k=10, s=5, w_min=1, w_max=6)
N_BUCKETS, MAX_SEEDS, BATCH_SIZE = 32_768, 65_536, 128


def pack_seed_bag(seqs: Seqs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seeds = seeder(seqs)
    s, e = seeds.active_bounds
    h = seeds.hashes[s:e]  # 64-bit hashes in NumPy
    n = min(len(h), MAX_SEEDS)

    bucket_ids = np.zeros(MAX_SEEDS, dtype=np.int32)
    signs = np.zeros(MAX_SEEDS, dtype=np.float32)
    seg_ids = np.full(MAX_SEEDS, BATCH_SIZE, dtype=np.int32)  # overflow sink bin

    bucket_ids[:n] = (h[:n] % np.uint64(N_BUCKETS)).astype(np.int32)
    signs[:n] = np.where((h[:n] >> np.uint64(63)) != 0, -1.0, 1.0).astype(np.float32)
    seg_ids[:n] = seeds.segment_ids[:n].astype(np.int32)
    return bucket_ids, signs, seg_ids
```

=== ":lucide-lambda: JAX"

    ```python
    import jax
    import jax.numpy as jnp


    @jax.jit
    def embed_bag(bucket_ids: jax.Array, signs: jax.Array, seg_ids: jax.Array, table: jax.Array) -> jax.Array:
        weighted = table[bucket_ids] * signs[:, None]
        pooled = jax.ops.segment_sum(weighted, seg_ids, num_segments=BATCH_SIZE + 1)[:BATCH_SIZE]
        return pooled / jnp.maximum(jnp.linalg.norm(pooled, axis=-1, keepdims=True), 1e-6)
    ```

=== ":lucide-flame: PyTorch"

    ```python
    import torch


    def embed_bag(
        bucket_ids: torch.Tensor, signs: torch.Tensor, seg_ids: torch.Tensor, table: torch.Tensor
    ) -> torch.Tensor:
        weighted = table[bucket_ids.long()] * signs.unsqueeze(-1)
        pooled = torch.zeros((BATCH_SIZE + 1, table.shape[1]), device=table.device, dtype=table.dtype)
        pooled.index_add_(0, seg_ids.long(), weighted)
        pooled = pooled[:BATCH_SIZE]
        return torch.nn.functional.normalize(pooled, dim=-1, eps=1e-6)
    ```

=== ":lucide-apple: MLX"

    ```python
    import mlx.core as mx


    def embed_bag(bucket_ids: mx.array, signs: mx.array, seg_ids: mx.array, table: mx.array) -> mx.array:
        weighted = table[bucket_ids] * signs[:, None]
        pooled = mx.zeros((BATCH_SIZE + 1, table.shape[1]), dtype=table.dtype)
        pooled = pooled.at[seg_ids].add(weighted)[:BATCH_SIZE]
        return pooled / mx.maximum(mx.linalg.norm(pooled, axis=-1, keepdims=True), 1e-6)
    ```

## Bidirected Synteny Graph Neural Network on Plasmids (`Genomes` CSR)

[`Graphs.graph_indices`](../reference/baclib/graph/models/#baclib.graph.models.Graphs.graph_indices), `edge_sources`, and `active_edge_targets` pack a batch of circular plasmid gene-order graphs straight into static GNN tensors:

```python
import numpy as np
from baclib.seq.genome import GeneNode, Genomes

MAX_G, MAX_V, MAX_E = 64, 4_096, 16_384


def pack_genomes_gnn(g: Genomes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nv, ne = g.total_nodes, g.total_nnz
    nt = g.active_node_types

    v_ids = np.zeros(MAX_V, dtype=np.int32)
    v_num = np.zeros((MAX_V, 2), dtype=np.float32)
    v_graph = np.full(MAX_V, MAX_G, dtype=np.int32)

    v_ids[:nv] = GeneNode.ID.extract_array(nt).astype(np.int32)
    v_num[:nv, 0] = np.log1p(GeneNode.LENGTH.extract_array(nt).astype(np.float32) * 4.0)
    v_num[:nv, 1] = GeneNode.IS_PARTIAL.extract_array(nt).astype(np.float32)
    v_graph[:nv] = g.graph_indices.astype(np.int32)

    edges = np.full((2, MAX_E), MAX_V - 1, dtype=np.int32)
    e_feat = np.zeros((MAX_E, 4), dtype=np.float32)

    edges[0, :ne] = g.edge_sources.astype(np.int32)
    edges[1, :ne] = g.active_edge_targets.astype(np.int32)
    e_feat[np.arange(ne), g.edge_orientations] = 1.0
    gaps = g.edge_gaps.astype(np.float32)
    e_feat[:ne, 3] = np.sign(gaps) * np.log1p(np.abs(gaps))
    return v_ids, v_num, v_graph, edges, e_feat
```

=== ":lucide-lambda: JAX"

    ```python
    import jax
    import jax.numpy as jnp


    @jax.jit
    def synteny_gnn_step(
        v_ids: jax.Array,
        v_num: jax.Array,
        v_graph: jax.Array,
        edges: jax.Array,
        e_feat: jax.Array,
        id_emb: jax.Array,
        w_msg: jax.Array,
        w_upd: jax.Array,
    ) -> jax.Array:
        h = jnp.concatenate([id_emb[v_ids], v_num], axis=-1)
        src, dst = edges[0], edges[1]
        msgs = jax.nn.silu(jnp.concatenate([h[src], e_feat], axis=-1) @ w_msg)
        agg = jax.ops.segment_sum(msgs, dst, num_segments=MAX_V)
        h = jax.nn.silu(jnp.concatenate([h, agg], axis=-1) @ w_upd)
        return jax.ops.segment_sum(h, v_graph, num_segments=MAX_G + 1)[:MAX_G]
    ```

=== ":lucide-flame: PyTorch"

    ```python
    import torch
    import torch.nn.functional as F


    def synteny_gnn_step(
        v_ids: torch.Tensor,
        v_num: torch.Tensor,
        v_graph: torch.Tensor,
        edges: torch.Tensor,
        e_feat: torch.Tensor,
        id_emb: torch.Tensor,
        w_msg: torch.Tensor,
        w_upd: torch.Tensor,
    ) -> torch.Tensor:
        h = torch.cat([id_emb[v_ids.long()], v_num], dim=-1)
        src, dst = edges[0].long(), edges[1].long()
        msgs = F.silu(torch.cat([h[src], e_feat], dim=-1) @ w_msg)
        agg = torch.zeros((MAX_V, msgs.shape[-1]), device=h.device, dtype=h.dtype).index_add_(0, dst, msgs)
        h = F.silu(torch.cat([h, agg], dim=-1) @ w_upd)
        out = torch.zeros((MAX_G + 1, h.shape[-1]), device=h.device, dtype=h.dtype)
        return out.index_add_(0, v_graph.long(), h)[:MAX_G]
    ```

=== ":lucide-apple: MLX"

    ```python
    import mlx.core as mx
    import mlx.nn as nn


    def synteny_gnn_step(
        v_ids: mx.array,
        v_num: mx.array,
        v_graph: mx.array,
        edges: mx.array,
        e_feat: mx.array,
        id_emb: mx.array,
        w_msg: mx.array,
        w_upd: mx.array,
    ) -> mx.array:
        h = mx.concatenate([id_emb[v_ids], v_num], axis=-1)
        src, dst = edges[0], edges[1]
        msgs = nn.silu(mx.concatenate([h[src], e_feat], axis=-1) @ w_msg)
        agg = mx.zeros((MAX_V, msgs.shape[-1]), dtype=h.dtype).at[dst].add(msgs)
        h = nn.silu(mx.concatenate([h, agg], axis=-1) @ w_upd)
        return mx.zeros((MAX_G + 1, h.shape[-1]), dtype=h.dtype).at[v_graph].add(h)[:MAX_G]
    ```

## Zero-Reformat Sparse Matrices (`CSRMatrix`)

[`CSRMatrix`](../reference/baclib/math/sparse/#baclib.math.sparse.CSRMatrix) uses standard 3-array [Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) (CSR) layout (`indptr`, `indices`, `values`), so `.to_jax()`, `.to_torch()`, and `.to_mlx()` hand straight into sparse matrix operators:

=== ":lucide-lambda: JAX"

    ```python
    import jax.numpy as jnp
    from jax.experimental.sparse import BCSR
    from baclib.math.sparse import CSRMatrix


    def csr_to_bcsr(csr: CSRMatrix) -> BCSR:
        t = csr.to_jax()
        return BCSR((t.values.astype(jnp.float32), t.indices, t.indptr), shape=csr.shape)
    ```

=== ":lucide-flame: PyTorch"

    ```python
    import torch
    from baclib.math.sparse import CSRMatrix


    def csr_to_torch_sparse(csr: CSRMatrix, device: str = "cpu") -> torch.Tensor:
        t = csr.to_torch(device=device)
        return torch.sparse_csr_tensor(t.indptr, t.indices, t.values.float(), size=csr.shape, device=device)
    ```

=== ":lucide-apple: MLX"

    ```python
    import mlx.core as mx
    import numpy as np
    from baclib.math.sparse import CSRMatrix


    def csr_spmv_mlx(csr: CSRMatrix, x: mx.array) -> mx.array:
        t = csr.to_mlx()
        rows = mx.array(np.repeat(np.arange(csr.n_rows, dtype=np.int32), np.diff(csr.indptr)))
        out = mx.zeros((csr.n_rows,), dtype=t.values.dtype)
        return out.at[rows].add(t.values * x[t.indices])
    ```
