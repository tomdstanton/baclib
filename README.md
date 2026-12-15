<div align="center">
  <h1>baclib</h1>
  <p><b>A high-performance Python library for microbial genomics</b></p>
</div>

---

## Introduction

### History

`baclib` is a formalisation of high-performance 

[blog-post](https://tomdstanton.com/blog/columnar-bioinformatics)

### Goals

### Why `baclib`?

#### Designed for researchers

`baclib` replaces UNIX-piped, Slurm-scheduled, dependency-hell bioinformatic pipelines with a few lines of code
so you can skip the Snakemake workflow and start asking _interesting_ questions about your data.


### Why not `baclib`?

#### Optimised for prokaryotes

#### Thinking in columns

`baclib` is designed around Arrow-like paradigms, which can be tricky to grasp if you are used to working with Excel 
or Biopython.

## Design

### Columnar-first

### Rust core

### Vendored tools

IMO `pyrodigal` and `pyhmmer` are two of my favourite and most-used Python libraries for bioinformatics. Made by the
ever-brilliant Martin Larrade, these libraries are masterclasses in creating high-performance, accessible bindings
to popular bioinformatics tools, and are especially useful for microbial genomics.

Despite their performance, they are tailored for scalar, procedural programming, and while they will still work with
`baclib`, they are not optimised for the `Batch` paradigms. To solve this, we vendored both Prodigal and HMMER C
libraries and provide optimised, SIMD `GeneFinder` and `HmmAligner` implementations.

## Examples

### ML Workflows with `baclib` + JAX

#### Out-of-Core Sequence Transformer / CNN DataLoader (`BatchStore` + `Alphabet.kmer_lut`)

```python
import jax
import jax.numpy as jnp
import numpy as np
from baclib.io.store import BatchStore
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs

PAD_ID = 21  # 0..19 = canonical AAs, 20 = X/unknown, 21 = <PAD>


def tokenize_padded(batch: Seqs, max_len: int = 512) -> tuple[jax.Array, jax.Array]:
    b = len(batch)
    out = np.full((b, max_len), PAD_ID, dtype=np.uint8)
    s, e = batch.active_bounds
    flat_toks = Alphabet.AMINO.kmer_lut[batch.seqs[s:e]]  # vectorized ASCII -> 0..20

    # Scatter ragged tokens into static (B, max_len) matrix without Python char loops
    clipped_lens = np.minimum(batch.lengths, max_len)
    row_idx = Seqs.expand_offsets_u32(Seqs.lengths_to_offsets(clipped_lens), clipped_lens)
    starts_per_tok = np.repeat(batch.offsets - s, clipped_lens)
    # Keep prefix up to max_len per sequence
    src_pos = np.arange(len(row_idx), dtype=np.int32) - np.repeat(
        Seqs.lengths_to_offsets(clipped_lens), clipped_lens
    )
    out[row_idx, src_pos] = flat_toks[starts_per_tok + src_pos]
    mask = np.arange(max_len, dtype=np.int32)[None, :] < clipped_lens[:, None]
    return jax.device_put(out), jax.device_put(mask)


@jax.jit
def forward_pooled(tokens: jax.Array, mask: jax.Array, embed_w: jax.Array) -> jax.Array:
    x = embed_w[tokens] * mask[..., None]  # (B, L, D)
    return x.sum(axis=1) / jnp.maximum(mask.sum(axis=1, keepdims=True), 1)


with BatchStore.open("proteins.bacz", Seqs) as store:
    w = jax.random.normal(jax.random.key(0), (22, 128))
    for seq_batch in store.iter_batches(batch_size=256):
        toks, attn_mask = tokenize_padded(seq_batch, max_len=512)
        reps = forward_pooled(toks, attn_mask, w)
```

#### Padding-Free Ragged Strobemer / Syncmer Classifier (`RandstrobeSeeder` + `segment_sum`)

```python
import jax
import jax.numpy as jnp
import numpy as np
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.seeds import RandstrobeSeeder
from baclib.seq.models import Seqs

seeder = RandstrobeSeeder(alphabet=Alphabet.MMSEQS, k=10, s=5, w_min=1, w_max=6)
N_BUCKETS = 32_768
MAX_SEEDS = 65_536  # static capacity bucket so @jax.jit compiles once
BATCH_SIZE = 128


def pack_seed_bag(seqs: Seqs) -> tuple[jax.Array, jax.Array, jax.Array]:
    seeds = seeder(seqs)
    s, e = seeds.active_bounds
    h = seeds.hashes[s:e]  # uint64 in NumPy (before JAX 32-bit truncation!)
    n = min(len(h), MAX_SEEDS)

    bucket_ids = np.zeros(MAX_SEEDS, dtype=np.int32)
    signs = np.zeros(MAX_SEEDS, dtype=np.float32)
    seg_ids = np.full(MAX_SEEDS, BATCH_SIZE, dtype=np.int32)  # dummy overflow bin

    bucket_ids[:n] = (h[:n] % np.uint64(N_BUCKETS)).astype(np.int32)
    signs[:n] = np.where((h[:n] >> np.uint64(63)) != 0, -1.0, 1.0).astype(np.float32)
    seg_ids[:n] = seeds.seq_indices[:n].astype(np.int32)
    return jax.device_put(bucket_ids), jax.device_put(signs), jax.device_put(seg_ids)


@jax.jit
def embed_bag(
    bucket_ids: jax.Array, signs: jax.Array, seg_ids: jax.Array, table: jax.Array
) -> jax.Array:
    weighted = table[bucket_ids] * signs[:, None]
    pooled = jax.ops.segment_sum(weighted, seg_ids, num_segments=BATCH_SIZE + 1)[:BATCH_SIZE]
    return pooled / jnp.maximum(jnp.linalg.norm(pooled, axis=-1, keepdims=True), 1e-6)
```

#### Bidirected Synteny Graph Neural Network on Plasmids (`GeneFinder` $\to$ `Genomes` CSR)

```python
import jax
import jax.numpy as jnp
import numpy as np
from baclib.seq.gene import GeneFinder
from baclib.seq.genome import GeneNode, Genomes
from baclib.seq.models import Seqs

MAX_G, MAX_V, MAX_E = 64, 4_096, 16_384


def pack_genomes_gnn(g: Genomes) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    nv, ne, ng = g.total_nodes, g.total_nnz, len(g)
    nt = g.active_node_types

    # Node features: [orthogroup_id, log1p(len_aa), is_partial]
    v_ids = np.zeros(MAX_V, dtype=np.int32)
    v_num = np.zeros((MAX_V, 2), dtype=np.float32)
    v_graph = np.full(MAX_V, MAX_G, dtype=np.int32)  # dummy graph MAX_G swallows padding

    v_ids[:nv] = GeneNode.ID.extract_array(nt).astype(np.int32)
    v_num[:nv, 0] = np.log1p(GeneNode.LENGTH.extract_array(nt).astype(np.float32) * 4.0)
    v_num[:nv, 1] = GeneNode.IS_PARTIAL.extract_array(nt).astype(np.float32)
    v_graph[:nv] = np.repeat(np.arange(ng, dtype=np.int32), g.node_lengths)

    # Edge indices + [codirectional/convergent/divergent one-hot, signed log-gap]
    src = np.full(MAX_E, MAX_V - 1, dtype=np.int32)
    dst = np.full(MAX_E, MAX_V - 1, dtype=np.int32)
    e_feat = np.zeros((MAX_E, 4), dtype=np.float32)

    src[:ne] = g.edge_sources.astype(np.int32)
    dst[:ne] = g.active_edge_targets.astype(np.int32)
    orient = g.edge_orientations  # 0=CODIRECTIONAL, 1=CONVERGENT, 2=DIVERGENT
    e_feat[np.arange(ne), orient] = 1.0
    gaps = g.edge_gaps.astype(np.float32)
    e_feat[:ne, 3] = np.sign(gaps) * np.log1p(np.abs(gaps))

    return jax.device_put((v_ids, v_num, v_graph, jnp.stack([src, dst]), e_feat))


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
    h = jnp.concatenate([id_emb[v_ids], v_num], axis=-1)  # (MAX_V, D)
    src, dst = edges[0], edges[1]
    msgs = jax.nn.silu(jnp.concatenate([h[src], e_feat], axis=-1) @ w_msg)
    agg = jax.ops.segment_sum(msgs, dst, num_segments=MAX_V)
    h = jax.nn.silu(jnp.concatenate([h, agg], axis=-1) @ w_upd)
    return jax.ops.segment_sum(h, v_graph, num_segments=MAX_G + 1)[:MAX_G]  # (MAX_G, D_out)


# End-to-end from raw plasmid FASTA sequences -> circular Prodigal -> Genomes CSR -> JAX GNN:
# genes = GeneFinder(meta=True).find(plasmid_seqs, circular=True)
# genomes = genes.to_genomes(plasmid_seqs, circular=True, per_contig=True).with_ids(orthogroups)
```

#### Zero-Reformat Sparse Operators (`CSRMatrix` $\to$ `BCSR`) & Optional PyTree Registration

```python
import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCSR
from baclib.interval import Intervals
from baclib.math.sparse import CSRMatrix

# 1. Zero-reformat CSRMatrix -> JAX BCSR
def csr_to_jax(csr: CSRMatrix) -> BCSR:
    return BCSR(
        (
            jnp.asarray(csr.values, dtype=jnp.float32),
            jnp.asarray(csr.indices, dtype=jnp.int32),
            jnp.asarray(csr.indptr, dtype=jnp.int32),
        ),
        shape=csr.shape,
    )

# 2. Register a numeric baclib Batch directly as a JAX PyTree (works inside @jax.jit / jax.vmap)
jax.tree_util.register_dataclass(
    Intervals,
    data_fields=("starts", "ends", "strands"),
    meta_fields=(),
)
```

## Disclaimer

Whilst the core architecture of `baclib` was painstakingly designed by a [human][author1] over many years - the Rust
kernels and some of the NumPy math were developed with the help of LLM agents with a large amount of scrutiny and
micro-management.

[author1](tomdstanton.com)
[docs](ttps://tomdstanton.github.io/baclib)

