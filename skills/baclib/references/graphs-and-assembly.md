# Graphs, Assembly & Metabolic Pathways

baclib represents multi-graph datasets, bidirected assembly graphs, and metabolic networks in a unified block-diagonal [Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) (CSR) [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) (SoA) batch layout backed by [NumPy](https://numpy.org/) and [Rust](https://www.rust-lang.org/) [Rayon](https://github.com/rayon-rs/rayon) kernels.

## Core Graph Containers & Topology

- `baclib.graph.models.Node` (32-bit) and `baclib.graph.models.Edge` (64-bit) are immutable `baclib.bitfield.BitPacked` integer primitives. `Edge` packs `DIRECTED` (bit 0), `WEIGHT` (bits 1 to 31), and 16-bit local endpoints `SOURCE` (bits 32 to 47) and `TARGET` (bits 48 to 63).
- `baclib.graph.models.Graphs` packs multiple graphs into five contiguous unsigned 32-bit arrays (`node_types`, `node_offsets`, `edge_indptr`, `edge_targets`, `edge_types`). Slicing `graphs[a:b]` is zero-copy; active projections (`active_node_types`, `active_edge_targets`, `total_nodes`, `total_edges`) restrict to the slice.
- Indexing `graphs[i]` yields a zero-copy `baclib.graph.models.Graph` cursor with local 0-based `edge_indptr` and `edge_targets`.

| Operation | Signature & Output |
| :--- | :--- |
| Build from COO or CSR | `Graphs.from_coo(num_nodes, sources, targets, edge_types=None, *, node_types=None, directed=True, expand_undirected=True)` and `Graphs.from_csr(csr, *, node_types=None, directed=True, weight_scale=1.0)` |
| Export sparse matrix | `graphs.to_csr(*, symmetrize=False, weighted=True, sum_duplicates=False, drop_self_loops=False)` returning `baclib.math.sparse.CSRMatrix` |
| Connectivity | `graphs.connected_components()` and `graphs.strongly_connected_components()` returning `(n_components, local_labels)` |
| Induced subgraphs | `graphs.subgraph(nodes, ...)` (one graph per input record) and `graphs.subgraphs(subsets=None, ...)` (one record per subset or per weakly connected component when `subsets=None`) |
| Quotient collapse | `graphs.quotient(node_mask=None, *, accumulate_weights=False)` collapsing equivalent masked `node_types` into a `baclib.graph.models.QuotientGraphs` batch (`node_counts`, `graph_counts`, `source_counts`) |

## Graph Walkers, Clustering & Attributed Matching

Every graph walker (`baclib.graph.walks.GraphWalker`), community clusterer (`baclib.graph.clustering.GraphClusterer`), and matcher (`baclib.graph.matching.SparseFAQ`) is a keyword-only `baclib.pipeline.Tool` invoked via `__call__`. All four walkers support both directed `Graphs` and bidirected `Assemblies` / `Genomes`, and stream via `.stream()` and `.to_store()`.

| Engine | Module Symbol | Purpose & Key Parameters |
| :--- | :--- | :--- |
| Non-branching | `baclib.graph.walks.NonBranchingWalker` | Partitions vertices into maximal 1-to-1 chains and pure cycles (`deduplicate_twins=True`); produces unitigs on assembly graphs |
| Walk-safe | `baclib.graph.walks.SafeWalker` | Enumerates maximal walk-safe walks via macro-arc compaction and a [KMP](https://en.wikipedia.org/wiki/Knuth%E2%80%93Morris%E2%80%93Pratt_algorithm) SCC oracle (`cover="edges" \| "nodes"`, `close_tips=True`); produces omnitigs |
| Minimum Eulerian | `baclib.graph.walks.EulerianWalker` | Minimum disjoint [Eulerian](https://en.wikipedia.org/wiki/Eulerian_path) trails via degree balancing and Hierholzer (`cover="edges" \| "nodes"`); produces eulertigs |
| Minimum-cost postman | `baclib.graph.walks.PostmanWalker` | Open [Chinese postman](https://en.wikipedia.org/wiki/Chinese_postman_problem) cover duplicating short paths below `break_cost` (`max_hops=64`, optional `node_weights=`); produces matchtigs |
| Leiden communities | `baclib.graph.clustering.LeidenClusterer` | Three-phase multi-level [Leiden](https://en.wikipedia.org/wiki/Leiden_algorithm) optimization under `"modularity"` or `"cpm"` (`resolution=1.0`, `theta=0.01`, `seed=42`); score any partition with `GraphClusterer.modularity(graphs, clusters)` |
| Markov clustering | `baclib.graph.clustering.MarkovClusterer` | Sparse column-pruned [MCL](https://en.wikipedia.org/wiki/Markov_cluster_algorithm) flow clustering (`inflation=2.0`, `loop_weight=1.0`, `max_neighbors=250`, `prune_threshold=1e-4`) |
| Greedy star cover | `baclib.graph.clustering.GreedyCoverClusterer` | Degree- or `priorities`-ordered greedy dominating-set cover (`symmetrize=True`) returning `baclib.math.clustering.Clusters` with star `representatives` |
| Attributed matching | `baclib.graph.matching.SparseFAQ` | [Frank-Wolfe](https://en.wikipedia.org/wiki/Frank%E2%80%93Wolfe_algorithm) sparse [Quadratic Assignment Problem](https://en.wikipedia.org/wiki/Quadratic_assignment_problem) matcher supporting `similarity`, `label_similarity`, pinned `seeds`, and `candidates`; returns `baclib.graph.matching.GraphMatchings` (exportable via `.to_csr(...)`) |

### Example 1: Graph Topology, Clustering, Walks, and SparseFAQ Matching

```python
import numpy as np
from baclib.graph.clustering import (
    GraphClusterer,
    GreedyCoverClusterer,
    LeidenClusterer,
    MarkovClusterer,
)
from baclib.graph.matching import SparseFAQ
from baclib.graph.models import Graphs
from baclib.graph.walks import EulerianWalker, NonBranchingWalker, PostmanWalker, SafeWalker

# Two 3-node cliques connected by one weak bridge (6 nodes total)
g_comm = Graphs.from_coo(
    6,
    sources=[0, 0, 1, 3, 3, 4, 2],
    targets=[1, 2, 2, 4, 5, 5, 3],
    directed=False,
)
leiden_part = LeidenClusterer(resolution=1.0, seed=7)(g_comm)
mcl_part = MarkovClusterer(inflation=2.0)(g_comm)
q_val = GraphClusterer.modularity(g_comm, leiden_part)
assert len(leiden_part) == 2 and len(mcl_part) == 2 and float(q_val[0]) > 0.3

# Split into subgraphs per community and verify connected_components, CSR export, and greedy cover
n_comp, comp_ids = g_comm.connected_components()
assert int(n_comp[0]) == 1 and len(comp_ids) == 6
sub = g_comm.subgraphs(leiden_part)
assert len(sub) == 2 and sub.to_csr(weighted=False).shape == (6, 6)
assert sub.connected_components()[0].tolist() == [1, 1]
greedy = GreedyCoverClusterer()(sub, priorities=np.array([10, 50, 20, 40, 15, 5], dtype=np.int64))
assert len(greedy) == 2

# Walkers over a directed X-repeat graph: (0, 1) -> 2 -> (3, 4)
x_graph = Graphs.from_coo(5, [0, 1, 2, 2], [2, 2, 3, 4], directed=True)
nb = NonBranchingWalker()(x_graph)
eul = EulerianWalker(cover="nodes")(x_graph)
pm = PostmanWalker(cover="nodes", break_cost=3)(x_graph, node_weights=np.array([5, 5, 1, 5, 5], dtype=np.int32))
safe = SafeWalker(cover="edges")(Graphs.from_coo(6, [0, 4, 1, 2, 2, 3, 5], [1, 1, 2, 3, 5, 4, 0], directed=True))
assert len(nb) == 5 and len(eul) == 3 and len(pm) == 2 and len(safe) >= 1

# Quotient collapse and attributed graph matching on permuted 3-gene operons
op1 = Graphs.from_coo(3, [0, 1], [1, 2], node_types=[10, 20, 30], directed=True)
op2 = Graphs.from_coo(3, [2, 0], [0, 1], node_types=[20, 30, 10], directed=True)
quot = Graphs.concat([op1, op2]).quotient()
assert quot.total_nodes == 3 and quot.graph_counts.tolist() == [2, 2, 2]

matchings = SparseFAQ(max_iter=20)(op1, op2)
assert len(matchings) == 1
assert matchings[0].query_nodes.tolist() == [0, 1, 2]
assert matchings[0].target_nodes.tolist() == [2, 0, 1]
assert matchings.to_csr(1, 1).nnz == 1
```

## Assembly Graphs, Short/Long-Read Assemblers & GFA IO

- `baclib.seq.assembly.Assemblies` extends `Graphs` with bidirected [GFA](https://gfa-spec.github.io/GFA-spec/) v1.0/v1.1 contig graphs (`baclib.seq.assembly.ContigNode` packing `IS_TIP`, `IS_BRANCH`, `IS_CYCLE`, `IS_PLACEHOLDER`; `baclib.seq.assembly.ContigEdge` packing `SRC_REV`, `TGT_REV`, `WEIGHT`), aligned `edge_cigars` (`baclib.seq.align.cigar.Cigars`), `paths` (`baclib.graph.walks.Walks`), `depths`, `kmer_counts`, and optional `color_sets` (`baclib.coloring.ColorSets`).
- Compute per-contig GC fractions via `asms.gc_contents()`, check circular replicons with `asms.is_circular_nodes`, populate paths with `asms.with_walks(walker)`, and project annotated features or ORFs across contig overlap links into `baclib.seq.genome.Genomes` via `asms.to_genomes(...)`.
- `baclib.seq.assembly.Assembler` builds compacted (and optionally colored via `color_by="record"` or `"run"`) bidirected [de Bruijn](https://en.wikipedia.org/wiki/De_Bruijn_graph) graphs for `k` in 1 to 128 (odd `k` required when `canonical=True`), with `min_count`, `min_base_qual`, `max_tip_len`, `max_bubble_len`, `max_bubble_depth_ratio`, and `min_depth` pruning.
- `baclib.seq.assembly.SeederAssembler` performs homopolymer-compressed (`homopolymer_compress=True`) seed-space de Bruijn assembly (mDBG) using `baclib.seq.kmers.seeds.SyncmerSeeder` or `baclib.seq.kmers.seeds.MinimizerSeeder` for HiFi and Q20+ ONT long reads, restoring base-space run-length consensus and exact overlap [CIGAR](https://samtools.github.io/hts-specs/SAMv1.pdf) links.
- `baclib.seq.assembly.WalkSpeller` is a streamable `Pipeline[Assemblies, Seqs]` that resolves walks (`NonBranchingWalker`, `SafeWalker`, `EulerianWalker`, `PostmanWalker`, or `walker=None` for pre-populated `paths`) and stitches oriented contig sequences while trimming link and circular wrap-around overlaps.
- Load and serialize GFA v1.0/v1.1 via `baclib.io.gfa.GfaReader` (`parse_bytes`, `expand_twins=True`) and `baclib.io.gfa.GfaWriter` (`to_bytes`, `version=b"1.1"`, `deduplicate_twins=True`, `write_walks=False`).

### Example 2: Colored Short-Read Assembly, Long-Read mDBG, WalkSpeller & GFA Round-Trip

```python
import numpy as np
from baclib.graph.walks import PostmanWalker
from baclib.io.gfa import GfaReader, GfaWriter
from baclib.seq.assembly import Assembler, SeederAssembler, WalkSpeller
from baclib.seq.models import Seqs

# 1. Colored compacted de Bruijn graph across two diverging KL1/KL2 alleles
flank_l = b"ATGCCGTTAGCAATGCTTACCGAT"
flank_r = b"GCTACGTAGTCGAATGTCGTAGCA"
alleles = Seqs.from_parts(
    [b"KL1", b"KL2"],
    [flank_l + b"CCGATAGTCAGTCATCGATG" + flank_r, flank_l + b"TTGCACGTAGGCTAGCTTCA" + flank_r],
)
cdbg = Assembler(k=15, color_by="record")(alleles)
assert cdbg.is_colored and cdbg.color_names.tolist() == [b"KL1", b"KL2"]
assert cdbg.total_nodes == 4
gc = cdbg.gc_contents()
assert len(gc) == 4 and bool(np.all((gc > 0.3) & (gc < 0.7)))

# Spell matchtigs with WalkSpeller and round-trip graph bytes through GFA v1.1
spelled = WalkSpeller(walker=PostmanWalker())(cdbg)
assert len(spelled) == 2
gfa_bytes = GfaWriter.to_bytes(cdbg.with_walks(), version=b"1.1")
rt = GfaReader.parse_bytes(gfa_bytes)
assert rt.total_nodes == cdbg.total_nodes and len(rt.paths) > 0

# 2. Homopolymer-compressed seed-space long-read assembly (mDBG) piped to WalkSpeller
ref = Seqs.random(n_seqs=1, length=3000, seed=7)
long_reads = Seqs.concat([ref, ref.reverse_complement(), ref])
long_tigs = (SeederAssembler(k=5, min_count=2, homopolymer_compress=True) | WalkSpeller())(long_reads)
assert len(long_tigs) == 1 and len(long_tigs[0].seq) > 2900
```

## Metabolic Pathways & DNF Enzyme Catalogs

- `baclib.graph.pathway.MetaboliteNode` packs `KIND` (`baclib.graph.pathway.MetaboliteKind`), `ROLE` (`baclib.graph.pathway.MetaboliteRole`), `IS_BRANCH_POINT`, and 20-bit `MOL_ID` (with `MetaboliteNode.SPECIES_MASK` matching species independently of local role).
- `baclib.graph.pathway.ReactionEdge` packs `TRANSITION_ROLE` (`baclib.graph.pathway.TransitionRole`), `STOICHIOMETRY`, `CATALYST_ROLE`, `IS_SPONTANEOUS`, 16-bit `REACTION_ID`, and 4-bit `WEIGHT`.
- `baclib.graph.pathway.ReactionCatalog` compiles [KEGG](https://www.genome.jp/kegg/) and [MetaCyc](https://metacyc.org/) boolean enzyme rules into a two-level CSR [Disjunctive Normal Form](https://en.wikipedia.org/wiki/Disjunctive_normal_form) (DNF) table (`ReactionCatalog.parse_dnf_bytes` + `ReactionCatalog.from_dnf`). Calling `catalog(catalysts)` evaluates all reactions in Rust; `ReactionCatalog.merge` deduplicates vocabularies across batches.
- `baclib.graph.pathway.Pathways` (cursor `baclib.graph.pathway.Pathway`, keyed by `codes`) shares `compound_codes` and `reactions` across batched pathways, exposing `Pathways.UBIQUITOUS_COFACTORS`, parallel `completeness(catalysts, *, active_roles=None, main_only=True)`, and AND-coupled multi-substrate network expansion `scope(seed_molecules=None, *, catalysts=None, active_roles=None, ignore_cofactors=True)`.

### Example 3: DNF ReactionCatalog, Pathway Completeness & Metabolic Scope

```python
import numpy as np
from baclib.graph.pathway import (
    MetaboliteNode,
    MetaboliteRole,
    Pathway,
    Pathways,
    ReactionCatalog,
    ReactionEdge,
)

# Parse KEGG-style DNF rules: '+' is AND (complex), ',' is OR (isoenzyme), '-' is optional
r1_clauses = ReactionCatalog.parse_dnf_bytes(b"K00844")
r2_clauses = ReactionCatalog.parse_dnf_bytes(b"(K00161+K00162, K00163) -K00164")
cat = ReactionCatalog.from_dnf(
    reaction_codes=[b"R00200", b"R00201"],
    reaction_complexes=[r1_clauses, r2_clauses],
)
assert cat([b"K00844", b"K00161"]).tolist() == [True, False]
assert cat([b"K00844", b"K00161", b"K00162"]).tolist() == [True, True]

# Two-step pathway M00001: C00031 --R00200--> C00022 --R00201--> C00024
pw = Pathway(
    nodes=[
        MetaboliteNode(mol_id=0, role=MetaboliteRole.PRECURSOR),
        MetaboliteNode(mol_id=1, role=MetaboliteRole.INTERMEDIATE),
        MetaboliteNode(mol_id=2, role=MetaboliteRole.PRODUCT),
    ],
    edges=[
        ReactionEdge(0, 1, reaction_id=0),
        ReactionEdge(1, 2, reaction_id=1),
    ],
    code=b"M00001",
    name=b"Core module",
    compound_codes=[b"C00031", b"C00022", b"C00024"],
    reactions=cat,
).to_batch()

assert isinstance(pw, Pathways) and b"M00001" in pw
assert np.isclose(pw.completeness([b"K00844"])[0], 0.5)
assert np.isclose(pw.completeness([b"K00844", b"K00163"])[0], 1.0)

# Scope expansion halts at C00022 when R00201 lacks a complete complex, and reaches C00024 when satisfied
partial_reach = pw.scope([b"C00031"], catalysts=[b"K00844", b"K00161"])
full_reach = pw.scope([b"C00031"], catalysts=[b"K00844", b"K00161", b"K00162"])
assert partial_reach.tolist() == [True, True, False]
assert full_reach.tolist() == [True, True, True]
```
