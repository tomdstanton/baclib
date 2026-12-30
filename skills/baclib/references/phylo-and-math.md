# Phylogenetics, Resampling & Sparse Math

Phylogenetic trees, evolutionary distance matrices, clade-support resampling, partition validation, and [GraphBLAS](https://graphblas.org/)-style sparse linear/tropical algebra in baclib share a [Compressed Sparse Row (CSR)](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) representation backed by parallel [Rust](https://www.rust-lang.org/) and [Rayon](https://github.com/rayon-rs/rayon) kernels over immutable [NumPy](https://numpy.org/) buffers.

## API Overview

| Symbol | Role & Key Parameters |
| :--- | :--- |
| `baclib.phylo.models.DistanceMatrices` | Dense or sparse upper-triangular symmetric distance matrices (`from_dense`, `from_upper_coo`, `from_csr`, `to_dense`, `to_csr`) |
| `baclib.phylo.models.PhyloTrees` | CSR batch of bit-packed phylogenetic/taxonomic trees (`from_parents`, `patristic_distances`, `mrca`, `lineage`, `induce`, `root_at_midpoint`, `root_at_outgroup`, `collapse_to_rank`) |
| `baclib.phylo.likelihood.ResidueModel` | Reversible CTMC substitution model over any `Alphabet` (`JC69`, `K80`, `HKY85`, `GTR`, `from_substitution_matrix`, `with_frequencies`, `transition_matrix`) |
| `baclib.phylo.ranks.TaxonomicRank` | 6-bit ordered Linnaean + microbial rank `IntEnum` (`DOMAIN` to `ISOLATE`, `from_str`) |
| `baclib.io.newick.NewickReader` | Iterative [Newick](https://en.wikipedia.org/wiki/Newick_format) parser (`parse_with_taxa`, `parse_bytes`) and serializer `baclib.io.newick.NewickWriter` (`to_bytes`) |
| `baclib.phylo.inference.UPGMA` | O(N^2) ultrametric [UPGMA](https://en.wikipedia.org/wiki/UPGMA) tree inference (`missing_distance`) |
| `baclib.phylo.inference.NeighborJoining` | O(N^3) Saitou-Nei [Neighbor joining](https://en.wikipedia.org/wiki/Neighbor_joining) (`root_midpoint=True`, `missing_distance`) |
| `baclib.phylo.inference.RobinsonFoulds` | O(N) Zobrist-hashed [Robinson-Foulds metric](https://en.wikipedia.org/wiki/Robinson%E2%80%93Foulds_metric) (`normalize`, `unrooted`) |
| `baclib.math.resampling.Bootstrap` | [Bootstrapping](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)) pipeline (`axis="records"`, `"elements"`, `"columns"`, or `"seeds"`, `n_replicates`, `fraction`, `seed`) |
| `baclib.math.resampling.Jackknife` | Order-preserving [Jackknife resampling](https://en.wikipedia.org/wiki/Jackknife_resampling) (`axis`, `fraction`, `drop`, `n_replicates`, `seed`) |
| `baclib.phylo.inference.SupportAnnotator` | Stamps replicate split frequencies (0 to 100) onto reference `PhyloTrees` (`unrooted=True`) |
| `baclib.phylo.inference.PhyloSupport` | End-to-end support pipeline pairing `estimator` + `resampler` ([Mashtree](https://github.com/lskatz/mashtree)-style) |
| `baclib.math.clustering.Clusters` | Ragged partition container (`from_labels`, `cluster_ids`, `compare`, `compare_labels`) returning `baclib.math.clustering.PartitionComparisons` |
| `baclib.math.sparse.CSRMatrix` | Immutable CSR matrix (`from_coo`, `from_dense`, `bmat`, `@`, `normalize_similarity`, `connected_components`, `strongly_connected_components`, `shortest_paths`) |
| `baclib.math.sparse.Semiring` | Static GraphBLAS namespaces: `baclib.math.sparse.PlusTimes`, `baclib.math.sparse.MinPlus`, `baclib.math.sparse.MaxPlus`, `baclib.math.sparse.MaxMin` |

## Distance Matrices, Trees, Ranks & Newick IO

- **Distance matrices**: `DistanceMatrices` stores strictly upper-triangular pairs (i < j) with lossless float64 weights plus bit-packed leaf `taxon_ids` and `ranks`. Construct from 2D/3D arrays via `DistanceMatrices.from_dense(..., max_distance=...)` or sparse triplets via `DistanceMatrices.from_upper_coo(...)`, and materialize with `.to_dense(0)` or `.to_csr()`.
- **Phylogenetic trees and taxonomic ranks**: `PhyloTrees` packs `is_leaf`, `is_root`, 6-bit `TaxonomicRank`, 7-bit `support` (0 to 100, or 127 unannotated), and 17-bit `taxon_id` into 32-bit `baclib.phylo.models.PhyloNode` words and stores double-precision evolutionary branch lengths in `PhyloTrees.branch_lengths`. Query structure in linear time via `.euler_tour()`, `.mrca(nodes)`, `.lineage(node)`, `.induce(nodes)`, `.patristic_distances(tips_only=True)`, `.root_at_midpoint()`, `.root_at_outgroup(...)`, and `.collapse_to_rank(TaxonomicRank.SPECIES)`.
- **Newick round-tripping**: Parse trees and discover their 1-based taxon vocabulary via `NewickReader.parse_with_taxa(raw)` and serialize via `NewickWriter.to_bytes(trees, taxa=taxa, include_branch_lengths=True, include_support=True)`.
- **Substitution models**: Use `baclib.phylo.likelihood.ResidueModel` singletons (`ResidueModel.JC69`, `ResidueModel.K80`, `ResidueModel.HKY85`, `ResidueModel.GTR`), parameterized factories (`.jc69`, `.k80`, `.hky85`, `.gtr`), `.with_frequencies(seqs)` for empirical alignment frequencies, or `.from_substitution_matrix(SubstitutionMatrix.BLOSUM62)` to obtain unit-flux spectral models and exact vectorized transition probability matrices via `.transition_matrix(t)`.

## Tree Inference, Robinson-Foulds & Resampling Support

- **Tree inference and discordance**: Pass any `DistanceMatrices` batch into `UPGMA()` (ultrametric) or `NeighborJoining(root_midpoint=True)` (additive, unequal rates) to obtain `PhyloTrees`. Compare gene trees (dnaA, recA, wzy) or replicates with `RobinsonFoulds(normalize=True, unrooted=True)(forest)`.
- **Resampling axes**: `Bootstrap` (with replacement) and `Jackknife` (Knuth Algorithm S without replacement, keeping sorted `Sketches` strictly sorted) operate across `"records"`, `"elements"`, `"columns"`, and `"seeds"`. When wrapping a `ChainPipeline` whose trailing stages are streamable (such as `SketchDistancer() | NeighborJoining()`), replicates are concatenated so the trailing Rust stage evaluates all replicates in one parallel batch.
- **Clade support**: Wrap any unary tree-inference pipeline in `PhyloSupport(estimator=..., resampler=...)` to infer the primary tree, generate replicate trees, and project rounded 0 to 100 split frequencies via `SupportAnnotator`. Use `Bootstrap(axis="seeds", ...)` for multi-seed sketching support or `Jackknife(axis="elements", fraction=0.5, ...)` for Mashtree-style 50% hash jackknifing.

## Partition Comparisons & GraphBLAS CSR Semirings

- **Partitions and validation**: `Clusters` stores cluster `representatives`, flat `members`, `offsets`, and `lengths`. Call `truth.compare(pred)` or `Clusters.compare_labels(y_true, y_pred)` to get a `PartitionComparisons` batch containing split-join errors, purity, BCubed F1, homogeneity, completeness, V-measure, [Adjusted Rand index](https://en.wikipedia.org/wiki/Rand_index#Adjusted_Rand_index) (`aris`), and Fowlkes-Mallows index (`fmis`).
- **CSR semirings**: `CSRMatrix` supports standard arithmetic (`+`, `-`, `*`, `@`) plus four static `Semiring` namespaces exposing `.spmv`, `.spmm`, and `.spgemm`: `PlusTimes` (`+`, `*`), `MinPlus` (`min`, `+`, tropical shortest paths), `MaxPlus` (`max`, `+`, longest/Viterbi paths), and `MaxMin` (`max`, `min`, bottleneck capacity paths).

## Examples

### Distance Matrices, UPGMA / Neighbor Joining, Robinson-Foulds & Newick

```python
import numpy as np
from baclib.io.newick import NewickReader, NewickWriter
from baclib.phylo.inference import NeighborJoining, RobinsonFoulds, UPGMA
from baclib.phylo.likelihood import ResidueModel
from baclib.phylo.models import DistanceMatrices, PhyloTrees
from baclib.phylo.ranks import TaxonomicRank
from baclib.seq.align.score import SubstitutionMatrix

# Dense additive distance matrix across four bacterial strains
d = np.array(
    [
        [0.0, 0.2, 0.6, 0.6],
        [0.2, 0.0, 0.6, 0.6],
        [0.6, 0.6, 0.0, 0.4],
        [0.6, 0.6, 0.4, 0.0],
    ]
)
taxa = [b"GCF_000005845.2", b"NC_000913.3", b"NZ_CP031107.1", b"KL1_ref"]
dm_dense = DistanceMatrices.from_dense(d, taxon_ids=[1, 2, 3, 4])
dm_sparse = DistanceMatrices.from_upper_coo(4, [0, 2], [1, 3], [0.2, 0.4], taxon_ids=[1, 2, 3, 4])
assert np.isnan(dm_sparse.to_dense(0)[0, 2])

t_upgma = UPGMA()(dm_dense)
t_nj = NeighborJoining(root_midpoint=True)(dm_dense)
assert np.allclose(t_nj.patristic_distances(tips_only=True).to_dense(0), d, atol=1e-2)

# Unrooted Robinson-Foulds confirms identical bipartitions
rf = RobinsonFoulds(normalize=True, unrooted=True)(PhyloTrees.concat([t_upgma, t_nj])).to_dense(0)
assert float(rf[0, 1]) == 0.0

# MRCA, taxonomic rank collapsing, and Newick round-trip
leaf_idx = np.flatnonzero(t_upgma.is_leaf)
assert t_upgma.mrca([int(leaf_idx[0]), int(leaf_idx[1])]) >= 0
nwk = NewickWriter.to_bytes(t_nj, taxa=taxa)
parsed, parsed_taxa = NewickReader.parse_with_taxa(nwk)
assert len(parsed) == 1 and set(parsed_taxa.tolist()) == set(taxa)

tax_tree = PhyloTrees.from_parents(
    parents=[-1, 0, 1],
    taxon_ids=[1, 2, 3],
    ranks=[TaxonomicRank.GENUS, TaxonomicRank.from_str("s__"), TaxonomicRank.STRAIN],
)
assert tax_tree.collapse_to_rank(TaxonomicRank.SPECIES).total_nodes == 2

# Reversible CTMC transition probabilities across scalar and batched branch lengths
p_batch = ResidueModel.HKY85.transition_matrix(np.array([0.1, 0.25, 0.35]))
assert p_batch.shape == (3, 4, 4) and np.allclose(p_batch[0] @ p_batch[1], p_batch[2], atol=1e-12)
assert len(ResidueModel.from_substitution_matrix(SubstitutionMatrix.BLOSUM62)) == 20
```

### Mashtree-Style Sketch Resampling & Clade Support

```python
from baclib.math.resampling import Bootstrap, Jackknife
from baclib.phylo.inference import NeighborJoining, PhyloSupport, SupportAnnotator
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.sketches import FracMinHashSketcher, SketchDistancer
from baclib.seq.models import Seqs

# Two divergent lineages (a0/a1 and b0/b1) differing at 1% within lineage
a0 = Seqs.random(Alphabet.DNA, 1, 2500, seed=1)[0].seq.tobytes()
b0 = Seqs.random(Alphabet.DNA, 1, 2500, seed=2)[0].seq.tobytes()
a1, b1 = bytearray(a0), bytearray(b0)
for pos in range(0, 2500, 100):
    a1[pos] = ord("C") if a1[pos] != ord("C") else ord("G")
    b1[pos] = ord("A") if b1[pos] != ord("A") else ord("T")
seqs = Seqs.from_parts([b"a0", b"a1", b"b0", b"b1"], [a0, bytes(a1), b0, bytes(b1)])

# 1. Multi-seed Bootstrap over FracMinHashSketcher | SketchDistancer | NeighborJoining
sketch_tree = FracMinHashSketcher(k=15, scaled=5) | SketchDistancer(k=15) | NeighborJoining()
supported = PhyloSupport(
    estimator=sketch_tree,
    resampler=Bootstrap(axis="seeds", n_replicates=8, seed=17),
    unrooted=True,
)(seqs)
valid_sup = supported.supports[supported.supports < 127]
assert len(supported) == 1 and int(valid_sup.max()) == 100

# 2. Order-preserving 50% hash Jackknife + explicit SupportAnnotator
sketches = FracMinHashSketcher(k=15, scaled=5)(seqs)
jk_reps = Jackknife(
    estimator=SketchDistancer(k=15) | NeighborJoining(),
    axis="elements",
    fraction=0.5,
    n_replicates=6,
    seed=23,
)(sketches)
ref_tree = (SketchDistancer(k=15) | NeighborJoining())(sketches)
annotated = SupportAnnotator(unrooted=True)(ref_tree, jk_reps)
assert len(jk_reps) == 6 and int(annotated.supports[annotated.supports < 127].max()) == 100
```

### GraphBLAS CSR Semirings & Partition Validation

```python
import numpy as np
from baclib.math.clustering import Clusters
from baclib.math.sparse import CSRMatrix, MaxMin, MaxPlus, MinPlus, PlusTimes

# 1. Tropical MinPlus shortest paths over a 4-node directed weighted graph (with 0 self-loops)
adj = CSRMatrix.from_coo(
    4,
    4,
    [0, 1, 2, 3, 0, 0, 1, 2],
    [0, 1, 2, 3, 1, 2, 3, 3],
    [0.0, 0.0, 0.0, 0.0, 1.0, 5.0, 2.0, 1.0],
)
two_hop = MinPlus.spgemm(adj, adj)
assert float(two_hop.to_dense(fill_value=np.inf)[0, 3]) == 3.0

# Compare with Dijkstra shortest_paths and MaxMin bottleneck capacity
dists, preds, _ = adj.shortest_paths(0)
assert dists.tolist() == [0.0, 1.0, 5.0, 3.0] and preds[3] == 1

cap = CSRMatrix.from_coo(3, 3, [0, 1, 0], [1, 2, 2], [10.0, 6.0, 4.0])
widest = MaxMin.spgemm(cap, cap)
assert float(widest.to_dense(fill_value=0.0)[0, 2]) == 6.0
assert float(MaxPlus.spgemm(cap, cap).to_dense(fill_value=-np.inf)[0, 2]) == 16.0
assert float(PlusTimes.spgemm(cap, cap).to_dense()[0, 2]) == 60.0

# 2. External partition comparison (ARI, V-measure, split/join errors, BCubed F1)
truth = Clusters.from_labels([0, 0, 0, 1, 1, 2])
exact = Clusters.from_labels([5, 5, 5, 8, 8, 9])
noisy = Clusters.from_labels([10, 10, 20, 20, 20, 30])
cmp = truth.compare([exact, noisy])
assert len(cmp) == 2
assert np.isclose(cmp.aris[0], 1.0) and np.isclose(cmp.v_measures[0], 1.0)
assert cmp.split_errors[1] == 1 and cmp.join_errors[1] == 1
assert 0.0 < float(cmp.bcubed_f1s[1]) < 1.0
```
