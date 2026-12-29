# K-mers, Sketches, Pseudoalignment & Clustering

K-mer hashing, cache-blocked membership filtering, suffix-array exact matching, positional seeding, coordinate-free sketching, quorum pseudoalignment, mixture deconvolution, and sequence clustering in baclib all execute in parallel [Rust](https://www.rust-lang.org/) kernels with [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) and [Rayon](https://github.com/rayon-rs/rayon) over read-only [NumPy](https://numpy.org/) buffers.

## API Overview

| Symbol | Role & Key Parameters |
| :--- | :--- |
| `baclib.seq.hashing.NtHash2` | Recursive rolling [ntHash2](https://github.com/bcgsc/ntHash) nucleotide hasher (`DNA`, `RNA`, arbitrary `k`, canonical) |
| `baclib.seq.hashing.AAHash` | Multi-level [BLOSUM62](https://en.wikipedia.org/wiki/BLOSUM) protein rolling hasher (`LEVEL1`, `LEVEL2`, `LEVEL3`) |
| `baclib.hashing.BloomFilter` | Immutable 512-bit cache-line blocked [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) (`from_hashes`, zero false negatives) |
| `baclib.suffix.SuffixArray` | Generalized enhanced [Suffix Array](https://en.wikipedia.org/wiki/Suffix_array) (`from_u8`, `from_u32`, `from_oriented_u32`, `count`, `locate`, `mems`, `mums`, `repeats`) |
| `baclib.seq.kmers.seeds.MinimizerSeeder` | Windowed (w, k)-minimizer seeder (`k`, `w`, `canonical`, `hasher`, `sort_by_hash`) returning `baclib.seq.kmers.seeds.Seeds` |
| `baclib.seq.kmers.seeds.SyncmerSeeder` | Closed (k, s)-syncmer seeder (`k`, `s`, `canonical`, `hasher`) |
| `baclib.seq.kmers.seeds.RandstrobeSeeder` | Order-2 syncmer-linked randstrobe seeder ([strobealign](https://github.com/ksahlin/strobealign)-style; `k`, `s`, `w_min`, `w_max`) |
| `baclib.seq.kmers.seeds.ProfileSeeder` | Branch-and-bound PSSM neighborhood seeder (`k`, `min_score`, `max_kmer_per_pos`) over `Motifs` |
| `baclib.seq.kmers.seeds.SeedColorer` | Compiles `Seeds` into `baclib.seq.kmers.seeds.ColoredSeeds` with deduplicated `ColorSets` |
| `baclib.seq.kmers.sketches.FracMinHashSketcher` | Unary [sourmash](https://sourmash.readthedocs.io/)-style scaled sketcher (`k`, `scaled`, `group_by`, `min_count`, `min_base_qual`, `seed`) |
| `baclib.seq.kmers.sketches.MinHashSketcher` | Unary [Mash](https://github.com/marbl/Mash)-style bottom-s [MinHash](https://en.wikipedia.org/wiki/MinHash) sketcher (`k`, `num_hashes`, `group_by`, `seed`) |
| `baclib.seq.kmers.sketches.SketchColorer` | Compiles `baclib.seq.kmers.sketches.Sketches` into `baclib.seq.kmers.sketches.ColoredSketches` |
| `baclib.seq.kmers.sketches.SketchDistancer` | Converts `Sketches` into dense or sparse radius-capped `baclib.phylo.models.DistanceMatrices` |
| `baclib.seq.kmers.seeds.Pseudoaligner` | Quorum/exact [Kallisto](https://pachterlab.github.io/kallisto/)-style pseudoaligner over `ColoredSeeds` or `ColoredSketches` returning `baclib.coloring.EquivalenceClasses` |
| `baclib.math.decomposition.Deconvolver` | Exposure-normalized [EM](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm) / [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods) mixture deconvolver (`solver="em"` or `"vb"`, `bic_prune`) |
| `baclib.seq.clustering.SeederClusterer` | Positional seed-anchor clustering (`seeder`, `metric`, `min_shared`, `min_similarity`, `greedy`) |
| `baclib.seq.clustering.SketcherClusterer` | Alignment-free ANI/containment sketch clustering (`sketcher`, `metric`, `min_similarity`, `min_shared`) |
| `baclib.seq.clustering.AlignerClusterer` | Cascaded [MMseqs2](https://github.com/soedinglab/MMseqs2) / [CD-HIT](https://sites.google.com/view/cd-hit) alignment clustering (`sketcher` or `seeder`, `aligner`, `min_identity`, `greedy`) |

## Rolling Hashers, Bloom Filters & Suffix Arrays

- **Rolling hashers**: `NtHash2.DNA` and `NtHash2.RNA` lift the 64-bit packing limit (`k > 32`) while keeping canonical strand invariance. `AAHash.LEVEL1`, `AAHash.LEVEL2`, and `AAHash.LEVEL3` collapse conservative protein substitutions into shared 64-bit rolling seeds for sensitive homology seeding.
- **Blocked Bloom filter**: `BloomFilter.from_hashes(hashes, fpr=0.01)` packs probes into single 64-byte CPU cache lines. Test batches with `bf(query_hashes)` or scalars with `int(h) in bf`.
- **Generalized Suffix Array**: `SuffixArray.from_u8` (DNA/protein bytes), `SuffixArray.from_u32` (orthogroup or KO IDs), and `SuffixArray.from_oriented_u32` (stranded gene order) run linear-time GSA-IS + Kasai LCP + BWT in Rust. Query with `.count(queries)`, `.locate(queries)` (returning `baclib.suffix.ExactMatches`), [MUMmer](https://mummer4.github.io/)-style `.mems(...)` and `.mums(...)`, and `.repeats(min_length=..., min_occurrences=..., mode="supermaximal" | "maximal" | "all")` (returning `baclib.suffix.RepeatIntervals` expandable via `.occurrences(sa)`).

## Positional Seeders, Sketchers & Coloring

- **Positional seeders**: `MinimizerSeeder` (pass `hasher=NtHash2` for SIMD DNA acceleration), `SyncmerSeeder`, `RandstrobeSeeder`, and `ProfileSeeder` emit `Seeds` carrying `hashes`, `positions`, and `strands`. Call `seeds.sorted_soa()` or `seeds.bloom_filter()` for fast lookup, and `SeedColorer(names=targets.ids)(seeds)` to build `.bacz`-savable `ColoredSeeds`.
- **Unary sketchers**: Both `FracMinHashSketcher` and `MinHashSketcher` are strictly unary `sketcher(seqs)` tools supporting `group_by="record"`, `"run"` (per `ReadInfo.RUN_ID` on `Reads`), or `"batch"` (pooled assembly/sample sketch), plus `min_count="auto"` error-valley filtering and `min_base_qual` masking.
- **Sketch metrics and sparse joins**: `Sketches` provides dense `.ani(k=...)`, `.mash_distance(k=...)`, `.jaccard()`, and `.containment()` matrices, plus inverted-index `.filter_pairs(other=None, min_similarity=..., min_shared=1, metric=..., k=..., upper_triangle=False)` where `metric` is one of `"ani"`, `"jaccard"`, `"min_containment"`, `"max_containment"`, or `"asymmetric_containment"`. Compile sketches into `ColoredSketches` with `SketchColorer` or into `DistanceMatrices` with `SketchDistancer`.

## Pseudoalignment, Deconvolution & Sequence Clustering

- **Quorum pseudoalignment and EM**: `Pseudoaligner(min_fraction=0.8, min_hits=1)` accepts `(Seeds, ColoredSeeds)` or `(Sketches, ColoredSketches)` and returns `EquivalenceClasses`. Streamed chunks merge via `EquivalenceClasses.merge(chunks)`, and `ecs.deconvolve(Deconvolver(solver="em"), exposures=target_lengths)` resolves shared multi-target counts into exposure-normalized `rates` and molar `proportions`.
- **Clustering pipelines**: `SeederClusterer`, `SketcherClusterer`, and `AlignerClusterer` partition `Seqs` into `baclib.math.clustering.Clusters` via either [Leiden](https://en.wikipedia.org/wiki/Leiden_algorithm) (`graph_clusterer=LeidenClusterer()`) or longest-first greedy cover (`greedy=True`), and also expose `.build_graph(seqs)` and `.build_matrix(queries, targets=None)` returning a `CSRMatrix`.

## Examples

### Positional Seeding, Pseudoalignment & EM Deconvolution

```python
import numpy as np
from baclib.hashing import BloomFilter
from baclib.math.decomposition import Deconvolver
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder, Pseudoaligner, RandstrobeSeeder, SeedColorer, SyncmerSeeder
from baclib.seq.models import Seqs

# Build two loci sharing a 200 bp conserved cassette (KL1, KL2)
shared = Seqs.random(Alphabet.DNA, 1, 200, seed=1)[0].seq.tobytes()
u1 = Seqs.random(Alphabet.DNA, 1, 400, seed=2)[0].seq.tobytes()
u2 = Seqs.random(Alphabet.DNA, 1, 400, seed=3)[0].seq.tobytes()
loci = Seqs.from_parts([b"KL1", b"KL2"], [u1 + shared, u2 + shared])

# Seed with SIMD canonical minimizers, syncmers, and randstrobes
min_seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2.DNA, k=15, w=5, canonical=True)
sync_seeds = SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2.DNA, k=15, s=5, canonical=True)(loci)
strobe_seeds = RandstrobeSeeder(alphabet=Alphabet.DNA, k=13, s=9, w_min=2, w_max=6)(loci)
assert len(sync_seeds[0]) > 20 and len(strobe_seeds[0]) > 20

# Color target seeds, verify Bloom filter, and deconvolve read mixture (3:1 KL1:KL2)
colored = (min_seeder | SeedColorer(names=loci.ids))(loci)
bf = BloomFilter.from_hashes(colored.hashes, fpr=0.01)
assert bool(bf(colored[0].hashes).all())

reads = Seqs.from_parts(
    [f"r{i}".encode() for i in range(8)],
    [u1[:150], u1[150:300], u1[250:400], shared[:150], shared[50:200], u2[:150], u1[50:200], u1[100:250]],
)
ecs = Pseudoaligner(min_fraction=0.8, min_hits=1)(min_seeder(reads), colored)
res = ecs.deconvolve(Deconvolver(solver="em"), exposures=loci.lengths.astype(np.float64))
assert ecs.n_mapped == 8 and float(res.proportions[0]) > float(res.proportions[1]) > 0.0
```

### FracMinHash Sketching, Sparse Pair Filtering & Distance Matrices

```python
from baclib.seq.alphabet import Alphabet
from baclib.seq.clustering import SketcherClusterer
from baclib.seq.kmers.sketches import FracMinHashSketcher, MinHashSketcher, SketchColorer, SketchDistancer
from baclib.seq.models import Seqs

# Three synthetic genomes: GCF_000005845.2 ref, close variant, and distant outgroup
g0 = Seqs.random(Alphabet.DNA, 1, 3000, seed=7)[0].seq.tobytes()
g1_buf = bytearray(g0)
for pos in range(60, 2940, 120):
    g1_buf[pos] = ord("C") if g1_buf[pos] != ord("C") else ord("G")
g2 = Seqs.random(Alphabet.DNA, 1, 3000, seed=99)[0].seq.tobytes()
genomes = Seqs.from_parts([b"GCF_000005845.2", b"NC_000913.3_var", b"NZ_CP031107.1"], [g0, bytes(g1_buf), g2])

# Unary FracMinHash and MinHash sketching
frac_sk = FracMinHashSketcher(k=15, scaled=5)(genomes)
mh_sk = MinHashSketcher(k=15, num_hashes=128)(genomes)
assert len(mh_sk[0]) == 128

# Sparse inverted-index pair discovery without O(N^2) matrix materialization
u, v, ani_vals = frac_sk.filter_pairs(min_similarity=0.95, min_shared=5, metric="ani", k=15, upper_triangle=True)
assert u.tolist() == [0] and v.tolist() == [1] and float(ani_vals[0]) > 0.95

# Containment screening of a 1 kb plasmid slice inside the chromosome
plasmid = FracMinHashSketcher(k=15, scaled=5)(Seqs.from_parts([b"p0"], [g0[500:1500]]))
qu, tv, cont = plasmid.filter_pairs(frac_sk, min_similarity=0.90, min_shared=5, metric="max_containment", k=15)
assert 0 in tv.tolist() and float(cont[0]) > 0.95

# Colored sketches, SketcherClusterer dereplication, and radius-capped DistanceMatrices
colored_sk = SketchColorer(names=genomes.ids)(frac_sk)
assert colored_sk.is_colored and colored_sk.num_colors == 3
sk_clusters = SketcherClusterer(
    sketcher=FracMinHashSketcher(k=15, scaled=5), metric="ani", min_similarity=0.95, min_shared=5
)(genomes)
assert len(sk_clusters) == 2
dm = SketchDistancer(k=15, metric="mash_distance", max_distance=0.05)(frac_sk)
assert len(dm) == 1 and dm[0].n_nodes == 3
```

### Sequence Clustering & Suffix Array Repeat/MUM Discovery

```python
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.clustering import AlignerClusterer, SeederClusterer
from baclib.seq.hashing import AAHash
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.suffix import SuffixArray

# 1. Seed-only clustering on DNA loci
a = Seqs.random(Alphabet.DNA, 1, 400, seed=1)[0].seq.tobytes()
b = Seqs.random(Alphabet.DNA, 1, 400, seed=2)[0].seq.tobytes()
dna_batch = Seqs.from_parts([b"a1", b"a2", b"b1"], [a, a[:200] + b"G" + a[201:], b])
seed_clusters = SeederClusterer(
    seeder=MinimizerSeeder(k=13, w=5, canonical=True),
    metric="max_containment",
    min_shared=5,
    min_similarity=0.5,
    greedy=True,
)(dna_batch)
assert len(seed_clusters) == 2

# 2. Alignment-verified protein clustering with AAHash prefiltering
prots = Seqs.from_parts(
    [b"dnaA_1", b"dnaA_2", b"recA_1"],
    [
        b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ",
        b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGAGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRR",
        b"MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGIL",
    ],
)
aln_clusters = AlignerClusterer(
    seeder=MinimizerSeeder(alphabet=Alphabet.AMINO, hasher=AAHash.LEVEL2, k=5, w=1, canonical=False),
    aligner=PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62),
    min_identity=0.85,
    min_coverage=0.80,
    greedy=True,
)(prots)
assert len(aln_clusters) == 2

# 3. Generalized Suffix Array exact search, MUMs, and maximal repeat discovery
sa = SuffixArray.from_u8([b"ATGACCGGTTAAACCGGTTCC", b"TTTTACCGGTTAACCCCCCCC"])
assert sa.count([b"ACCGGTT"]).tolist() == [3]
assert len(sa.locate([b"ACCGGTT"])) == 3
mums = sa.mums(min_length=8, cross_doc_only=True)
assert len(mums) == 1 and int(mums.lengths[0]) == 9
reps = sa.repeats(min_length=6, min_occurrences=2, mode="maximal")
assert len(reps) >= 1 and len(reps.occurrences(sa)) >= 2
```
