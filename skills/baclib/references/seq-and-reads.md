# Sequences, Annotations, Gene Calling & Reads

Sequence, annotation, coding-evolution, and read-QC workflows in baclib run vectorized [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) and [Rayon](https://github.com/rayon-rs/rayon) kernels over immutable [NumPy](https://numpy.org/) `RaggedBatch` tapes. Always execute transformations on the batch container (`Seqs`, `AnnotatedSeqs`, `Genomes`, `Reads`, `CodonDeltas`) rather than iterating over `View` cursors.

## Alphabets & Genetic Codes

- **Canonical alphabets (`baclib.seq.alphabet.Alphabet`)**: Predefined singletons `Alphabet.DNA` (A, C, G, T with alias U to T), `Alphabet.RNA` (A, C, G, U with alias T to U), and `Alphabet.AMINO` (20 canonical amino acids), plus reduced protein alphabets `Alphabet.DAYHOFF` (6 letters), `Alphabet.MURPHY` (10 letters), and `Alphabet.MMSEQS` (12 letters) for distant-homology seeding via `seqs.project_alphabet(...)`.
- **Alphabet sniffing (`baclib.seq.alphabet.AlphabetSniffer`)**: 256-byte lookup classifier distinguishing [IUPAC](https://en.wikipedia.org/wiki/Nucleic_acid_notation)-ambiguous DNA, RNA, and proteins in O(min(N, max_bytes)) time. Call `AlphabetSniffer.DEFAULT(raw)` or `seqs.infer_alphabet()`.
- **Genetic codes (`baclib.seq.alphabet.GeneticCode`)**: [NCBI genetic code](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/) singletons `GeneticCode.BACTERIAL` (Table 11, default across bacterial tools), `GeneticCode.STANDARD` (Table 1), and `GeneticCode.MYCOPLASMA` (Table 4, where TGA encodes W), or resolve integer table IDs via `GeneticCode.from_table(table_id)`.

## Sequences, Features, Annotations & Synteny Graphs

| Container / Enum | Leaf Symbol | Role & Key Operations |
| :--- | :--- | :--- |
| `Seqs` | `baclib.seq.models.Seqs` | `RaggedBatch` + `KeyedBase` sequence tape (`ids`, `seqs`, `offsets`, `lengths`). Build with `Seqs.from_parts(ids, seq_parts, *, normalize=False, uppercase=True)` or `Seqs.random(alphabet=Alphabet.DNA, n_seqs=10, length=(50, 250), seed=0)`. Vectorized ops: `reverse_complement()`, `gc_contents()`, `translate(code=GeneticCode.BACTERIAL, *, frames=None, to_stop=False)`, `extract(indices, starts, ends, strands, new_ids=None)` (wraps across circular origins when `ends[i] > len(parent)`), `deduplicate(base=None)`, `canonicalize_circular(k=21)`, and `infer_alphabet()`. |
| `KeyedBase` | `baclib.hashing.KeyedBase` | Mixin equipping `Seqs`, `Reads`, `Genomes`, and `CodonDeltas` with lazy O(1) `BytesIndex` lookup: `key_index()`, `index(key_or_keys)`, `b"id" in batch`, `batch[b"id"]`, `batch[[b"a", b"b"]]`, `drop(keys, missing_ok=False)`, and `upsert(incoming)`. |
| `FeatureKey` | `baclib.seq.models.FeatureKey` | Standardized [INSDC](https://www.insdc.org/) / [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) feature enum (`CDS`, `GENE`, `TRNA`, `RRNA`, `TMRNA`, `NCRNA`, `REGULATORY`, `REPEAT_REGION`, `MOBILE_ELEMENT`, `IS_ELEMENT`, `BIOSYNTHETIC_GENE_CLUSTER`). |
| `Qualifiers` | `baclib.seq.models.Qualifiers` | Ragged `(key, value)` tag store (`from_mapping`, `get(key, default=None)`, `get_all(key)`, `b"gene" in quals`). |
| `Features` | `baclib.seq.models.Features` | `RaggedBatch` + `LocusBase` pairing `keys`, `Intervals`, and ragged `Qualifiers` (`filter_by_key(*keys)`, `qualifier_values(keys, default=b"")`). |
| `AnnotatedSeqs` | `baclib.seq.annotated.AnnotatedSeqs` | Pairs `seqs`, per-record `circular` topology flags, and ragged `features`. Build with `AnnotatedSeqs.from_parts(seqs, features_list=None, *, circular=False)`; translate CDS with `translate(...)` or compile synteny graphs via `to_genomes(...)`. |
| `Genomes` | `baclib.seq.genome.Genomes` | CSR bidirected gene-synteny `Graphs` batch (`ColoredBase` + `KeyedBase`) with bit-packed `baclib.seq.genome.GeneNode`, `baclib.seq.genome.GeneEdge`, and `baclib.seq.genome.IntergenicOrientation` (`CODIRECTIONAL`, `CONVERGENT`, `DIVERGENT`). Build via `AnnotatedSeqs.to_genomes(...)` or `Genomes.from_features(...)`; inspect `.sense_edges()`, `.edge_gaps`, and `.edge_orientations`. |

## ORF Scanning, Gene Calling & Codon Deltas

- **6-frame ORF scanning (`baclib.seq.orf.OrfFinder`)**: Scans forward or all 6 reading frames in parallel (`min_length=90`, `genetic_code=GeneticCode.BACTERIAL`, `require_start=True`, `longest_per_stop=True`, `include_partial=True`, `both_strands=True`, `alternative_starts=False`). Accepts `Seqs`, `AnnotatedSeqs`, or `Assemblies` (inheriting circularity unless overridden via `circular=`) and returns `baclib.seq.orf.Orfs`.
- **Streamable translation (`baclib.seq.orf.Translator`)**: Composable `Tool` translating `Seqs`, `Orfs`, `Genes`, `AnnotatedSeqs`, or `Genomes` into protein `Seqs` (`genetic_code=None`, `to_stop=True`, `init_met=True`). Chain directly with `OrfFinder(...) | Translator()` or `GeneFinder(...) | Translator()`.
- **Prodigal gene calling (`baclib.seq.gene.GeneFinder`)**: Parallel SIMD implementation of [Prodigal](https://github.com/hyattpd/Prodigal) v2.6.3 returning `baclib.seq.gene.Genes` (`scores`, `translation_tables`, `to_features(prefix=b"cds")`):
  - **Single-genome mode (`meta=False`, default)**: Runs unsupervised dicodon and RBS training across the input assembly (`genetic_code=GeneticCode.BACTERIAL` or Table 1; requires at least 2,500 bp, 20 kb+ recommended). Call `finder.train(seqs)` to save or reuse a `baclib.seq.gene.TrainingInfo` snapshot (`GeneFinder(training_info=info)` enables streaming).
  - **Metagenomic mode (`meta=True`)**: Evaluates 50 pre-trained Table 11 and Table 4 profiles per contig independently, enabling short contigs and `.stream(...)` execution. Set `min_train_length=` in single-genome mode to auto-fallback to `meta=True` on short inputs.
- **Lossless codon-delta compression & selection (`baclib.seq.codons.CodonDeltas`)**: Compresses homologous CDS alleles as 6-bit codon overrides against immutable `keyframes` (`CodonDeltas.from_seqs(seqs, genetic_code=GeneticCode.BACTERIAL, min_aa_identity=0.80)`). Supports append-only updates (`append`), byte-exact decoding (`to_seqs`), empirical transition/transversion estimation (`estimate_kappa`), and vectorized Modified Nei-Gojobori divergence (`pairwise_divergence(q_idx, t_idx, kappa=2.0, jukes_cantor=True)` returning `baclib.seq.codons.CodonDivergence` with `dn`, `ds`, `omega`, `nt_diffs`, `indel_bp`).

## Reads, QC Trimming, Error Models & Read Simulation

- **Quality-scored `Reads` (`baclib.seq.reads.models.Reads`)**: Subclasses `Seqs` with ragged [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) `quals`, 32-bit bit-packed `baclib.seq.reads.models.ReadInfo` (`MATE`, `ORIENTATION`, `CHEMISTRY`, `IS_LONG`, `RUN_ID`, `PAIR_TAG`), and shared `run_names`.
  - Enums: `baclib.seq.reads.models.ReadMate` (`UNPAIRED`, `R1`, `R2`), `baclib.seq.reads.models.PairOrientation` (`NONE`, `FR`, `RF`, `FF`), and `baclib.seq.reads.models.ReadChemistry` (`ILLUMINA`, `BGI`, `ELEMENT`, `ION_TORRENT`, `ONT`, `ONT_DUPLEX`, `PACBIO_CLR`, `PACBIO_HIFI`, `SANGER`).
  - Pairing & template operations: Interleave mates with `Reads.from_paired(r1, r2, ...)`; split or filter intact pairs with `.r1`, `.r2`, `.paired`, `.unpaired`, `.n_pairs`, `.n_templates`, `.pair_mask`, and `.select_templates(selection)` (expands single-mate hits to intact `(R1, R2)` pairs).
  - Batch QC metrics: Call `reads.mean_quals()` for mean Phred per read and `reads.expected_errors(error_model=None)` for expected base-call error counts.
- **Fused QC trimming (`baclib.seq.reads.qc.ReadTrimmer`)**: Single-pass Rust SIMD `Tool[Reads, Reads]` executing hard crops (`crop_front`, `crop_tail`, `max_crop_length`), 2-color poly-G stripping (`poly_g_min_len`), N-tail stripping (`trim_n=True`), quality trimming (`mode="mott"`, `"window"`, `"tails"`, or `"none"`, `trim_qual=20.0`, `window_size=4`), and post-trim filters (`min_length`, `max_length`, `min_mean_qual`, `max_expected_errors`, `max_n_count`). Set `keep_orphans=True` to clear `PAIR_TAG` on surviving singletons or `keep_orphans=False` to drop incomplete pairs.
- **Error models (`baclib.seq.reads.error.ErrorModel`)**: Immutable, `.bacz`-serializable error profiles governing simulation, QC, and variant calling. Fit empirically from CIGAR alignments via `ErrorModel.from_alignments(queries, targets, alignments)`, resolve by chemistry via `ErrorModel.for_chemistry(...)`, or estimate seed survival via `kmer_survival(k)` and `min_seed_hits(read_length, seeder)`.

| `ErrorModel` Preset | Chemistry & Default Layout | Typical Profile |
| :--- | :--- | :--- |
| `ErrorModel.ILLUMINA` / `ErrorModel.BGI` | Short paired `FR` (150 bp, insert 350 +/- 50 bp) | Substitution-dominated (~0.12% to 0.15%), Q35-Q36 mid-read |
| `ErrorModel.ELEMENT` | Short paired `FR` (high-Q Avidity) | Ultra-low error (~0.02%), Q41-Q42 |
| `ErrorModel.ONT` / `ErrorModel.ONT_DUPLEX` | Unpaired long Gamma (10 kb +/- 6 kb) | Homopolymer indels + Markov quality regimes (Q20 simplex, Q31 duplex) |
| `ErrorModel.PACBIO_HIFI` / `ErrorModel.PACBIO_CLR` | Unpaired long Gamma (10 kb +/- 6 kb) | High-accuracy CCS (~0.07%, Q34) vs high-indel CLR (~10%, Q11) |
| `ErrorModel.PHRED` | Neutral Phred baseline (`is_neutral=True`) | Pure symmetric 10^(-Q/10) likelihoods without indel rescaling |

- **Read simulation (`baclib.seq.reads.simulate.ReadSimulator`)**: Deterministic Rayon-parallel `Tool` accepting `Seqs`, `AnnotatedSeqs`, or `Assemblies` (inheriting circularity and contig depth weights unless overridden with `circular=` / `weights=`). Supports paired short reads, circular plasmids (`circular=True`), long reads (`length_dist="gamma"` or `"lognormal"`), adapters, chimeras, and exact ground-truth alignments via `sim.with_truth(templates, ...)`.

## Examples

### Sequence Operations, ORF/Gene Calling, Synteny Graphs & Codon Divergence

```python
import numpy as np
from baclib.interval import Strand
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.codons import CodonDeltas
from baclib.seq.gene import GeneFinder
from baclib.seq.genome import IntergenicOrientation
from baclib.seq.models import Seqs
from baclib.seq.orf import OrfFinder, Translator

# 1. Construct Seqs, run KeyedBase lookups/updates, and extract circular wrap-around intervals
cds_a = b"ATG" + b"GCTGAACTGAAAGGTATCCGCGATACCGTTCTGGCGAAAGCG" * 8 + b"TAA"
cds_b = b"ATG" + b"GCCGAACTGAAGGGTATCCGCGATACCGTTCTGGCGAAAGCG" * 8 + b"TAA"
contig = b"TTTTAGGAGGTTACATT" + cds_a + b"GGGG" + b"TTTTAGGAGGTTACATT" + cds_b + b"TTTT"
seqs = Seqs.from_parts([b"NC_000913.3_seg1"], [contig])
assert seqs.infer_alphabet() is Alphabet.DNA and seqs.index(b"NC_000913.3_seg1") == 0
assert float(seqs.gc_contents()[0]) > 0.4 and len(seqs.reverse_complement()[0]) == len(contig)

wrapped = Seqs.from_parts([b"p01"], [b"AAATTTGGGCCC"]).extract(
    np.array([0], dtype=np.int32),
    np.array([9], dtype=np.int32),
    np.array([15], dtype=np.int32),
    np.array([Strand.FORWARD], dtype=np.int8),
    new_ids=[b"ori_span"],
)
assert wrapped[b"ori_span"].seq.tobytes() == b"CCCAAA"

# 2. Compose OrfFinder | Translator and run Prodigal GeneFinder (meta=True for short contigs)
orf_pipe = OrfFinder(min_length=90, genetic_code=GeneticCode.BACTERIAL, include_partial=False) | Translator()
assert len(orf_pipe(seqs)) >= 2

genes = GeneFinder(meta=True, closed=True, genetic_code=GeneticCode.BACTERIAL)(seqs)
assert len(genes) == 2
prots = Translator(to_stop=True, init_met=True)(genes)
assert len(prots) == 2 and prots[0].seq[0] == ord("M")

# 3. Build AnnotatedSeqs and compile a bidirected Genomes synteny graph
ann = AnnotatedSeqs.from_parts(seqs, [genes.to_features(prefix=b"cds")], circular=False)
genomes = ann.to_genomes()
assert genomes[0].n_nodes == 2
assert int(genomes.sense_edges().edge_orientations[0]) == int(IntergenicOrientation.CODIRECTIONAL)

# 4. Lossless codon-delta storage and Modified Nei-Gojobori dN/dS
alleles = Seqs.from_parts([b"a1", b"a2"], [cds_a, cds_b])
deltas = CodonDeltas.from_seqs(alleles, genetic_code=GeneticCode.BACTERIAL)
assert deltas.to_seqs([1])[0].seq.tobytes() == cds_b
div = deltas.pairwise_divergence([0], [1], kappa=2.0, jukes_cantor=True)
assert int(div.nt_diffs[0]) == 16 and float(div.ds[0]) > 0.0
```

### Paired & Long-Read Simulation, Mate Splitting & Fused `ReadTrimmer` QC

```python
import numpy as np
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import PairOrientation, ReadChemistry, Reads
from baclib.seq.reads.qc import ReadTrimmer
from baclib.seq.reads.simulate import ReadSimulator

# 1. Simulate paired Illumina reads on a circular replicon alongside exact truth alignments
plasmid = Seqs.random(Alphabet.DNA, n_seqs=1, length=2_000, seed=7)
short_sim = ReadSimulator(
    error_model=ErrorModel.ILLUMINA,
    n_fragments=40,
    read_length=100,
    insert_mean=260.0,
    insert_std=25.0,
    orientation=PairOrientation.FR,
    seed=42,
)
reads, truth = short_sim.with_truth(plasmid, circular=True, run_name=b"lane1")
assert reads.n_pairs == 40 and len(reads) == 80 and len(truth) >= 80
assert int(reads.chemistries[0]) == int(ReadChemistry.ILLUMINA)

# Split into synchronized R1/R2 batches and re-interleave via Reads.from_paired
r1, r2 = reads.r1, reads.r2
repaired = Reads.from_paired(r1, r2, orientation=PairOrientation.FR, chemistry=ReadChemistry.ILLUMINA)
assert repaired.n_pairs == 40 and repaired.ids.tolist() == reads.ids.tolist()

# 2. Trim and filter with ReadTrimmer and inspect batch QC metrics
trimmer = ReadTrimmer(mode="mott", trim_qual=20.0, min_length=60, min_mean_qual=25.0, keep_orphans=False)
clean = trimmer(reads)
assert clean.n_pairs > 0 and len(clean.unpaired) == 0
assert float(np.min(clean.mean_quals())) >= 25.0
assert np.all(clean.expected_errors(ErrorModel.ILLUMINA) >= 0.0)

# 3. Simulate unpaired ONT long reads and inspect ErrorModel k-mer survival
long_sim = ReadSimulator(error_model=ErrorModel.ONT, n_fragments=10, read_length=800, length_std=150.0, seed=9)
ont_reads = long_sim(plasmid, circular=True)
assert len(ont_reads) == 10 and ont_reads.n_pairs == 0 and bool(np.all(ont_reads.is_long_mask))
assert ErrorModel.ELEMENT.kmer_survival(21) > ErrorModel.ONT.kmer_survival(21)
```
