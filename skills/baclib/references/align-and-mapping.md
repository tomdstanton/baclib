# Alignment, Mapping, HMMs, Motifs & Variants

Columnar sequence alignment, pre-indexed read mapping, profile-HMM search, motif scanning, pileups, variant calling, and consensus polishing in baclib run in [Rust](https://www.rust-lang.org/) with [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) and [Rayon](https://github.com/rayon-rs/rayon) over read-only [NumPy](https://numpy.org/) buffers. All coordinates are 0-based half-open [start, end), and every identity metric (`fidents`, `min_fident`, `min_identity`) uses a fraction in 0.0 to 1.0 rather than a percentage.

## API Overview

| Symbol | Role & Key Parameters |
| :--- | :--- |
| `baclib.seq.align.score.SubstitutionMatrix` | Cache-resident 256x256 ASCII scoring LUT (`DNA`, `BLOSUM62`, `from_match_mismatch`, `project_alphabet`, `bitscore`, `evalue`, `score_pairs`, `score_diagonals`) |
| `baclib.seq.align.cigar.Cigars` | Ragged BAM-packed [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) tape (`CigarStep`, `CigarOp`, `parse`, `from_exact_matches`, `to_bytes_list`, `reverse`, `op_counts`, `matches`, `mismatches`, `gaps`) |
| `baclib.seq.align.pairwise.PairwiseAligner` | Batched aligner (`mode="block"`, `"banded"`, or `"wfa"`, `emit_cigar`, `both_strands`, `guide=Anchors` or `Chains`) |
| `baclib.seq.align.pairwise.PairwiseSearcher` | Two-pass striped [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm) database screen (`min_score`, `min_bitscore`, `max_evalue`, `min_zscore`, `.bind_targets`) |
| `baclib.seq.align.profile.ProfileAligner` | PSSM-to-sequence [block-aligner](https://github.com/Daniel-Liu-c0deb0t/block-aligner) engine over `baclib.seq.motifs.Profiles` or `baclib.seq.motifs.Motifs` |
| `baclib.seq.align.profile.ProfileSearcher` | Iterative [MMseqs2](https://github.com/soedinglab/MMseqs2)-style seeded PSSM enrichment (`num_iterations`, `max_evalue`, `pseudocount_beta`) |
| `baclib.seq.align.hmm.HmmProfiles` | Plan-7 profile-HMM batch (`from_seqs`, `from_p7hmm`, `from_profiles`, `calibrated`, `consensus`) |
| `baclib.seq.align.hmm.HmmAligner` | [HMMER](http://hmmer.org/) 3.4 SIMD search (`cutoff="none"`, `"ga"`, `"tc"`, or `"nc"`, `emit_cigar`, `multi_domain`); `baclib.seq.align.hmm.HmmHits.to_domains` |
| `baclib.seq.align.motif.MotifScanner` | [FIMO](https://meme-suite.org/meme/doc/fimo.html)-style ungapped PWM scanner (`max_pvalue`, `min_score`, `both_strands`, `qvalue_by_motif`) over `baclib.seq.motifs.Motifs` |
| `baclib.seq.align.anchors.AnchorFinder` | Seed-join anchor finder (`mode="aggregate"`, `"top"`, or `"all"`, `max_occurrences`, `min_ungapped_score`, `both_strands`) |
| `baclib.seq.align.chaining.Chainer` | [Minimap2](https://github.com/lh3/minimap2)-style concave-gap collinear anchor chainer (`min_cnt`, `min_score`, `max_band`, `primary_only`) |
| `baclib.seq.align.mapper.MapIndexer` | Builds `.bacz`-persistable `baclib.seq.align.mapper.MapIndex` with pre-sorted seed tables and `.bloom_filter()` |
| `baclib.seq.align.mapper.ReadMapper` | Fused [BWA-MEM](https://github.com/lh3/bwa)/Minimap2 read mapper (`chainer`, `aligner`, `mate_rescue`, `split_reads`) returning `baclib.seq.align.mapper.ReadMappings` |
| `baclib.seq.align.pileup.Pileups` | Base-resolution pileup columns and left-normalized indels (`from_alignments`, `interval_coverage`, `consensus`) |
| `baclib.seq.variants.Variants` | Prokaryotic variant caller (`from_alignments`, `csq`, `mutated_proteins`, `apply`) and iterative `baclib.seq.variants.Polisher` |

## Scoring, CIGARs & Alignment Engines

- **Matrices and CIGARs**: `baclib.seq.align.score.SubstitutionMatrix` ships predefined `SubstitutionMatrix.DNA` (+2 match, -3 mismatch) and [BLOSUM62](https://en.wikipedia.org/wiki/BLOSUM) (`SubstitutionMatrix.BLOSUM62`), plus `SubstitutionMatrix.from_match_mismatch(...)`. `baclib.seq.align.cigar.CigarStep` packs a 4-bit `baclib.seq.align.cigar.CigarOp` and 28-bit length into 32 bits; `baclib.seq.align.base.AlignedBase` exposes `fidents` in 0.0 to 1.0 and `edit_distances`.
- **Pairwise alignment**: `baclib.seq.align.pairwise.PairwiseAligner` supports adaptive block DP (`mode="block"`), fixed-width banded DP (`mode="banded"`), and [WFA2](https://github.com/smarco/WFA2-lib) wavefront alignment (`mode="wfa"`). Pass `guide=anchors` or `guide=chains` to restrict corridors, or use `baclib.seq.align.pairwise.PairwiseSearcher` for all-vs-all Farrar striped Smith-Waterman screening with bitscore, E-value, and shuffled Z-score filters.
- **Profiles, HMMs, and motifs**: Build PSSMs with `baclib.seq.motifs.Profiles.from_seqs` / `from_motifs` / `from_alignments` and align with `ProfileAligner` or iterative `ProfileSearcher`. Build calibrated Plan-7 models via `HmmProfiles.from_seqs` or `HmmProfiles.from_p7hmm`, search with `HmmAligner`, and resolve N-to-C architectures via `HmmHits.to_domains(n_targets)`. Scan ungapped DNA/protein PWMs with `MotifScanner` and export hits via `MotifHits.to_features(motifs)`.

## Anchor-Chain-Extend & Pre-Indexed Read Mapping

- **Modular seed-chain-align**: Run `AnchorFinder(mode="all")` on `Seeds` (or `Anchors.from_matches` on suffix-array matches), chain collinear anchors with `Chainer`, and extend piecewise with `PairwiseAligner(..., guide=chains)`.
- **Pre-indexed read mapping**: Build a `MapIndex` once with `MapIndexer()` and persist it with `.save("ref.bacz")` (zero startup radix-sort on reload). Call `index.bloom_filter()` for FASTQ pre-sieving and `ReadMapper()(reads, index)` for single-end, paired-end (insert-size calibration plus SIMD mate rescue), or long-read mapping.
- **Post-mapping analytics**: `ReadMappings` combines `baclib.seq.align.base.MappedBase` and `AlignedBase`, providing `.primary()`, `.filter_mapq(min_mapq)`, `.interval_coverage(targets, intervals=...)`, `.junction_support(left_intervals, right_intervals)`, `.breakpoints(targets)`, `.deconvolve(n_targets, target_lengths=...)`, and `.reweight(target_priors)`.

## Pileups, Variant Calling, Consequences & Polishing

- **Pileups & consensus**: `Pileups.from_alignments(reads, targets, alignments)` handles [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) base-quality filtering, paired-end overlap reconciliation via `pair_ids`, posterior `weights`, and [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf)-style indel left-alignment, exposing `.indels` and `.interval_coverage(...)`. Pass `(pile, targets)` to `baclib.seq.align.pileup.ConsensusCaller` for fused substitution and indel consensus (or `substitutions=False, indels=True` for indels-only homopolymer polishing that preserves sample SNPs).
- **Variants & consequences**: `Variants.from_alignments` accepts `mode="haploid"` (clonal) or `mode="continuous"` (polymorphic mixtures, [breseq](https://barricklab.org/breseq)-style), `phasing="micro"` (read/pair micro-haplotypes), and `error_model="auto"` or an explicit `baclib.seq.reads.error.ErrorModel` (such as `ErrorModel.ILLUMINA` or `ErrorModel.ONT`). Call `variants.csq(annotated_seqs)` or `variants.mutated_proteins(annotated_seqs)` for [BCFtools](https://samtools.github.io/bcftools/) csq-style compound haplotype consequences, and `variants.apply(targets)` to patch non-overlapping edits.
- **Iterative polishing**: `Polisher(rounds=2)` chains `MapIndexer`, `ReadMapper`, haploid `Variants.from_alignments` ([Polypolish](https://github.com/rrwick/Polypolish)-style multi-mapper weighting), and `Variants.apply` until convergence.

## Examples

### Pairwise Alignment, Profile-HMM & Motif Scanning

```python
import numpy as np
from baclib.interval import Strand
from baclib.seq.align.cigar import CigarOp, Cigars
from baclib.seq.align.hmm import HmmAligner, HmmProfiles
from baclib.seq.align.motif import MotifScanner
from baclib.seq.align.pairwise import PairwiseAligner, PairwiseSearcher
from baclib.seq.align.profile import ProfileAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs, Profiles

# 1. WFA2 pairwise DNA alignment across both strands with extended CIGARs
ref = b"ACGTACGTACGTACGTGGGGCCCCAAAATTTTACGTACGTACGTACGT"
mut = b"ACGTACGTATGTACGTGGGCCCCAAAATTTTACGTACGTACGTACGT"
rc_mut = Seqs.from_parts([b"r"], [mut]).reverse_complement()[0].seq.tobytes()
q_dna = Seqs.from_parts([b"fwd", b"rev"], [mut, rc_mut])
t_dna = Seqs.from_parts([b"NC_000913.3", b"NC_000913.3"], [ref, ref])

alns = PairwiseAligner(
    matrix=SubstitutionMatrix.DNA,
    gap_open=4,
    gap_extend=2,
    mode="wfa",
    emit_cigar=True,
    both_strands=True,
)(q_dna, t_dna)
assert alns[0].query_interval.strand == Strand.FORWARD
assert alns[1].query_interval.strand == Strand.REVERSE
assert 0.9 < float(alns.fidents[0]) < 1.0
assert int(alns.cigars.op_counts[0, int(CigarOp.X)]) == 1
assert Cigars.parse([b"10=1X5="]).matches.tolist() == [15]

# 2. Striped Smith-Waterman search, PSSM alignment, and Plan-7 Profile-HMM domains
dom = (
    b"MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALT"
    b"NAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
)
q_prot = Seqs.from_parts([b"PF_recA_demo"], [dom])
proteome = Seqs.concat([Seqs.from_parts([b"recA"], [dom]), Seqs.random(Alphabet.AMINO, 3, 140, seed=5)])
sw_hits = PairwiseSearcher(matrix=SubstitutionMatrix.BLOSUM62, max_evalue=1e-5)(q_prot, proteome)
assert sw_hits.target_indices.tolist() == [0]
prof_alns = ProfileAligner(emit_cigar=True)(Profiles.from_seqs(q_prot), proteome[:1])
assert float(prof_alns.fidents[0]) == 1.0

hmms = HmmProfiles.from_seqs(q_prot)
hits = HmmAligner(max_evalue=1e-4, emit_cigar=True)(hmms, proteome)
domains = hits.to_domains(len(proteome))
assert len(hits) == 1 and len(domains[0]) == 1 and len(domains[1]) == 0

# 3. Ungapped PWM motif scan on both strands
site = b"TTGACATATATA"
probs = np.full((len(site), 4), 0.01, dtype=np.float32)
for i, base in enumerate(site):
    probs[i, int(Alphabet.DNA.kmer_lut[base])] = 0.97
motifs = Motifs.from_probs([b"sigma70_box"], [probs], alphabet=Alphabet.DNA)
site_rc = Seqs.from_parts([b"s"], [site]).reverse_complement()[0].seq.tobytes()
locus = Seqs.from_parts([b"NC_000913.3_prom"], [b"CGCGCGCGCGCG" + site + b"CGCGCGCGCGCG" + site_rc + b"CGCGCG"])
mhits = MotifScanner(max_pvalue=1e-4, both_strands=True)(motifs, locus).select_non_overlapping()
assert len(mhits) == 2 and len(mhits.to_features(motifs)) == 2
```

### Indexed Read Mapping, Coverage & Pileup Consensus

```python
from pathlib import Path
from baclib.interval import Interval, Intervals
from baclib.seq.align.chaining import Chainer
from baclib.seq.align.mapper import MapIndex, MapIndexer, ReadMapper
from baclib.seq.align.pileup import ConsensusCaller, Pileups
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs

# Build and .bacz round-trip a MapIndex over two loci (KL1, KL2)
loci = Seqs.from_parts(
    [b"KL1", b"KL2"],
    [
        Seqs.random(Alphabet.DNA, 1, 600, seed=11)[0].seq.tobytes(),
        Seqs.random(Alphabet.DNA, 1, 600, seed=22)[0].seq.tobytes(),
    ],
)
idx_path = Path("loci.bacz")
indexer = MapIndexer(seeder=MinimizerSeeder(k=15, w=5, canonical=True, hasher=NtHash2.DNA))
indexer(loci).save(idx_path)
index = MapIndex.load(idx_path)

# Map reads spanning a KL1 gene boundary and verify Bloom filter recall
kl1_seq = loci[0].seq.tobytes()
reads = Seqs.from_parts([b"r0", b"r1", b"r2"], [kl1_seq[80:260], kl1_seq[120:300], kl1_seq[100:280]])
assert bool(index.bloom_filter()(index.seeder(reads).hashes).all())

mapper = ReadMapper(chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40)
maps = mapper(reads, index)
reweighted, deconv = maps.deconvolve(len(loci), target_lengths=loci.lengths)
assert float(deconv.proportions[0]) > 0.99

prim = reweighted.primary()
cov = prim.interval_coverage(loci, Interval(120, 260).to_batch(), target_indices=[0], min_depth=2.0)
assert float(cov.breadths[0]) == 1.0 and float(cov.mean_depths[0]) >= 3.0

junc = prim.junction_support(Intervals.unstranded([100], [180]), Intervals.unstranded([180], [260]), target_indices=[0])
assert int(junc.spanning_reads[0]) == 3 and len(prim.breakpoints(loci)) == 0

pile = Pileups.from_alignments(reads, loci, prim)
cons = ConsensusCaller(min_depth=2)(pile, loci)
assert cons[0].seq.tobytes()[120:260] == kl1_seq[120:260]
```

### Variant Calling, Haplotype Consequences & Polishing

```python
import numpy as np
from baclib.interval import Interval, Strand
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import Reads
from baclib.seq.variants import ConsequenceKind, Polisher, Variants

# 1. Call micro-phased variants with an Illumina ErrorModel and evaluate CDS consequences
ref_seq = b"GGGGGGATGGCTGAATAACCCCCC"  # CDS [6, 18): ATG GCT GAA TAA -> M A E *
alt_seq = b"GGGGGGATGGCACAATAACCCCCC"  # pos 11 T->A (syn) + pos 12 G->C (E->Q)
targets = Seqs.from_parts([b"NC_000913.3"], [ref_seq])
reads = Reads.from_parts([f"r{i}".encode() for i in range(6)], [alt_seq] * 6)
alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, gap_open=4, gap_extend=2, emit_cigar=True)(
    reads, targets, query_indices=list(range(6)), target_indices=[0] * 6
)
vs = Variants.from_alignments(
    reads,
    targets,
    alns,
    mode="haploid",
    phasing="micro",
    min_qual=10.0,
    error_model=ErrorModel.ILLUMINA,
)
assert len(vs) == 2 and int(vs.haplotype_ids[0]) == int(vs.haplotype_ids[1]) >= 0
assert vs.apply(targets)[0].seq.tobytes() == alt_seq

cds = Features.from_list(
    [Feature(FeatureKey.CDS, Interval(6, 18, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"rpoB"}))]
)
ann = AnnotatedSeqs.from_parts(targets, [cds], circular=False)
csq, mut_prots = vs.mutated_proteins(ann)
assert len(vs.csq(ann)) == 1 and len(csq) == 1 and bool(csq.is_missense[0]) and not bool(csq.is_lof[0])
assert int(csq.kinds[0]) & int(ConsequenceKind.MISSENSE)
assert mut_prots[0].seq.tobytes() == b"MAQ"

# 2. Polish a draft contig with a point error and 1-bp deletion back to truth
rng = np.random.default_rng(12)
truth = np.frombuffer(b"ACGT", dtype=np.uint8)[rng.integers(0, 4, size=240)].tobytes()
wrong_base = b"C" if truth[80:81] != b"C" else b"G"
draft = Seqs.from_parts([b"KL1_draft"], [truth[:80] + wrong_base + truth[81:150] + truth[151:]])
polish_reads = Reads.from_parts([f"p{i}".encode() for i in range(6)], [truth] * 6)
polished = Polisher(rounds=2, error_model=ErrorModel.ILLUMINA)(polish_reads, draft)
assert polished[0].seq.tobytes() == truth
```
