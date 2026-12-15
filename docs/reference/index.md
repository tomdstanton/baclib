---
title: API Reference
subtitle: baclib Modules
description: API overview for baclib modules across core SoA, I/O, sequences, alignment, graphs, math, phylogenetics, and clients.
author: Tom Stanton
icon: lucide/code-xml
---

# API Reference

- **Core SoA & Primitives**: `baclib.struct`, `baclib.types`, `baclib.bitfield`, `baclib.catalog`, `baclib.arrow`, `baclib.hashing`, `baclib.interval`, `baclib.suffix`
- **Streaming & Batch I/O**: `baclib.io.{auto,base,zstd,bacz,array,store,fasta,fastq,genbank,gff,gfa,paf,bed,vcf,motif,hmm,newick}`
- **Sequences, Gene Prediction, Seeds, Alignment, Profile-HMMs, Motifs & Variants**: `baclib.seq.{alphabet,models,motifs,assembly,genome,orf,gene,codons,hashing,clustering,variants}`, `baclib.seq.kmers.{seeds,sketches}`, `baclib.seq.align.{anchors,cigar,chaining,pairwise,profile,hmm,pileup,wfa,score,motif}`
- **Graphs, Pathways, Math & Phylogenetics**: `baclib.graph.{models,clustering,matching,pathway}`, `baclib.math.{functions,sparse,clustering}`, `baclib.phylo.{ranks,models,inference}`
- **Repository API Clients**: `baclib.client.{base,ncbi,interpro,kegg,uniprot,dsmz,pathogenwatch,plsdb,prodoric,bigsdb}`
