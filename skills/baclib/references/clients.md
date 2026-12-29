# Public Repository Clients

`baclib.client` provides zero-dependency HTTP/1.1 clients built on the [Python](https://www.python.org/) standard library (`http.client`, `urllib`, `asyncio`) that parse remote payloads directly into read-only [NumPy](https://numpy.org/) `Batch`, `RaggedBatch`, and `Graphs` containers (`Seqs`, `AnnotatedSeqs`, `Features`, `HmmProfiles`, `Motifs`, `Pathways`, `Regulons`).

## Client Lifecycle, Pooling, Retries & Rate Limiting

All repository clients subclass `baclib.client.base.Client`:

- **Context-managed lifecycle**: Always instantiate clients inside a `with ... as client:` block so pooled keep-alive `HTTPConnection` sockets are closed cleanly on exit.
- **Shared configuration kwargs**: Every client accepts `base_url`, `api_key`, `timeout`, `max_concurrency`, `polite_delay`, `max_retries`, `retry_backoff`, `retry_statuses`, `follow_redirects`, and `headers`.
- **Rate limiting & backoff**: A thread-safe global rate slot enforces `polite_delay` across concurrent workers (`map_concurrent`, `map_batches`, `amap_concurrent`). Retryable HTTP statuses (default 429, 502, 503, 504) and transient socket errors trigger shared exponential cooldown (`retry_backoff * 2**attempt`).
- **Missing-record behavior & batching**: Batch `fetch_*` methods deduplicate input tokens, partition requests into API-compliant `batch_size` chunks, and raise `KeyError` on unresolved IDs unless `allow_missing=True`.
- **Credential safety & env vars**: Cross-host HTTP redirects strip `api_key_header` automatically. API keys resolve from environment variables when `api_key=None`: `NCBI_API_KEY` (`NcbiDatasetsClient`, `NcbiNuccoreClient`, lowering default `polite_delay`) and `PW_API_KEY` / `PATHOGENWATCH_API_KEY` (`PathogenwatchClient`, required).
- **Direct socket streaming**: Clients exposing `stream_*` methods return a context-managed `baclib.io.fasta.FastaReader` backed by `baclib.client.base.HttpStreamReader` for bounded-RAM streaming without buffering full responses.

## Public Repository Client Catalog

| Client Symbol | Service & Auth | Key Methods | Returned Containers |
| :--- | :--- | :--- | :--- |
| `baclib.client.ncbi.NcbiDatasetsClient` | [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 (`NCBI_API_KEY` optional) | `fetch_reports`, `search_by_taxon`, `fetch_seqs(..., seq_type="genome" / "protein" / "cds" / "rna")`, `fetch_features`, `fetch_annotated_seqs` | `AssemblyReports`, `Seqs`, `Features`, `AnnotatedSeqs` |
| `baclib.client.ncbi.NcbiNuccoreClient` | [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) nuccore (`NCBI_API_KEY` optional) | `fetch_seqs`, `fetch_annotated_seqs`, `fetch_fasta_bytes`, `fetch_genbank_bytes` (with `NuccoreQuery` slicing) | `Seqs`, `AnnotatedSeqs`, `bytes` |
| `baclib.client.plsdb.PlsdbClient` | [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) 2025 (public) | `filter_accessions`, `fetch_plasmids`, `fetch_seqs`, `fetch_annotated_seqs`, `search_seqs(..., search_type=PlsdbSearchType.MASH_SCREEN)` | `PlsdbPlasmids`, `Seqs`, `AnnotatedSeqs`, `PlsdbHits` |
| `baclib.client.uniprot.UniProtClient` | [UniProt](https://www.uniprot.org/) REST (public) | `stream_seqs`, `search_seqs`, `fetch_seqs`, `search_entries`, `fetch_entries` | `FastaReader`, `Seqs`, `UniProtEntries` |
| `baclib.client.interpro.InterProClient` | [InterPro](https://www.ebi.ac.uk/interpro/) v7 (public) | `fetch_entries`, `count_entries`, `search_entries`, `resolve_hmm_targets`, `fetch_hmms(..., sources=, prefer_single=)` | `InterProEntries`, `HmmProfiles` |
| `baclib.client.kegg.KeggClient` | [KEGG](https://www.genome.jp/kegg/) REST (public) | `info`, `list_entries`, `list_organisms`, `find`, `get`, `conv`, `link`, `fetch_entries`, `fetch_seqs`, `fetch_pathways(..., include_cofactors=)` | `KeggPairs`, `KeggOrganisms`, `KeggEntries`, `Seqs`, `Pathways` |
| `baclib.client.pathogenwatch.PathogenwatchClient` | [Pathogenwatch](https://pathogen.watch/) (`PW_API_KEY` required) | `list_collections`, `get_collection`, `get_collection_genomes`, `download_distance_matrix`, `download_analysis`, `download_metadata`, `fetch_collection_bundle` | `PathogenwatchCollections`, `PathogenwatchCollectionBundle` |
| `baclib.client.bigsdb.BIGSdbClient` | [BIGSdb](https://bigsdb.readthedocs.io/) ([PubMLST](https://pubmlst.org/) / [Institut Pasteur](https://bigsdb.pasteur.fr/)) | `BIGSdbClient.pubmlst()`, `BIGSdbClient.pasteur()`, `list_databases`, `list_schemes`, `list_loci`, `fetch_loci`, `stream_locus_alleles`, `fetch_locus_alleles`, `fetch_scheme_alleles`, `fetch_scheme_profiles`, `list_isolates`, `search_isolates`, `fetch_isolates`, `stream_isolate_contigs`, `fetch_isolate_contigs`, `query_sequence`, `query_designations` | `BigsdbDatabases`, `BigsdbSchemes`, `BigsdbLoci`, `SchemeProfiles`, `BigsdbIsolates`, `AlleleHits`, `Seqs` |
| `baclib.client.dsmz.StrainInfoClient` | [DSMZ](https://bacdive.dsmz.de/) StrainInfo v2 (public) | `search_by_taxon`, `search_by_cc_no`, `search_by_designation`, `search_by_collection`, `fetch_passports`, `fetch_taxon_passports` | `StrainPassports` |
| `baclib.client.prodoric.ProdoricClient` | [PRODORIC](https://www.prodoric.de/) (public) | `fetch_catalog`, `fetch_motifs`, `fetch_regulator_motifs`, `fetch_regulons`, `parse_motif_dicts`, `parse_regulon_dicts` | `ProdoricCatalog`, `Motifs`, `Regulons` |

## NCBI Assembly QC Filtering & Nuccore Slicing

- **Taxon search filters**: `NcbiDatasetsClient.search_by_taxon(taxon, *, reference_only=False, assembly_level=None, source="all", exclude_atypical=False, page_size=1000, limit=None)` supports server-side `source="refseq"`, `"genbank"`, or `"all"`, `exclude_atypical=True`, and `baclib.client.ncbi.AssemblyLevel` filtering (`COMPLETE_GENOME`, `CHROMOSOME`, `SCAFFOLD`, `CONTIG`).
- **Vectorized QC columns on `baclib.client.ncbi.AssemblyReports`**: Keyed by `accessions` (`KeyedBase`), exposing `checkm_completeness`, `checkm_contamination`, `taxonomy_checks` (`baclib.client.ncbi.TaxonomyCheck`: `OK`, `INCONCLUSIVE`, `FAILED`), `assembly_statuses` (`baclib.client.ncbi.AssemblyStatus`: `CURRENT`, `SUPPRESSED`, `REPLACED`), `is_atypical`, `atypical_warnings`, `sequencing_techs`, `contig_n50s`, `contig_counts`, and `total_lengths`. Build offline from NCBI Datasets JSON dicts with `AssemblyReports.from_raw_dicts(items)`.
- **Server-side locus slicing (`baclib.client.ncbi.NuccoreQuery`)**: Parse accession and 1-based inclusive range specs (`"NC_000913.3:390-1900"`, `"NC_000913.3:c1000..2500"`, descending coordinates, or semicolon-separated lists) with `NuccoreQuery.parse` or `NuccoreQuery.parse_many` before passing to `NcbiNuccoreClient.fetch_seqs` or `NcbiNuccoreClient.fetch_annotated_seqs`. Use `NuccoreQuery.is_assembly_accession(tok)` to distinguish RefSeq/GenBank assembly accessions (GCF_/GCA_) from nuccore sequence accessions.

## Examples

### Offline `NuccoreQuery` Parsing & `AssemblyReports` QC Filtering

```python
import numpy as np
from baclib.client.ncbi import (
    AssemblyLevel,
    AssemblyReports,
    AssemblyStatus,
    NuccoreQuery,
    TaxonomyCheck,
)
from baclib.interval import Strand

# 1. Parse nuccore slice specifications (1-based inclusive ranges + strand normalization)
queries = NuccoreQuery.parse_many("NC_000913.3:390-1900; NZ_CP031107.1:c500..1200")
assert len(queries) == 2
assert queries[0].is_sliced and queries[0].strand == Strand.FORWARD
assert queries[1].strand == Strand.REVERSE and queries[1].canonical_spec == "NZ_CP031107.1:500-1200(-)"
assert NuccoreQuery.is_assembly_accession("GCF_000005845.2") is True
assert NuccoreQuery.is_assembly_accession("NC_000913.3") is False

# 2. Parse NCBI Datasets v2 report dicts offline and apply vectorized QC filters
raw_reports = [
    {
        "accession": "GCF_000005845.2",
        "paired_accession": "GCA_000005845.2",
        "organism": {"tax_id": 511145, "infraspecific_names": {"strain": "K-12"}},
        "assembly_info": {
            "assembly_level": "Complete Genome",
            "assembly_status": "current",
            "sequencing_tech": "Sanger",
            "atypical": {"is_atypical": False, "warnings": []},
        },
        "assembly_stats": {"number_of_contigs": 1, "total_sequence_length": 4641652, "contig_n50": 4641652},
        "checkm_info": {"completeness": 99.9, "contamination": 0.1},
        "average_nucleotide_identity": {"taxonomy_check_status": "OK"},
    },
    {
        "accession": "GCA_000009999.1",
        "organism": {"tax_id": 511145},
        "assembly_info": {
            "assembly_level": "Contig",
            "assembly_status": "current",
            "sequencing_tech": "Illumina",
            "atypical": {"is_atypical": True, "warnings": ["contaminated"]},
        },
        "assembly_stats": {"number_of_contigs": 420, "total_sequence_length": 5900000, "contig_n50": 25000},
        "checkm_info": {"completeness": 94.0, "contamination": 8.5},
        "average_nucleotide_identity": {"taxonomy_check_status": "Failed"},
    },
]
reports = AssemblyReports.from_raw_dicts(raw_reports)
qc_mask = (
    (reports.assembly_statuses == int(AssemblyStatus.CURRENT))
    & (reports.taxonomy_checks == int(TaxonomyCheck.OK))
    & (reports.assembly_levels >= int(AssemblyLevel.SCAFFOLD))
    & (~reports.is_atypical)
    & (reports.checkm_completeness >= 95.0)
    & (reports.checkm_contamination <= 5.0)
    & (reports.contig_n50s >= 100_000)
)
passed = reports[qc_mask]
assert passed.accessions.tolist() == [b"GCF_000005845.2"]
assert passed[b"GCF_000005845.2"].sequencing_tech == b"Sanger"
assert reports[b"GCA_000009999.1"].atypical_warnings == b"contaminated"
assert bool(np.all(passed.contig_n50s >= 100_000))
```

### Live NCBI Datasets & Entrez Nuccore Retrieval

<!-- live-network -->
```python
from baclib.client.ncbi import AssemblyLevel, NcbiDatasetsClient, NcbiNuccoreClient

with NcbiDatasetsClient() as ncbi:
    reports = ncbi.search_by_taxon(
        511145,
        source="refseq",
        exclude_atypical=True,
        assembly_level=AssemblyLevel.COMPLETE_GENOME,
        limit=2,
    )
    ref_rep = ncbi.fetch_reports(["GCF_000005845.2"])
    genome_seqs = ncbi.fetch_seqs(["GCF_000005845.2"], seq_type="genome")
    annotated = ncbi.fetch_annotated_seqs(["GCF_000005845.2"])
    assert len(reports) >= 1 and len(ref_rep) == 1 and len(genome_seqs) >= 1 and len(annotated) >= 1

with NcbiNuccoreClient() as nuccore:
    locus = nuccore.fetch_annotated_seqs("NC_000913.3:390-1900")
    assert len(locus) == 1
```

### Live PLSDB, UniProt Streaming & KEGG Pathway Retrieval

<!-- live-network -->
```python
from baclib.client.kegg import KeggClient
from baclib.client.plsdb import PlsdbClient
from baclib.client.uniprot import UniProtClient

with PlsdbClient() as plsdb:
    plasmids = plsdb.fetch_plasmids(["NZ_CP031107.1"])
    plasmid_ann = plsdb.fetch_annotated_seqs(["NZ_CP031107.1"])
    assert len(plasmids) == 1 and len(plasmid_ann) == 1

with UniProtClient() as uniprot, uniprot.stream_seqs("accession:P0A7V0", compressed=True) as reader:
    prots = reader.load(limit=1)
    assert len(prots) == 1

with KeggClient() as kegg:
    ko_entries = kegg.fetch_entries(["K00844", "K02847"])
    pathways = kegg.fetch_pathways(["map00010"], include_cofactors=False)
    assert len(ko_entries) == 2 and len(pathways) == 1
```
