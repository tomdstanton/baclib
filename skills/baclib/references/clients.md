# Public Repository Clients

`baclib.client` provides zero-dependency HTTP/1.1 clients built on the [Python](https://www.python.org/) standard library (`http.client`, `urllib`, `asyncio`) that parse remote payloads directly into read-only [NumPy](https://numpy.org/) `Batch`, `RaggedBatch`, and `Graphs` containers (`Seqs`, `AnnotatedSeqs`, `Features`, `HmmProfiles`, `Motifs`, `Pathways`, `Regulons`, `DistanceMatrices`, `PhyloTrees`).

## Client Lifecycle, Batch Contracts, Pooling & Rate Limiting

All repository clients subclass `baclib.client.base.Client`:

- **Context-managed lifecycle**: Always instantiate clients inside a `with ... as client:` block so pooled keep-alive `HTTPConnection` sockets are closed cleanly on exit.
- **Strict columnar batch inputs**: Multi-record endpoints accept only 1D NumPy columns (`Types.BytesArray`, `Types.Int32Array`), `Seqs` batches, optional `Intervals` batches, or upstream client `Batch` containers (`AssemblyReports`, `PlsdbPlasmids`, `UniProtEntries`, `InterProEntries`, `ProdoricCatalog`, `BigsdbLoci`, `BigsdbIsolates`, `PathogenwatchCollections`, `SchemeProfiles`). Scalar strings, lists of strings, and `View` cursors raise `TypeError`.
- **Canonical scalar arguments**: HTTP URLs, headers, and server-side query DSL strings take `str`; single biological codes matching `View` columns (such as `BIGSdbClient` `database: bytes` and `KeggClient` `database: bytes`) take ASCII `bytes`.
- **Deduplication & 1-to-1 scattering**: One-to-one `fetch_*` endpoints deduplicate unique keys upfront via `np.unique(..., return_inverse=True)`, dispatch non-blocking async HTTP batches (`aget_*` / `apost_*`), parse payloads in [Rust](https://www.rust-lang.org/) (`TabularReader`, `FastaReader`, `GffReader`, `GenBankReader`, `HmmProfiles`, `NewickReader`), and scatter rows back 1-to-1 in input order (raising `KeyError` on any missing key).
- **Rate limiting & backoff**: A thread-safe global rate slot enforces `polite_delay` across concurrent workers (`map_concurrent`, `map_batches`, `amap_concurrent`). Retryable HTTP statuses (default 429, 502, 503, 504) and transient socket errors trigger shared exponential cooldown (`retry_backoff * 2**attempt`).
- **Credential safety & env vars**: Cross-host HTTP redirects strip `api_key_header` automatically. API keys resolve from environment variables when `api_key=None`: `NCBI_API_KEY` (`NcbiDatasetsClient`, `NcbiNuccoreClient`, lowering default `polite_delay`), `PW_API_KEY` / `PATHOGENWATCH_API_KEY` (`PathogenwatchClient`, required), and `SEQHUB_TOKEN` / `SEQHUB_API_KEY` (`SeqHubClient`, required).
- **Direct socket streaming**: Clients exposing `stream_*` methods return a context-managed `baclib.io.fasta.FastaReader` backed by `baclib.client.base.HttpStreamReader` for bounded-RAM streaming without buffering full responses.

## Public Repository Client Catalog

| Client Symbol | Service & Auth | Key Methods | Returned Containers |
| :--- | :--- | :--- | :--- |
| `baclib.client.ncbi.NcbiDatasetsClient` | [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/) v2 (`NCBI_API_KEY` optional) | `fetch_reports`, `search_by_taxon`, `fetch_seqs(..., seq_type="genome" / "protein" / "cds" / "rna")`, `fetch_features`, `fetch_annotated_seqs` | `AssemblyReports`, `Seqs`, `Features`, `AnnotatedSeqs` |
| `baclib.client.ncbi.NcbiNuccoreClient` | [NCBI Entrez](https://www.ncbi.nlm.nih.gov/books/NBK25501/) nuccore (`NCBI_API_KEY` optional) | `fetch_seqs(..., intervals=)`, `fetch_annotated_seqs(..., intervals=)` | `Seqs`, `AnnotatedSeqs` |
| `baclib.client.plsdb.PlsdbClient` | [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) 2025 (public) | `filter_accessions`, `fetch_plasmids`, `fetch_seqs`, `fetch_annotated_seqs`, `search_seqs(seqs, search_type=PlsdbSearchType.MASH_SCREEN)` | `Types.BytesArray`, `PlsdbPlasmids`, `Seqs`, `AnnotatedSeqs`, `PlsdbHits` |
| `baclib.client.uniprot.UniProtClient` | [UniProt](https://www.uniprot.org/) REST (public) | `stream_seqs`, `search_seqs`, `fetch_seqs`, `search_entries`, `fetch_entries` | `FastaReader`, `Seqs`, `UniProtEntries` |
| `baclib.client.interpro.InterProClient` | [InterPro](https://www.ebi.ac.uk/interpro/) v7 (public) | `fetch_entries`, `search_entries`, `fetch_hmms(..., sources=, prefer_single=)` | `InterProEntries`, `HmmProfiles` |
| `baclib.client.kegg.KeggClient` | [KEGG](https://www.genome.jp/kegg/) REST (public) | `list_database`, `list_entries`, `list_organisms`, `find`, `conv_database`, `conv`, `link_database`, `link`, `fetch_entries`, `fetch_seqs`, `fetch_pathways(..., include_cofactors=)` | `KeggPairs`, `KeggOrganisms`, `KeggEntries`, `Seqs`, `Pathways` |
| `baclib.client.pathogenwatch.PathogenwatchClient` | [Pathogenwatch](https://pathogen.watch/) (`PW_API_KEY` required) | `list_collections`, `fetch_distance_matrices`, `fetch_trees` | `PathogenwatchCollections`, `DistanceMatrices`, `PhyloTrees` |
| `baclib.client.bigsdb.BIGSdbClient` | [BIGSdb](https://bigsdb.readthedocs.io/) ([PubMLST](https://pubmlst.org/) / [Institut Pasteur](https://bigsdb.pasteur.fr/)) | `BIGSdbClient.pubmlst()`, `BIGSdbClient.pasteur()`, `list_databases`, `list_schemes`, `list_loci`, `fetch_loci`, `stream_locus_alleles`, `fetch_locus_alleles`, `fetch_scheme_profiles`, `list_isolates`, `search_isolates`, `fetch_isolates`, `stream_isolate_contigs`, `fetch_isolate_contigs`, `query_sequence`, `query_profiles` | `BigsdbDatabases`, `BigsdbSchemes`, `BigsdbLoci`, `SchemeProfiles`, `BigsdbIsolates`, `AlleleHits`, `Seqs` |
| `baclib.client.dsmz.StrainInfoClient` | [DSMZ](https://bacdive.dsmz.de/) StrainInfo v2 (public) | `search_by_taxon`, `search_by_cc_no`, `search_by_designation`, `search_by_collection`, `fetch_passports` | `Types.Int32Array`, `StrainPassports` |
| `baclib.client.prodoric.ProdoricClient` | [PRODORIC](https://www.prodoric.de/) (public) | `fetch_catalog`, `fetch_motifs`, `fetch_regulator_motifs`, `fetch_regulons` | `ProdoricCatalog`, `Motifs`, `Regulons` |
| `baclib.client.seqhub.SeqHubClient` | [SeqHub](https://seqhub.org/) (`SEQHUB_TOKEN` required) | `annotate_proteins` (takes protein `Seqs`, deduplicates and batches up to 128) | `ProteinAnnotations` |

## NCBI Assembly QC Filtering & Nuccore Interval Slicing

- **Batch taxon search & `POST` batching**: `NcbiDatasetsClient.search_by_taxon(taxons, *, reference_only=False, assembly_levels=None, source="all", exclude_atypical=False, page_size=1000, limit=None)` accepts a 1D `Types.Int32Array` of TaxIDs or `Types.BytesArray` of taxon names in a single `POST genome/dataset_report` cursor stream (`source="refseq"`, `"genbank"`, or `"all"`, `exclude_atypical=True`, and `baclib.client.ncbi.AssemblyLevel`). `fetch_reports`, `fetch_seqs`, `fetch_features`, and `fetch_annotated_seqs` accept either `Types.BytesArray` or an `AssemblyReports` batch directly.
- **Vectorized QC columns on `baclib.client.ncbi.AssemblyReports`**: Keyed by `accessions` (`KeyedBase`), exposing `checkm_completeness`, `checkm_contamination`, `taxonomy_checks` (`baclib.client.ncbi.TaxonomyCheck`: `OK`, `INCONCLUSIVE`, `FAILED`), `assembly_statuses` (`baclib.client.ncbi.AssemblyStatus`: `CURRENT`, `SUPPRESSED`, `REPLACED`), `is_atypical`, `atypical_warnings`, `sequencing_techs`, `contig_n50s`, `contig_counts`, and `total_lengths`. Build offline from NCBI Datasets JSON dicts with `AssemblyReports.from_raw_dicts(items)`.
- **Server-side locus slicing (`NcbiNuccoreClient`)**: Pass `accessions: Types.BytesArray` plus optional 0-based half-open `intervals: Intervals` aligned 1-to-1 with `accessions` to `NcbiNuccoreClient.fetch_seqs` or `NcbiNuccoreClient.fetch_annotated_seqs` (converted automatically to Entrez 1-based inclusive `seq_start`, `seq_stop`, and `strand`).

## Examples

### Offline `AssemblyReports` QC Filtering, `SchemeProfiles` Grid Parsing & `ProteinAnnotations`

```python
import numpy as np
from baclib.client.bigsdb import SchemeProfiles
from baclib.client.ncbi import AssemblyLevel, AssemblyReports, AssemblyStatus, TaxonomyCheck
from baclib.client.seqhub import ProteinAnnotations

# 1. Parse NCBI Datasets v2 report dicts offline and apply vectorized QC filters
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

# 2. Parse BIGSdb allelic profiles via Rust TabularReader.parse_grid and lookup by ST key
profiles = SchemeProfiles.from_tsv_bytes(b"ST\tadk\tfumC\tclonal_complex\n10\t10\t11\tST10 Cplx\n131\t53\t40\tST131\n")
assert profiles.loci.tolist() == [b"adk", b"fumC"]
assert profiles[b"131"].alleles.tolist() == [b"53", b"40"]

# 3. Parse SeqHub protein annotation dicts offline (percentIdentity/queryCoverage scaled to [0, 1])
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
    query_ids=np.array([b"groL"], dtype="S"),
)
assert anns[b"groL"].accession == b"P0A6F5" and np.isclose(anns[b"groL"].fident, 0.982, atol=1e-4)
```

### Live NCBI Datasets & Entrez Nuccore Retrieval

<!-- live-network -->
```python
import numpy as np
from baclib.client.ncbi import AssemblyLevel, NcbiDatasetsClient, NcbiNuccoreClient
from baclib.interval import Intervals, Strand

with NcbiDatasetsClient() as ncbi:
    reports = ncbi.search_by_taxon(
        np.array([511145], dtype=np.int32),
        source="refseq",
        exclude_atypical=True,
        assembly_levels=[AssemblyLevel.COMPLETE_GENOME],
        limit=2,
    )
    accs = np.array([b"GCF_000005845.2"], dtype="S")
    ref_rep = ncbi.fetch_reports(accs)
    genome_seqs = ncbi.fetch_seqs(ref_rep, seq_type="genome")
    annotated = ncbi.fetch_annotated_seqs(ref_rep)
    assert len(reports) >= 1 and len(ref_rep) == 1 and len(genome_seqs) >= 1 and len(annotated) >= 1

with NcbiNuccoreClient() as nuccore:
    ivs = Intervals(
        starts=np.array([389], dtype=np.int32),
        ends=np.array([1900], dtype=np.int32),
        strands=np.array([Strand.FORWARD], dtype=np.int8),
    )
    locus = nuccore.fetch_annotated_seqs(np.array([b"NC_000913.3"], dtype="S"), intervals=ivs)
    assert len(locus) == 1
```

### Live PLSDB, UniProt Streaming & KEGG Pathway Retrieval

<!-- live-network -->
```python
import numpy as np
from baclib.client.kegg import KeggClient
from baclib.client.plsdb import PlsdbClient
from baclib.client.uniprot import UniProtClient

with PlsdbClient() as plsdb:
    plasmids = plsdb.fetch_plasmids(np.array([b"NZ_CP031107.1"], dtype="S"))
    plasmid_ann = plsdb.fetch_annotated_seqs(plasmids)
    assert len(plasmids) == 1 and len(plasmid_ann) == 1

with UniProtClient() as uniprot, uniprot.stream_seqs("accession:P0A7V0", compressed=True) as reader:
    prots = reader.load(limit=1)
    assert len(prots) == 1

with KeggClient() as kegg:
    ko_entries = kegg.fetch_entries(np.array([b"K00844", b"K02847"], dtype="S"))
    pathways = kegg.fetch_pathways(np.array([b"map00010"], dtype="S"), include_cofactors=False)
    assert len(ko_entries) == 2 and len(pathways) == 1
```
