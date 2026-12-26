"""6-bit prokaryotic and Linnaean taxonomic rank hierarchy (`TaxonomicRank`).

Defines [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank], a compact `IntEnum` encoding
taxonomic levels from `NO_RANK` (0) and `DOMAIN` (1) through standard Linnaean ranks
(`PHYLUM`, `CLASS`, `ORDER`, `FAMILY`, `GENUS`, `SPECIES`) down to microbial infraspecific
typing levels (`SEROVAR`, `GENOTYPE`, `LINEAGE`, `CLADE`, `STRAIN`, `ISOLATE`).

Every rank fits inside the 6-bit `PhyloNode.RANK` bitfield (0 to 63) of
[`PhyloNode`][baclib.phylo.models.PhyloNode], enabling vectorized rank filtering and
taxonomic collapsing ([`PhyloTrees.collapse_to_rank`][baclib.phylo.models.PhyloTrees.collapse_to_rank])
without string allocations. Because enum values increase monotonically from coarsest
(`DOMAIN`) to finest (`ISOLATE`), ordinary integer comparisons directly test taxonomic
specificity (for example, `TaxonomicRank.GENUS < TaxonomicRank.SPECIES`).

Examples:
    ```python
    from baclib.phylo.ranks import TaxonomicRank

    assert TaxonomicRank.from_str("d__") is TaxonomicRank.DOMAIN
    assert TaxonomicRank.from_str("g__") is TaxonomicRank.GENUS
    assert TaxonomicRank.from_str(b"subspecies") is TaxonomicRank.SUBSPECIES
    assert TaxonomicRank.DOMAIN < TaxonomicRank.FAMILY < TaxonomicRank.SPECIES < TaxonomicRank.STRAIN
    ```
"""

from enum import IntEnum


class TaxonomicRank(IntEnum):
    """6-bit ordered Linnaean and microbial infraspecific rank codes (0 to 40) stored in `PhyloNode.RANK`.

    Values increase monotonically with taxonomic resolution from `DOMAIN` (1) to `ISOLATE`
    (40), with `NO_RANK` (0) reserved for unranked internal clades. Any unassigned 6-bit
    integer in 0 to 63 falls back to `NO_RANK` via `_missing_`.

    Examples:
        ```python
        from baclib.phylo.ranks import TaxonomicRank

        assert TaxonomicRank.from_str("superkingdom") is TaxonomicRank.DOMAIN
        assert TaxonomicRank.from_str("s__") is TaxonomicRank.SPECIES
        assert TaxonomicRank(63) is TaxonomicRank.NO_RANK
        ```
    """

    NO_RANK = 0
    DOMAIN = 1
    KINGDOM = 2
    SUBKINGDOM = 3
    SUPERPHYLUM = 4
    PHYLUM = 5
    SUBPHYLUM = 6
    SUPERCLASS = 7
    CLASS = 8
    SUBCLASS = 9
    INFRACLASS = 10
    COHORT = 11
    SUPERORDER = 12
    ORDER = 13
    SUBORDER = 14
    INFRAORDER = 15
    PARVORDER = 16
    SUPERFAMILY = 17
    FAMILY = 18
    SUBFAMILY = 19
    TRIBE = 20
    SUBTRIBE = 21
    GENUS = 22
    SUBGENUS = 23
    SPECIES_GROUP = 24
    SPECIES_SUBGROUP = 25
    SPECIES = 26
    SUBSPECIES = 27
    VARIETAS = 28
    FORMA = 29
    SEROGROUP = 30
    SEROTYPE = 31
    SEROVAR = 32
    PATHOVAR = 33
    BIOVAR = 34
    PHAGE_TYPE = 35
    GENOTYPE = 36
    LINEAGE = 37
    CLADE = 38
    STRAIN = 39
    ISOLATE = 40

    @classmethod
    def _missing_(cls, value: object) -> TaxonomicRank | None:
        if isinstance(value, int) and 0 <= value <= 63:
            return cls.NO_RANK
        return None

    @classmethod
    def from_str(cls, raw: str | bytes | None) -> TaxonomicRank:
        """Resolve an [NCBI Taxonomy](https://www.ncbi.nlm.nih.gov/taxonomy) name or [GTDB](https://gtdb.ecogenomic.org/) prefix string into a [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank].

        Normalizes case, whitespace, and hyphens/underscores, mapping NCBI synonyms (such
        as `"superkingdom"` and `"realm"`), GTDB single-letter rank prefixes (such as
        `"d__"` through `"s__"`), and enum member names. Unrecognized or empty strings
        return `TaxonomicRank.NO_RANK`.

        Args:
            raw: Rank label string, ASCII/UTF-8 bytes, or `None`.

        Returns:
            Matched [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank] enum member, or
            `TaxonomicRank.NO_RANK` when unrecognized.

        Examples:
            ```python
            from baclib.phylo.ranks import TaxonomicRank

            assert TaxonomicRank.from_str("p__") is TaxonomicRank.PHYLUM
            assert TaxonomicRank.from_str("species-group") is TaxonomicRank.SPECIES_GROUP
            assert TaxonomicRank.from_str("unknown") is TaxonomicRank.NO_RANK
            ```
        """
        if not raw:
            return cls.NO_RANK
        norm = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw).strip().lower()
        norm = norm.replace(" ", "_").replace("-", "_")
        match norm:
            case "superkingdom" | "realm" | "d__":
                return cls.DOMAIN
            case "k__":
                return cls.KINGDOM
            case "p__":
                return cls.PHYLUM
            case "c__":
                return cls.CLASS
            case "o__":
                return cls.ORDER
            case "f__":
                return cls.FAMILY
            case "g__":
                return cls.GENUS
            case "s__":
                return cls.SPECIES
            case _:
                try:
                    return cls[norm.upper()]
                except KeyError:
                    return cls.NO_RANK
