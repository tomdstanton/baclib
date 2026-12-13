r"""6-bit Linnaean and infraspecific taxonomic rank codes (`TaxonomicRank`) packed into `PhyloNode.RANK`."""

from enum import IntEnum


class TaxonomicRank(IntEnum):
    """6-bit Linnaean and infraspecific taxonomic rank codes (`0..40`) stored in `PhyloNode.RANK`."""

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
        """Resolve an NCBI or GTDB rank string/prefix into a [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank]."""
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
