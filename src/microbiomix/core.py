from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import math
import numpy as np
from scipy.spatial.distance import braycurtis
from scipy.stats import spearmanr


class TaxonomicLevel(Enum):
    KINGDOM = "kingdom"
    PHYLUM = "phylum"
    CLASS = "class"
    ORDER = "order"
    FAMILY = "family"
    GENUS = "genus"
    SPECIES = "species"


@dataclass
class Taxon:
    taxon_id: str
    name: str
    level: TaxonomicLevel
    lineage: list[str] = field(default_factory=list)


@dataclass
class OTUTable:
    """Operational Taxonomic Unit table. Rows = samples, columns = taxa."""

    sample_ids: list[str]
    taxon_ids: list[str]
    counts: list[list[float]]

    def validate(self) -> bool:
        """Checks that dimensions match and all counts are >= 0."""
        n_samples = len(self.sample_ids)
        n_taxa = len(self.taxon_ids)
        if len(self.counts) != n_samples:
            return False
        for row in self.counts:
            if len(row) != n_taxa:
                return False
            if any(c < 0 for c in row):
                return False
        return True

    def total_reads(self, sample_idx: int) -> float:
        """Sum of counts for a sample."""
        return sum(self.counts[sample_idx])

    def relative_abundance(self, sample_idx: int) -> list[float]:
        """Counts / total. Returns zeros if total = 0."""
        total = self.total_reads(sample_idx)
        if total == 0:
            return [0.0] * len(self.taxon_ids)
        return [c / total for c in self.counts[sample_idx]]

    def to_relative(self) -> OTUTable:
        """Returns new OTUTable with relative abundances."""
        new_counts = [self.relative_abundance(i) for i in range(len(self.sample_ids))]
        return OTUTable(
            sample_ids=list(self.sample_ids),
            taxon_ids=list(self.taxon_ids),
            counts=new_counts,
        )


class AlphaDiversityCalculator:
    """Computes within-sample diversity metrics."""

    def species_richness(self, counts: list[float]) -> int:
        """Number of OTUs with count > 0."""
        return sum(1 for c in counts if c > 0)

    def shannon_index(self, counts: list[float]) -> float:
        """H = -sum(p_i * ln(p_i)) for all p_i > 0."""
        total = sum(counts)
        if total == 0:
            return 0.0
        h = 0.0
        for c in counts:
            if c > 0:
                p = c / total
                h -= p * math.log(p)
        return h

    def simpson_index(self, counts: list[float]) -> float:
        """D = 1 - sum(p_i^2) for relative abundances, or 1 - sum(n_i*(n_i-1))/(N*(N-1)) for raw."""
        total = sum(counts)
        if total == 0:
            return 0.0
        # Detect whether these look like raw integer counts or relative abundances
        # If all values are <= 1.0, treat as relative abundances
        if all(c <= 1.0 for c in counts):
            # Use p_i^2 formula
            return 1.0 - sum((c / total) ** 2 for c in counts if c > 0)
        else:
            n = total
            if n <= 1:
                return 0.0
            return 1.0 - sum(c * (c - 1) for c in counts if c > 0) / (n * (n - 1))

    def chao1_estimator(self, counts: list[float]) -> float:
        """Chao1 richness estimator based on singletons and doubletons."""
        s_obs = self.species_richness(counts)
        f1 = sum(1 for c in counts if c == 1)
        f2 = sum(1 for c in counts if c == 2)
        if f1 == 0:
            return float(s_obs)
        if f2 == 0:
            return float(s_obs) + f1 * (f1 - 1) / 2.0
        return float(s_obs) + (f1 ** 2) / (2.0 * f2)

    def evenness(self, counts: list[float]) -> float:
        """Pielou's J = H / ln(S). Returns 0 if S <= 1."""
        s = self.species_richness(counts)
        if s <= 1:
            return 0.0
        h = self.shannon_index(counts)
        return h / math.log(s)


class BetaDiversityCalculator:
    """Computes between-sample diversity."""

    def bray_curtis(self, counts_a: list[float], counts_b: list[float]) -> float:
        """Bray-Curtis dissimilarity = sum|a_i - b_i| / sum(a_i + b_i)."""
        denom = sum(a + b for a, b in zip(counts_a, counts_b))
        if denom == 0:
            return 1.0
        numer = sum(abs(a - b) for a, b in zip(counts_a, counts_b))
        return numer / denom

    def jaccard_dissimilarity(self, counts_a: list[float], counts_b: list[float]) -> float:
        """Jaccard dissimilarity based on presence/absence: 1 - (shared / union)."""
        present_a = set(i for i, c in enumerate(counts_a) if c > 0)
        present_b = set(i for i, c in enumerate(counts_b) if c > 0)
        union = present_a | present_b
        if not union:
            return 1.0
        shared = present_a & present_b
        return 1.0 - len(shared) / len(union)

    def distance_matrix(self, table: OTUTable, method: str = "bray_curtis") -> list[list[float]]:
        """Returns NxN matrix of pairwise dissimilarities between all samples."""
        n = len(table.sample_ids)
        matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                counts_a = table.counts[i]
                counts_b = table.counts[j]
                if method == "bray_curtis":
                    d = self.bray_curtis(counts_a, counts_b)
                elif method == "jaccard":
                    d = self.jaccard_dissimilarity(counts_a, counts_b)
                else:
                    raise ValueError(f"Unknown method: {method}. Use 'bray_curtis' or 'jaccard'.")
                matrix[i][j] = d
                matrix[j][i] = d
        return matrix


_GREENGENES_PREFIXES = {
    "k__": TaxonomicLevel.KINGDOM,
    "p__": TaxonomicLevel.PHYLUM,
    "c__": TaxonomicLevel.CLASS,
    "o__": TaxonomicLevel.ORDER,
    "f__": TaxonomicLevel.FAMILY,
    "g__": TaxonomicLevel.GENUS,
    "s__": TaxonomicLevel.SPECIES,
}

_SILVA_LEVELS = [
    TaxonomicLevel.KINGDOM,
    TaxonomicLevel.PHYLUM,
    TaxonomicLevel.CLASS,
    TaxonomicLevel.ORDER,
    TaxonomicLevel.FAMILY,
    TaxonomicLevel.GENUS,
    TaxonomicLevel.SPECIES,
]


class TaxonomyParser:
    """Parses taxonomy strings into Taxon objects."""

    def parse_greengenes(self, taxonomy_str: str) -> Taxon:
        """Parses GreenGenes-style taxonomy strings.

        Example: "k__Bacteria;p__Firmicutes;c__Bacilli;..."
        """
        parts = [p.strip() for p in taxonomy_str.split(";") if p.strip()]
        lineage: list[str] = []
        name = ""
        level = TaxonomicLevel.KINGDOM
        taxon_id = taxonomy_str.strip()

        for part in parts:
            matched = False
            for prefix, tax_level in _GREENGENES_PREFIXES.items():
                if part.startswith(prefix):
                    taxon_name = part[len(prefix):]
                    if taxon_name:
                        lineage.append(taxon_name)
                        name = taxon_name
                        level = tax_level
                    matched = True
                    break
            if not matched:
                # Unknown prefix — store as-is
                lineage.append(part)
                name = part

        return Taxon(taxon_id=taxon_id, name=name, level=level, lineage=lineage)

    def parse_silva(self, taxonomy_str: str) -> Taxon:
        """Parses SILVA-style taxonomy strings.

        Example: "Bacteria;Firmicutes;Bacilli;..."
        """
        parts = [p.strip() for p in taxonomy_str.split(";") if p.strip()]
        lineage: list[str] = [p for p in parts if p]
        taxon_id = taxonomy_str.strip()

        if not lineage:
            return Taxon(taxon_id=taxon_id, name="", level=TaxonomicLevel.KINGDOM, lineage=[])

        name = lineage[-1]
        level_idx = min(len(lineage) - 1, len(_SILVA_LEVELS) - 1)
        level = _SILVA_LEVELS[level_idx]

        return Taxon(taxon_id=taxon_id, name=name, level=level, lineage=lineage)


@dataclass
class MicrobiomeProfile:
    """Complete microbiome profile for a single sample."""

    sample_id: str
    subject_id: str
    timepoint: int = 0
    body_site: str = "gut"
    otu_counts: list[float] = field(default_factory=list)
    taxon_ids: list[str] = field(default_factory=list)

    @property
    def shannon(self) -> float:
        """Shannon diversity index."""
        calc = AlphaDiversityCalculator()
        return calc.shannon_index(self.otu_counts)

    @property
    def richness(self) -> int:
        """Species richness (number of OTUs with count > 0)."""
        calc = AlphaDiversityCalculator()
        return calc.species_richness(self.otu_counts)

    @property
    def dominant_taxon(self) -> Optional[str]:
        """Taxon ID with the highest count, or None if empty."""
        if not self.otu_counts or not self.taxon_ids:
            return None
        max_count = max(self.otu_counts)
        if max_count == 0:
            return None
        max_idx = self.otu_counts.index(max_count)
        return self.taxon_ids[max_idx]


class LongitudinalAnalyzer:
    """Analyzes microbiome changes over time."""

    def stability_index(self, profiles: list[MicrobiomeProfile]) -> float:
        """Mean Bray-Curtis similarity (1 - dissimilarity) between consecutive timepoints."""
        if len(profiles) <= 1:
            return 1.0
        sorted_profiles = sorted(profiles, key=lambda p: p.timepoint)
        beta = BetaDiversityCalculator()
        similarities = []
        for i in range(len(sorted_profiles) - 1):
            a = sorted_profiles[i].otu_counts
            b = sorted_profiles[i + 1].otu_counts
            dissimilarity = beta.bray_curtis(a, b)
            similarities.append(1.0 - dissimilarity)
        return sum(similarities) / len(similarities)

    def diversity_trend(self, profiles: list[MicrobiomeProfile]) -> str:
        """Returns 'INCREASING', 'DECREASING', or 'STABLE' based on Shannon diversity over time."""
        if len(profiles) <= 1:
            return "STABLE"
        sorted_profiles = sorted(profiles, key=lambda p: p.timepoint)
        first_shannon = sorted_profiles[0].shannon
        last_shannon = sorted_profiles[-1].shannon
        slope = last_shannon - first_shannon
        if slope > 0.1:
            return "INCREASING"
        elif slope < -0.1:
            return "DECREASING"
        else:
            return "STABLE"
