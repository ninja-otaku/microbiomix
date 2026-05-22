# microbiomix

**Gut microbiome alpha and beta diversity analysis toolkit.**

`microbiomix` provides fast, dependency-light Python tools for computing standard microbiome diversity metrics from OTU/ASV count tables — no heavy bioinformatics runtimes required.

## Features

- **Alpha diversity** — Shannon index, Simpson index, Chao1 richness estimator, Pielou evenness, species richness
- **Beta diversity** — Bray-Curtis dissimilarity, Jaccard dissimilarity, NxN distance matrices
- **Taxonomy parsing** — GreenGenes and SILVA taxonomy string parsers
- **Longitudinal analysis** — stability index and diversity trend detection over time
- **OTU tables** — validate, compute relative abundances, convert between raw and relative count tables

## Install

```bash
pip install microbiomix
```

For optional visualization and scikit-bio integration:

```bash
pip install "microbiomix[full]"
```

## Quick Example

```python
from microbiomix import (
    OTUTable,
    AlphaDiversityCalculator,
    BetaDiversityCalculator,
    MicrobiomeProfile,
    LongitudinalAnalyzer,
    TaxonomyParser,
)

# Build an OTU table (rows = samples, columns = taxa)
table = OTUTable(
    sample_ids=["Patient_A_T0", "Patient_A_T1", "Patient_B_T0"],
    taxon_ids=["Bacteroidetes", "Firmicutes", "Proteobacteria", "Actinobacteria"],
    counts=[
        [150.0, 200.0, 30.0, 20.0],
        [100.0, 180.0, 80.0, 40.0],
        [300.0,  50.0, 10.0,  5.0],
    ],
)
assert table.validate()

# Alpha diversity
alpha = AlphaDiversityCalculator()
for i, sid in enumerate(table.sample_ids):
    counts = table.counts[i]
    print(f"{sid}: Shannon={alpha.shannon_index(counts):.3f}, Richness={alpha.species_richness(counts)}, Chao1={alpha.chao1_estimator(counts):.1f}")

# Beta diversity distance matrix
beta = BetaDiversityCalculator()
dm = beta.distance_matrix(table, method="bray_curtis")
print("Bray-Curtis distance matrix:")
for row in dm:
    print([f"{v:.3f}" for v in row])

# Longitudinal analysis
profiles = [
    MicrobiomeProfile(
        sample_id="Patient_A_T0", subject_id="Patient_A", timepoint=0,
        otu_counts=[150.0, 200.0, 30.0, 20.0],
        taxon_ids=["Bacteroidetes", "Firmicutes", "Proteobacteria", "Actinobacteria"],
    ),
    MicrobiomeProfile(
        sample_id="Patient_A_T1", subject_id="Patient_A", timepoint=30,
        otu_counts=[100.0, 180.0, 80.0, 40.0],
        taxon_ids=["Bacteroidetes", "Firmicutes", "Proteobacteria", "Actinobacteria"],
    ),
]
analyzer = LongitudinalAnalyzer()
print(f"Stability index: {analyzer.stability_index(profiles):.3f}")
print(f"Diversity trend: {analyzer.diversity_trend(profiles)}")

# Taxonomy parsing
parser = TaxonomyParser()
taxon = parser.parse_greengenes(
    "k__Bacteria;p__Firmicutes;c__Bacilli;o__Lactobacillales;f__Lactobacillaceae;g__Lactobacillus;s__acidophilus"
)
print(f"Taxon: {taxon.name} ({taxon.level.value}), lineage: {taxon.lineage}")
```

## License

Apache-2.0
