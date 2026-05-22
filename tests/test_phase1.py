"""Phase 1 tests for microbiomix — 55+ test methods."""
from __future__ import annotations

import math
import pytest

from microbiomix.core import (
    AlphaDiversityCalculator,
    BetaDiversityCalculator,
    LongitudinalAnalyzer,
    MicrobiomeProfile,
    OTUTable,
    Taxon,
    TaxonomicLevel,
    TaxonomyParser,
)


# ---------------------------------------------------------------------------
# TestOTUTable
# ---------------------------------------------------------------------------
class TestOTUTable:
    def _make_table(self) -> OTUTable:
        return OTUTable(
            sample_ids=["S1", "S2"],
            taxon_ids=["T1", "T2", "T3"],
            counts=[[10.0, 20.0, 30.0], [5.0, 0.0, 15.0]],
        )

    def test_validate_valid(self):
        table = self._make_table()
        assert table.validate() is True

    def test_validate_wrong_row_count(self):
        table = OTUTable(
            sample_ids=["S1", "S2", "S3"],
            taxon_ids=["T1", "T2"],
            counts=[[1.0, 2.0], [3.0, 4.0]],
        )
        assert table.validate() is False

    def test_validate_wrong_col_count(self):
        table = OTUTable(
            sample_ids=["S1"],
            taxon_ids=["T1", "T2", "T3"],
            counts=[[1.0, 2.0]],
        )
        assert table.validate() is False

    def test_validate_negative_count(self):
        table = OTUTable(
            sample_ids=["S1"],
            taxon_ids=["T1", "T2"],
            counts=[[-1.0, 2.0]],
        )
        assert table.validate() is False

    def test_validate_empty_table(self):
        table = OTUTable(sample_ids=[], taxon_ids=[], counts=[])
        assert table.validate() is True

    def test_total_reads_sample0(self):
        table = self._make_table()
        assert table.total_reads(0) == 60.0

    def test_total_reads_sample1(self):
        table = self._make_table()
        assert table.total_reads(1) == 20.0

    def test_relative_abundance_sums_to_one(self):
        table = self._make_table()
        rel = table.relative_abundance(0)
        assert abs(sum(rel) - 1.0) < 1e-9

    def test_relative_abundance_zero_count_sample(self):
        table = OTUTable(
            sample_ids=["S1"],
            taxon_ids=["T1", "T2"],
            counts=[[0.0, 0.0]],
        )
        rel = table.relative_abundance(0)
        assert rel == [0.0, 0.0]

    def test_relative_abundance_values(self):
        table = self._make_table()
        rel = table.relative_abundance(0)
        assert abs(rel[0] - 10 / 60) < 1e-9
        assert abs(rel[1] - 20 / 60) < 1e-9
        assert abs(rel[2] - 30 / 60) < 1e-9

    def test_to_relative_returns_new_table(self):
        table = self._make_table()
        rel_table = table.to_relative()
        assert rel_table is not table

    def test_to_relative_sums_to_one(self):
        table = self._make_table()
        rel_table = table.to_relative()
        for i in range(len(rel_table.sample_ids)):
            assert abs(sum(rel_table.counts[i]) - 1.0) < 1e-9

    def test_to_relative_preserves_sample_ids(self):
        table = self._make_table()
        rel_table = table.to_relative()
        assert rel_table.sample_ids == table.sample_ids

    def test_to_relative_preserves_taxon_ids(self):
        table = self._make_table()
        rel_table = table.to_relative()
        assert rel_table.taxon_ids == table.taxon_ids


# ---------------------------------------------------------------------------
# TestAlphaDiversityCalculator
# ---------------------------------------------------------------------------
class TestAlphaDiversityCalculator:
    def setup_method(self):
        self.calc = AlphaDiversityCalculator()

    def test_species_richness_all_zero(self):
        assert self.calc.species_richness([0.0, 0.0, 0.0]) == 0

    def test_species_richness_mixed(self):
        assert self.calc.species_richness([10.0, 0.0, 5.0]) == 2

    def test_species_richness_all_present(self):
        assert self.calc.species_richness([1.0, 2.0, 3.0]) == 3

    def test_species_richness_empty(self):
        assert self.calc.species_richness([]) == 0

    def test_shannon_uniform_is_max(self):
        # Uniform distribution has max entropy
        uniform = [25.0, 25.0, 25.0, 25.0]
        h = self.calc.shannon_index(uniform)
        assert abs(h - math.log(4)) < 1e-9

    def test_shannon_single_species_is_zero(self):
        h = self.calc.shannon_index([100.0, 0.0, 0.0])
        assert h == 0.0

    def test_shannon_empty_is_zero(self):
        assert self.calc.shannon_index([]) == 0.0

    def test_shannon_all_zero_is_zero(self):
        assert self.calc.shannon_index([0.0, 0.0]) == 0.0

    def test_shannon_two_equal_species(self):
        h = self.calc.shannon_index([50.0, 50.0])
        assert abs(h - math.log(2)) < 1e-9

    def test_simpson_single_species_is_zero(self):
        d = self.calc.simpson_index([100.0, 0.0, 0.0])
        assert d == 0.0

    def test_simpson_uniform_high(self):
        # 4 equal species → D close to 1 - 1/4 = 0.75
        d = self.calc.simpson_index([25.0, 25.0, 25.0, 25.0])
        assert d > 0.7

    def test_simpson_zero_total(self):
        d = self.calc.simpson_index([0.0, 0.0])
        assert d == 0.0

    def test_simpson_two_species(self):
        d = self.calc.simpson_index([50.0, 50.0])
        assert d > 0.4

    def test_chao1_no_singletons_returns_sobs(self):
        counts = [2.0, 3.0, 4.0, 5.0]  # No singletons
        s_obs = self.calc.species_richness(counts)
        assert self.calc.chao1_estimator(counts) == float(s_obs)

    def test_chao1_with_singletons_and_doubletons(self):
        counts = [1.0, 1.0, 2.0, 5.0, 10.0]  # f1=2, f2=1, s_obs=5
        result = self.calc.chao1_estimator(counts)
        expected = 5.0 + (2.0 ** 2) / (2.0 * 1.0)
        assert abs(result - expected) < 1e-9

    def test_chao1_with_singletons_no_doubletons(self):
        counts = [1.0, 1.0, 1.0, 5.0]  # f1=3, f2=0, s_obs=4
        result = self.calc.chao1_estimator(counts)
        expected = 4.0 + 3.0 * 2.0 / 2.0  # s_obs + f1*(f1-1)/2
        assert abs(result - expected) < 1e-9

    def test_chao1_single_species(self):
        counts = [0.0, 0.0, 5.0]
        result = self.calc.chao1_estimator(counts)
        assert result == 1.0

    def test_evenness_single_species_is_zero(self):
        e = self.calc.evenness([100.0, 0.0, 0.0])
        assert e == 0.0

    def test_evenness_uniform_is_one(self):
        e = self.calc.evenness([25.0, 25.0, 25.0, 25.0])
        assert abs(e - 1.0) < 1e-9

    def test_evenness_empty_is_zero(self):
        assert self.calc.evenness([]) == 0.0

    def test_evenness_all_zero_is_zero(self):
        assert self.calc.evenness([0.0, 0.0]) == 0.0

    def test_evenness_between_zero_and_one(self):
        e = self.calc.evenness([10.0, 50.0, 100.0])
        assert 0.0 <= e <= 1.0


# ---------------------------------------------------------------------------
# TestBetaDiversityCalculator
# ---------------------------------------------------------------------------
class TestBetaDiversityCalculator:
    def setup_method(self):
        self.calc = BetaDiversityCalculator()

    def test_bray_curtis_identical_samples(self):
        a = [10.0, 20.0, 30.0]
        assert self.calc.bray_curtis(a, a) == 0.0

    def test_bray_curtis_disjoint_samples(self):
        a = [10.0, 0.0]
        b = [0.0, 10.0]
        assert self.calc.bray_curtis(a, b) == 1.0

    def test_bray_curtis_both_zero(self):
        a = [0.0, 0.0]
        b = [0.0, 0.0]
        assert self.calc.bray_curtis(a, b) == 1.0

    def test_bray_curtis_partial_overlap(self):
        a = [10.0, 10.0, 0.0]
        b = [10.0, 0.0, 10.0]
        d = self.calc.bray_curtis(a, b)
        assert 0.0 < d < 1.0

    def test_bray_curtis_range(self):
        a = [5.0, 15.0, 30.0]
        b = [1.0, 10.0, 50.0]
        d = self.calc.bray_curtis(a, b)
        assert 0.0 <= d <= 1.0

    def test_jaccard_identical(self):
        a = [1.0, 1.0, 0.0]
        assert self.calc.jaccard_dissimilarity(a, a) == 0.0

    def test_jaccard_disjoint(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert self.calc.jaccard_dissimilarity(a, b) == 1.0

    def test_jaccard_both_empty(self):
        a = [0.0, 0.0]
        assert self.calc.jaccard_dissimilarity(a, a) == 1.0

    def test_jaccard_partial_overlap(self):
        a = [1.0, 1.0, 0.0]
        b = [1.0, 0.0, 1.0]
        d = self.calc.jaccard_dissimilarity(a, b)
        # shared={0}, union={0,1,2} → 1 - 1/3
        assert abs(d - 2 / 3) < 1e-9

    def test_distance_matrix_shape(self):
        table = OTUTable(
            sample_ids=["S1", "S2", "S3"],
            taxon_ids=["T1", "T2"],
            counts=[[10.0, 5.0], [3.0, 7.0], [8.0, 2.0]],
        )
        matrix = self.calc.distance_matrix(table)
        assert len(matrix) == 3
        assert all(len(row) == 3 for row in matrix)

    def test_distance_matrix_diagonal_zeros(self):
        table = OTUTable(
            sample_ids=["S1", "S2", "S3"],
            taxon_ids=["T1", "T2"],
            counts=[[10.0, 5.0], [3.0, 7.0], [8.0, 2.0]],
        )
        matrix = self.calc.distance_matrix(table)
        for i in range(3):
            assert matrix[i][i] == 0.0

    def test_distance_matrix_symmetric(self):
        table = OTUTable(
            sample_ids=["S1", "S2", "S3"],
            taxon_ids=["T1", "T2"],
            counts=[[10.0, 5.0], [3.0, 7.0], [8.0, 2.0]],
        )
        matrix = self.calc.distance_matrix(table)
        for i in range(3):
            for j in range(3):
                assert abs(matrix[i][j] - matrix[j][i]) < 1e-9

    def test_distance_matrix_jaccard_method(self):
        table = OTUTable(
            sample_ids=["S1", "S2"],
            taxon_ids=["T1", "T2"],
            counts=[[1.0, 0.0], [0.0, 1.0]],
        )
        matrix = self.calc.distance_matrix(table, method="jaccard")
        assert matrix[0][1] == 1.0

    def test_distance_matrix_unknown_method_raises(self):
        table = OTUTable(
            sample_ids=["S1", "S2"],
            taxon_ids=["T1"],
            counts=[[1.0], [2.0]],
        )
        with pytest.raises(ValueError):
            self.calc.distance_matrix(table, method="unknown")

    def test_distance_matrix_values_in_range(self):
        table = OTUTable(
            sample_ids=["S1", "S2", "S3"],
            taxon_ids=["T1", "T2", "T3"],
            counts=[[10.0, 5.0, 1.0], [3.0, 7.0, 4.0], [8.0, 2.0, 6.0]],
        )
        matrix = self.calc.distance_matrix(table)
        for row in matrix:
            for val in row:
                assert 0.0 <= val <= 1.0


# ---------------------------------------------------------------------------
# TestTaxonomyParser
# ---------------------------------------------------------------------------
class TestTaxonomyParser:
    def setup_method(self):
        self.parser = TaxonomyParser()

    def _greengenes_str(self) -> str:
        return "k__Bacteria;p__Firmicutes;c__Bacilli;o__Lactobacillales;f__Lactobacillaceae;g__Lactobacillus;s__acidophilus"

    def test_parse_greengenes_species_level(self):
        taxon = self.parser.parse_greengenes(self._greengenes_str())
        assert taxon.level == TaxonomicLevel.SPECIES

    def test_parse_greengenes_name(self):
        taxon = self.parser.parse_greengenes(self._greengenes_str())
        assert taxon.name == "acidophilus"

    def test_parse_greengenes_lineage_length(self):
        taxon = self.parser.parse_greengenes(self._greengenes_str())
        assert len(taxon.lineage) == 7

    def test_parse_greengenes_lineage_contains_kingdom(self):
        taxon = self.parser.parse_greengenes(self._greengenes_str())
        assert taxon.lineage[0] == "Bacteria"

    def test_parse_greengenes_lineage_contains_genus(self):
        taxon = self.parser.parse_greengenes(self._greengenes_str())
        assert "Lactobacillus" in taxon.lineage

    def test_parse_greengenes_taxon_id_set(self):
        s = self._greengenes_str()
        taxon = self.parser.parse_greengenes(s)
        assert taxon.taxon_id == s.strip()

    def test_parse_greengenes_phylum_only(self):
        taxon = self.parser.parse_greengenes("k__Bacteria;p__Firmicutes")
        assert taxon.level == TaxonomicLevel.PHYLUM
        assert taxon.name == "Firmicutes"

    def test_parse_silva_species_level(self):
        s = "Bacteria;Firmicutes;Bacilli;Lactobacillales;Lactobacillaceae;Lactobacillus;Lactobacillus acidophilus"
        taxon = self.parser.parse_silva(s)
        assert taxon.level == TaxonomicLevel.SPECIES

    def test_parse_silva_name(self):
        s = "Bacteria;Firmicutes;Bacilli;Lactobacillales;Lactobacillaceae;Lactobacillus;Lactobacillus acidophilus"
        taxon = self.parser.parse_silva(s)
        assert taxon.name == "Lactobacillus acidophilus"

    def test_parse_silva_lineage_length(self):
        s = "Bacteria;Firmicutes;Bacilli;Lactobacillales;Lactobacillaceae;Lactobacillus;Lactobacillus acidophilus"
        taxon = self.parser.parse_silva(s)
        assert len(taxon.lineage) == 7

    def test_parse_silva_lineage_first(self):
        s = "Bacteria;Firmicutes;Bacilli"
        taxon = self.parser.parse_silva(s)
        assert taxon.lineage[0] == "Bacteria"

    def test_parse_silva_two_levels(self):
        s = "Bacteria;Firmicutes"
        taxon = self.parser.parse_silva(s)
        assert taxon.level == TaxonomicLevel.PHYLUM

    def test_parse_greengenes_malformed_empty_string(self):
        taxon = self.parser.parse_greengenes("")
        assert taxon.lineage == []

    def test_parse_silva_empty_string(self):
        taxon = self.parser.parse_silva("")
        assert taxon.name == ""
        assert taxon.lineage == []


# ---------------------------------------------------------------------------
# TestMicrobiomeProfile
# ---------------------------------------------------------------------------
class TestMicrobiomeProfile:
    def _make_profile(self) -> MicrobiomeProfile:
        return MicrobiomeProfile(
            sample_id="S1",
            subject_id="Subj1",
            timepoint=0,
            body_site="gut",
            otu_counts=[10.0, 50.0, 20.0, 0.0],
            taxon_ids=["T1", "T2", "T3", "T4"],
        )

    def test_shannon_positive(self):
        p = self._make_profile()
        assert p.shannon > 0.0

    def test_richness_correct(self):
        p = self._make_profile()
        assert p.richness == 3  # T4 has count 0

    def test_dominant_taxon_correct(self):
        p = self._make_profile()
        assert p.dominant_taxon == "T2"

    def test_dominant_taxon_empty_profile(self):
        p = MicrobiomeProfile(sample_id="S0", subject_id="Subj0")
        assert p.dominant_taxon is None

    def test_dominant_taxon_all_zero(self):
        p = MicrobiomeProfile(
            sample_id="S0",
            subject_id="Subj0",
            otu_counts=[0.0, 0.0],
            taxon_ids=["T1", "T2"],
        )
        assert p.dominant_taxon is None

    def test_shannon_single_species_is_zero(self):
        p = MicrobiomeProfile(
            sample_id="S1",
            subject_id="Subj1",
            otu_counts=[100.0, 0.0],
            taxon_ids=["T1", "T2"],
        )
        assert p.shannon == 0.0

    def test_richness_empty_is_zero(self):
        p = MicrobiomeProfile(sample_id="S0", subject_id="Subj0")
        assert p.richness == 0

    def test_body_site_default(self):
        p = MicrobiomeProfile(sample_id="S0", subject_id="Subj0")
        assert p.body_site == "gut"

    def test_timepoint_default(self):
        p = MicrobiomeProfile(sample_id="S0", subject_id="Subj0")
        assert p.timepoint == 0


# ---------------------------------------------------------------------------
# TestLongitudinalAnalyzer
# ---------------------------------------------------------------------------
class TestLongitudinalAnalyzer:
    def setup_method(self):
        self.analyzer = LongitudinalAnalyzer()

    def _stable_profiles(self) -> list[MicrobiomeProfile]:
        """Three profiles with identical OTU counts → stability = 1.0."""
        counts = [20.0, 20.0, 20.0, 20.0]
        return [
            MicrobiomeProfile(
                sample_id=f"S{i}",
                subject_id="Subj1",
                timepoint=i * 7,
                otu_counts=list(counts),
                taxon_ids=["T1", "T2", "T3", "T4"],
            )
            for i in range(3)
        ]

    def test_stability_identical_profiles_is_one(self):
        profiles = self._stable_profiles()
        s = self.analyzer.stability_index(profiles)
        assert abs(s - 1.0) < 1e-9

    def test_stability_single_profile_is_one(self):
        p = MicrobiomeProfile(
            sample_id="S1",
            subject_id="Subj1",
            otu_counts=[10.0, 20.0],
            taxon_ids=["T1", "T2"],
        )
        assert self.analyzer.stability_index([p]) == 1.0

    def test_stability_disjoint_is_zero(self):
        p1 = MicrobiomeProfile(
            sample_id="S1",
            subject_id="Subj1",
            timepoint=0,
            otu_counts=[10.0, 0.0],
            taxon_ids=["T1", "T2"],
        )
        p2 = MicrobiomeProfile(
            sample_id="S2",
            subject_id="Subj1",
            timepoint=7,
            otu_counts=[0.0, 10.0],
            taxon_ids=["T1", "T2"],
        )
        s = self.analyzer.stability_index([p1, p2])
        assert abs(s - 0.0) < 1e-9

    def test_stability_range(self):
        p1 = MicrobiomeProfile(
            sample_id="S1",
            subject_id="Subj1",
            timepoint=0,
            otu_counts=[10.0, 5.0, 2.0],
            taxon_ids=["T1", "T2", "T3"],
        )
        p2 = MicrobiomeProfile(
            sample_id="S2",
            subject_id="Subj1",
            timepoint=7,
            otu_counts=[8.0, 6.0, 3.0],
            taxon_ids=["T1", "T2", "T3"],
        )
        s = self.analyzer.stability_index([p1, p2])
        assert 0.0 <= s <= 1.0

    def test_diversity_trend_increasing(self):
        p1 = MicrobiomeProfile(
            sample_id="S1",
            subject_id="Subj1",
            timepoint=0,
            otu_counts=[100.0, 0.0, 0.0, 0.0],
            taxon_ids=["T1", "T2", "T3", "T4"],
        )
        p2 = MicrobiomeProfile(
            sample_id="S2",
            subject_id="Subj1",
            timepoint=30,
            otu_counts=[25.0, 25.0, 25.0, 25.0],
            taxon_ids=["T1", "T2", "T3", "T4"],
        )
        assert self.analyzer.diversity_trend([p1, p2]) == "INCREASING"

    def test_diversity_trend_decreasing(self):
        p1 = MicrobiomeProfile(
            sample_id="S1",
            subject_id="Subj1",
            timepoint=0,
            otu_counts=[25.0, 25.0, 25.0, 25.0],
            taxon_ids=["T1", "T2", "T3", "T4"],
        )
        p2 = MicrobiomeProfile(
            sample_id="S2",
            subject_id="Subj1",
            timepoint=30,
            otu_counts=[100.0, 0.0, 0.0, 0.0],
            taxon_ids=["T1", "T2", "T3", "T4"],
        )
        assert self.analyzer.diversity_trend([p1, p2]) == "DECREASING"

    def test_diversity_trend_stable(self):
        counts = [25.0, 25.0, 25.0, 25.0]
        taxons = ["T1", "T2", "T3", "T4"]
        profiles = [
            MicrobiomeProfile(
                sample_id=f"S{i}",
                subject_id="Subj1",
                timepoint=i * 7,
                otu_counts=list(counts),
                taxon_ids=taxons,
            )
            for i in range(4)
        ]
        assert self.analyzer.diversity_trend(profiles) == "STABLE"

    def test_diversity_trend_single_profile_is_stable(self):
        p = MicrobiomeProfile(
            sample_id="S1",
            subject_id="Subj1",
            otu_counts=[10.0, 5.0],
            taxon_ids=["T1", "T2"],
        )
        assert self.analyzer.diversity_trend([p]) == "STABLE"

    def test_stability_uses_timepoint_order(self):
        # Profiles given out-of-order — should still compute correctly
        p1 = MicrobiomeProfile(
            sample_id="S1",
            subject_id="Subj1",
            timepoint=14,
            otu_counts=[10.0, 0.0],
            taxon_ids=["T1", "T2"],
        )
        p0 = MicrobiomeProfile(
            sample_id="S0",
            subject_id="Subj1",
            timepoint=0,
            otu_counts=[10.0, 0.0],
            taxon_ids=["T1", "T2"],
        )
        s = self.analyzer.stability_index([p1, p0])
        assert abs(s - 1.0) < 1e-9
