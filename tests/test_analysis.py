import os
import tempfile
import unittest

from src.analysis import (
    compute_subject_summary,
    demographic_breakdown,
    generate_charts,
    load_dataset,
    train_math_score_model,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(REPO_ROOT, "StudentsPerformance.csv")


class TestStudentAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_dataset(CSV_PATH)

    def test_dataset_dimensions_and_averages(self):
        self.assertEqual(len(self.df), 1000)
        summary = compute_subject_summary(self.df)
        self.assertEqual(list(summary["Subject"]), ["Mathematics", "Reading", "Writing"])
        math_avg = summary.loc[summary["Subject"] == "Mathematics", "Average"].iloc[0]
        self.assertAlmostEqual(math_avg, 66.09, places=2)

    def test_performance_categories_sum_to_total(self):
        counts = self.df["Performance Category"].value_counts()
        self.assertEqual(int(counts.sum()), 1000)
        self.assertEqual(int(counts["Excellent"]), 198)

    def test_demographic_breakdown_includes_all_five_features(self):
        breakdown = demographic_breakdown(self.df)
        self.assertEqual(len(breakdown), 5)
        prep_df = breakdown["test preparation course"]
        self.assertGreater(
            prep_df.loc["completed", "Average Score"],
            prep_df.loc["none", "Average Score"],
        )

    def test_ml_model_achieves_strong_r2(self):
        bundle = train_math_score_model(self.df)
        self.assertGreater(bundle["metrics"]["linear_regression"]["r2"], 0.75)
        self.assertGreater(bundle["metrics"]["random_forest"]["r2"], 0.75)

    def test_chart_generation_writes_all_pngs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            generate_charts(self.df, output_dir=tmpdir)
            for fname in [
                "subject_averages.png",
                "performance_distribution.png",
                "score_histogram.png",
                "test_prep_impact.png",
                "correlation_heatmap.png",
            ]:
                path = os.path.join(tmpdir, fname)
                self.assertTrue(os.path.exists(path), f"Missing chart {fname}")
                self.assertGreater(os.path.getsize(path), 5000)


if __name__ == "__main__":
    unittest.main()
