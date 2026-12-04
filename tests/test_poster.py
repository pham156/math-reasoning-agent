import unittest
from pathlib import Path
import struct

from scripts.paper.prepare_poster import A0_MM, aime_year_metrics, check_atlas_metric, ecdf, inference_choice_series, sampled_diagnostics, supervision_rows, transition_matrix, validate_recovered_result


class PosterTests(unittest.TestCase):
    def test_aime_breakdown_requires_complete_years_and_matches_pool(self):
        rows = [{"source_index": i, "type": "AIME 2025" if i < 30 else "AIME 2026",
                 "candidates": [{"correct": i % 2 == 0}]} for i in range(60)]
        result = aime_year_metrics(rows, .5)
        self.assertEqual(result["AIME 2025"], {"n": 30, "accuracy": .5})
        self.assertEqual(result["AIME 2026"], {"n": 30, "accuracy": .5})
        for invalid in (rows[:-1], rows[:-1] + [rows[0]],
                        [{**rows[0], "type": "Other"}] + rows[1:],
                        [{**rows[0], "candidates": [{"correct": 1}]}] + rows[1:]):
            with self.assertRaises(ValueError):
                aime_year_metrics(invalid, .5)
        with self.assertRaises(ValueError):
            aime_year_metrics(rows, .6)

    def test_official_horizontal_logo_is_bundled(self):
        data = (Path(__file__).resolve().parents[1] / "docs/poster/assets/PU-H-Full-RGB.png").read_bytes()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack(">II", data[16:24])
        self.assertGreater(width, 1000)
        self.assertGreater(width / height, 4)

    def test_inference_panels_keep_protocols_and_denominators_separate(self):
        inference = [{"checkpoint": model, "mode": "sampled", "temperature": t, "cap": 3000,
                      "selected_accuracy": .8} for model in ("base", "step128", "step256", "step512")
                     for t in (.4, .7, 1.)]
        saved = [{"checkpoint": "step256", "temperature": .4, "candidate_budgets": [
            {"rule": rule, "k": k, "n": 100, "accuracy": .85}
            for rule in ("first", "majority_first", "plurality") for k in (1, 2, 4, 8)]}]
        result = inference_choice_series(inference, saved)
        self.assertEqual(result["temperature"]["step512"], [.8] * 3)
        self.assertEqual(result["selection"]["plurality"], [.85] * 4)
        for invalid in (inference[:-1], inference + [inference[0]]):
            with self.assertRaises(ValueError):
                inference_choice_series(invalid, saved)
        saved[0]["candidate_budgets"][0]["n"] = 99
        with self.assertRaises(ValueError):
            inference_choice_series(inference, saved)

    def test_complete_pass_curve_and_response_denominators(self):
        rows = [{"source_index": i, "num_correct": count, "candidates": [
            {"correct": j < count, "generated_tokens": 10 + j, "truncated": False} for j in range(8)]}
            for i, count in enumerate((0, 4, 8))]
        result = sampled_diagnostics(rows, expected=3)
        self.assertEqual(result["responses"], 24)
        self.assertEqual(result["pass_at_k"]["1"], .5)
        self.assertAlmostEqual(result["pass_at_k"]["8"], 2 / 3)
        self.assertEqual(len(result["pass_at_k"]), 8)
        values = list(result["pass_at_k"].values())
        self.assertEqual(values, sorted(values))
        self.assertEqual(result["all_correct_rate"], 1 / 3)
        self.assertEqual(result["all_wrong_rate"], 1 / 3)
        with self.assertRaises(ValueError):
            sampled_diagnostics(rows[:2], expected=3)
        with self.assertRaises(ValueError):
            sampled_diagnostics([rows[0], rows[0], rows[2]], expected=3)
        with self.assertRaises(ValueError):
            sampled_diagnostics([{**rows[0], "num_correct": 1}], expected=1)

    def test_atlas_reference_rejects_missing_duplicate_or_changed_metrics(self):
        record = {"section": "A", "label": "B", "cohort": "C", "metrics": {"accuracy": .5}}
        check_atlas_metric([record], "A", "B", "C", .5)
        for records, value in (([], .5), ([record, record], .5), ([record], .6)):
            with self.assertRaises(ValueError):
                check_atlas_metric(records, "A", "B", "C", value)

    def test_recovered_selection_requires_full_frozen_protocol(self):
        valid = {"n": 500, "samples_per_problem": 8, "checkpoint": "step512", "dataset": "math500",
                 "prompt_variant": "original", "temperature": .7}
        validate_recovered_result(valid)
        for key, value in (("n", 480), ("samples_per_problem", 7), ("temperature", 1.), ("checkpoint", "base")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_recovered_result({**valid, key: value})

    def test_supervision_table_does_not_select_the_best_observed_arm(self):
        entry = {b: {"n": n, "accuracy": .5, "avg_generated_tokens": 100} for b, n in
                 (("dev300", 300), ("math500", 500), ("gsm8k100", 100), ("aime", 60))}
        rows = supervision_rows({"gt_full": entry, "rft_full": entry, "gt_lora": {"dev300": {"accuracy": 1.}}})
        self.assertEqual([r[0] for r in rows], ["Human SFT (3 passes)", "RFT (3 passes)"])
        with self.assertRaises(ValueError):
            supervision_rows({"gt_full": entry, "rft_full": {**entry, "math500": {"n": 488}}})

    def test_exact_a0_landscape(self):
        self.assertEqual(A0_MM, (1189, 841))

    def test_transition_preserves_question_counts_and_direction(self):
        before = [{"source_index": i, "prompt_hash": str(i), "num_correct": c} for i, c in enumerate([0, 2, 8])]
        after = [{"source_index": i, "prompt_hash": str(i), "num_correct": c} for i, c in enumerate([8, 3, 8])]
        matrix = transition_matrix(before, after)
        self.assertEqual(sum(map(sum, matrix)), 3)
        self.assertEqual(matrix[0][8], 1)
        self.assertEqual(matrix[2][3], 1)
        self.assertEqual(matrix[8][8], 1)

    def test_transition_rejects_different_questions_prompts_or_sample_count(self):
        row = {"source_index": 1, "prompt_hash": "a", "num_correct": 4}
        for change in ({"source_index": 2}, {"prompt_hash": "b"}, {"num_correct": 9}):
            with self.assertRaises(ValueError):
                transition_matrix([row], [{**row, **change}])

    def test_ecdf_uses_observations_not_fitted_values(self):
        xs, ys = ecdf([4, 2, 4, 1])
        self.assertEqual(xs, [1, 2, 4, 4])
        self.assertEqual(ys, [0.25, 0.5, 0.75, 1])
        with self.assertRaises(ValueError):
            ecdf([])


if __name__ == "__main__":
    unittest.main()
