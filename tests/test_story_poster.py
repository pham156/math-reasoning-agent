import unittest
from pathlib import Path

from scripts.paper.prepare_story_poster import cost_points, cost_table, load_snapshot, validate_rft_response


class StoryPosterTests(unittest.TestCase):
    def setUp(self):
        self.rows = [[benchmark, policy, str(n), "70.4", "71.2", "7.89"]
                     for benchmark, n in (("MATH-500", 500), ("GSM8K-100", 100))
                     for policy in ("No RL", "512")]

    def test_cost_is_relative_to_each_policys_own_greedy(self):
        points = cost_points(self.rows)
        self.assertEqual(len(points), 8)
        self.assertEqual({p["relative_output_tokens"] for p in points if p["mode"] == "Greedy"}, {1.})
        self.assertEqual({p["relative_output_tokens"] for p in points if p["mode"] == "Vote (8)"}, {7.89})
        self.assertEqual(points[0]["accuracy_percent"], 70.4)

    def test_incomplete_duplicate_or_nonfinite_costs_are_rejected(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[0]],
                     [[*self.rows[0][:-1], "nan"], *self.rows[1:]],
                     [[self.rows[0][0], self.rows[0][1], "499", *self.rows[0][3:]], *self.rows[1:]]):
            with self.assertRaises(ValueError):
                cost_points(rows)

    def test_table_retains_accuracy_gain_and_output_token_ratio(self):
        rows = cost_table(self.rows)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0], ["MATH-500", "No RL", "70.4", "71.2", "+0.8", "7.89x"])
        self.assertEqual(rows[1][1], "GRPO 512")

    def test_rft_case_cannot_change_saved_correctness_or_invent_quotes(self):
        record = {"answer": "8", "correct": False, "generated_tokens": 3000,
                  "truncated": True, "quotes": [r"\boxed{8}"]}
        response = {**record, "raw_solution": r"The result is \boxed{8}."}
        validate_rft_response(record, response)
        for change in ({"correct": True}, {"answer": "4"}, {"raw_solution": "No quoted answer"}):
            with self.assertRaises(ValueError):
                validate_rft_response(record, {**response, **change})

    def test_frozen_snapshot_has_complete_pass_curves_and_migration(self):
        root = Path(__file__).resolve().parents[1]
        evidence, points = load_snapshot(root / "docs/poster/source_data")
        self.assertEqual(sum(map(sum, evidence["transition_matrix"])), 100)
        self.assertEqual(len(points), evidence["plotted_records"])


if __name__ == "__main__":
    unittest.main()
