import unittest

from scripts.paper.prepare_training_budget import join_evaluations, reconstruct_batches


class TrainingBudgetTests(unittest.TestCase):
    def setUp(self):
        self.history = [{"step": 1, "completions/mean_length": 10,
                         "frac_reward_zero_std": 0., "reward": .5}]
        self.records = [{"problem": str(i), "reward": r} for i in range(16) for r in (1., 0., 1., 0.)]

    def test_tokens_count_once_per_consumed_rollout_batch(self):
        batches, problems = reconstruct_batches(self.history, self.records, 4)
        self.assertEqual(batches[0]["end_step"], 4)
        self.assertEqual(batches[0]["cumulative_completion_tokens"], 640)
        self.assertEqual(batches[0]["mixed_groups"], 16)
        self.assertEqual(len(problems), 16)

    def test_rejects_missing_extra_shaped_or_ungrouped_rollouts(self):
        wrong_group = [{**r, "problem": str(i)} for i, r in enumerate(self.records)]
        shaped = [{**self.records[0], "reward": 1.1}, *self.records[1:]]
        for rows in (self.records[:-1], self.records + [self.records[0]], wrong_group, shaped):
            with self.assertRaises(ValueError):
                reconstruct_batches(self.history, rows, 4)

    def test_rejects_logger_disagreement_and_duplicate_batches(self):
        for history in ([{**self.history[0], "frac_reward_zero_std": .5}], self.history * 2,
                        [{**self.history[0], "reward": 1.}]):
            with self.assertRaises(ValueError):
                reconstruct_batches(history, self.records, 4)

    def test_checkpoint_budget_uses_only_completed_batches(self):
        batches = [{"end_step": s, "cumulative_completion_tokens": s * 160} for s in range(4, 513, 4)]
        curve = {str(s): {"dev300": .5, "gsm8k100": .6,
                         **({"math500": .4} if s % 64 == 0 else {})} for s in range(0, 513, 16)}
        rows = join_evaluations(batches, curve)
        self.assertEqual(len(rows), 75)
        self.assertEqual(rows[0]["completion_tokens"], 0)
        self.assertEqual(next(r["completion_tokens"] for r in rows if r["step"] == 16), 2560)
        del curve["64"]["math500"]
        with self.assertRaises(ValueError):
            join_evaluations(batches, curve)


if __name__ == "__main__":
    unittest.main()
