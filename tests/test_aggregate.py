import unittest

from mythical_beast_eval.cli import aggregate_records, mode_score


class AggregateTests(unittest.TestCase):
    def test_mode_score_chooses_nearest_to_mean_then_lower_score(self) -> None:
        self.assertEqual(mode_score([80, 80, 90, 90, 100]), (90, 2, [80, 90]))

    def test_aggregate_records_computes_delta_from_modal_scores(self) -> None:
        records = [
            {"ok": True, "query": "Dragon", "model_label": "gpt-5.1", "score": 70},
            {"ok": True, "query": "Dragon", "model_label": "gpt-5.1", "score": 80},
            {"ok": True, "query": "Dragon", "model_label": "gpt-5.1", "score": 80},
            {"ok": True, "query": "Dragon", "model_label": "gpt-5.5-low", "score": 90},
            {"ok": True, "query": "Dragon", "model_label": "gpt-5.5-low", "score": 90},
            {"ok": False, "query": "Dragon", "model_label": "gpt-5.5-low", "score": 5},
        ]

        rows = aggregate_records(records, "gpt-5.1", "gpt-5.5-low")

        self.assertEqual(
            rows,
            [
                {
                    "query": "Dragon",
                    "gpt-5.1_n": 3,
                    "gpt-5.1_mode": 80,
                    "gpt-5.1_mode_count": 2,
                    "gpt-5.1_tied_modes": [80],
                    "gpt-5.5-low_n": 2,
                    "gpt-5.5-low_mode": 90,
                    "gpt-5.5-low_mode_count": 2,
                    "gpt-5.5-low_tied_modes": [90],
                    "delta": 10,
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
