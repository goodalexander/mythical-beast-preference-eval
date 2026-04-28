import unittest

from mythical_beast_eval.cli import ModelConfig, aggregate_records, build_chat_kwargs, mode_score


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

    def test_build_chat_kwargs_uses_json_mode_for_legacy_models(self) -> None:
        kwargs = build_chat_kwargs(
            model_config=ModelConfig(label="gpt-3.5-turbo", model="gpt-3.5-turbo", api="chat"),
            query="Goblin",
            temperature=0,
            max_output_tokens=128,
        )

        self.assertEqual(kwargs["model"], "gpt-3.5-turbo")
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(kwargs["max_tokens"], 128)
        self.assertEqual(kwargs["temperature"], 0)
        self.assertIn("Mythical beast: Goblin", kwargs["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
