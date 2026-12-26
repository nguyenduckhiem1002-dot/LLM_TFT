import unittest

from finetune.weighted_lora import field_weight_spans, token_weights


class WeightedSpansTests(unittest.TestCase):
    def test_spans_and_token_weights(self):
        text = '<think>\nMáu thấp.\n</think>\n\n{"action": "roll", "carry": "Jhin", "front": ["Thresh"]}'
        spans = field_weight_spans(text)
        think_spans = [s for s in spans if s[2] == 0.5]
        self.assertEqual(len(think_spans), 1)
        high_spans = [s for s in spans if s[2] == 3.0]
        self.assertEqual(len(high_spans), 2)  # action & carry

        # Build char offsets per 1-char token for exact verification
        offsets = [(i, i + 1) for i in range(len(text))]
        w = token_weights(offsets, spans, len(text), prompt_len=0)
        act_idx = text.index('"roll"') + 1
        carry_idx = text.index('"Jhin"') + 1
        think_idx = text.index("Máu")
        front_idx = text.index('"Thresh"') + 1
        self.assertEqual(w[act_idx], 3.0)
        self.assertEqual(w[carry_idx], 3.0)
        self.assertEqual(w[think_idx], 0.5)
        self.assertEqual(w[front_idx], 1.0)

        # Prompt tokens before prompt_len stay 1.0
        w_prompted = token_weights(offsets, spans, len(text), prompt_len=len(text))
        self.assertTrue(all(x == 1.0 for x in w_prompted))


if __name__ == "__main__":
    unittest.main()
