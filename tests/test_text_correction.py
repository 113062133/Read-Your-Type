import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from text_correction import build_prompt, parse_output, model_directory, spelling_candidates, acoustic_cost


class TextCorrectionTests(unittest.TestCase):
    def test_candidates_extend_beyond_acoustic_top_three(self):
        self.assertIn('machine learning', spelling_candidates('machind earnng'))
        self.assertIn('hello world', spelling_candidates('helo wrld'))
        self.assertEqual(spelling_candidates('hello world 123'), ['hello world 123'])

    def test_acoustic_evidence_is_soft(self):
        events = [{'key': 'd', 'top': [{'key': 'd', 'prob': .5}, {'key': 'e', 'prob': .4}]}]
        self.assertLess(acoustic_cost('d', 'e', events), acoustic_cost('d', 'x', events))
        self.assertGreater(acoustic_cost('d', 'learning', events), 0)

    def test_evidence_is_preserved_as_data(self):
        events = [{'key': 'd', 'top': [{'key': 'd', 'prob': .6}, {'key': 'e', 'prob': .3}]}]
        prompt = build_prompt('machind', events)
        data = json.loads(prompt[1]['content'])
        self.assertEqual(data['events'], events)
        self.assertEqual(data['original_text'], 'machind')
        self.assertNotIn('reference', data)

    def test_reasoning_and_fences(self):
        self.assertEqual(parse_output('<think></think>```json\n{"corrected_text":"machine learning"}\n```'), 'machine learning')

    def test_invalid_output_is_not_a_correction(self):
        for value in ['hello', '{"corrected_text":123}', '{"corrected_text":null}']:
            with self.assertRaises(ValueError):
                parse_output(value)

    def test_profile_cannot_escape_cache(self):
        with self.assertRaises(ValueError):
            model_directory('../secret')
