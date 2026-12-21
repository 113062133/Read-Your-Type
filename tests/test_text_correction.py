import json
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from text_correction import build_prompt, parse_output, model_directory
import text_correction


class TextCorrectionTests(unittest.TestCase):
    def test_direct_model_output_is_used_without_word_rules(self):
        model, tokenizer = MagicMock(), MagicMock()
        inputs = MagicMock()
        inputs.keys.return_value = ['input_ids']
        inputs.input_ids.shape = (1, 2)
        tokenizer.return_value = inputs
        tokenizer.decode.return_value = '{"corrected_text":"a model-selected phrase"}'
        directory = MagicMock()
        directory.__truediv__.return_value.exists.return_value = True
        events = [{'key': 'x', 'top': [{'key': 'x', 'prob': .9}]}]
        with patch.dict(text_correction.LOADED, {'windows': (model, tokenizer)}, clear=True), \
             patch.object(text_correction, 'model_directory', return_value=directory), \
             patch.dict(sys.modules, {'torch': SimpleNamespace(inference_mode=nullcontext)}):
            result = text_correction.correct_text('x', events, 'windows')
        self.assertEqual(result['corrected_text'], 'a model-selected phrase')
        messages = tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(json.loads(messages[1]['content'])['events'], events)
        model.generate.assert_called_once()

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
