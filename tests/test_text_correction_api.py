import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from fastapi.testclient import TestClient
import api_server


class CorrectionApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api_server.app)
        self.body = {'original_text': 'machind', 'events': [
            {'key': 'd', 'top': [{'key': 'd', 'prob': .55}, {'key': 'e', 'prob': .4}, {'key': 'r', 'prob': .03}]}]}

    def test_api_passes_evidence_without_classifier(self):
        with patch.object(api_server, 'correct_text', return_value={'corrected_text': 'machine'}) as infer:
            response = self.client.post('/api/correct-text', json=self.body)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(infer.call_args.args[1], self.body['events'])

    def test_invalid_probabilities_and_profile(self):
        for update in [{'profile': 'other'}, {'events': []}, {'original_text': ''},
                       {'events': [{'key': 'a', 'top': [{'key': 'a', 'prob': .9}]}]},
                       {'events': [{'key': 'a', 'top': [{'key': 'a', 'prob': 2}]}]}]:
            self.assertEqual(self.client.post('/api/correct-text', json={**self.body, **update}).status_code, 422)

    def test_missing_model_and_malformed_generation(self):
        for exception, status in [(FileNotFoundError('missing'), 503), (ValueError('bad JSON'), 502)]:
            with patch.object(api_server, 'correct_text', side_effect=exception):
                self.assertEqual(self.client.post('/api/correct-text', json=self.body).status_code, status)
