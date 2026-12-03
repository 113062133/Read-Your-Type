import io
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_server
import recording


def upload(client, audio, sr=44100):
    wav = io.BytesIO()
    sf.write(wav, audio, sr, format="WAV", subtype="FLOAT")
    return client.post("/api/predict/recording", files={"file": ("typing.wav", wav.getvalue(), "audio/wav")})


class RecordingApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api_server.app)
        self.classifier = Mock()
        patcher = patch.object(api_server, "CLF", self.classifier)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_speech_subtraction_precedes_detection_and_model(self):
        clips_seen = []
        sr = recording.MODEL_SR
        key_audio = np.zeros(sr)
        key_audio[int(sr * 0.4)] = 0.4
        mixture = key_audio.copy()
        mixture[int(sr * 0.7)] = 0.7  # A second spike removed with the speech estimate.

        def estimate_speech(audio, rate):
            self.assertEqual(rate, sr)
            self.assertEqual(len(audio), sr)
            np.testing.assert_allclose(audio, mixture, atol=1e-6)
            return mixture - key_audio

        def predict(clips):
            clips_seen.extend(clips)
            return [{"key": "7", "prob": 0.82, "top": [{"key": "7", "prob": 0.82}]}]

        self.classifier.predict.side_effect = predict
        with patch("scripts.speech_source_separation.estimate_speech_clearvoice", side_effect=estimate_speech) as estimator:
            response = upload(self.client, np.stack([mixture, mixture], axis=1))

        self.assertEqual(response.status_code, 200, response.text)
        estimator.assert_called_once()
        result = response.json()
        self.assertEqual((result["text"], result["n_keys"], result["speech_detected"]), ("7", 1, True))
        self.assertAlmostEqual(result["keys"][0]["t"], 0.4, delta=0.004)
        self.assertFalse(result["keys"][0]["uncertain"])
        self.assertEqual(len(clips_seen[0]), 6615)
        self.assertAlmostEqual(np.argmax(np.abs(clips_seen[0])), recording.PRE_SAMPLES, delta=55)

    def test_silence_and_resampled_audio_with_no_keys(self):
        with patch.object(recording, "remove_speech", wraps=recording.remove_speech) as remove:
            response = upload(self.client, np.zeros(4800), sr=48000)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["keys"], [])
        self.assertEqual(remove.call_args.args[1], 44100)
        self.classifier.predict.assert_not_called()

    def test_speech_stage_failure_never_reaches_the_classifier(self):
        with patch.object(recording, "remove_speech", side_effect=RuntimeError("weights unavailable")), \
                self.assertLogs("api_server", level="ERROR"):
            response = upload(self.client, np.ones(6615) * 0.01)
        self.assertEqual(response.status_code, 503)
        self.classifier.predict.assert_not_called()

    def test_model_missing_returns_service_unavailable(self):
        with patch.object(api_server, "CLF", None):
            response = upload(self.client, np.zeros(6615))
        self.assertEqual(response.status_code, 503)
        self.assertIn("KEY_MODEL", response.json()["detail"])

    def test_invalid_audio_is_rejected(self):
        response = self.client.post("/api/predict/recording", files={"file": ("bad.wav", b"bad")})
        self.assertEqual(response.status_code, 400)
        self.classifier.predict.assert_not_called()
