import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from speech_source_separation import (
    remove_speech,
    subtract_estimated_speech,
)


class SpeechSourceSeparationTests(unittest.TestCase):
    def test_subtracts_speech_only_inside_mask(self):
        mixture = np.array([1.0, 1.0, 1.0, 1.0])
        speech = np.array([0.4, 0.4, 0.4, 0.4])
        mask = np.array([0.0, 1.0, 1.0, 0.0])
        residual = subtract_estimated_speech(mixture, speech, mask)
        np.testing.assert_allclose(residual, [1.0, 0.6, 0.6, 1.0])

    def test_pipeline_accepts_injected_speech_estimator(self):
        sr = 16000
        audio = np.zeros(sr, dtype=np.float64)

        # Avoid testing the downloaded model in a unit test. The estimator is
        # injectable so pipeline math can be validated deterministically.
        def estimator(mixture, sample_rate):
            self.assertEqual(sample_rate, sr)
            return np.zeros_like(mixture)

        residual, info = remove_speech(audio, sr, speech_estimator=estimator)
        np.testing.assert_array_equal(residual, audio)
        self.assertFalse(info["speech_detected"])

    def test_searches_full_recording_without_vad_gating(self):
        audio = np.ones(8, dtype=np.float64)

        def estimator(mixture, sample_rate):
            return np.full_like(mixture, 0.25)

        residual, info = remove_speech(audio, 48000, speech_estimator=estimator)
        np.testing.assert_allclose(residual, 0.75)
        self.assertTrue(info["speech_detected"])


if __name__ == "__main__":
    unittest.main()
