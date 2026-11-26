import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from speech_source_separation import (
    build_speech_mask,
    remove_speech,
    subtract_estimated_speech,
)
from speech_vad import VadFrame


class SpeechSourceSeparationTests(unittest.TestCase):
    def test_subtracts_speech_only_inside_mask(self):
        mixture = np.array([1.0, 1.0, 1.0, 1.0])
        speech = np.array([0.4, 0.4, 0.4, 0.4])
        mask = np.array([0.0, 1.0, 1.0, 0.0])
        residual = subtract_estimated_speech(mixture, speech, mask)
        np.testing.assert_allclose(residual, [1.0, 0.6, 0.6, 1.0])

    def test_builds_mask_from_voiced_frames(self):
        frames = [
            VadFrame(0.00, 0.03, False),
            VadFrame(0.03, 0.06, True),
            VadFrame(0.06, 0.09, False),
        ]
        mask = build_speech_mask(frames, num_samples=100, sr=1000, fade_ms=5)
        self.assertLess(mask[5], 0.1)
        self.assertGreater(mask[45], 0.9)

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


if __name__ == "__main__":
    unittest.main()
