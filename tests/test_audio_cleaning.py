import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audio_cleaning import reduce_background, reduce_background_sliding


class AudioCleaningTests(unittest.TestCase):
    def test_sliding_reduction_attenuates_steady_noise_without_silent_lead_in(self):
        sr = 44100
        rng = np.random.default_rng(42)
        t = np.arange(sr * 2, dtype=np.float64) / sr
        steady = (
            0.04 * np.sin(2 * np.pi * 420 * t)
            + 0.03 * rng.normal(size=len(t))
        ).astype(np.float32)

        impulse = np.zeros_like(steady)
        center = int(0.8 * sr)
        burst = np.abs(np.arange(len(t)) - center) <= int(0.008 * sr)
        impulse[burst] = (
            0.35 * np.hanning(burst.sum()) * np.sin(2 * np.pi * 2400 * t[burst])
        ).astype(np.float32)

        mixture = steady + impulse
        cleaned = reduce_background_sliding(mixture, sr=sr)

        self.assertEqual(cleaned.shape, mixture.shape)
        self.assertEqual(cleaned.dtype, np.float32)
        self.assertTrue(np.isfinite(cleaned).all())

        # Steady background intervals before and after the keystroke are strongly attenuated.
        quiet_mask = np.abs(np.arange(len(t)) - center) > int(0.10 * sr)
        noise_before = float(np.sqrt(np.mean(np.square(mixture[quiet_mask], dtype=np.float64))))
        noise_after = float(np.sqrt(np.mean(np.square(cleaned[quiet_mask], dtype=np.float64))))
        self.assertLess(noise_after, noise_before * 0.35)

        # Transient keystroke peak at 2.4 kHz is preserved.
        peak_before = float(np.max(np.abs(impulse[burst])))
        peak_after = float(np.max(np.abs(cleaned[burst])))
        self.assertGreater(peak_after, peak_before * 0.70)

    def test_sliding_reduction_handles_short_and_silent_audio_safely(self):
        silent = np.zeros(6615, dtype=np.float32)
        out_silent = reduce_background_sliding(silent, sr=44100)
        self.assertEqual(out_silent.shape, (6615,))
        np.testing.assert_allclose(out_silent, 0.0, atol=1e-7)

        tiny = np.array([0.0, 0.1, -0.1, 0.0], dtype=np.float32)
        out_tiny = reduce_background_sliding(tiny, sr=44100)
        self.assertEqual(out_tiny.shape, (4,))
        self.assertTrue(np.isfinite(out_tiny).all())

    def test_existing_reference_interval_reduce_background_remains_intact(self):
        sr = 44100
        rng = np.random.default_rng(7)
        noise = (0.02 * rng.normal(size=sr * 3)).astype(np.float32)
        cleaned = reduce_background(noise, 0, sr * 2, sr=sr)
        self.assertEqual(len(cleaned), len(noise))
        self.assertLess(np.std(cleaned), np.std(noise) * 0.75)


if __name__ == "__main__":
    unittest.main()
