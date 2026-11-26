import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from noise_reduction import reduce_stationary_noise


class NoiseReductionTests(unittest.TestCase):
    def test_reduces_background_and_preserves_transient(self):
        sr = 16000
        rng = np.random.default_rng(7)
        audio = rng.normal(0.0, 0.025, sr)

        peak = sr // 2
        width = int(0.04 * sr)
        transient = 0.35 * np.hanning(width) * np.sin(
            2 * np.pi * 2200 * np.arange(width) / sr
        )
        audio[peak : peak + width] += transient

        cleaned = reduce_stationary_noise(audio, sr, [peak], protect_ms=80)

        background = slice(0, sr // 4)
        event = slice(peak, peak + width)
        raw_noise_rms = np.sqrt(np.mean(audio[background] ** 2))
        clean_noise_rms = np.sqrt(np.mean(cleaned[background] ** 2))
        raw_event_rms = np.sqrt(np.mean(audio[event] ** 2))
        clean_event_rms = np.sqrt(np.mean(cleaned[event] ** 2))

        self.assertLess(clean_noise_rms, raw_noise_rms * 0.8)
        self.assertGreater(clean_event_rms, raw_event_rms * 0.45)
        self.assertEqual(len(cleaned), len(audio))


if __name__ == "__main__":
    unittest.main()
