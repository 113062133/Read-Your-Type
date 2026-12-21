import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_audio_preview import relative_db, si_sdr
from train_activity_gate import SR, metrics, noisy_examples


class GateChecks(unittest.TestCase):
    def test_noise_controls_are_paired_and_unknown_seconds_excluded(self):
        audio = np.zeros(3 * SR, np.float32)
        voice = np.random.default_rng(1).normal(size=SR)
        with patch('train_activity_gate.read_session', return_value=(audio, np.array([0, 1, -1]))):
            x, labels = noisy_examples([('mock', False)], [voice], 4, background=True)
            y, known = noisy_examples([('mock', False)], [voice], 4)
        self.assertEqual(x.shape, (15, 120))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(labels, np.tile([False, True, False, False, False], 3))
        np.testing.assert_array_equal(known, np.tile([False, True], 3))
        np.testing.assert_array_equal(x.reshape(3, 5, 120)[:, :2], y.reshape(3, 2, 120))

    def test_metrics_separate_misses_from_background_false_alarms(self):
        self.assertEqual(metrics(np.array([True, False, True, True]), np.array([True, True, False, False])),
                         dict(hit=1, active=2, false=2, inactive=2))

    def test_lower_volume_alone_does_not_improve_fidelity(self):
        original, noise = np.random.default_rng(7).normal(size=(2, 2000))
        mix = original + noise
        self.assertAlmostEqual(relative_db(mix / 2, mix), -6.0206, places=4)
        self.assertAlmostEqual(si_sdr(mix / 2, original), si_sdr(mix, original))
        self.assertLess(si_sdr(np.zeros_like(mix), original), si_sdr(mix, original))
        with self.assertRaises(ValueError):
            si_sdr(mix, np.zeros_like(mix))
