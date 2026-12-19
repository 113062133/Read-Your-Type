import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audiosep_separation import (
    AUDIOSEP_SR,
    DEFAULT_KEYBOARD_PROMPT,
    MAX_AUDIOSEP_GAIN,
    TARGET_AUDIOSEP_RMS,
    chunked_separate,
    extract_target_audio,
    with_audiosep_gain,
)


class AudioSepSeparationTests(unittest.TestCase):
    def test_silence_skips_separator_and_preserves_shape(self):
        sr = 44100
        audio = np.zeros(sr, dtype=np.float32)
        called = False

        def fake_separator(wave_32k, prompt):
            nonlocal called
            called = True
            return wave_32k

        extracted, info = extract_target_audio(audio, sr, separator=fake_separator)
        self.assertFalse(called)
        self.assertEqual(extracted.shape, audio.shape)
        np.testing.assert_array_equal(extracted, 0.0)
        self.assertFalse(info["target_detected"])
        self.assertEqual(info["prompt"], DEFAULT_KEYBOARD_PROMPT)

    def test_resamples_to_32khz_for_separator_and_restores_original_length(self):
        sr = 44100
        duration_samples = sr + 321  # Non-integer second length to verify exact sample preservation
        t = np.arange(duration_samples) / sr
        tone = (0.4 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
        seen = {}

        def fake_separator(wave_32k, prompt):
            seen["len_32k"] = len(wave_32k)
            seen["prompt"] = prompt
            return 0.5 * wave_32k

        extracted, info = extract_target_audio(
            tone, sr, prompt="computer keyboard clicking", separator=fake_separator
        )
        self.assertEqual(seen["prompt"], "computer keyboard clicking")
        expected_32k = round(duration_samples * AUDIOSEP_SR / sr)
        self.assertAlmostEqual(seen["len_32k"], expected_32k, delta=2)
        self.assertEqual(extracted.shape, tone.shape)
        self.assertTrue(info["target_detected"])
        # Amplitude mid-signal should be scaled by ~0.5 after round-trip resampling
        mid = slice(2000, duration_samples - 2000)
        np.testing.assert_allclose(extracted[mid], 0.5 * tone[mid], atol=0.03)

    def test_chunked_separate_handles_short_audio_without_zeroing_output(self):
        short_wave = np.linspace(-0.5, 0.5, AUDIOSEP_SR * 2, dtype=np.float32)
        calls = []

        def identity_chunk(chunk):
            calls.append(len(chunk))
            return chunk * 0.8

        out = chunked_separate(short_wave, identity_chunk, sr=AUDIOSEP_SR, center_sec=4.0, context_sec=1.0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(out.shape, short_wave.shape)
        np.testing.assert_allclose(out, short_wave * 0.8, atol=1e-6)

    def test_chunked_separate_stitches_long_audio_seamlessly(self):
        # 11.3 seconds > 6.0s window (1s left + 4s center + 1s right)
        total = int(11.3 * AUDIOSEP_SR)
        t = np.arange(total) / AUDIOSEP_SR
        long_wave = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        calls = []

        def scale_chunk(chunk):
            calls.append(len(chunk))
            return 0.75 * chunk

        out = chunked_separate(long_wave, scale_chunk, sr=AUDIOSEP_SR, center_sec=4.0, context_sec=1.0)
        self.assertGreater(len(calls), 2)
        self.assertEqual(out.shape, long_wave.shape)
        np.testing.assert_allclose(out, 0.75 * long_wave, atol=1e-5)

    def test_empty_prompt_raises_value_error(self):
        with self.assertRaises(ValueError):
            extract_target_audio(np.ones(1000, dtype=np.float32), 44100, prompt="   ")

    def test_with_audiosep_gain_normalizes_quiet_input_and_restores_original_scale(self):
        t = np.arange(AUDIOSEP_SR) / AUDIOSEP_SR
        quiet = (0.002 * np.sqrt(2) * np.sin(2 * np.pi * 500 * t)).astype(np.float32)  # RMS ~ 0.002
        seen_rms = []

        def inspect_and_halve(scaled):
            seen_rms.append(float(np.sqrt(np.mean(scaled ** 2))))
            return 0.5 * scaled

        restored = with_audiosep_gain(quiet, inspect_and_halve)
        self.assertAlmostEqual(seen_rms[0], TARGET_AUDIOSEP_RMS, places=3)
        np.testing.assert_allclose(restored, 0.5 * quiet, atol=1e-6)

        # Ultra-faint hiss must respect MAX_AUDIOSEP_GAIN cap
        hiss = np.full(1000, 1e-5, dtype=np.float32)
        seen_hiss = []
        with_audiosep_gain(hiss, lambda s: (seen_hiss.append(float(np.max(np.abs(s)))) or s))
        self.assertAlmostEqual(seen_hiss[0], 1e-5 * MAX_AUDIOSEP_GAIN, places=7)


if __name__ == "__main__":
    unittest.main()
