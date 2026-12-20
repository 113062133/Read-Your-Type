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
from weak_onset import FEATURE_COUNT, WeakOnsetDetector


def upload(client, audio, sr=44100, query=""):
    wav = io.BytesIO()
    sf.write(wav, audio, sr, format="WAV", subtype="FLOAT")
    return client.post(
        "/api/predict/recording" + query,
        files={"file": ("typing.wav", wav.getvalue(), "audio/wav")},
    )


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
        self.assertEqual(response.json()["decisions"], [])
        self.assertEqual(remove.call_args.args[1], 44100)
        self.classifier.predict.assert_not_called()

    def test_sustained_noise_is_rejected_without_losing_quiet_or_low_frequency_keys(self):
        sr = recording.MODEL_SR
        time = np.arange(sr * 2) / sr
        audio = np.zeros_like(time)
        audio[int(sr * 0.4)] = 0.009
        rumble = (time >= 0.9) & (time < 1.05)
        amplitude = 0.00055 + 0.001 * np.exp(-((time[rumble] - 1) / 0.015) ** 2)
        audio[rumble] = amplitude * np.sin(2 * np.pi * 900 * time[rumble])
        key = np.abs(time - 1.6) < 0.012
        audio[key] = 0.003 * np.hanning(key.sum()) * np.sin(2 * np.pi * 900 * time[key])

        guess = {"key": "7", "prob": 0.82, "top": [{"key": "7", "prob": 0.82}]}
        self.classifier.predict.side_effect = lambda clips: [guess.copy() for _ in clips]
        with patch("scripts.speech_source_separation.estimate_speech_clearvoice", return_value=np.zeros_like(audio)):
            response = upload(self.client, audio)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["n_keys"], 2)
        np.testing.assert_allclose([key["t"] for key in result["keys"]], [0.4, 1.6], atol=0.004)
        self.assertEqual(self.classifier.predict.call_args.args[0].shape, (2, 6615))

    def test_speech_stage_failure_never_reaches_the_classifier(self):
        with patch.object(recording, "remove_speech", side_effect=RuntimeError("weights unavailable")), \
                self.assertLogs("api_server", level="ERROR"):
            response = upload(self.client, np.ones(6615) * 0.01)
        self.assertEqual(response.status_code, 503)
        self.classifier.predict.assert_not_called()

    def test_non_key_prediction_does_not_count_as_a_key(self):
        sr = recording.MODEL_SR
        audio = np.zeros(2 * sr)
        audio[(np.array([0.4, 0.8, 1.2]) * sr).astype(int)] = 0.25
        self.classifier.predict.return_value = [
            {"key": key, "prob": 0.9, "top": [{"key": key, "prob": 0.9}]}
            for key in ("a", "non_key", "p")
        ]
        with patch.object(recording, "remove_speech", return_value=(audio, {"speech_detected": False})):
            response = upload(self.client, audio)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual((result["text"], result["n_keys"]), ("ap", 2))
        np.testing.assert_allclose([key["t"] for key in result["keys"]], [0.4, 1.2], atol=0.004)
        self.assertEqual([row["key"] for row in result["decisions"]], ["a", "non_key", "p"])
        self.assertEqual([row["status"] for row in result["decisions"]], ["accepted", "non_key", "accepted"])
        self.assertEqual([row["output_key"] for row in result["decisions"]], ["a", None, "p"])
        np.testing.assert_allclose([row["t"] for row in result["decisions"]], [0.4, 0.8, 1.2], atol=0.004)

    def test_trained_detector_adds_a_weak_press_to_the_upload(self):
        sr = recording.MODEL_SR
        audio = np.zeros(sr)
        audio[int(0.3 * sr)] = 0.2
        audio[int(0.7 * sr)] = 0.001
        self.classifier.predict.return_value = [
            {"key": key, "prob": 0.92, "top": [{"key": key, "prob": 0.92}]}
            for key in ("a", "b")
        ]

        detector = Mock()
        detector.candidates.return_value = (np.array([int(0.7 * sr)]), np.array([0.9]))
        detector.select.return_value = np.array([int(0.7 * sr)])
        detector.key_threshold = 0.3
        with patch.object(api_server, "WEAK_DETECTOR", detector), \
                patch.object(recording, "remove_speech", return_value=(audio, {"speech_detected": False})):
            result = upload(self.client, audio)

        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["text"], "ab")
        np.testing.assert_allclose([key["t"] for key in result.json()["keys"]], [0.3, 0.7], atol=0.004)
        self.assertEqual(self.classifier.predict.call_args.args[0].shape, (2, 6615))

    def test_low_key_confidence_filters_only_the_new_weak_candidate(self):
        sr = recording.MODEL_SR
        audio = np.zeros(sr)
        audio[int(0.3 * sr)] = 0.2
        audio[int(0.7 * sr)] = 0.001
        self.classifier.predict.return_value = [
            {"key": key, "prob": 0.2, "top": [{"key": key, "prob": 0.2}]}
            for key in ("a", "b")
        ]
        detector = Mock()
        detector.candidates.return_value = (np.array([int(0.7 * sr)]), np.array([0.9]))
        detector.select.return_value = np.array([int(0.7 * sr)])
        detector.key_threshold = 0.3
        with patch.object(api_server, "WEAK_DETECTOR", detector), \
                patch.object(recording, "remove_speech", return_value=(audio, {"speech_detected": False})):
            result = upload(self.client, audio)

        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["text"], "a")
        self.assertEqual(result.json()["decisions"][1]["status"], "low_key_confidence")

    def test_weak_peaks_preserve_primary_keys_and_keep_only_one_candidate_per_press(self):
        detector = WeakOnsetDetector(np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT),
                                     np.zeros((FEATURE_COUNT, 1)), np.zeros(1), np.ones(1),
                                     0., threshold=0.75, minimum_interval_ms=150)
        sr = recording.MODEL_SR
        candidates = np.rint(np.array([0.33, 0.65, 0.70, 1.0]) * sr).astype(int)
        detected = detector.select(candidates, np.array([0.99, 0.81, 0.88, 0.3]),
                                   [int(0.3 * sr)], sr)
        np.testing.assert_array_equal(detected, [30870])

    def test_noise_peak_does_not_hide_a_nearby_weak_press(self):
        sr = recording.MODEL_SR
        audio = np.zeros(sr)
        audio[13230] = 0.2
        audio[15435] = 0.001
        self.classifier.predict.side_effect = [[
            {"key": "non_key", "prob": 0.9, "top": [{"key": "non_key", "prob": 0.9}]},
            {"key": "b", "prob": 0.8, "top": [{"key": "b", "prob": 0.8}]},
        ]]
        selector = WeakOnsetDetector(np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT),
                                     np.zeros((FEATURE_COUNT, 1)), np.zeros(1), np.ones(1),
                                     0., threshold=0.75, minimum_interval_ms=85, key_threshold=0.3)
        detector = Mock(key_threshold=selector.key_threshold)
        detector.select.side_effect = selector.select
        detector.candidates.return_value = (np.array([15435]), np.array([0.95]))
        with patch.object(api_server, "WEAK_DETECTOR", detector), \
                patch.object(recording, "remove_speech", return_value=(audio, {"speech_detected": False})):
            response = upload(self.client, audio)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["text"], "b")
        self.assertAlmostEqual(response.json()["keys"][0]["t"], 0.35, delta=0.004)

    def test_ambiguous_non_key_keeps_a_quiet_key_and_marks_it_uncertain(self):
        sr = recording.MODEL_SR
        audio = np.zeros(2 * sr)
        audio[(np.array([0.4, 0.8, 1.2, 1.6]) * sr).astype(int)] = [0.009, 0.03, 0.009, 0.02]

        def prediction(non_key_prob, digit, digit_prob):
            noise = {"key": "non_key", "prob": non_key_prob}
            return {**noise, "top": [noise, {"key": digit, "prob": digit_prob}]}

        self.classifier.predict.return_value = [
            prediction(0.29, "1", 0.17), prediction(0.66, "enter", 0.09),
            prediction(0.28, "6", 0.27),
            {"key": "3", "prob": 0.78, "top": [{"key": "3", "prob": 0.78}]},
        ]
        with patch.object(recording, "remove_speech", return_value=(audio, {"speech_detected": False})):
            response = upload(self.client, audio)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual((result["text"], result["n_keys"]), ("163", 3))
        quiet = result["keys"][0]
        self.assertEqual((quiet["key"], quiet["prob"], quiet["uncertain"]), ("1", 0.17, True))
        self.assertEqual([entry["key"] for entry in quiet["top"]], ["1", "non_key"])
        decision = result["decisions"][0]
        self.assertEqual((decision["key"], decision["prob"], decision["output_key"]), ("non_key", 0.29, "1"))
        self.assertEqual([entry["key"] for entry in decision["top"]], ["non_key", "1"])
        self.assertTrue(result["keys"][1]["uncertain"])
        self.assertFalse(result["keys"][2]["uncertain"])

    def test_non_key_above_threshold_is_ignored_even_with_a_strong_alternative(self):
        sr = recording.MODEL_SR
        audio = np.zeros(2 * sr)
        audio[(np.array([0.4, 0.8, 1.2]) * sr).astype(int)] = [0.02, 0.03, 0.009]
        self.classifier.predict.return_value = [
            {"key": "non_key", "prob": noise,
             "top": [{"key": "non_key", "prob": noise}, {"key": key, "prob": prob}]}
            for noise, key, prob in [(0.4043, "8", 0.0954), (0.5398, "1", 0.2523), (0.28, "6", 0.27)]
        ]
        with patch.object(recording, "remove_speech", return_value=(audio, {"speech_detected": False})):
            response = upload(self.client, audio)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual((result["text"], result["n_keys"]), ("6", 1))
        self.assertTrue(result["keys"][0]["uncertain"])

    def test_model_missing_returns_service_unavailable(self):
        with patch.object(api_server, "CLF", None):
            response = upload(self.client, np.zeros(6615))
        self.assertEqual(response.status_code, 503)
        self.assertIn("KEY_MODEL", response.json()["detail"])

    def test_invalid_audio_is_rejected(self):
        response = self.client.post("/api/predict/recording", files={"file": ("bad.wav", b"bad")})
        self.assertEqual(response.status_code, 400)
        self.classifier.predict.assert_not_called()

    def test_audiosep_mode_separates_before_detection_and_classification(self):
        sr = recording.MODEL_SR
        clean_key = np.zeros(sr, dtype=np.float32)
        clean_key[int(sr * 0.4)] = 0.35
        mixture = clean_key.copy()
        mixture[int(sr * 0.75)] = 0.8  # Non-keyboard spike suppressed by AudioSep

        clips_seen = []

        def fake_extract(audio, rate, prompt="keyboard typing"):
            self.assertEqual(rate, sr)
            self.assertEqual(prompt, "computer keyboard clicking")
            return clean_key, {"prompt": prompt, "target_detected": True, "energy_ratio": 0.2}

        def predict(clips):
            clips_seen.extend(clips)
            return [{"key": "k", "prob": 0.88, "top": [{"key": "k", "prob": 0.88}]}]

        self.classifier.predict.side_effect = predict
        with patch.object(recording, "extract_target_audio", side_effect=fake_extract) as extractor, \
                patch.object(recording, "remove_speech") as clearvoice:
            response = upload(
                self.client,
                mixture,
                query="?cleaning=audiosep&prompt=computer+keyboard+clicking",
            )

        self.assertEqual(response.status_code, 200, response.text)
        extractor.assert_called_once()
        clearvoice.assert_not_called()
        payload = response.json()
        self.assertEqual((payload["text"], payload["n_keys"]), ("k", 1))
        self.assertEqual(payload["cleaning"], "audiosep")
        self.assertEqual(payload["prompt"], "computer keyboard clicking")
        self.assertEqual(len(clips_seen), 1)

    def test_audiosep_detect_uses_separated_peaks_but_cuts_original_audio_for_cnn(self):
        sr = recording.MODEL_SR
        # Separated track only has key at 0.4s (scaled down to 0.1), suppressing noise spike at 0.75s
        separated = np.zeros(sr, dtype=np.float32)
        separated[int(sr * 0.4)] = 0.10
        mixture = np.zeros(sr, dtype=np.float32)
        mixture[int(sr * 0.4)] = 0.50
        mixture[int(sr * 0.75)] = 0.80

        clips_seen_audiosep = []
        clips_seen_hybrid = []
        guess = {"key": "a", "prob": 0.91, "top": [{"key": "a", "prob": 0.91}]}

        with patch.object(
            recording,
            "extract_target_audio",
            return_value=(separated, {"prompt": "keyboard typing", "target_detected": True}),
        ):
            self.classifier.predict.side_effect = lambda clips: (clips_seen_audiosep.extend(clips) or [guess.copy()])
            res_sep = upload(self.client, mixture, query="?cleaning=audiosep")

            self.classifier.predict.side_effect = lambda clips: (clips_seen_hybrid.extend(clips) or [guess.copy()])
            res_hyb = upload(self.client, mixture, query="?cleaning=audiosep_detect")

        self.assertEqual(res_sep.status_code, 200)
        self.assertEqual(res_hyb.status_code, 200)
        self.assertEqual(res_hyb.json()["n_keys"], 1)
        self.assertAlmostEqual(res_hyb.json()["keys"][0]["t"], 0.4, delta=0.004)
        # Hybrid clip comes from original mixture (5x stronger peak at 0.4s than separated)
        self.assertGreater(
            np.max(np.abs(clips_seen_hybrid[0])),
            3.0 * np.max(np.abs(clips_seen_audiosep[0])),
        )

    def test_none_cleaning_mode_skips_clearvoice_and_audiosep(self):
        sr = recording.MODEL_SR
        audio = np.zeros(sr, dtype=np.float32)
        audio[int(sr * 0.4)] = 0.3
        self.classifier.predict.return_value = [{"key": "z", "prob": 0.9, "top": [{"key": "z", "prob": 0.9}]}]
        with patch.object(recording, "remove_speech") as clearvoice, \
                patch.object(recording, "extract_target_audio") as extractor:
            response = upload(self.client, audio, query="?cleaning=none")

        self.assertEqual(response.status_code, 200, response.text)
        clearvoice.assert_not_called()
        extractor.assert_not_called()
        self.assertEqual(response.json()["text"], "z")
        self.assertEqual(response.json()["cleaning"], "none")

    def test_rejects_unknown_cleaning_mode_or_blank_prompt(self):
        audio = np.zeros(6615, dtype=np.float32)
        bad_mode = upload(self.client, audio, query="?cleaning=magic")
        self.assertEqual(bad_mode.status_code, 400)
        blank_prompt = upload(self.client, audio, query="?cleaning=audiosep&prompt=%20%20")
        self.assertEqual(blank_prompt.status_code, 400)

    def test_clearvoice_audiosep_chains_speech_removal_then_target_extraction(self):
        sr = recording.MODEL_SR
        key_only = np.zeros(sr, dtype=np.float32)
        key_only[int(sr * 0.4)] = 0.35
        speech_removed = key_only.copy()
        speech_removed[int(sr * 0.7)] = 0.5  # Non-speech noise spike left after ClearVoice
        mixture = speech_removed.copy()
        mixture[int(sr * 0.2)] = 0.9  # Speech spike removed by ClearVoice

        def fake_remove_speech(audio, rate):
            np.testing.assert_allclose(audio, mixture, atol=1e-6)
            return speech_removed, {"speech_detected": True}

        def fake_extract(audio, rate, prompt="keyboard typing"):
            np.testing.assert_allclose(audio, speech_removed, atol=1e-6)
            return key_only, {"prompt": prompt, "target_detected": True}

        self.classifier.predict.return_value = [{"key": "m", "prob": 0.9, "top": [{"key": "m", "prob": 0.9}]}]
        with patch.object(recording, "remove_speech", side_effect=fake_remove_speech) as cv, \
                patch.object(recording, "extract_target_audio", side_effect=fake_extract) as sep:
            response = upload(self.client, mixture, query="?cleaning=clearvoice_audiosep")

        self.assertEqual(response.status_code, 200, response.text)
        cv.assert_called_once()
        sep.assert_called_once()
        payload = response.json()
        self.assertEqual((payload["text"], payload["n_keys"], payload["speech_detected"]), ("m", 1, True))
        self.assertEqual(payload["cleaning"], "clearvoice_audiosep")

    def test_hybrid_noisy_mode_uses_audiosep_for_peaks_and_44k_sliding_clean_for_clips(self):
        sr = recording.MODEL_SR
        # AudioSep track only keeps keystroke at 0.4s and suppresses noise transient at 0.75s
        separated = np.zeros(sr, dtype=np.float32)
        separated[int(sr * 0.4)] = 0.25
        # Speech-removed 44.1 kHz track has an elevated noisy background floor plus 0.4s keystroke and 0.75s noise spike
        rng = np.random.default_rng(7)
        speech_removed = (0.002 * rng.normal(size=sr)).astype(np.float32)
        speech_removed[int(sr * 0.4)] = 0.65
        speech_removed[int(sr * 0.75)] = 0.90

        clips_seen = []

        def predict(clips):
            clips_seen.extend(clips)
            return [{"key": "h", "prob": 0.91, "top": [{"key": "h", "prob": 0.91}]}]

        self.classifier.predict.side_effect = predict
        with patch.object(recording, "remove_speech", return_value=(speech_removed, {"speech_detected": True})) as cv, \
                patch.object(recording, "extract_target_audio", return_value=(separated, {"target_detected": True})) as sep:
            response = upload(self.client, speech_removed, query="?cleaning=hybrid_noisy")

        self.assertEqual(response.status_code, 200, response.text)
        cv.assert_called_once()
        sep.assert_called_once()
        payload = response.json()
        self.assertEqual((payload["text"], payload["n_keys"], payload["speech_detected"]), ("h", 1, True))
        self.assertEqual(payload["cleaning"], "hybrid_noisy")
        self.assertEqual(len(clips_seen), 1)
        # Verify clip came from 44.1 kHz speech_removed track rather than attenuated 0.25 separated track
        self.assertGreater(float(np.max(np.abs(clips_seen[0]))), 0.35)

    def test_dedicated_key_gate_rejects_non_key_and_masks_40th_non_key_class_on_accepted(self):
        sr = recording.MODEL_SR
        audio = np.zeros(2 * sr, dtype=np.float32)
        audio[(np.array([0.4, 1.0]) * sr).astype(int)] = 0.30

        # First peak rejected by KeyGate (prob=0.12), second peak accepted by KeyGate (prob=0.95)
        gate = Mock(threshold=0.80, strong_threshold=0.70)
        gate.predict_proba.return_value = np.array([0.12, 0.95], dtype=np.float32)

        # Simulate a legacy 40-class classifier returning non_key top-1 on the second peak:
        # When KeyGate accepts it, recording pipeline must resolve the best genuine key ("e") instead of dropping it!
        self.classifier.predict.return_value = [
            {"key": "a", "prob": 0.85, "top": [{"key": "a", "prob": 0.85}]},
            {
                "key": "non_key",
                "prob": 0.60,
                "top": [{"key": "non_key", "prob": 0.60}, {"key": "e", "prob": 0.35}],
            },
        ]
        with patch.object(api_server, "KEY_GATE", gate), \
                patch.object(recording, "remove_speech", return_value=(audio, {"speech_detected": False})):
            response = upload(self.client, audio)

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        gate.predict_proba.assert_called_once()
        self.assertEqual((payload["text"], payload["n_keys"]), ("e", 1))
        self.assertEqual([d["status"] for d in payload["decisions"]], ["non_key", "accepted"])
        self.assertEqual([d["output_key"] for d in payload["decisions"]], [None, "e"])
        self.assertAlmostEqual(payload["decisions"][0]["gate_prob"], 0.12, places=3)
        self.assertAlmostEqual(payload["decisions"][1]["gate_prob"], 0.95, places=3)
