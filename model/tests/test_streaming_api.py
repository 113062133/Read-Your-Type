import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_server


SR = 48000


def play_socket(socket, *times, duration=1):
    samples = np.random.default_rng(2).normal(0, 0.00003, round(duration * SR)).astype("<f4")
    burst = np.hanning(96) * np.sin(2 * np.pi * 2600 * np.arange(96) / SR)
    for time in times:
        start = round(time * SR)
        samples[start:start + len(burst)] += 0.1 * burst
    for start in range(0, len(samples), 1024):
        socket.send_bytes(samples[start:start + 1024].tobytes())


class StreamingApiTests(unittest.TestCase):
    def setUp(self):
        self.classifier = Mock(labels=["a", "b", "non_key"])
        patcher = patch.object(api_server, "CLF", self.classifier)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(api_server.app)

    def test_finish_drains_the_last_detected_press(self):
        self.classifier.predict.side_effect = [
            [{"key": key, "prob": 0.9, "top": [{"key": key, "prob": 0.9}]}]
            for key in ("a", "b")
        ]
        with self.client.websocket_connect(f"/ws/stream?sr={SR}") as socket:
            self.assertEqual(socket.receive_json()["type"], "ready")
            play_socket(socket, 0.48, 0.86, duration=0.94)
            first = socket.receive_json()
            self.assertEqual((first["type"], first["key"]), ("key", "a"))
            socket.send_text("finish")
            socket.send_text("ping")
            last = socket.receive_json()
            self.assertEqual((last["type"], last.get("key")), ("key", "b"))
            self.assertAlmostEqual(last["t"], 0.86, delta=0.02)
            self.assertEqual(socket.receive_json()["type"], "done")
        for call in self.classifier.predict.call_args_list:
            peak = int(np.argmax(np.abs(call.args[0][0])))
            self.assertAlmostEqual(peak, round(.025 * 44100), delta=75)

    def test_non_key_is_visible_as_a_decision_without_an_emitted_key(self):
        self.classifier.predict.return_value = [
            {"key": "non_key", "prob": 0.8, "top": [{"key": "non_key", "prob": 0.8},
                                                    {"key": "a", "prob": 0.15}]},
        ]
        with self.client.websocket_connect(f"/ws/stream?sr={SR}") as socket:
            self.assertEqual(socket.receive_json()["type"], "ready")
            play_socket(socket, 0.5)
            message = socket.receive_json()
            self.assertEqual(message["type"], "decision")
            self.assertEqual((message["key"], message["status"], message["output_key"]),
                             ("non_key", "non_key", None))
            self.assertAlmostEqual(message["t"], 0.5, delta=0.02)

    def test_fast_mode_uses_key_gate_to_filter_39key_classifier_false_triggers(self):
        pure_39_clf = Mock(labels=["a", "b"])
        pure_39_clf.predict.side_effect = [
            [{"key": "a", "prob": 0.72, "top": [{"key": "a", "prob": 0.72}, {"key": "b", "prob": 0.28}]}],
            [{"key": "b", "prob": 0.91, "top": [{"key": "b", "prob": 0.91}, {"key": "a", "prob": 0.09}]}],
        ]
        fake_gate = Mock(strong_threshold=0.75, threshold=0.85)
        fake_gate.predict_proba.side_effect = [
            np.array([0.20], dtype=np.float32),
            np.array([0.93], dtype=np.float32),
        ]
        with patch.object(api_server, "CLF", pure_39_clf), patch.object(api_server, "KEY_GATE", fake_gate):
            with self.client.websocket_connect(f"/ws/stream?sr={SR}&mode=fast") as socket:
                ready = socket.receive_json()
                self.assertEqual((ready["type"], ready["mode"]), ("ready", "fast"))
                play_socket(socket, 0.45, 0.82, duration=1.10)
                first = socket.receive_json()
                while first["type"] == "level":
                    first = socket.receive_json()
                self.assertEqual((first["type"], first["status"], first["output_key"]), ("decision", "non_key", None))
                self.assertAlmostEqual(first["gate_prob"], 0.20, places=3)

                second = socket.receive_json()
                while second["type"] == "level":
                    second = socket.receive_json()
                self.assertEqual((second["type"], second["key"]), ("key", "b"))
                self.assertAlmostEqual(second["gate_prob"], 0.93, places=3)
                socket.send_text("finish")
                tail = socket.receive_json()
                while tail["type"] == "level":
                    tail = socket.receive_json()
                self.assertEqual(tail["type"], "done")

    def test_accurate_mode_runs_sliding_window_pipeline_and_deduplicates_boundaries(self):
        calls = []

        def fake_recognize(audio, sr, clf, thresh_db, weak_detector=None, *, key_gate=None, decisions=None, cleaning="hybrid_noisy", prompt="keyboard typing"):
            win_dur = len(audio) / sr
            call_idx = len(calls)
            calls.append((len(audio), sr, cleaning))
            if call_idx == 0:
                # First live window [0.0, 1.8s]: emit key at local 1.15s (near 1.2s boundary) and non_key at 0.50s
                if decisions is not None:
                    decisions.append({"t": 0.50, "key": "x", "prob": 0.4, "top": [{"key": "x", "prob": 0.4}], "status": "non_key", "output_key": None, "gate_prob": 0.12})
                    decisions.append({"t": 1.15, "key": "a", "prob": 0.92, "top": [{"key": "a", "prob": 0.92}], "status": "accepted", "output_key": "a", "gate_prob": 0.95})
                return [{"t": 1.15, "snr_db": 18.0, "key": "a", "prob": 0.92, "top": [{"key": "a", "prob": 0.92}], "gate_prob": 0.95}], False
            # Final flush window starts at 1.2 - 0.8 = 0.4s -> local 0.76s is global 1.16s (duplicate of 1.15s!), local 1.40s is global 1.80s (new key 'b')
            self.assertGreater(win_dur, 0.5)
            if decisions is not None:
                decisions.append({"t": 0.76, "key": "a", "prob": 0.91, "top": [{"key": "a", "prob": 0.91}], "status": "accepted", "output_key": "a", "gate_prob": 0.94})
                decisions.append({"t": 1.40, "key": "b", "prob": 0.88, "top": [{"key": "b", "prob": 0.88}], "status": "accepted", "output_key": "b", "gate_prob": 0.91})
            return [
                {"t": 0.76, "snr_db": 17.5, "key": "a", "prob": 0.91, "top": [{"key": "a", "prob": 0.91}], "gate_prob": 0.94},
                {"t": 1.40, "snr_db": 16.0, "key": "b", "prob": 0.88, "top": [{"key": "b", "prob": 0.88}], "gate_prob": 0.91},
            ], True

        with patch.object(api_server, "recognize_uploaded_recording", side_effect=fake_recognize):
            with self.client.websocket_connect(f"/ws/stream?sr={SR}&mode=accurate") as socket:
                ready = socket.receive_json()
                self.assertEqual((ready["type"], ready["mode"]), ("ready", "accurate"))
                play_socket(socket, 1.15, 1.80, duration=2.10)
                socket.send_text("finish")
                events = []
                while True:
                    msg = socket.receive_json()
                    if msg["type"] == "done":
                        break
                    if msg["type"] != "level":
                        events.append(msg)

        emitted_keys = [(e["key"], round(e["t"], 2)) for e in events if e["type"] == "key"]
        rejected = [round(e["t"], 2) for e in events if e["type"] == "decision"]
        self.assertEqual(emitted_keys, [("a", 1.15), ("b", 1.80)])
        self.assertEqual(rejected, [0.50])
        self.assertEqual(len(calls), 2)

    def test_invalid_stream_mode_closes_socket(self):
        with self.assertRaises(WebSocketDisconnect) as ctx:
            with self.client.websocket_connect(f"/ws/stream?sr={SR}&mode=unknown"):
                pass
        self.assertEqual(ctx.exception.code, 1008)


if __name__ == "__main__":
    unittest.main()
