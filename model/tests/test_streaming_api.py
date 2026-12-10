import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient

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


if __name__ == "__main__":
    unittest.main()
