"""Check PCM parity at the API boundary without running inference."""

import io
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_server


class AudioInputTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.client = stack.enter_context(TestClient(api_server.app))
        stack.enter_context(patch.object(api_server, "CLF", Mock(labels=[])))
        self.upload_handler = stack.enter_context(
            patch.object(api_server, "recognize_uploaded_recording", return_value=([], False))
        )
        self.detector = stack.enter_context(patch.object(api_server, "KeystrokeDetector")).return_value
        self.detector.feed.return_value = []
        self.detector.finish.return_value = []

    def upload(self, samples, rate, subtype):
        audio = io.BytesIO()
        sf.write(audio, samples, rate, format="WAV", subtype=subtype)
        return self.client.post("/api/predict/recording", files={"file": ("input.wav", audio.getvalue())})

    def test_same_samples_across_transports_and_packet_boundaries(self):
        for fmt, subtype, rate, samples in [
            ("f32", "FLOAT", 48000, np.array([-1.5, -0.25, 0, 0.75, 1.5], dtype="<f4")),
            ("i16", "PCM_16", 44100, np.array([-32768, -128, 0, 1024, 32767], dtype="<i2")),
        ]:
            with self.subTest(fmt=fmt):
                self.detector.feed.reset_mock()
                response = self.upload(samples, rate, subtype)
                self.assertEqual(response.status_code, 200, response.text)
                uploaded, sr = self.upload_handler.call_args.args[:2]
                self.assertEqual(sr, rate)
                with self.client.websocket_connect(f"/ws/stream?sr={rate}&fmt={fmt}") as socket:
                    self.assertEqual(socket.receive_json()["type"], "ready")
                    socket.send_bytes(samples[:2].tobytes())
                    socket.send_bytes(samples[2:].tobytes())
                    socket.send_text("finish")
                    self.assertEqual(socket.receive_json()["type"], "done")
                streamed = np.concatenate([call.args[0] for call in self.detector.feed.call_args_list])
                expected = samples / 32768.0 if fmt == "i16" else np.clip(samples, -1, 1)
                for result in (uploaded, streamed):
                    self.assertEqual(result.dtype, np.float32)
                    np.testing.assert_array_equal(result, expected)

    def test_mix_channels_before_limiting(self):
        samples = np.array([[1.5, -0.5], [2, 2]], dtype=np.float32)
        self.assertEqual(self.upload(samples, 44100, "FLOAT").status_code, 200)
        np.testing.assert_array_equal(self.upload_handler.call_args.args[0], [0.5, 1])

    def test_nonfinite_input_rejected_before_processing(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(value=bad):
                samples = np.array([0, bad], dtype="<f4")
                self.assertEqual(self.upload(samples, 44100, "FLOAT").status_code, 400)
                with self.client.websocket_connect("/ws/stream") as socket:
                    self.assertEqual(socket.receive_json()["type"], "ready")
                    socket.send_bytes(samples.tobytes())
                    self.assertEqual(socket.receive()["code"], 1003)
        self.detector.feed.assert_not_called()
        self.upload_handler.assert_not_called()
