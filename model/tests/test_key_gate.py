import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch not installed")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from key_gate import AUX_DIM, KeyGate, KeyGateNet, extract_gate_aux_features


class KeyGateTests(unittest.TestCase):
    def test_aux_features_distinguish_sharp_key_from_quiet_touch_and_sustained_noise(self):
        sr = 44100
        n = 6615
        pre = int(0.025 * sr)
        t = np.arange(n, dtype=np.float64) / sr
        rng = np.random.default_rng(123)

        # 1) Genuine sharp keystroke impulse at 25 ms with strong >2 kHz energy and high local SNR
        key_clip = (0.0002 * rng.normal(size=n)).astype(np.float32)
        attack = slice(pre - 80, pre + 360)
        win = np.hanning(attack.stop - attack.start)
        key_clip[attack] += (
            0.12 * win * (0.6 * np.sin(2 * np.pi * 3200 * t[attack]) + 0.4 * np.sin(2 * np.pi * 1200 * t[attack]))
        ).astype(np.float32)

        # 2) Same shape scaled down 100x (faint touch that max_norm alone would make identical!)
        faint_touch = (key_clip * 0.01).astype(np.float32)

        # 3) Sustained low-frequency hum (<1 kHz) with poor local SNR
        hum_clip = (0.05 * np.sin(2 * np.pi * 420 * t) + 0.01 * rng.normal(size=n)).astype(np.float32)

        feats = extract_gate_aux_features(np.stack([key_clip, faint_touch, hum_clip]))
        self.assertEqual(feats.shape, (3, AUX_DIM))
        self.assertEqual(feats.dtype, np.float32)
        self.assertTrue(np.isfinite(feats).all())

        # Column 0: clip_rms_db must separate genuine key from 100x fainter touch by ~40 dB
        self.assertGreater(feats[0, 0] - feats[1, 0], 35.0)
        # Column 2: local_snr_db must separate sharp key from sustained hum
        self.assertGreater(feats[0, 2], feats[2, 2] + 15.0)
        # Column 4: >2 kHz / <1 kHz energy ratio (dB) must separate broadband click from 420 Hz hum
        self.assertGreater(feats[0, 4], feats[2, 4] + 15.0)

    def test_key_gate_net_forward_and_unfrozen_gradients(self):
        net = KeyGateNet(aux_dim=AUX_DIM)
        # All conv and head parameters must be trainable (not frozen!)
        self.assertTrue(all(p.requires_grad for p in net.parameters()))

        mel = torch.randn(4, 1, 64, 64)
        aux = torch.randn(4, AUX_DIM)
        logits = net(mel, aux)
        self.assertEqual(logits.shape, (4,))
        loss = logits.sum()
        loss.backward()
        # First conv block must receive non-zero gradients
        first_conv_weight = next(net.f.parameters())
        self.assertIsNotNone(first_conv_weight.grad)
        self.assertGreater(float(first_conv_weight.grad.abs().sum()), 0.0)

    def test_key_gate_save_load_and_predict_probs(self):
        net = KeyGateNet(aux_dim=AUX_DIM).eval()
        clips = np.random.default_rng(9).normal(scale=0.02, size=(5, 6615)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "key_gate.pt"
            torch.save(
                {
                    "version": 1,
                    "arch": "key_gate_v1",
                    "aux_dim": AUX_DIM,
                    "mel_mu": -42.0,
                    "mel_sd": 14.0,
                    "aux_mu": np.zeros(AUX_DIM, dtype=np.float32).tolist(),
                    "aux_sd": np.ones(AUX_DIM, dtype=np.float32).tolist(),
                    "threshold": 0.52,
                    "strong_threshold": 0.35,
                    "model": net.state_dict(),
                },
                ckpt_path,
            )
            gate = KeyGate(ckpt_path, device="cpu")
            probs = gate.predict_proba(clips)
            self.assertEqual(probs.shape, (5,))
            self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
            decisions = gate.accept_mask(clips)
            self.assertEqual(decisions.shape, (5,))
            self.assertEqual(decisions.dtype, bool)

    def test_small_coord_classifier_preserves_frequency_time_and_loads_via_key_classifier(self):
        from realtime import CLIP, KeyClassifier
        from train_cnn import build_model

        model = build_model("small_coord", 39)
        logits = model(torch.randn(4, 1, 64, 64))
        self.assertEqual(tuple(logits.shape), (4, 39))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best_coord.pt"
            labels = [str(i) for i in range(39)]
            torch.save(
                {"model": model.state_dict(), "arch": "small_coord", "labels": labels, "mu": -40.0, "sd": 15.0, "norm": True},
                ckpt,
            )
            clf = KeyClassifier(ckpt, device="cpu")
            preds = clf.predict(np.random.default_rng(3).normal(0, 0.05, (2, CLIP)).astype(np.float32))
            self.assertEqual(len(preds), 2)
            self.assertIn(preds[0]["key"], labels)

        ens = build_model("small_ensemble", 39).eval()
        with torch.no_grad():
            probs = ens(torch.randn(2, 1, 64, 64)).softmax(1)
        self.assertEqual(tuple(probs.shape), (2, 39))
        np.testing.assert_allclose(probs.sum(1).numpy(), [1.0, 1.0], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
