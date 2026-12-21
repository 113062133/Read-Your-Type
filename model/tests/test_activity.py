import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import typing_activity as activity
from audit_activity import metrics
from audit_checks import summarize
from train_activity import read_session, select_cutoff, windows


class ActivityTests(unittest.TestCase):
    def test_summary_discards_order_and_incomplete_seconds(self):
        rng = np.random.default_rng(3)
        frames = rng.standard_normal((100, 441))
        expected = activity.summary(frames.ravel())
        np.testing.assert_allclose(activity.summary(frames[::-1].ravel()), expected, atol=1e-5)
        self.assertEqual(windows(np.zeros(44101)).shape, (1, len(expected)))
        for x in [np.zeros(441), np.full(activity.SR, np.nan)]:
            with self.assertRaises(ValueError):
                activity.summary(x)

    def test_portable_forest(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "weights.npz"
            np.savez(path, roots=[0, 3], children=[[1, 2]] + [[-1, -1]] * 3,
                     feature=[0, -1, -1, -1], threshold=[1, 0, 0, 0],
                     outputs=[[0, 0], [0, 0], [1, 3], [.5, 1]], cutoff=.55)
            pred = activity.ActivityModel(path).estimate([[1], [2]])
            np.testing.assert_array_equal(pred, [0, 2])
            model = activity.ActivityModel(path)
            self.assertEqual(model.estimate([[1]], cutoff=.2)[0], 1)
            self.assertEqual(model.estimate([[1]])[0], 0)

    def test_sensitive_demo_reports_presence_only(self):
        model = MagicMock()
        model.estimate.return_value = np.array([3])
        with patch.object(activity, "microphone"), redirect_stdout(io.StringIO()) as output, \
                patch.object(activity, "read_second", side_effect=[np.zeros(120), KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                activity.live(model, sensitive=True)
        self.assertEqual(model.estimate.call_args.kwargs["cutoff"], activity.SENSITIVE_CUTOFF)
        self.assertIn("有打字聲", output.getvalue())
        self.assertNotIn("約 3 下", output.getvalue())

    def test_prompt_coverage_counts_only_typing_seconds(self):
        active = np.zeros((2, 3, 20), dtype=bool)
        active[:, 0] = True
        active[:, 1, 2:] = True
        report = summarize(active)
        self.assertEqual(report["background"], 40)
        self.assertEqual(report["normal"], 36)
        self.assertEqual(report["light"], 0)
        self.assertEqual(report["coverage"], .45)
        self.assertEqual(report["coverage_after_two_seconds"], .5)

    def test_negative_seconds_with_keyboard_events_are_excluded(self):
        with tempfile.TemporaryDirectory() as temp, patch("train_activity.DATA", Path(temp)):
            path = Path(temp) / "non_key_data/recordings/user/test"
            path.mkdir(parents=True)
            (path / "events.csv").write_text("sample,key\n44100,<??>\n")
            (path / "meta.json").write_text('{"input_overflow": false}')
            with patch("train_activity.sf.read", return_value=(np.zeros(88200), 44100)):
                _, counts = read_session("test", True)
            np.testing.assert_array_equal(counts, [0, -1])

    def test_validation_balances_classes(self):
        cutoff = select_cutoff(np.array([.1, .2, .3, .4, .6]), np.array([0, 0, 0, 0, 1]))
        self.assertGreater(cutoff, .4)
        self.assertLessEqual(cutoff, .6)

    def test_one_second_metrics_do_not_cancel_over_and_under_counts(self):
        result = metrics(np.array([2, 0, 1]), np.array([0, 2, 1]))
        self.assertEqual(result["missed"], 1)
        self.assertEqual(result["false_positive"], 1)
        self.assertEqual(result["recall"], .5)
        self.assertAlmostEqual(result["count_mae"], 4 / 3)
        self.assertIsNone(metrics(np.zeros(2), np.zeros(2))["recall"])

    def test_48k_input_and_overflow(self):
        stream = MagicMock(samplerate=48000)
        stream.read.return_value = (np.zeros((48000, 1)), False)
        self.assertTrue(np.isfinite(activity.read_second(stream)).all())
        stream.read.assert_called_once_with(48000)
        stream.read.return_value = (None, True)
        with self.assertRaises(RuntimeError):
            activity.read_second(stream)

    def test_prompted_trial_saves_summary_only(self):
        model = MagicMock()
        model.estimate.return_value = np.zeros(20)
        with tempfile.TemporaryDirectory() as temp, patch.object(activity, "ROOT", Path(temp)), \
                patch.object(activity, "microphone") as mic, patch("builtins.input"), \
                patch("time.sleep"), redirect_stdout(io.StringIO()):
            stream = mic.return_value.__enter__.return_value
            stream.samplerate = activity.SR
            stream.read.return_value = (np.zeros((activity.SR, 1)), False)
            activity.collect(model, "noisy")
            self.assertEqual(stream.read.call_count, 60)
            path, = (Path(temp) / "activity-checks").iterdir()
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(set(data.files), {"features", "conditions"})
                self.assertEqual(data["features"].shape[:2], (3, 20))
                self.assertEqual(data["conditions"].tolist(), ["background", "normal", "light"])
