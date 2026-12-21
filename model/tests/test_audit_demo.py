import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_demo import GROUPS, audit_dataset, metrics, score, stream_counts


def decision(t, status="accepted", output="a"):
    return {"t": t, "status": status, "output_key": output if status == "accepted" else None}


class AuditTests(unittest.TestCase):
    def test_flat_folder_exposes_held_out_and_unlisted_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "dataset_clean_auto"
            directory.mkdir()
            for name in ("key_0_001.wav", "key_1_001.wav", "key_space_001.wav"):
                (directory / name).touch()
            (root / "metadata").mkdir()
            session = next(iter(GROUPS["light"]))
            (root / "metadata/dataset_manifest_auto.csv").write_text(
                "filename_clean,source_audio\n"
                f"key_0_001.wav,{session}.wav\n"
                f"key_space_001.wav,{session}.wav\n"
                "key_2_001.wav,other.wav\n", encoding="utf-8")
            result = audit_dataset(root)
        self.assertEqual(result["held_out_clips_in_directory"], 2)
        self.assertEqual(result["held_out_clips_in_legacy_scan"], 1)
        self.assertEqual(result["legacy_scan_ignored"], 1)
        self.assertEqual(result["legacy_scan_sessions"], 1)
        self.assertEqual(result["manifest_sources"], 2)
        self.assertEqual(result["unlisted"], 1)
        self.assertEqual(result["missing"], 1)

    def test_final_output_takes_priority_over_nearer_rejection(self):
        decisions = [decision(1, "non_key"), dict(decision(1.01), key="non_key"),
                     decision(2, output="b"), decision(2.5)]
        result = metrics(score([(1, "a"), (2, "a"), (3, "a")], decisions))
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["wrong"], 1)
        self.assertEqual(result["extra"], 1)
        self.assertEqual(result["non_key"], 0)
        self.assertEqual(result["no_match"], 1)
        self.assertEqual(result["event_recall"], 2 / 3)
        self.assertEqual(result["correct_recall"], 1 / 3)
        self.assertEqual(result["accuracy_on_matched"], 1 / 2)

    def test_rejections_are_one_to_one_and_not_extra_outputs(self):
        events = [(t, "a") for t in (1, 1.02, 2, 3, 4)]
        decisions = [decision(1.01, "non_key"), decision(2.035, "low_key_confidence"),
                     decision(3, "nearby_key"), decision(4.036)]
        result = metrics(score(events, decisions))
        self.assertEqual(result["missed"], 5)
        self.assertEqual(result["no_match"], 2)
        self.assertEqual(result["non_key"], 1)
        self.assertEqual(result["low_key_confidence"], 1)
        self.assertEqual(result["nearby_key"], 1)
        self.assertEqual(result["extra"], 1)
        self.assertIsNone(result["accuracy_on_matched"])

    def test_match_does_not_prefer_the_correct_label(self):
        result = score([(1, "a"), (1.02, "b")], [decision(1.019)])
        self.assertEqual(result["wrong"], 1)
        self.assertEqual(result["missed"], 1)
        self.assertEqual(result["correct"], 0)

    def test_invalid_decision_is_not_counted_as_a_miss(self):
        for item in [decision(1, "invalid"), decision(1, output=None)]:
            with self.assertRaises(ValueError):
                score([(1, "a")], [item])

    def test_stream_drains_tail_and_scores_nested_decisions_only_once(self):
        client = MagicMock()
        socket = client.websocket_connect.return_value.__enter__.return_value
        socket.receive_json.side_effect = [
            {"type": "ready"}, {"type": "level"},
            dict(decision(0.01, "non_key"), type="decision"),
            {"type": "key", "decision": decision(0.02)}, {"type": "done"},
        ]
        seconds = np.zeros((1, 2), dtype=int)
        result = stream_counts(client, np.zeros(1030), 44100, [(0.02, "a")], seconds=seconds)
        np.testing.assert_array_equal(seconds, [[2, 1]])
        socket.send_text.assert_called_once_with("finish")
        self.assertEqual([len(c.args[0]) for c in socket.send_bytes.call_args_list], [4096, 24])
        self.assertEqual(result["decisions"], 2)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["extra"], 0)


if __name__ == "__main__":
    unittest.main()
