import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import process_keystrokes_mix as mix


class MixOutputTests(unittest.TestCase):
    def test_audio_output_routing_and_custom_directories(self):
        for filename, speech_removal, clean_dir, raw_dir, custom in [
            ("typing.wav", True, "dataset_clean_mix", "dataset_raw_mix", {}),
            ("typing_noise.wav", True, "dataset_noise_mix", "dataset_noise_raw_mix", {}),
            ("typing.wav", False, "dataset_noise_mix", "dataset_noise_raw_mix", {}),
            ("typing.wav", False, "custom_clean", "custom_raw", {
                "custom_clean_dir_name": "custom_clean", "custom_raw_dir_name": "custom_raw",
            }),
        ]:
            with self.subTest(filename=filename, speech_removal=speech_removal, custom=custom):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    audio = np.zeros(44100)
                    audio[8820] = 0.8
                    sf.write(root / filename, audio, 44100)
                    with patch.object(mix, "remove_speech", return_value=(audio, {"speech_detected": False})):
                        rows = mix.process_mix_audio(
                            str(root / filename), directory, sequence="1",
                            fixed_threshold=0.001, use_speech_removal=speech_removal,
                            save_plots=False, **custom,
                        )
                    self.assertEqual(len(rows), 1)
                    for folder, field in [(clean_dir, "filename_clean"), (raw_dir, "filename_raw")]:
                        clip = root / folder / rows[0][field]
                        self.assertTrue(clip.is_file())
                        self.assertEqual(sf.info(clip).frames, 6615)

    def run_cli(self, root, names, *options):
        inputs = root / "inputs"
        inputs.mkdir()
        (root / "metadata").mkdir()
        for name in names:
            (inputs / name).touch()

        def process(path, output_base_dir, **kwargs):
            return [{"source_audio": Path(path).name, "label": "1"}]

        with patch.object(mix, "__file__", str(root / "scripts/process_keystrokes_mix.py")), \
                patch.object(mix, "process_mix_audio", side_effect=process) as processor, \
                patch.object(sys, "argv", ["process_keystrokes_mix.py", str(inputs), *options]):
            mix.main()
        return processor.call_args_list

    def read_sources(self, root, manifest):
        with (root / "metadata" / manifest).open() as stream:
            return [row["source_audio"] for row in csv.DictReader(stream)]

    def test_cli_keeps_normal_and_noise_manifests_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_cli(root, ["typing.wav", "typing_noise.wav"])
            self.assertEqual(self.read_sources(root, "dataset_manifest_mix.csv"), ["typing.wav"])
            self.assertEqual(self.read_sources(root, "dataset_manifest_noise_mix.csv"), ["typing_noise.wav"])

    def test_cli_without_speech_removal_writes_noise_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_cli(root, ["typing.wav"], "--no-speech-removal")
            self.assertEqual(self.read_sources(root, "dataset_manifest_noise_mix.csv"), ["typing.wav"])
            self.assertFalse((root / "metadata/dataset_manifest_mix.csv").exists())

    def test_overwrite_resets_each_output_group_once(self):
        with tempfile.TemporaryDirectory() as directory:
            calls = self.run_cli(
                Path(directory), ["a_noise.wav", "b_typing.wav", "c_noise.wav"], "--overwrite",
            )
            self.assertEqual([call.kwargs["overwrite_mode"] for call in calls], [True, True, False])


if __name__ == "__main__":
    unittest.main()
