import tempfile
import unittest
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import prepare_data


class StagingTests(unittest.TestCase):
    def test_staging_refuses_to_delete_source_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sample = root / "real" / "original.wav"
            sample.parent.mkdir()
            sample.touch()
            args = [
                "prepare_data.py", "--real-root", str(sample.parent),
                "--fake-root", str(root / "fake"), "--output", str(root),
            ]
            with patch("sys.argv", args), self.assertRaisesRegex(ValueError, "separate"):
                prepare_data.main()
            self.assertTrue(sample.exists())


@unittest.skipUnless(find_spec("torchaudio"), "Run setup.ps1 for the audio pipeline tests.")
class PipelineTests(unittest.TestCase):
    def test_missing_inputs_preserve_previous_demo(self):
        from build_demo import create_conditions

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old_clip = root / "demo" / "test_clean" / "real" / "clip.wav"
            old_clip.parent.mkdir(parents=True)
            old_clip.touch()
            args = SimpleNamespace(
                data_dir=root / "missing", samples_per_class=1, seed=42,
                output_dir=root / "demo", predictions_dir=root / "scores",
            )
            with self.assertRaisesRegex(RuntimeError, "Need at least"):
                create_conditions(args)
            self.assertTrue(old_clip.exists())
