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

    def test_partial_batch_has_proportional_weight(self):
        import torch
        from train import evaluate

        logits = torch.tensor([2.0, -2.0, 3.0])
        labels = torch.tensor([1.0, 0.0, 0.0])
        batches = [(logits[:2], labels[:2]), (logits[2:], labels[2:])]
        loss = torch.nn.BCEWithLogitsLoss()
        with (
            patch("train.extract_embeddings", side_effect=[logits[:2], logits[2:]]),
            patch("train.time.perf_counter", side_effect=[0, 4, 5, 6]),
        ):
            metrics, _, _ = evaluate(torch.nn.Identity(), None, None, batches, loss, "cpu")
        self.assertAlmostEqual(metrics["loss"], loss(logits, labels).item(), places=6)
        self.assertAlmostEqual(metrics["avg_inference_time_seconds"], 5 / 3)

    def test_invalid_prediction_settings(self):
        from predict import parse_args

        for flag, value in [("--running-window", "0"), ("--hop-seconds", "-1"), ("--threshold", "nan")]:
            with (
                self.subTest(flag=flag),
                patch("sys.argv", ["predict.py", "sample.wav", flag, value]),
                patch("sys.stderr", new_callable=StringIO) as stderr,
                self.assertRaises(SystemExit),
            ):
                parse_args()
            self.assertIn(flag, stderr.getvalue())
