import tempfile
import unittest
import wave
from pathlib import Path

from game_app import create_app


class GameTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.wav = self.root / "test_clean/real/real_speaker.wav"
        self.wav.parent.mkdir(parents=True)
        with wave.open(str(self.wav), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            audio.writeframes(bytes(320))
        self.csv = self.root / "predictions_clean.csv"
        self.csv.write_text("label,prediction,fake_probability\n0,1,0.875\n")

    def client(self):
        app = create_app(self.root, self.root)
        app.testing = True
        return app.test_client()

    def test_blind_round_with_legacy_csv(self):
        client = self.client()
        sample = client.get("/api/round").get_json()
        self.assertNotIn("label", sample)
        self.assertNotEqual(sample["id"], "clean-0001")
        with client.get(sample["audio_url"], headers={"Range": "bytes=0-3"}) as response:
            self.assertEqual(response.status_code, 206)
            self.assertEqual(response.data, b"RIFF")
            self.assertIn("filename=sample.wav", response.headers["Content-Disposition"])
        result = client.post("/api/reveal", json={"guess": "real", "sample_id": sample["id"]}).get_json()
        self.assertTrue(result["user_correct"])
        self.assertFalse(result["ai_correct"])
        self.assertEqual(result["fake_probability_percent"], 87.5)

    def test_invalid_requests(self):
        client = self.client()
        for body in ([], {}, {"sample_id": [], "guess": "real"}, {"sample_id": "x", "guess": {}}):
            with self.subTest(body=body):
                self.assertEqual(client.post("/api/reveal", json=body).status_code, 400)
        self.assertEqual(client.post("/api/reveal", json={"sample_id": "x", "guess": "fake"}).status_code, 404)
        self.assertEqual(client.get("/api/round?condition=missing").status_code, 400)
