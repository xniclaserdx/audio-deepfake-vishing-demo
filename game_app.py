import argparse
import csv
import os
import random
import secrets
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file, url_for


DEFAULT_DATA_ROOT = Path(os.environ.get("DEEPFAKE_GAME_DATA", "demo_data"))
DEFAULT_PREDICTIONS_DIR = Path(
    os.environ.get("DEEPFAKE_GAME_PREDICTIONS", "demo_predictions")
)

LABEL_NAMES = {0: "real", 1: "fake"}
LABEL_IDS = {value: key for key, value in LABEL_NAMES.items()}

CONDITIONS = {
    "clean": {
        "title": "Clean",
        "folder": "test_clean",
        "predictions": "predictions_clean.csv",
        "description": "Sauberes Testaudio",
    },
    "noise": {
        "title": "Noise",
        "folder": "test_noise",
        "predictions": "predictions_noise.csv",
        "description": "Testaudio mit Rauschen",
    },
    "noise_denoised": {
        "title": "Noise + Denoiser",
        "folder": "test_noise_denoised",
        "predictions": "predictions_noise_denoised.csv",
        "description": "Rauschen nach Denoising",
    },
    "clean_denoised": {
        "title": "Clean + Denoiser",
        "folder": "test_clean_denoised",
        "predictions": "predictions_clean_denoised.csv",
        "description": "Sauberes Audio nach Denoising",
    },
}


def create_app(
    data_root: Path = DEFAULT_DATA_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
) -> Flask:
    app = Flask(__name__)
    registry = load_registry(data_root, predictions_dir)

    @app.get("/")
    def index():
        available_conditions = []
        if registry["samples"]:
            available_conditions.append({"id": "mixed", "title": "Gemischt", "description": "Zufälliger Modus"})
            available_conditions.extend(
                {
                    "id": condition,
                    "title": config["title"],
                    "description": config["description"],
                }
                for condition, config in CONDITIONS.items()
                if condition in registry["by_condition"]
            )

        return render_template(
            "game.html",
            conditions=available_conditions,
            has_samples=bool(registry["samples"]),
            sample_count=len(registry["samples"]),
        )

    @app.get("/api/round")
    def next_round():
        if not registry["samples"]:
            abort(503, description="No demo samples are configured.")

        requested_condition = request.args.get("condition", "mixed")
        if requested_condition == "mixed":
            condition = random.choice(list(registry["by_condition"]))
        elif requested_condition in registry["by_condition"]:
            condition = requested_condition
        else:
            abort(400, description=f"Unknown condition: {requested_condition}")

        sample = random.choice(registry["by_condition"][condition])
        return jsonify(
            {
                "id": sample["id"],
                "condition": condition,
                "condition_title": CONDITIONS[condition]["title"],
                "condition_description": CONDITIONS[condition]["description"],
                "audio_url": url_for("audio", sample_id=sample["id"]),
            }
        )

    @app.post("/api/reveal")
    def reveal():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            abort(400, description="Expected a JSON object.")
        sample_id = payload.get("sample_id")
        user_guess = payload.get("guess")

        if not isinstance(sample_id, str) or not sample_id:
            abort(400, description="Expected a sample ID.")
        if not isinstance(user_guess, str) or user_guess not in LABEL_IDS:
            abort(400, description="Guess must be either 'real' or 'fake'.")

        sample = registry["by_id"].get(sample_id)
        if sample is None:
            abort(404, description="Sample not found.")

        user_label = LABEL_IDS[user_guess]
        user_correct = user_label == sample["label"]
        ai_correct = sample["prediction"] == sample["label"]
        fake_probability = sample["fake_probability"]

        if user_correct and ai_correct:
            verdict = "Ihr lagt beide richtig."
        elif user_correct and not ai_correct:
            verdict = "Du warst besser als die KI."
        elif not user_correct and ai_correct:
            verdict = "Die KI lag richtig, du diesmal nicht."
        else:
            verdict = "Ihr lagt beide daneben."

        return jsonify(
            {
                "actual_label": LABEL_NAMES[sample["label"]],
                "ai_prediction": LABEL_NAMES[sample["prediction"]],
                "fake_probability": fake_probability,
                "fake_probability_percent": round(fake_probability * 100, 1),
                "user_correct": user_correct,
                "ai_correct": ai_correct,
                "verdict": verdict,
                "condition_title": CONDITIONS[sample["condition"]]["title"],
            }
        )

    @app.get("/audio/<sample_id>")
    def audio(sample_id: str):
        sample = registry["by_id"].get(sample_id)
        if sample is None:
            abort(404)
        return send_file(
            sample["path"], mimetype="audio/wav", download_name="sample.wav",
            conditional=True, etag=sample_id, max_age=60,
        )

    return app


def load_registry(data_root: Path, predictions_dir: Path) -> dict:
    samples = []
    by_condition = {}

    for condition, config in CONDITIONS.items():
        condition_dir = data_root / config["folder"]
        predictions_path = predictions_dir / config["predictions"]
        if not condition_dir.exists() or not predictions_path.exists():
            continue

        files = list_condition_wavs(condition_dir)
        predictions = read_predictions(predictions_path)
        if len(files) != len(predictions):
            raise RuntimeError(
                f"Condition {condition} has {len(files)} WAVs but {len(predictions)} prediction rows."
            )

        if not files:
            continue

        condition_samples = []
        for line, ((path, label), row) in enumerate(zip(files, predictions), start=2):
            location = f"{predictions_path}:{line}"
            if "filename" in row and row["filename"] != path.name:
                raise RuntimeError(f"{location}: expected filename {path.name}.")
            try:
                predicted_label = int(row["prediction"])
                prediction_label = int(row["label"])
                probability = float(row["fake_probability"])
            except (KeyError, TypeError, ValueError) as error:
                raise RuntimeError(f"{location}: invalid prediction row ({error}).") from error
            if predicted_label not in LABEL_NAMES or not 0 <= probability <= 1:
                raise RuntimeError(f"{location}: expected binary prediction and probability in [0, 1].")
            if prediction_label != label:
                raise RuntimeError(
                    f"Label mismatch for {path.name}: file label {label}, prediction label {prediction_label}."
                )

            sample = {
                "id": secrets.token_urlsafe(16),
                "condition": condition,
                "path": path.resolve(),
                "label": label,
                "fake_probability": probability,
                "prediction": predicted_label,
            }
            samples.append(sample)
            condition_samples.append(sample)

        by_condition[condition] = condition_samples

    return {
        "samples": samples,
        "by_condition": by_condition,
        "by_id": {sample["id"]: sample for sample in samples},
    }


def list_condition_wavs(condition_dir: Path) -> list[tuple[Path, int]]:
    files = []
    for label, label_name in LABEL_NAMES.items():
        files.extend((path, label) for path in sorted((condition_dir / label_name).glob("*.wav")))
    return files


def read_predictions(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Start the real/fake audio game. Provide local audio folders and matching prediction CSVs."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Root folder containing test_clean/, test_noise/, and optional denoised WAV folders.",
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=DEFAULT_PREDICTIONS_DIR,
        help="Folder containing predictions_clean.csv, predictions_noise.csv, and related CSV files.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    demo_app = create_app(args.data_root, args.predictions_dir)
    demo_app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
