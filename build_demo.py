import argparse
import csv
import random
import shutil
from pathlib import Path

import soundfile as sf
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from train import (
    LABEL_NAMES,
    SAMPLE_RATE,
    DeepfakeClassifier,
    extract_embeddings,
    load_waveform,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a small, local listening-game dataset from an existing data/ directory."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_classifier.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("demo_data"))
    parser.add_argument("--predictions-dir", type=Path, default=Path("demo_predictions"))
    parser.add_argument("--samples-per-class", type=int, default=8)
    parser.add_argument("--noise-snr-db", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def selected_sources(data_dir: Path, samples_per_class: int, seed: int) -> dict[int, list[Path]]:
    if samples_per_class < 1:
        raise ValueError("Choose at least one sample per class.")
    selected = {}
    for label, label_name in LABEL_NAMES.items():
        paths = sorted((data_dir / label_name).glob("*.wav"))
        if len(paths) < samples_per_class:
            raise RuntimeError(
                f"Need at least {samples_per_class} WAV files in {data_dir / label_name}."
            )
        rng = random.Random(seed + label)
        selected[label] = rng.sample(paths, samples_per_class)
    return selected


def add_noise(waveform: torch.Tensor, snr_db: float, generator: torch.Generator) -> torch.Tensor:
    noise = torch.randn(waveform.shape, generator=generator, dtype=waveform.dtype)
    signal_power = waveform.pow(2).mean().clamp(min=1e-12)
    noise_power = noise.pow(2).mean().clamp(min=1e-12)
    scale = torch.sqrt(signal_power / (noise_power * (10 ** (snr_db / 10))))
    return (waveform + scale * noise).clamp(-1.0, 1.0)


def write_wav(path: Path, waveform: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), waveform.detach().cpu().numpy(), SAMPLE_RATE)


def create_conditions(args) -> None:
    sources = selected_sources(args.data_dir, args.samples_per_class, args.seed)
    args.predictions_dir.mkdir(parents=True, exist_ok=True)
    for condition in ("clean", "noise"):
        directory = args.output_dir / f"test_{condition}"
        if args.data_dir.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Demo output would overwrite the source data in {directory}.")
    for condition in ("clean", "noise"):
        # An interrupted rebuild must never serve predictions for the old audio.
        (args.predictions_dir / f"predictions_{condition}.csv").unlink(missing_ok=True)
        reset_dir(args.output_dir / f"test_{condition}")
    generator = torch.Generator().manual_seed(args.seed)

    for label, label_name in LABEL_NAMES.items():
        for index, source in enumerate(sources[label], start=1):
            filename = f"{index:03d}_{source.name}"
            waveform = load_waveform(source, fixed_length=True)
            write_wav(args.output_dir / "test_clean" / label_name / filename, waveform)
            write_wav(
                args.output_dir / "test_noise" / label_name / filename,
                add_noise(waveform, args.noise_snr_db, generator),
            )


def condition_files(condition_dir: Path) -> list[tuple[Path, int]]:
    files = []
    for label, label_name in LABEL_NAMES.items():
        files.extend((path, label) for path in sorted((condition_dir / label_name).glob("*.wav")))
    return files


@torch.no_grad()
def predict_condition(
    condition_dir: Path,
    csv_path: Path,
    classifier: DeepfakeClassifier,
    feature_extractor: Wav2Vec2FeatureExtractor,
    ssl_model: Wav2Vec2Model,
    device: str,
) -> None:
    rows = []
    files = condition_files(condition_dir)
    for start in range(0, len(files), 8):
        batch = files[start : start + 8]
        waveforms = torch.stack([load_waveform(path, fixed_length=True) for path, _ in batch]).to(device)
        embeddings = extract_embeddings(waveforms, feature_extractor, ssl_model, device)
        probabilities = torch.sigmoid(classifier(embeddings)).detach().cpu().tolist()
        for (path, label), probability in zip(batch, probabilities):
            prediction = int(probability >= 0.5)
            rows.append(
                {
                    "filename": path.name,
                    "label": label,
                    "label_name": LABEL_NAMES[label],
                    "fake_probability": f"{probability:.8f}",
                    "prediction": prediction,
                    "prediction_name": LABEL_NAMES[prediction],
                }
            )

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_detector(checkpoint_path: Path, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_name = checkpoint["model_name"]
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    ssl_model = Wav2Vec2Model.from_pretrained(model_name).to(device)
    ssl_model.eval()
    classifier = DeepfakeClassifier(input_dim=checkpoint["input_dim"]).to(device)
    classifier.load_state_dict(checkpoint["state_dict"])
    classifier.eval()
    return checkpoint, classifier, feature_extractor, ssl_model


def main():
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    create_conditions(args)
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    print(f"Scoring local demo samples on {device}...")
    _, classifier, feature_extractor, ssl_model = load_detector(args.checkpoint, device)
    predict_condition(
        args.output_dir / "test_clean",
        args.predictions_dir / "predictions_clean.csv",
        classifier,
        feature_extractor,
        ssl_model,
        device,
    )
    predict_condition(
        args.output_dir / "test_noise",
        args.predictions_dir / "predictions_noise.csv",
        classifier,
        feature_extractor,
        ssl_model,
        device,
    )
    print(f"Demo data ready in: {args.output_dir}")
    print(f"Demo predictions ready in: {args.predictions_dir}")


if __name__ == "__main__":
    main()
