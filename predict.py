import argparse
import json
import math
from pathlib import Path
import sys

_TORCH_IMPORT_ERROR = (
    "PyTorch could not be imported from the active interpreter. "
    f"Current interpreter: {sys.executable}. "
    "This usually means VS Code or the terminal is using the system Python instead of "
    "the project .venv, or the installed torch/torchaudio wheels do not match your "
    "CPU/CUDA setup. Activate .\\.venv and reinstall either requirements-torch-cpu.txt "
    "or requirements-torch-gpu.txt, then rerun with .\\.venv\\Scripts\\python.exe."
)

try:
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
except (ImportError, OSError, RuntimeError) as exc:
    raise RuntimeError(_TORCH_IMPORT_ERROR) from exc

from train import (
    DeepfakeClassifier,
    SEGMENT_LENGTH,
    SEGMENT_SECONDS,
    SAMPLE_RATE,
    extract_embeddings,
    fit_to_segment,
    load_waveform,
)


def load_full_waveform(path: Path) -> torch.Tensor:
    return load_waveform(path, fixed_length=False)


def iter_segments(waveform: torch.Tensor, hop_seconds: float):
    hop_length = int(hop_seconds * SAMPLE_RATE)
    if hop_length < 1:
        raise ValueError("The hop must cover at least one audio sample.")
    start = 0

    while start < waveform.numel():
        segment = fit_to_segment(waveform[start : start + SEGMENT_LENGTH])
        yield start / SAMPLE_RATE, segment

        if start + SEGMENT_LENGTH >= waveform.numel():
            break
        start += hop_length


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run segment-level German audio deepfake detection on one WAV file."
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_classifier.pt"))
    parser.add_argument("--hop-seconds", type=float, default=SEGMENT_SECONDS)
    parser.add_argument("--running-window", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.hop_seconds) or args.hop_seconds < 1 / SAMPLE_RATE:
        parser.error("--hop-seconds must cover at least one audio sample")
    if args.running_window < 1:
        parser.error("--running-window must be positive")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    return args


@torch.no_grad()
def main():
    args = parse_args()
    waveform = load_full_waveform(args.audio)
    if not waveform.numel():
        raise ValueError(f"Empty audio file: {args.audio}")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_name = checkpoint["model_name"]

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    ssl_model = Wav2Vec2Model.from_pretrained(model_name).to(device)
    ssl_model.eval()

    classifier = DeepfakeClassifier(input_dim=checkpoint["input_dim"]).to(device)
    classifier.load_state_dict(checkpoint["state_dict"])
    classifier.eval()

    recent_probs = []
    results = []

    for start_seconds, segment in iter_segments(waveform, args.hop_seconds):
        embeddings = extract_embeddings(segment.unsqueeze(0).to(device), feature_extractor, ssl_model, device)
        probability = torch.sigmoid(classifier(embeddings)).item()

        recent_probs.append(probability)
        recent_probs = recent_probs[-args.running_window :]
        running_score = sum(recent_probs) / len(recent_probs)

        results.append(
            {
                "start_seconds": start_seconds,
                "fake_probability": probability,
                "running_score": running_score,
                "flagged": running_score >= args.threshold,
            }
        )

    payload = {
        "audio": str(args.audio),
        "checkpoint": str(args.checkpoint),
        "segment_seconds": SEGMENT_SECONDS,
        "hop_seconds": args.hop_seconds,
        "running_window": args.running_window,
        "threshold": args.threshold,
        "segments": results,
        "final_running_score": results[-1]["running_score"] if results else None,
        "flagged": any(item["flagged"] for item in results),
    }

    print(json.dumps(payload, indent=2))
    if args.output:
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
