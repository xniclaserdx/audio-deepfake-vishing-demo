import argparse
import csv
import json
import random
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_TORCH_IMPORT_ERROR = (
    "PyTorch could not be imported from the active interpreter. "
    f"Current interpreter: {sys.executable}. "
    "This usually means VS Code or the terminal is using the system Python instead of "
    "the project .venv, or the installed torch/torchaudio wheels do not match your "
    "CPU/CUDA setup. Activate .\\.venv and reinstall either requirements-torch-cpu.txt "
    "or requirements-torch-gpu.txt, then rerun with .\\.venv\\Scripts\\python.exe."
)

try:
    import soundfile as sf
    import torch
    import torch.nn as nn
    import torchaudio
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_curve,
        roc_auc_score,
    )
    from torch.utils.data import DataLoader, Dataset, Subset
    from tqdm import tqdm
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
except (ImportError, OSError, RuntimeError) as exc:
    raise RuntimeError(_TORCH_IMPORT_ERROR) from exc


SEED = 42
SAMPLE_RATE = 16_000
SEGMENT_SECONDS = 3
SEGMENT_LENGTH = SAMPLE_RATE * SEGMENT_SECONDS
BATCH_SIZE = 8
EPOCHS = 10
LR = 1e-4

MODEL_NAME = "facebook/wav2vec2-base"
DATA_DIR = Path("data")
LABEL_NAMES = {0: "real", 1: "fake"}


class VariantUnavailable(RuntimeError):
    pass


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fit_to_segment(waveform: torch.Tensor) -> torch.Tensor:
    if waveform.numel() < SEGMENT_LENGTH:
        padding = SEGMENT_LENGTH - waveform.numel()
        return torch.nn.functional.pad(waveform, (0, padding))
    return waveform[:SEGMENT_LENGTH]


def mono_resample(waveform: torch.Tensor, sr: int) -> torch.Tensor:
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=SAMPLE_RATE)
        waveform = resampler(waveform)

    return waveform.squeeze(0)


def load_waveform(path: Path, fixed_length: bool = True) -> torch.Tensor:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio.T)
    waveform = mono_resample(waveform, sr)
    if fixed_length:
        waveform = fit_to_segment(waveform)
    return waveform


class AudioDeepfakeDataset(Dataset):
    def __init__(self, data_dir: Path, balance: bool = True, seed: int = SEED):
        self.samples = []
        rng = random.Random(seed)

        real_paths = sorted((data_dir / "real").glob("*.wav"))
        fake_paths = sorted((data_dir / "fake").glob("*.wav"))

        if not real_paths or not fake_paths:
            raise RuntimeError(
                "Expected WAV files in data/real/*.wav and data/fake/*.wav. "
                "For the default research setup, place German bona fide speech in real/ "
                "and German synthetic speech from MLAAD or equivalent sources in fake/."
            )

        if balance:
            class_size = min(len(real_paths), len(fake_paths))
            real_paths = rng.sample(real_paths, class_size)
            fake_paths = rng.sample(fake_paths, class_size)

        self.samples = [(path, 0) for path in real_paths] + [(path, 1) for path in fake_paths]
        rng.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    @property
    def labels(self) -> list[int]:
        return [label for _, label in self.samples]

    def label_counts(self) -> Counter:
        return Counter(self.labels)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        waveform = load_waveform(path, fixed_length=True)
        return waveform, torch.tensor(label, dtype=torch.float32)


class DeepfakeClassifier(nn.Module):
    def __init__(self, input_dim: int = 768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def collate_fn(batch):
    waveforms, labels = zip(*batch)
    return torch.stack(waveforms), torch.stack(labels)


def stratified_split(dataset: AudioDeepfakeDataset, seed: int):
    rng = random.Random(seed)
    by_label = {0: [], 1: []}

    for idx, label in enumerate(dataset.labels):
        by_label[label].append(idx)

    if min(len(indices) for indices in by_label.values()) < 3:
        raise RuntimeError(
            "Need at least three WAV files per class to create train/val/test splits."
        )

    train_indices = []
    val_indices = []
    test_indices = []

    for indices in by_label.values():
        rng.shuffle(indices)
        count = len(indices)
        train_count = max(1, int(0.7 * count))
        val_count = max(1, int(0.15 * count))
        test_count = count - train_count - val_count

        if test_count < 1:
            train_count -= 1
            test_count = 1

        train_indices.extend(indices[:train_count])
        val_indices.extend(indices[train_count : train_count + val_count])
        test_indices.extend(indices[train_count + val_count : train_count + val_count + test_count])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    return Subset(dataset, train_indices), Subset(dataset, val_indices), Subset(dataset, test_indices)


def add_background_noise(waveforms: torch.Tensor, snr_db: float) -> torch.Tensor:
    noise = torch.randn_like(waveforms)
    signal_power = waveforms.pow(2).mean(dim=1, keepdim=True).clamp(min=1e-12)
    noise_power = noise.pow(2).mean(dim=1, keepdim=True).clamp(min=1e-12)
    scale = torch.sqrt(signal_power / (noise_power * (10 ** (snr_db / 10))))
    return (waveforms + scale * noise).clamp(-1.0, 1.0)


def mp3_compress_one(waveform: torch.Tensor, bit_rate: int) -> torch.Tensor:
    # A seekable output lets FFmpeg record the encoder delay and padding.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "segment.mp3"
        try:
            subprocess.run(
                [
                    "ffmpeg", "-loglevel", "error", "-f", "f32le", "-ar", str(SAMPLE_RATE),
                    "-ac", "1", "-i", "pipe:0", "-codec:a", "libmp3lame", "-b:a", str(bit_rate),
                    str(path),
                ],
                input=waveform.detach().cpu().numpy().astype("<f4", copy=False).tobytes(),
                capture_output=True,
                check=True,
            )
        except FileNotFoundError as exc:
            raise VariantUnavailable("MP3 evaluation requires FFmpeg on PATH.") from exc
        except subprocess.CalledProcessError as exc:
            raise VariantUnavailable(f"MP3 encoding failed: {exc.stderr.decode(errors='replace').strip()}") from exc
        try:
            return load_waveform(path)
        except sf.LibsndfileError as exc:
            raise VariantUnavailable(f"Could not decode the MP3 segment: {exc}") from exc


def apply_test_variant(
    waveforms: torch.Tensor,
    variant: str,
    noise_snr_db: float,
    mp3_bitrate: int,
) -> torch.Tensor:
    if variant == "clean":
        return waveforms
    if variant == "noise":
        return add_background_noise(waveforms, noise_snr_db)
    if variant == "mp3":
        return torch.stack([mp3_compress_one(waveform, mp3_bitrate) for waveform in waveforms])
    raise ValueError(f"Unknown test variant: {variant}")


@torch.no_grad()
def extract_embeddings(waveforms, feature_extractor, ssl_model, device):
    inputs = feature_extractor(
        waveforms.detach().cpu().numpy(),
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
        return_attention_mask=True,
    )

    input_values = inputs.input_values.to(device)
    attention_mask = inputs.attention_mask.to(device) if "attention_mask" in inputs else None

    outputs = ssl_model(input_values=input_values, attention_mask=attention_mask)
    hidden_states = outputs.last_hidden_state

    if attention_mask is None:
        return hidden_states.mean(dim=1)

    mask = ssl_model._get_feature_vector_attention_mask(
        hidden_states.shape[1],
        attention_mask,
    ).unsqueeze(-1)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)
    return summed / counts


def train_one_epoch(classifier, ssl_model, feature_extractor, loader, optimizer, criterion, device):
    classifier.train()
    total_loss = 0.0

    for waveforms, labels in tqdm(loader, desc="Training"):
        waveforms = waveforms.to(device)
        labels = labels.to(device)

        embeddings = extract_embeddings(waveforms, feature_extractor, ssl_model, device)
        logits = classifier(embeddings)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.numel()

    return total_loss / len(loader.dataset)


def safe_roc_auc(labels, probs):
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, probs))


def safe_average_precision(labels, probs):
    if len(np.unique(labels)) < 2:
        return None
    return float(average_precision_score(labels, probs))


@torch.no_grad()
def evaluate(
    classifier,
    ssl_model,
    feature_extractor,
    loader,
    criterion,
    device,
    variant: str = "clean",
    noise_snr_db: float = 10.0,
    mp3_bitrate: int = 64_000,
):
    classifier.eval()

    all_labels = []
    all_probs = []
    total_loss = 0.0
    inference_seconds = 0.0
    on_cuda = torch.device(device).type == "cuda"

    for waveforms, labels in tqdm(loader, desc=f"Evaluating ({variant})"):
        waveforms = apply_test_variant(waveforms, variant, noise_snr_db, mp3_bitrate)
        waveforms = waveforms.to(device)
        labels = labels.to(device)

        if on_cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        embeddings = extract_embeddings(waveforms, feature_extractor, ssl_model, device)
        logits = classifier(embeddings)
        probs = torch.sigmoid(logits)
        if on_cuda:
            torch.cuda.synchronize(device)
        inference_seconds += time.perf_counter() - start

        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.numel()

        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = (all_probs >= 0.5).astype(int)

    metrics = {
        "loss": total_loss / len(all_labels),
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
        "roc_auc": safe_roc_auc(all_labels, all_probs),
        "average_precision": safe_average_precision(all_labels, all_probs),
        "avg_inference_time_seconds": inference_seconds / len(all_labels),
    }

    report = classification_report(
        all_labels,
        all_preds,
        labels=[0, 1],
        target_names=[LABEL_NAMES[0], LABEL_NAMES[1]],
        zero_division=0,
    )
    details = {
        "labels": all_labels,
        "probs": all_probs,
        "preds": all_preds,
    }
    return metrics, report, details


def serializable_metrics(metrics: dict) -> dict:
    return {
        key: None if value is None else float(value)
        for key, value in metrics.items()
    }


def print_metrics(metrics: dict) -> None:
    for key, value in metrics.items():
        if value is None:
            print(f"{key}: n/a")
        else:
            print(f"{key}: {value:.4f}")


def class_counts_from_subset(subset: Subset) -> Counter:
    dataset = subset.dataset
    indices = subset.indices
    return Counter(dataset.samples[index][1] for index in indices)


def plot_dataset_summary(split_counts: dict[str, Counter], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = list(split_counts)
    real_counts = [split_counts[split][0] for split in splits]
    fake_counts = [split_counts[split][1] for split in splits]
    x = np.arange(len(splits))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width / 2, real_counts, width, label="real", color="#2d6cdf")
    ax.bar(x + width / 2, fake_counts, width, label="fake", color="#d1495b")
    ax.set_title("Dataset split class balance")
    ax.set_ylabel("Samples")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "dataset_split_balance.png", dpi=180)
    plt.close(fig)


def plot_training_history(history: list[dict], output_dir: Path) -> None:
    if not history:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label="train loss")
    axes[0].plot(epochs, [row["val_loss"] for row in history], marker="o", label="val loss")
    axes[0].set_title("Loss over epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    for metric, color in [
        ("val_accuracy", "#2d6cdf"),
        ("val_precision", "#4f8a10"),
        ("val_recall", "#d1495b"),
        ("val_f1", "#7b2cbf"),
        ("val_roc_auc", "#f18701"),
    ]:
        values = [np.nan if row[metric] is None else row[metric] for row in history]
        axes[1].plot(epochs, values, marker="o", label=metric.replace("val_", ""), color=color)

    axes[1].set_title("Validation metrics over epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "training_history.png", dpi=180)
    plt.close(fig)


def plot_confusion(details: dict, output_dir: Path, variant: str) -> None:
    matrix = confusion_matrix(details["labels"], details["preds"], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title(f"Confusion matrix ({variant})")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels([LABEL_NAMES[0], LABEL_NAMES[1]])
    ax.set_yticklabels([LABEL_NAMES[0], LABEL_NAMES[1]])

    threshold = matrix.max() / 2 if matrix.max() else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            color = "white" if matrix[row, col] > threshold else "black"
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color=color)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / f"confusion_matrix_{variant}.png", dpi=180)
    plt.close(fig)


def plot_curves(details: dict, output_dir: Path, variant: str) -> None:
    labels = details["labels"]
    probs = details["probs"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    if len(np.unique(labels)) >= 2:
        fpr, tpr, _ = roc_curve(labels, probs)
        roc_value = roc_auc_score(labels, probs)
        axes[0].plot(fpr, tpr, color="#2d6cdf", label=f"ROC-AUC = {roc_value:.3f}")
        axes[0].plot([0, 1], [0, 1], linestyle="--", color="#777777", label="chance")
        precision, recall, _ = precision_recall_curve(labels, probs)
        ap_value = average_precision_score(labels, probs)
        axes[1].plot(recall, precision, color="#d1495b", label=f"AP = {ap_value:.3f}")
    else:
        axes[0].text(0.5, 0.5, "ROC unavailable: one class only", ha="center", va="center")
        axes[1].text(0.5, 0.5, "PR unavailable: one class only", ha="center", va="center")

    axes[0].set_title(f"ROC curve ({variant})")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].set_title(f"Precision-recall curve ({variant})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / f"roc_pr_curves_{variant}.png", dpi=180)
    plt.close(fig)


def plot_score_distribution(details: dict, output_dir: Path, variant: str) -> None:
    labels = details["labels"]
    probs = details["probs"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(probs[labels == 0], bins=30, alpha=0.7, label="real", color="#2d6cdf")
    ax.hist(probs[labels == 1], bins=30, alpha=0.7, label="fake", color="#d1495b")
    ax.axvline(0.5, color="#222222", linestyle="--", linewidth=1.5, label="threshold")
    ax.set_title(f"Predicted fake probability distribution ({variant})")
    ax.set_xlabel("Predicted fake probability")
    ax.set_ylabel("Samples")
    ax.set_xlim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"score_distribution_{variant}.png", dpi=180)
    plt.close(fig)


def plot_robustness_summary(all_results: dict, output_dir: Path) -> None:
    rows = [
        (variant, metrics)
        for variant, metrics in all_results.items()
        if isinstance(metrics, dict) and "skipped" not in metrics
    ]
    if not rows:
        return

    variants = [variant for variant, _ in rows]
    metrics_to_plot = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    x = np.arange(len(variants))
    width = 0.12

    fig, ax = plt.subplots(figsize=(11, 5))
    for offset, metric in enumerate(metrics_to_plot):
        values = [metrics.get(metric) if metrics.get(metric) is not None else 0 for _, metrics in rows]
        ax.bar(x + (offset - 2.5) * width, values, width, label=metric)

    ax.set_title("Robustness metrics by test condition")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(variants)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(output_dir / "robustness_metrics.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    values = [metrics["avg_inference_time_seconds"] * 1000 for _, metrics in rows]
    ax.bar(variants, values, color="#4f8a10")
    ax.set_title("Average inference latency by test condition")
    ax.set_ylabel("Milliseconds per segment")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "inference_latency.png", dpi=180)
    plt.close(fig)


def save_predictions_csv(details: dict, output_dir: Path, variant: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"predictions_{variant}.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "label_name", "fake_probability", "prediction", "prediction_name"])
        for label, probability, prediction in zip(
            details["labels"],
            details["probs"],
            details["preds"],
        ):
            writer.writerow(
                [
                    int(label),
                    LABEL_NAMES[int(label)],
                    float(probability),
                    int(prediction),
                    LABEL_NAMES[int(prediction)],
                ]
            )


def save_variant_visualizations(details: dict, output_dir: Path, variant: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion(details, output_dir, variant)
    plot_curves(details, output_dir, variant)
    plot_score_distribution(details, output_dir, variant)
    save_predictions_csv(details, output_dir, variant)


def save_checkpoint(path: Path, classifier, ssl_model, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": classifier.state_dict(),
        "input_dim": ssl_model.config.hidden_size,
        "model_name": args.model_name,
        "sample_rate": SAMPLE_RATE,
        "segment_seconds": SEGMENT_SECONDS,
        "labels": LABEL_NAMES,
        "description": "German audio deepfake detection using SSL speech representations.",
    }
    torch.save(checkpoint, path)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train a German audio deepfake detector with "
            "balanced real/fake speech, 3 second 16 kHz segments, frozen SSL embeddings, "
            "and clean plus distorted test evaluation."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/best_classifier.pt"))
    parser.add_argument("--metrics-output", type=Path, default=Path("results/test_metrics.json"))
    parser.add_argument("--visuals-dir", type=Path, default=Path("results/visualizations"))
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--no-balance", dest="balance", action="store_false")
    parser.add_argument(
        "--robustness-variants",
        nargs="+",
        default=["clean", "noise", "mp3"],
        choices=["clean", "noise", "mp3"],
    )
    parser.add_argument("--noise-snr-db", type=float, default=10.0)
    parser.add_argument("--mp3-bitrate", type=int, default=64_000)
    parser.set_defaults(balance=True)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    dataset = AudioDeepfakeDataset(args.data_dir, balance=args.balance, seed=args.seed)
    counts = dataset.label_counts()
    print(
        "Dataset: "
        f"{counts[0]} real / {counts[1]} fake "
        f"({'balanced' if args.balance else 'unbalanced'})"
    )

    train_ds, val_ds, test_ds = stratified_split(dataset, args.seed)
    print(f"Splits: {len(train_ds)} train / {len(val_ds)} val / {len(test_ds)} test")

    if not args.no_plots:
        split_counts = {
            "train": class_counts_from_subset(train_ds),
            "val": class_counts_from_subset(val_ds),
            "test": class_counts_from_subset(test_ds),
        }
        plot_dataset_summary(split_counts, args.visuals_dir)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.model_name)
    ssl_model = Wav2Vec2Model.from_pretrained(args.model_name).to(device)
    ssl_model.eval()

    for param in ssl_model.parameters():
        param.requires_grad = False

    classifier = DeepfakeClassifier(input_dim=ssl_model.config.hidden_size).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(classifier.parameters(), lr=args.lr)

    best_val_f1 = -1.0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss = train_one_epoch(
            classifier,
            ssl_model,
            feature_extractor,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        val_metrics, _, _ = evaluate(
            classifier,
            ssl_model,
            feature_extractor,
            val_loader,
            criterion,
            device,
            variant="clean",
        )

        print(f"Train loss: {train_loss:.4f}")
        print("Validation metrics:")
        print_metrics(val_metrics)

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_metrics["loss"]),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_precision": float(val_metrics["precision"]),
                "val_recall": float(val_metrics["recall"]),
                "val_f1": float(val_metrics["f1"]),
                "val_roc_auc": None if val_metrics["roc_auc"] is None else float(val_metrics["roc_auc"]),
                "val_avg_inference_time_seconds": float(val_metrics["avg_inference_time_seconds"]),
            }
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            epochs_without_improvement = 0
            save_checkpoint(args.output, classifier, ssl_model, args)
            print(f"Saved new best model to {args.output}.")
        else:
            epochs_without_improvement += 1

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"Early stopping after {args.patience} epochs without validation F1 improvement.")
            break

    if not args.no_plots:
        args.visuals_dir.mkdir(parents=True, exist_ok=True)
        (args.visuals_dir / "history.json").write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )
        plot_training_history(history, args.visuals_dir)

    print("\nLoading best model for final test evaluation.")
    checkpoint = torch.load(args.output, map_location=device)
    classifier.load_state_dict(checkpoint["state_dict"])

    all_results = {}
    for variant in args.robustness_variants:
        print(f"\nFinal test metrics ({variant}):")
        try:
            test_metrics, test_report, test_details = evaluate(
                classifier,
                ssl_model,
                feature_extractor,
                test_loader,
                criterion,
                device,
                variant=variant,
                noise_snr_db=args.noise_snr_db,
                mp3_bitrate=args.mp3_bitrate,
            )
        except VariantUnavailable as exc:
            print(f"Skipped {variant}: {exc}")
            all_results[variant] = {"skipped": str(exc)}
            continue

        print_metrics(test_metrics)
        print("\nClassification report:")
        print(test_report)
        all_results[variant] = serializable_metrics(test_metrics)
        if not args.no_plots:
            save_variant_visualizations(test_details, args.visuals_dir, variant)

    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    if not args.no_plots:
        plot_robustness_summary(all_results, args.visuals_dir)
        print(f"Wrote visualizations to {args.visuals_dir}.")
    print(f"\nWrote test metrics to {args.metrics_output}.")


if __name__ == "__main__":
    main()
