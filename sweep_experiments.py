import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from train import (
    LABEL_NAMES,
    AudioDeepfakeDataset,
    DeepfakeClassifier,
    collate_fn,
    evaluate,
    stratified_split,
)


CONDITION_ORDER = ["clean", "noise", "noise_denoised"]
CONDITION_NAMES = {
    "clean": "Clean",
    "noise": "Noise",
    "noise_denoised": "Noise + Denoiser",
}
CONDITION_COLORS = {
    "clean": "#2d6cdf",
    "noise": "#7a7a7a",
    "noise_denoised": "#d1495b",
}
SNR_LEVELS = [20, 15, 10, 5, 0]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_predictions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    labels = []
    probs = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            labels.append(int(row["label"]))
            probs.append(float(row["fake_probability"]))
    return np.array(labels), np.array(probs)


def metrics_at_threshold(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "fake_recall": float(recall_score(labels, preds, pos_label=1, zero_division=0)),
        "real_recall": float(recall_score(labels, preds, pos_label=0, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }


def run_threshold_sweep(predictions_dir: Path, output_dir: Path) -> dict:
    thresholds = np.linspace(0.0, 1.0, 101)
    rows = []
    summary = {}
    curves = {}

    for condition in CONDITION_ORDER:
        path = predictions_dir / f"predictions_{condition}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing predictions file: {path}")

        labels, probs = load_predictions(path)
        condition_rows = []
        for threshold in thresholds:
            row = metrics_at_threshold(labels, probs, threshold)
            row["condition"] = condition
            rows.append(row)
            condition_rows.append(row)

        best = max(condition_rows, key=lambda row: row["f1"])
        fixed = min(condition_rows, key=lambda row: abs(row["threshold"] - 0.5))
        summary[condition] = {
            "best_threshold": best["threshold"],
            "best_f1": best["f1"],
            "f1_at_0_5": fixed["f1"],
            "accuracy_at_0_5": fixed["accuracy"],
            "real_recall_at_0_5": fixed["real_recall"],
            "fake_recall_at_0_5": fixed["fake_recall"],
        }
        curves[condition] = condition_rows

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "threshold_sweep_metrics.csv", rows)
    (output_dir / "threshold_sweep_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    plot_threshold_sweep(curves, output_dir)
    return summary


def plot_threshold_sweep(curves: dict, output_dir: Path) -> None:
    metrics = [
        ("accuracy", "Accuracy"),
        ("f1", "F1"),
        ("real_recall", "Real recall"),
        ("fake_recall", "Fake recall"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True, sharey=True)

    for ax, (metric, title) in zip(axes.flat, metrics):
        for condition in CONDITION_ORDER:
            rows = curves[condition]
            thresholds = [row["threshold"] for row in rows]
            values = [row[metric] for row in rows]
            ax.plot(
                thresholds,
                values,
                linewidth=2,
                color=CONDITION_COLORS[condition],
                label=CONDITION_NAMES[condition],
            )
        ax.axvline(0.5, color="#222222", linestyle="--", linewidth=1.2, label="fixed threshold")
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)

    for ax in axes[:, 0]:
        ax.set_ylabel("Score")
    for ax in axes[-1, :]:
        ax.set_xlabel("Decision threshold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output_dir / "threshold_sweep_noise_conditions.png", dpi=180)
    plt.close(fig)


def load_detector(checkpoint_path: Path, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_name = checkpoint["model_name"]

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    ssl_model = Wav2Vec2Model.from_pretrained(model_name).to(device)
    ssl_model.eval()
    for parameter in ssl_model.parameters():
        parameter.requires_grad = False

    classifier = DeepfakeClassifier(input_dim=checkpoint["input_dim"]).to(device)
    classifier.load_state_dict(checkpoint["state_dict"])
    classifier.eval()
    return classifier, ssl_model, feature_extractor


def threshold_summary_from_details(labels: np.ndarray, probs: np.ndarray) -> dict:
    thresholds = np.linspace(0.0, 1.0, 101)
    rows = [metrics_at_threshold(labels, probs, threshold) for threshold in thresholds]
    best = max(rows, key=lambda row: row["f1"])
    return {
        "best_threshold": best["threshold"],
        "best_f1": best["f1"],
    }


def serializable_metrics(metrics: dict) -> dict:
    return {key: None if value is None else float(value) for key, value in metrics.items()}


def run_snr_sweep(args, output_dir: Path) -> list[dict]:
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Using device for SNR sweep: {device}")

    dataset = AudioDeepfakeDataset(args.data_dir, balance=True, seed=args.seed)
    _, _, test_ds = stratified_split(dataset, args.seed)
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    classifier, ssl_model, feature_extractor = load_detector(args.checkpoint, device)
    criterion = torch.nn.BCEWithLogitsLoss()
    rows = []

    conditions = [("clean", None)] + [(f"{snr}_db", snr) for snr in SNR_LEVELS]
    for index, (condition, snr) in enumerate(conditions):
        print(f"\nEvaluating SNR condition: {condition}")
        set_seed(args.seed + 1000)
        if snr is None:
            metrics, _, details = evaluate(
                classifier,
                ssl_model,
                feature_extractor,
                loader,
                criterion,
                device,
                variant="clean",
            )
        else:
            metrics, _, details = evaluate(
                classifier,
                ssl_model,
                feature_extractor,
                loader,
                criterion,
                device,
                variant="noise",
                noise_snr_db=float(snr),
            )

        labels = details["labels"]
        probs = details["probs"]
        best = threshold_summary_from_details(labels, probs)
        fixed_threshold = metrics_at_threshold(labels, probs, 0.5)
        row = {
            "condition": condition,
            "plot_order": index,
            "snr_db": None if snr is None else float(snr),
            **serializable_metrics(metrics),
            "real_recall": fixed_threshold["real_recall"],
            "fake_recall": fixed_threshold["fake_recall"],
            **best,
        }
        rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "snr_sweep_metrics.csv", rows)
    (output_dir / "snr_sweep_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    plot_snr_sweep(rows, output_dir)
    return rows


def plot_snr_sweep(rows: list[dict], output_dir: Path) -> None:
    labels = ["Clean" if row["snr_db"] is None else f"{int(row['snr_db'])} dB" for row in rows]
    x = np.arange(len(rows))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    overall_metrics = [
        ("accuracy", "Accuracy", "#2d6cdf"),
        ("f1", "F1 at 0.5", "#d1495b"),
        ("roc_auc", "ROC-AUC", "#4f8a10"),
        ("average_precision", "AP", "#7b2cbf"),
    ]
    for metric, label, color in overall_metrics:
        axes[0].plot(x, [row[metric] for row in rows], marker="o", linewidth=2, label=label, color=color)
    axes[0].set_title("Overall robustness across SNR levels")
    axes[0].set_ylabel("Score")

    class_metrics = [
        ("real_recall", "Real recall", "#2d6cdf"),
        ("fake_recall", "Fake recall", "#d1495b"),
        ("best_f1", "Best F1 after threshold sweep", "#f18701"),
    ]
    for metric, label, color in class_metrics:
        values = []
        for row in rows:
            if metric in row:
                values.append(row[metric])
            else:
                values.append(np.nan)
        axes[1].plot(x, values, marker="o", linewidth=2, label=label, color=color)
    axes[1].set_title("Class recall and best threshold performance")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend()
        ax.set_xlabel("Signal-to-noise ratio")

    fig.suptitle("Detector robustness across controlled signal-to-noise ratios", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_dir / "snr_robustness_curve.png", dpi=180)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_latex_snippets(output_dir: Path, threshold_summary: dict, snr_rows: list[dict]) -> None:
    lines = [
        r"\begin{figure}[H]",
        r"\centering",
        r"\includegraphics[width=\textwidth]{figures/threshold_sweep_noise_conditions.png}",
        r"\caption{Threshold sensitivity under clean, noisy, and denoised noisy conditions}",
        r"\label{fig:threshold-sweep-noise-conditions}",
        r"\end{figure}",
        "",
        r"\begin{figure}[H]",
        r"\centering",
        r"\includegraphics[width=\textwidth]{figures/snr_robustness_curve.png}",
        r"\caption{Detector robustness across controlled signal-to-noise ratios}",
        r"\label{fig:snr-robustness-curve}",
        r"\end{figure}",
        "",
    ]

    lines.extend(
        [
            r"\begin{table}[H]",
            r"\centering",
            r"\caption{Best F1 thresholds under clean, noisy, and denoised noisy conditions}",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r"Condition & Best threshold & Best F1 & F1 at 0.5 \\",
            r"\midrule",
        ]
    )
    for condition in CONDITION_ORDER:
        row = threshold_summary[condition]
        lines.append(
            f"{CONDITION_NAMES[condition]} & "
            f"{row['best_threshold']:.2f} & "
            f"{row['best_f1']:.3f} & "
            f"{row['f1_at_0_5']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    lines.extend(
        [
            r"\begin{table}[H]",
            r"\centering",
            r"\caption{Robustness metrics across controlled signal-to-noise ratios}",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"Condition & Accuracy & F1 & ROC-AUC & Best F1 \\",
            r"\midrule",
        ]
    )
    for row in snr_rows:
        name = "Clean" if row["snr_db"] is None else f"{int(row['snr_db'])} dB"
        lines.append(
            f"{name} & "
            f"{row['accuracy']:.3f} & "
            f"{row['f1']:.3f} & "
            f"{row['roc_auc']:.3f} & "
            f"{row['best_f1']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    (output_dir / "sweep_figure_table_snippets.tex").write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Run threshold and SNR sweeps for the fixed detector.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results/main/best_classifier.pt"))
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path("results/denoising/visualizations"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/sweeps"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    threshold_summary = run_threshold_sweep(args.predictions_dir, args.output_dir)
    snr_rows = run_snr_sweep(args, args.output_dir)
    write_latex_snippets(args.output_dir, threshold_summary, snr_rows)

    print("\nThreshold summary:")
    print(json.dumps(threshold_summary, indent=2))
    print("\nSNR sweep:")
    print(json.dumps(snr_rows, indent=2))
    print(f"\nWrote sweep outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
