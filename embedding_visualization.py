import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from tqdm import tqdm

from denoising_experiment import condition_loader
from sweep_experiments import load_detector
from train import LABEL_NAMES, extract_embeddings


CONDITIONS = {
    "clean": "Clean",
    "noise": "Noise",
}


@torch.no_grad()
def collect_condition_embeddings(condition_dir: Path, classifier, ssl_model, feature_extractor, device: str, batch_size: int):
    loader = condition_loader(condition_dir, batch_size)
    all_embeddings = []
    all_labels = []
    all_probs = []
    all_preds = []

    for waveforms, labels in tqdm(loader, desc=f"Embedding {condition_dir.name}"):
        waveforms = waveforms.to(device)
        labels = labels.to(device)

        embeddings = extract_embeddings(waveforms, feature_extractor, ssl_model, device)
        logits = classifier(embeddings)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).long()

        all_embeddings.append(embeddings.detach().cpu().numpy())
        all_labels.append(labels.long().detach().cpu().numpy())
        all_probs.append(probs.detach().cpu().numpy())
        all_preds.append(preds.detach().cpu().numpy())

    return {
        "embeddings": np.concatenate(all_embeddings, axis=0),
        "labels": np.concatenate(all_labels, axis=0),
        "probs": np.concatenate(all_probs, axis=0),
        "preds": np.concatenate(all_preds, axis=0),
    }


def write_points_csv(path: Path, transformed: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "condition",
                "pca_1",
                "pca_2",
                "label",
                "label_name",
                "fake_probability",
                "prediction",
                "prediction_name",
                "correct",
            ]
        )
        for condition, values in transformed.items():
            coords = values["coords"]
            labels = values["labels"]
            probs = values["probs"]
            preds = values["preds"]
            for coord, label, probability, prediction in zip(coords, labels, probs, preds):
                writer.writerow(
                    [
                        condition,
                        float(coord[0]),
                        float(coord[1]),
                        int(label),
                        LABEL_NAMES[int(label)],
                        float(probability),
                        int(prediction),
                        LABEL_NAMES[int(prediction)],
                        bool(label == prediction),
                    ]
                )


def plot_pca_fake_probability(transformed: dict, explained_variance: np.ndarray, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    marker_map = {0: "o", 1: "^"}
    label_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555", markersize=7, label="real"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#555555", markersize=7, label="fake"),
        Line2D([0], [0], marker="o", color="black", markerfacecolor="none", markersize=7, label="misclassified"),
    ]

    scatter = None
    for ax, (condition, title) in zip(axes, CONDITIONS.items()):
        values = transformed[condition]
        coords = values["coords"]
        labels = values["labels"]
        probs = values["probs"]
        preds = values["preds"]

        for label in [0, 1]:
            mask = labels == label
            scatter = ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                c=probs[mask],
                cmap="viridis",
                vmin=0,
                vmax=1,
                marker=marker_map[label],
                s=18,
                alpha=0.72,
                linewidths=0,
            )

        error_mask = labels != preds
        ax.scatter(
            coords[error_mask, 0],
            coords[error_mask, 1],
            facecolors="none",
            edgecolors="black",
            s=38,
            linewidths=0.75,
            alpha=0.85,
        )

        ax.set_title(title)
        ax.set_xlabel(f"PC1 ({explained_variance[0] * 100:.1f}% variance)")
        ax.grid(alpha=0.25)

    axes[0].set_ylabel(f"PC2 ({explained_variance[1] * 100:.1f}% variance)")
    axes[0].legend(handles=label_handles, loc="upper left")

    fig.subplots_adjust(left=0.07, right=0.87, bottom=0.13, top=0.84, wspace=0.06)
    color_axis = fig.add_axes([0.9, 0.16, 0.018, 0.64])
    colorbar = fig.colorbar(scatter, cax=color_axis)
    colorbar.set_label("Predicted fake probability")

    fig.suptitle("2D PCA projection of Wav2Vec2 embeddings colored by predicted artificialness", y=0.98)
    fig.savefig(output_dir / "embedding_pca_fake_probability.png", dpi=180)
    plt.close(fig)


def write_latex_snippet(path: Path) -> None:
    lines = [
        r"\begin{figure}[H]",
        r"\centering",
        r"\includegraphics[width=\textwidth]{figures/embedding_pca_fake_probability.png}",
        r"\caption{Two-dimensional PCA projection of Wav2Vec2 embeddings colored by predicted fake probability}",
        r"\label{fig:embedding-pca-fake-probability}",
        r"\end{figure}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a 2D PCA visualization of detector embeddings and predicted artificialness."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("results/main/best_classifier.pt"))
    parser.add_argument("--conditions-dir", type=Path, default=Path("results/denoising/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/embeddings"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Using device: {device}")

    classifier, ssl_model, feature_extractor = load_detector(args.checkpoint, device)
    collected = {}
    for condition in CONDITIONS:
        condition_dir = args.conditions_dir / f"test_{condition}"
        if not condition_dir.exists():
            raise FileNotFoundError(f"Missing condition directory: {condition_dir}")
        collected[condition] = collect_condition_embeddings(
            condition_dir,
            classifier,
            ssl_model,
            feature_extractor,
            device,
            args.batch_size,
        )

    combined = np.concatenate([collected[condition]["embeddings"] for condition in CONDITIONS], axis=0)
    pca = PCA(n_components=2, random_state=42)
    combined_coords = pca.fit_transform(combined)

    transformed = {}
    offset = 0
    for condition in CONDITIONS:
        count = len(collected[condition]["labels"])
        transformed[condition] = {
            "coords": combined_coords[offset : offset + count],
            "labels": collected[condition]["labels"],
            "probs": collected[condition]["probs"],
            "preds": collected[condition]["preds"],
        }
        offset += count

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_points_csv(args.output_dir / "embedding_pca_points.csv", transformed)
    plot_pca_fake_probability(transformed, pca.explained_variance_ratio_, args.output_dir)
    write_latex_snippet(args.output_dir / "embedding_visualization_snippet.tex")

    summary = {
        "explained_variance_ratio": [float(value) for value in pca.explained_variance_ratio_],
        "conditions": {condition: int(len(values["labels"])) for condition, values in transformed.items()},
    }
    (args.output_dir / "embedding_pca_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote embedding visualization outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
