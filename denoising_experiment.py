import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from denoiser import pretrained as denoiser_pretrained

from train import (
    LABEL_NAMES,
    SAMPLE_RATE,
    AudioDeepfakeDataset,
    DeepfakeClassifier,
    add_background_noise,
    evaluate,
    load_waveform,
    plot_robustness_summary,
    save_variant_visualizations,
    stratified_split,
)


CONDITION_ORDER = ["clean", "noise", "noise_denoised", "clean_denoised"]
CONDITION_NAMES = {
    "clean": "Clean",
    "noise": "Noise",
    "noise_denoised": "Noise + Denoiser",
    "clean_denoised": "Clean + Denoiser",
}


def reset_dir(path: Path) -> None:
    if path.exists():
        for child in path.rglob("*"):
            if child.is_file() or child.is_symlink():
                child.unlink()
        for child in sorted(path.rglob("*"), reverse=True):
            if child.is_dir():
                child.rmdir()
    path.mkdir(parents=True, exist_ok=True)


def safe_name(index: int, source: Path) -> str:
    stem = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in source.stem)
    return f"{index:06d}_{stem}.wav"


def write_wav(path: Path, waveform: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = waveform.detach().cpu().numpy()
    sf.write(str(path), audio, SAMPLE_RATE)


def export_test_conditions(args) -> dict[str, Path]:
    clean_dir = args.experiment_dir / "data" / "test_clean"
    noise_dir = args.experiment_dir / "data" / "test_noise"

    if clean_dir.exists() and noise_dir.exists() and not args.force:
        print("Reusing existing clean/noise test condition directories.")
        return {"clean": clean_dir, "noise": noise_dir}

    print("Reconstructing deterministic test split and exporting clean/noise WAVs...")
    dataset = AudioDeepfakeDataset(args.data_dir, balance=True, seed=args.seed)
    _, _, test_ds = stratified_split(dataset, args.seed)

    reset_dir(clean_dir)
    reset_dir(noise_dir)

    manifest_path = args.experiment_dir / "data" / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(args.seed)

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "label", "label_name", "source_path", "clean_path", "noise_path"])

        for out_index, dataset_index in enumerate(tqdm(test_ds.indices, desc="Exporting test WAVs"), start=1):
            source_path, label = dataset.samples[dataset_index]
            class_name = LABEL_NAMES[label]
            filename = safe_name(out_index, source_path)
            clean_path = clean_dir / class_name / filename
            noise_path = noise_dir / class_name / filename

            waveform = load_waveform(source_path, fixed_length=True)
            noise = torch.randn(waveform.shape, generator=rng, dtype=waveform.dtype)
            signal_power = waveform.pow(2).mean().clamp(min=1e-12)
            noise_power = noise.pow(2).mean().clamp(min=1e-12)
            scale = torch.sqrt(signal_power / (noise_power * (10 ** (args.noise_snr_db / 10))))
            noisy = (waveform + scale * noise).clamp(-1.0, 1.0)

            write_wav(clean_path, waveform)
            write_wav(noise_path, noisy)
            writer.writerow([out_index, label, class_name, source_path, clean_path, noise_path])

    return {"clean": clean_dir, "noise": noise_dir}


def get_denoiser_model(name: str, device: str):
    if name == "dns48":
        model = denoiser_pretrained.dns48()
    elif name == "dns64":
        model = denoiser_pretrained.dns64()
    elif name == "master64":
        model = denoiser_pretrained.master64()
    elif name == "valentini_nc":
        model = denoiser_pretrained.valentini_nc()
    else:
        raise ValueError(f"Unknown denoiser model: {name}")

    model.to(device)
    model.eval()
    return model


def list_condition_wavs(condition_dir: Path) -> list[tuple[Path, int]]:
    files = []
    for label, class_name in LABEL_NAMES.items():
        for path in sorted((condition_dir / class_name).glob("*.wav")):
            files.append((path, label))
    return files


@torch.no_grad()
def denoise_condition(
    model,
    input_dir: Path,
    output_dir: Path,
    device: str,
    batch_size: int,
    force: bool,
) -> dict:
    if output_dir.exists() and list(output_dir.rglob("*.wav")) and not force:
        print(f"Reusing existing denoised directory: {output_dir}")
        return {"reused": True, "avg_denoise_time_seconds": None}

    reset_dir(output_dir)
    files = list_condition_wavs(input_dir)
    total_audio = 0
    total_time = 0.0

    for start in tqdm(range(0, len(files), batch_size), desc=f"Denoising {input_dir.name}"):
        batch = files[start : start + batch_size]
        waveforms = []
        paths = []
        labels = []

        for path, label in batch:
            waveforms.append(load_waveform(path, fixed_length=True))
            paths.append(path)
            labels.append(label)

        tensor = torch.stack(waveforms).unsqueeze(1).to(device)
        step_start = time.perf_counter()
        enhanced = model(tensor)
        torch.cuda.synchronize() if device == "cuda" else None
        step_end = time.perf_counter()

        total_time += step_end - step_start
        total_audio += len(batch)

        enhanced = enhanced.squeeze(1).detach().cpu().clamp(-1.0, 1.0)
        for output_waveform, source_path, label in zip(enhanced, paths, labels):
            class_name = LABEL_NAMES[label]
            output_path = output_dir / class_name / source_path.name
            write_wav(output_path, output_waveform)

    return {
        "reused": False,
        "avg_denoise_time_seconds": total_time / max(total_audio, 1),
        "files": len(files),
    }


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


def condition_loader(condition_dir: Path, batch_size: int):
    from torch.utils.data import DataLoader, Dataset

    class ConditionDataset(Dataset):
        def __init__(self, root: Path):
            self.samples = list_condition_wavs(root)

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            path, label = self.samples[index]
            waveform = load_waveform(path, fixed_length=True)
            return waveform, torch.tensor(label, dtype=torch.float32)

    def collate(batch):
        waveforms, labels = zip(*batch)
        return torch.stack(waveforms), torch.stack(labels)

    return DataLoader(ConditionDataset(condition_dir), batch_size=batch_size, shuffle=False, collate_fn=collate)


def evaluate_conditions(args, condition_dirs: dict[str, Path], denoise_timings: dict[str, dict]) -> dict:
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    classifier, ssl_model, feature_extractor = load_detector(args.checkpoint, device)
    criterion = torch.nn.BCEWithLogitsLoss()
    visuals_dir = args.experiment_dir / "results" / "visualizations"
    results = {}
    all_details = {}

    for condition, path in condition_dirs.items():
        print(f"\nEvaluating condition: {condition}")
        loader = condition_loader(path, args.batch_size)
        metrics, report, details = evaluate(
            classifier,
            ssl_model,
            feature_extractor,
            loader,
            criterion,
            device,
            variant="clean",
        )

        denoise_info = denoise_timings.get(condition, {})
        metrics["avg_denoise_time_seconds"] = denoise_info.get("avg_denoise_time_seconds")
        if metrics["avg_denoise_time_seconds"] is not None:
            metrics["avg_total_time_seconds"] = (
                metrics["avg_denoise_time_seconds"] + metrics["avg_inference_time_seconds"]
            )
        else:
            metrics["avg_total_time_seconds"] = metrics["avg_inference_time_seconds"]

        print(report)
        results[condition] = {
            key: None if value is None else float(value)
            for key, value in metrics.items()
        }
        all_details[condition] = details
        save_variant_visualizations(details, visuals_dir, condition)

    results_dir = args.experiment_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "denoising_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_robustness_summary(results, visuals_dir)
    plot_latency_breakdown(results, visuals_dir)
    plot_score_distribution_grid(all_details, visuals_dir)
    plot_noisy_score_shift(all_details, visuals_dir)
    plot_noisy_curves(all_details, visuals_dir)
    write_latex_table(results, results_dir / "denoising_results_table.tex")
    write_figure_snippets(results_dir / "denoising_figure_snippets.tex")
    return results


def plot_score_distribution_grid(all_details: dict, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True, sharey=True)
    bins = np.linspace(0, 1, 31)

    for ax, condition in zip(axes.flat, CONDITION_ORDER):
        details = all_details[condition]
        labels = details["labels"]
        probs = details["probs"]
        ax.hist(probs[labels == 0], bins=bins, alpha=0.68, label="real", color="#2d6cdf")
        ax.hist(probs[labels == 1], bins=bins, alpha=0.68, label="fake", color="#d1495b")
        ax.axvline(0.5, color="#222222", linestyle="--", linewidth=1.3)
        ax.set_title(CONDITION_NAMES[condition])
        ax.grid(axis="y", alpha=0.25)

    for ax in axes[:, 0]:
        ax.set_ylabel("Samples")
    for ax in axes[-1, :]:
        ax.set_xlabel("Predicted fake probability")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("Predicted fake-score distributions across denoising conditions", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_dir / "score_distributions_all_conditions.png", dpi=180)
    plt.close(fig)


def plot_noisy_score_shift(all_details: dict, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True)
    bins = np.linspace(0, 1, 31)

    for ax, condition in zip(axes, ["noise", "noise_denoised"]):
        details = all_details[condition]
        labels = details["labels"]
        probs = details["probs"]
        ax.hist(probs[labels == 0], bins=bins, alpha=0.7, label="real", color="#2d6cdf")
        ax.hist(probs[labels == 1], bins=bins, alpha=0.7, label="fake", color="#d1495b")
        ax.axvline(0.5, color="#222222", linestyle="--", linewidth=1.3, label="threshold")
        ax.set_title(f"Predicted fake probability distribution ({condition})")
        ax.set_xlabel("Predicted fake probability")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper left")

    axes[0].set_ylabel("Samples")
    fig.tight_layout()
    fig.savefig(output_dir / "score_distribution_noise_vs_denoised.png", dpi=180)
    plt.close(fig)


def plot_noisy_curves(all_details: dict, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = {"noise": "#7a7a7a", "noise_denoised": "#2d6cdf"}

    for condition in ["noise", "noise_denoised"]:
        details = all_details[condition]
        labels = details["labels"]
        probs = details["probs"]
        fpr, tpr, _ = roc_curve(labels, probs)
        precision, recall, _ = precision_recall_curve(labels, probs)
        auc = roc_auc_score(labels, probs)
        ap = average_precision_score(labels, probs)
        axes[0].plot(fpr, tpr, color=colors[condition], linewidth=2, label=f"{CONDITION_NAMES[condition]} AUC={auc:.3f}")
        axes[1].plot(
            recall,
            precision,
            color=colors[condition],
            linewidth=2,
            label=f"{CONDITION_NAMES[condition]} AP={ap:.3f}",
        )

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#222222", linewidth=1.2, label="chance")
    axes[0].set_title("ROC curve")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[1].set_title("Precision-recall curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")

    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle("ROC and precision-recall curves under noisy conditions", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_dir / "roc_pr_curves_noisy_conditions.png", dpi=180)
    plt.close(fig)


def plot_latency_breakdown(results: dict, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [CONDITION_NAMES[key] for key in CONDITION_ORDER]
    detector = [results[key]["avg_inference_time_seconds"] * 1000 for key in CONDITION_ORDER]
    denoiser = [
        0 if results[key]["avg_denoise_time_seconds"] is None else results[key]["avg_denoise_time_seconds"] * 1000
        for key in CONDITION_ORDER
    ]

    x = np.arange(len(CONDITION_ORDER))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x, detector, label="Detector", color="#2d6cdf")
    ax.bar(x, denoiser, bottom=detector, label="Denoiser", color="#d1495b")
    ax.set_title("Processing latency per 3s segment")
    ax.set_ylabel("Milliseconds")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "latency_breakdown.png", dpi=180)
    plt.close(fig)


def write_latex_table(results: dict, path: Path) -> None:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Comparison of clean, noisy, and denoised test conditions}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Condition & Accuracy & Precision & Recall & F1 & ROC-AUC & AP \\",
        r"\midrule",
    ]
    for key in CONDITION_ORDER:
        metrics = results[key]
        lines.append(
            f"{CONDITION_NAMES[key]} & "
            f"{metrics['accuracy']:.3f} & "
            f"{metrics['precision']:.3f} & "
            f"{metrics['recall']:.3f} & "
            f"{metrics['f1']:.3f} & "
            f"{metrics['roc_auc']:.3f} & "
            f"{metrics['average_precision']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_figure_snippets(path: Path) -> None:
    lines = [
        r"\begin{figure}[H]",
        r"\centering",
        r"\includegraphics[width=\textwidth]{figures/score_distribution_noise_vs_denoised.png}",
        r"\caption{Predicted fake-score distributions under noisy and denoised noisy conditions}",
        r"\label{fig:score-distribution-noise-denoised}",
        r"\end{figure}",
        "",
        r"\begin{figure}[H]",
        r"\centering",
        r"\includegraphics[width=\textwidth]{figures/score_distributions_all_conditions.png}",
        r"\caption{Predicted fake-score distributions across clean, noisy, and denoised test conditions}",
        r"\label{fig:score-distributions-all-conditions}",
        r"\end{figure}",
        "",
        r"\begin{figure}[H]",
        r"\centering",
        r"\includegraphics[width=\textwidth]{figures/roc_pr_curves_noisy_conditions.png}",
        r"\caption{ROC curve and precision-recall curve under noisy conditions}",
        r"\label{fig:roc-pr-noisy-conditions}",
        r"\end{figure}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference-time denoising robustness experiment with a fixed detector checkpoint."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results/main/best_classifier.pt"))
    parser.add_argument("--experiment-dir", type=Path, default=Path("results/denoising"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-snr-db", type=float, default=10.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--denoise-batch-size", type=int, default=16)
    parser.add_argument(
        "--denoiser-model",
        choices=["dns48", "dns64", "master64", "valentini_nc"],
        default="dns64",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    args.experiment_dir.mkdir(parents=True, exist_ok=True)
    condition_dirs = export_test_conditions(args)

    print(f"\nLoading denoiser model {args.denoiser_model} on {device}...")
    denoiser = get_denoiser_model(args.denoiser_model, device)

    noise_denoised = args.experiment_dir / "data" / "test_noise_denoised"
    clean_denoised = args.experiment_dir / "data" / "test_clean_denoised"
    denoise_timings = {
        "noise_denoised": denoise_condition(
            denoiser,
            condition_dirs["noise"],
            noise_denoised,
            device,
            args.denoise_batch_size,
            args.force,
        ),
        "clean_denoised": denoise_condition(
            denoiser,
            condition_dirs["clean"],
            clean_denoised,
            device,
            args.denoise_batch_size,
            args.force,
        ),
    }

    condition_dirs = {
        "clean": condition_dirs["clean"],
        "noise": condition_dirs["noise"],
        "noise_denoised": noise_denoised,
        "clean_denoised": clean_denoised,
    }

    print("\nEvaluating fixed detector across all conditions...")
    results = evaluate_conditions(args, condition_dirs, denoise_timings)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
