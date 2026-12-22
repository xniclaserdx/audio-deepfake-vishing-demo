import argparse
import random
import shutil
from pathlib import Path


WAV_SUFFIX = ".wav"


def find_wavs(root: Path, include: list[str]) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {root}")

    include_terms = [term.lower() for term in include]
    wavs = []

    for path in root.rglob(f"*{WAV_SUFFIX}"):
        normalized = str(path).lower().replace("\\", "/")
        if include_terms and not any(term in normalized for term in include_terms):
            continue
        wavs.append(path)

    return sorted(wavs)


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def unique_target_name(index: int, source: Path) -> str:
    clean_stem = "".join(
        char if char.isalnum() or char in {"-", "_"} else "_"
        for char in source.stem
    )
    return f"{index:06d}_{clean_stem}{source.suffix.lower()}"


def place_file(source: Path, target: Path, mode: str) -> None:
    if mode == "copy":
        shutil.copy2(source, target)
        return

    if mode == "hardlink":
        try:
            target.hardlink_to(source)
            return
        except OSError as exc:
            raise RuntimeError(
                "Hardlink failed. Use --mode copy, or keep source and output on the same drive."
            ) from exc

    if mode == "symlink":
        target.symlink_to(source.absolute())
        return

    raise ValueError(f"Unknown mode: {mode}")


def stage_class(
    sources: list[Path],
    target_dir: Path,
    limit: int | None,
    seed: int,
    mode: str,
) -> int:
    rng = random.Random(seed)
    selected = list(sources)
    rng.shuffle(selected)

    if limit is not None:
        selected = selected[:limit]

    reset_dir(target_dir)
    for index, source in enumerate(selected, start=1):
        target = target_dir / unique_target_name(index, source)
        place_file(source, target, mode)

    return len(selected)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create a train.py-compatible data/real and data/fake directory from "
            "downloaded real and fake WAV folders."
        )
    )
    parser.add_argument("--real-root", type=Path, required=True)
    parser.add_argument("--fake-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--limit-per-class", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fake-include",
        nargs="*",
        default=["de_de", "german", "/de/"],
        help="Only fake WAV paths containing one of these lowercase terms are used.",
    )
    parser.add_argument(
        "--real-include",
        nargs="*",
        default=[],
        help="Only real WAV paths containing one of these lowercase terms are used.",
    )
    parser.add_argument(
        "--mode",
        choices=["copy", "hardlink", "symlink"],
        default="copy",
        help="copy is safest; hardlink saves space when source and output are on one drive.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.limit_per_class is not None and args.limit_per_class < 1:
        raise ValueError("--limit-per-class must be positive.")
    for label in ("real", "fake"):
        target = (args.output / label).resolve()
        for source in (args.real_root.resolve(), args.fake_root.resolve()):
            if source.is_relative_to(target) or target.is_relative_to(source):
                raise ValueError(f"Keep source {source} separate from staging directory {target}.")

    real_wavs = find_wavs(args.real_root, args.real_include)
    fake_wavs = find_wavs(args.fake_root, args.fake_include)

    if not real_wavs:
        raise RuntimeError(f"No real WAV files found under {args.real_root}")
    if not fake_wavs:
        raise RuntimeError(
            f"No fake WAV files found under {args.fake_root}. "
            "Try adjusting --fake-include for the MLAAD folder names you downloaded."
        )

    balanced_limit = min(len(real_wavs), len(fake_wavs))
    if args.limit_per_class is not None:
        balanced_limit = min(balanced_limit, args.limit_per_class)

    real_count = stage_class(
        real_wavs,
        args.output / "real",
        balanced_limit,
        args.seed,
        args.mode,
    )
    fake_count = stage_class(
        fake_wavs,
        args.output / "fake",
        balanced_limit,
        args.seed,
        args.mode,
    )

    print(f"Prepared {real_count} real WAVs and {fake_count} fake WAVs in {args.output}")
    print("Train with:")
    print(f"  python train.py --data-dir {args.output}")


if __name__ == "__main__":
    main()
