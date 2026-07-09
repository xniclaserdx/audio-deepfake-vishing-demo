import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download the German synthetic MLAAD subset with resumable Hugging Face downloads."
    )
    parser.add_argument("--output", type=Path, default=Path("downloads/MLAAD"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".hf-cache"))
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading MLAAD fake/de to: {args.output}")
    print("The download is resumable. Hugging Face may pause and retry when rate limited.")
    snapshot_download(
        repo_id="mueller91/MLAAD",
        repo_type="dataset",
        allow_patterns=["fake/de/**"],
        local_dir=args.output,
        cache_dir=args.cache_dir,
    )
    print("MLAAD German fake subset is ready.")


if __name__ == "__main__":
    main()
