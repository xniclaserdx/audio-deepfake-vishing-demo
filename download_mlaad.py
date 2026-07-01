import argparse
import fnmatch
import os
import sys
import threading
import time
from pathlib import Path

import datasets
from datasets import load_dataset
from datasets.utils import logging as datasets_logging
from huggingface_hub import HfApi, get_token, snapshot_download, whoami
from huggingface_hub.utils import logging as hf_logging


class Spinner:
    def __init__(self, message: str, enabled: bool = True):
        self.message = message
        self.enabled = enabled
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.started_at = 0.0
        self.last_line = ""

    def __enter__(self):
        if self.enabled:
            self.started_at = time.perf_counter()
            self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        if not self.enabled:
            return

        self.stop_event.set()
        self.thread.join()
        self._clear_line()
        elapsed = time.perf_counter() - self.started_at
        status = "failed" if exc_type else "done"
        print(f"{self.message} {status} after {elapsed:.1f}s", flush=True)

    def _spin(self):
        frames = "|/-\\"
        index = 0

        while not self.stop_event.is_set():
            elapsed = time.perf_counter() - self.started_at
            self.last_line = f"\r{frames[index % len(frames)]} {self.message} ({elapsed:.0f}s)"
            sys.stderr.write(self.last_line)
            sys.stderr.flush()
            index += 1
            self.stop_event.wait(0.2)

    def _clear_line(self):
        width = max(len(self.last_line), len(self.message) + 32)
        sys.stderr.write("\r" + " " * width + "\r")
        sys.stderr.flush()


class DirectoryMonitor:
    def __init__(
        self,
        paths: list[Path],
        label: str,
        total_bytes: int | None = None,
        interval: float = 5.0,
        enabled: bool = True,
    ):
        self.paths = paths
        self.label = label
        self.total_bytes = total_bytes
        self.interval = interval
        self.enabled = enabled
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.started_at = 0.0
        self.start_bytes = 0
        self.last_bytes = 0
        self.last_at = 0.0

    def __enter__(self):
        if self.enabled:
            self.started_at = time.perf_counter()
            self.start_bytes = self._current_size()
            self.last_bytes = self.start_bytes
            self.last_at = self.started_at
            self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        if not self.enabled:
            return

        self.stop_event.set()
        self.thread.join()
        self._print_status(final=True)

    def _run(self):
        while not self.stop_event.wait(self.interval):
            self._print_status(final=False)

    def _current_size(self) -> int:
        total = 0
        for root in self.paths:
            if not root.exists():
                continue

            for path in root.rglob("*"):
                try:
                    if path.is_file():
                        total += path.stat().st_size
                except OSError:
                    continue
        return total

    def _print_status(self, final: bool) -> None:
        now = time.perf_counter()
        current_bytes = self._current_size()
        elapsed = max(now - self.started_at, 1e-9)
        interval_elapsed = max(now - self.last_at, 1e-9)
        delta_total = current_bytes - self.start_bytes
        delta_interval = current_bytes - self.last_bytes
        avg_mbps = (delta_total / 1_000_000) / elapsed
        recent_mbps = (delta_interval / 1_000_000) / interval_elapsed

        progress = ""
        if self.total_bytes:
            done_bytes = min(max(delta_total, 0), self.total_bytes)
            percent = 100 * done_bytes / self.total_bytes
            bar_width = 24
            filled = min(bar_width, int(bar_width * percent / 100))
            bar = "#" * filled + "-" * (bar_width - filled)
            progress = (
                f" [{bar}] {percent:5.1f}% "
                f"({done_bytes / (1024 ** 3):.2f}/{self.total_bytes / (1024 ** 3):.2f} GiB)"
            )

        prefix = "final" if final else "status"
        print(
            f"\n{prefix}: {self.label}{progress} "
            f"recent={recent_mbps:.2f} MB/s avg={avg_mbps:.2f} MB/s "
            f"cache+output={current_bytes / (1024 ** 3):.2f} GiB",
            flush=True,
        )

        self.last_bytes = current_bytes
        self.last_at = now


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download MLAAD from Hugging Face and save it to disk."
    )
    parser.add_argument("--repo", default="mueller91/MLAAD")
    parser.add_argument("--cache-dir", type=Path, default=Path("hf-cache"))
    parser.add_argument("--output", type=Path, default=Path("data/mlaad_fake_de"))
    parser.add_argument(
        "--language",
        default="de",
        help="Language folder to download in snapshot mode. Default: de.",
    )
    parser.add_argument(
        "--full-dataset",
        action="store_true",
        help="Use datasets.load_dataset and download the whole dataset.",
    )
    parser.add_argument(
        "--config",
        help="Full-dataset mode only: optional dataset config/name.",
    )
    parser.add_argument(
        "--split",
        help="Full-dataset mode only: optional split to download.",
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Show the matched snapshot files and size without downloading.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Parallel downloads. Keep this low on free Hugging Face accounts to avoid 429 rate limits.",
    )
    parser.add_argument(
        "--include-metadata",
        action="store_true",
        help="Also download repo metadata files such as README.md and LICENSE.",
    )
    parser.add_argument(
        "--no-spinner",
        action="store_true",
        help="Disable the moving terminal status indicator.",
    )
    parser.add_argument(
        "--no-monitor",
        action="store_true",
        help="Disable periodic size/speed/progress status lines.",
    )
    parser.add_argument(
        "--monitor-interval",
        type=float,
        default=5.0,
        help="Seconds between progress status lines.",
    )
    return parser.parse_args()


def require_login() -> None:
    if os.environ.get("HF_TOKEN") or get_token():
        return

    try:
        whoami()
    except Exception as exc:
        raise SystemExit(
            "Not logged in to Hugging Face. Run:\n"
            "  .\\.venv\\Scripts\\hf.exe auth login\n"
            "Then re-run this script after accepting access to mueller91/MLAAD."
        ) from exc


def download_language_snapshot(args) -> None:
    language = args.language.strip().strip("/").lower()
    allow_patterns = [f"fake/{language}/**"]

    if args.include_metadata:
        allow_patterns.extend(
            [
                "README.md",
                "LICENSE",
                "NOTICE*",
                ".gitattributes",
            ]
        )

    print(f"Downloading only MLAAD fake/{language}/**", flush=True)
    print("This is the useful subset for the German fake class.", flush=True)

    if args.estimate_only:
        print("Estimating matched files without downloading...", flush=True)
        api = HfApi()
        info = api.repo_info(args.repo, repo_type="dataset", files_metadata=True)
        matched_files = []

        for sibling in info.siblings:
            name = sibling.rfilename
            if not any(fnmatch.fnmatch(name, pattern) for pattern in allow_patterns):
                continue

            size = getattr(sibling, "size", None)
            if size is None and getattr(sibling, "lfs", None):
                size = sibling.lfs.get("size")
            matched_files.append((name, size or 0))

        total_size = sum(size for _, size in matched_files)
        print(f"Matched files: {len(matched_files)}")
        print(f"Estimated size: {total_size / (1024 ** 3):.2f} GiB ({total_size / 1e9:.2f} GB)")
        return

    api = HfApi()
    info = api.repo_info(args.repo, repo_type="dataset", files_metadata=True)
    total_size = 0
    matched_count = 0
    for sibling in info.siblings:
        name = sibling.rfilename
        if not any(fnmatch.fnmatch(name, pattern) for pattern in allow_patterns):
            continue

        size = getattr(sibling, "size", None)
        if size is None and getattr(sibling, "lfs", None):
            size = sibling.lfs.get("size")
        total_size += size or 0
        matched_count += 1

    print(
        f"Matched {matched_count} files, estimated {total_size / (1024 ** 3):.2f} GiB "
        f"({total_size / 1e9:.2f} GB).",
        flush=True,
    )
    print(f"Using max_workers={args.max_workers}. Lower is slower but avoids rate limits.", flush=True)

    with Spinner(f"Downloading MLAAD fake/{language}", enabled=not args.no_spinner):
        with DirectoryMonitor(
            paths=[args.output],
            label=f"MLAAD fake/{language}",
            total_bytes=total_size,
            interval=args.monitor_interval,
            enabled=not args.no_monitor,
        ):
            local_path = snapshot_download(
                repo_id=args.repo,
                repo_type="dataset",
                cache_dir=args.cache_dir,
                local_dir=args.output,
                allow_patterns=allow_patterns,
                max_workers=args.max_workers,
            )

    print(f"Saved MLAAD fake/{language} snapshot to {local_path}", flush=True)
    print(f"Fake root for prepare_data.py: {args.output}", flush=True)


def download_full_dataset(args) -> None:
    load_kwargs = {
        "path": args.repo,
        "cache_dir": str(args.cache_dir),
    }
    if args.config:
        load_kwargs["name"] = args.config
    if args.split:
        load_kwargs["split"] = args.split

    print(f"Starting full download/load for {args.repo}...", flush=True)
    print("This can take many hours and use far more disk than the German subset.", flush=True)
    with Spinner("Downloading/loading full MLAAD", enabled=not args.no_spinner):
        dataset = load_dataset(**load_kwargs)

    print("Download/load finished. Saving local copy...", flush=True)
    with Spinner("Saving full MLAAD local copy", enabled=not args.no_spinner):
        dataset.save_to_disk(str(args.output))

    print(f"Saved {args.repo} to {args.output}", flush=True)


def main():
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    datasets.enable_progress_bars()
    datasets_logging.set_verbosity_info()
    hf_logging.set_verbosity_info()

    print(f"Using cache dir: {args.cache_dir}", flush=True)
    print(f"Saving dataset to: {args.output}", flush=True)
    print("Checking Hugging Face login...", flush=True)
    require_login()
    user = whoami().get("name", "unknown")
    print(f"Logged in as: {user}", flush=True)

    if args.full_dataset:
        download_full_dataset(args)
    else:
        download_language_snapshot(args)

    print(f"Cache used: {args.cache_dir}", flush=True)


if __name__ == "__main__":
    main()
