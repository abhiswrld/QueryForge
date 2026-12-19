"""Download, extract, and verify official BIRD-SQL dataset archives."""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

BIRD_URLS: dict[str, str] = {
    "dev": "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip",
    "train": "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip",
    "minidev": "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip",
}

DEFAULT_RAW_DIR = Path("data/raw/bird")


class BirdDatasetLayout(BaseModel):
    """Resolved paths for extracted BIRD-SQL metadata and SQLite databases."""

    root_dir: Path
    dev_json: Path | None = None
    dev_databases_dir: Path | None = None
    train_json: Path | None = None
    train_databases_dir: Path | None = None
    sqlite_count: int = 0


def _is_macosx_metadata(member_name: str) -> bool:
    """Return True if a zip entry belongs to macOS resource fork metadata."""
    parts = Path(member_name).parts
    return "__MACOSX" in parts or any(part.startswith("._") for part in parts)


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Extract a zip archive safely, blocking Zip Slip path traversal."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_dest = dest_dir.resolve()
    extracted: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if _is_macosx_metadata(info.filename):
                continue

            target_path = (resolved_dest / info.filename).resolve()
            if target_path != resolved_dest and not target_path.is_relative_to(resolved_dest):
                raise ValueError(f"Unsafe zip entry escapes target directory: {info.filename}")

            if info.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue

            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target_path)

    return extracted


def _nested_extract_target(zip_path: Path) -> Path:
    """Determine extraction root for a nested zip without creating duplicate nesting."""
    stem = zip_path.stem
    with zipfile.ZipFile(zip_path, "r") as zf:
        non_meta_roots = {
            Path(name).parts[0]
            for name in zf.namelist()
            if not _is_macosx_metadata(name) and Path(name).parts
        }
    if non_meta_roots == {stem}:
        return zip_path.parent
    return zip_path.parent / stem


def extract_bird_archive(
    zip_path: Path,
    split_dir: Path,
    cleanup_zips: bool = False,
) -> None:
    """Extract a BIRD archive and any nested database zip files inside it."""
    safe_extract_zip(zip_path, split_dir)

    nested_zips = sorted(p for p in split_dir.rglob("*.zip") if p.resolve() != zip_path.resolve())
    for nested_zip in nested_zips:
        target = _nested_extract_target(nested_zip)
        safe_extract_zip(nested_zip, target)
        if cleanup_zips:
            nested_zip.unlink()

    if cleanup_zips and zip_path.exists():
        zip_path.unlink()


def download_file(
    url: str,
    dest_path: Path,
    chunk_size: int = 1024 * 1024,
    overwrite: bool = False,
) -> Path:
    """Stream-download a URL to ``dest_path`` with optional HTTP Range resume."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and not overwrite:
        return dest_path

    part_path = dest_path.with_suffix(f"{dest_path.suffix}.part")
    if overwrite and part_path.exists():
        part_path.unlink()

    existing_bytes = part_path.stat().st_size if part_path.exists() else 0
    headers = {"User-Agent": "QueryForge/0.1"}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        status = getattr(response, "status", 200)
        resuming = existing_bytes > 0 and status == 206
        mode = "ab" if resuming else "wb"
        downloaded = existing_bytes if resuming else 0

        content_length = response.headers.get("Content-Length")
        total_bytes = int(content_length) + downloaded if content_length else None

        next_report = downloaded + (25 * 1024 * 1024)
        with part_path.open(mode) as out:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    _print_progress(dest_path.name, downloaded, total_bytes)
                    next_report = downloaded + (25 * 1024 * 1024)

    _print_progress(dest_path.name, downloaded, total_bytes)
    part_path.replace(dest_path)
    return dest_path


def _print_progress(filename: str, downloaded: int, total_bytes: int | None) -> None:
    """Print human-readable download progress in MiB."""
    mb_done = downloaded / (1024 * 1024)
    if total_bytes and total_bytes > 0:
        mb_total = total_bytes / (1024 * 1024)
        pct = min(100.0, (downloaded / total_bytes) * 100.0)
        print(f"  {filename}: {mb_done:.1f} / {mb_total:.1f} MiB ({pct:.1f}%)", file=sys.stderr)
    else:
        print(f"  {filename}: {mb_done:.1f} MiB downloaded", file=sys.stderr)


def _find_first(root: Path, filename: str) -> Path | None:
    """Locate the shallowest file matching ``filename`` outside __MACOSX."""
    matches = sorted(
        (p for p in root.rglob(filename) if "__MACOSX" not in p.parts),
        key=lambda p: (len(p.parts), str(p)),
    )
    return matches[0] if matches else None


def _find_databases_dir(root: Path, split_hint: str) -> Path | None:
    """Infer the parent directory containing ``<db_id>/<db_id>.sqlite`` folders."""
    sqlite_files = [
        p
        for p in root.rglob("*.sqlite")
        if "__MACOSX" not in p.parts and split_hint in str(p).lower()
    ]
    if not sqlite_files:
        return None
    # Each BIRD database lives at <databases_dir>/<db_id>/<db_id>.sqlite
    parents = {p.parent.parent for p in sqlite_files}
    return sorted(parents, key=lambda p: (len(p.parts), str(p)))[0]


def discover_bird_layout(raw_dir: Path) -> BirdDatasetLayout:
    """Inspect an extracted BIRD-SQL directory and return resolved paths."""
    if not raw_dir.exists():
        return BirdDatasetLayout(root_dir=raw_dir)

    sqlite_files = [p for p in raw_dir.rglob("*.sqlite") if "__MACOSX" not in p.parts]
    return BirdDatasetLayout(
        root_dir=raw_dir,
        dev_json=_find_first(raw_dir, "dev.json"),
        dev_databases_dir=_find_databases_dir(raw_dir, "dev"),
        train_json=_find_first(raw_dir, "train.json"),
        train_databases_dir=_find_databases_dir(raw_dir, "train"),
        sqlite_count=len(sqlite_files),
    )


def download_bird(
    raw_dir: Path = DEFAULT_RAW_DIR,
    splits: Sequence[str] = ("dev",),
    cleanup_zips: bool = False,
    overwrite: bool = False,
) -> BirdDatasetLayout:
    """Download and extract requested BIRD-SQL splits into ``raw_dir``."""
    archives_dir = raw_dir / "_archives"
    for split in splits:
        if split not in BIRD_URLS:
            supported = ", ".join(sorted(BIRD_URLS))
            raise ValueError(f"Unsupported BIRD split '{split}'. Expected one of: {supported}")

        zip_path = archives_dir / f"{split}.zip"
        split_dir = raw_dir / split
        print(f"Downloading BIRD '{split}' archive from {BIRD_URLS[split]}...", file=sys.stderr)
        download_file(BIRD_URLS[split], zip_path, overwrite=overwrite)
        print(f"Extracting '{zip_path.name}' into {split_dir}...", file=sys.stderr)
        extract_bird_archive(zip_path, split_dir, cleanup_zips=cleanup_zips)

    return discover_bird_layout(raw_dir)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for BIRD-SQL download and verification."""
    parser = argparse.ArgumentParser(
        description="Download and unpack BIRD-SQL splits into data/raw/bird."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Destination directory for raw BIRD-SQL files.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=sorted(BIRD_URLS),
        default=["dev"],
        help="Splits to download (note: 'train' is ~8.3 GiB compressed).",
    )
    parser.add_argument(
        "--cleanup-zips",
        action="store_true",
        help="Delete outer and nested .zip archives after successful extraction.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download archives even if already present locally.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Inspect existing extracted files without downloading.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for downloading or verifying BIRD-SQL locally."""
    args = parse_args(argv)
    if args.verify_only:
        layout = discover_bird_layout(args.raw_dir)
    else:
        layout = download_bird(
            raw_dir=args.raw_dir,
            splits=args.splits,
            cleanup_zips=args.cleanup_zips,
            overwrite=args.overwrite,
        )
    print(layout.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
