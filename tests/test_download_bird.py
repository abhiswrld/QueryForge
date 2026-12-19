"""Unit tests for BIRD-SQL downloader, safe zip extraction, and layout discovery."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import pytest

from data.download_bird import (
    BIRD_URLS,
    discover_bird_layout,
    download_file,
    extract_bird_archive,
    parse_args,
    safe_extract_zip,
)


def _build_zip_bytes(entries: dict[str, bytes]) -> bytes:
    """Build an in-memory zip archive mapping archive paths to raw bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_safe_extract_zip_blocks_zip_slip(tmp_path: Path) -> None:
    """Zip entries attempting directory traversal must raise ValueError."""
    malicious_zip = tmp_path / "evil.zip"
    malicious_zip.write_bytes(_build_zip_bytes({"../../escape.txt": b"pwned"}))

    with pytest.raises(ValueError, match="Unsafe zip entry"):
        safe_extract_zip(malicious_zip, tmp_path / "out")


def test_extract_bird_archive_handles_nested_databases_and_cleanup(tmp_path: Path) -> None:
    """Nested database zips unpack cleanly, skip __MACOSX, and honor cleanup_zips."""
    nested_db_bytes = _build_zip_bytes(
        {
            "dev_databases/california_schools/california_schools.sqlite": b"SQLite format 3\x00",
            "__MACOSX/._california_schools": b"junk",
        }
    )
    outer_zip = tmp_path / "dev.zip"
    outer_zip.write_bytes(
        _build_zip_bytes(
            {
                "dev_20240627/dev.json": b"[]",
                "dev_20240627/dev_databases.zip": nested_db_bytes,
                "__MACOSX/dev_20240627/._dev.json": b"junk",
            }
        )
    )

    split_dir = tmp_path / "bird" / "dev"
    extract_bird_archive(outer_zip, split_dir, cleanup_zips=True)

    assert not outer_zip.exists()
    assert not (split_dir / "dev_20240627" / "dev_databases.zip").exists()
    assert not (split_dir / "__MACOSX").exists()
    assert (split_dir / "dev_20240627" / "dev.json").exists()
    assert (
        split_dir
        / "dev_20240627"
        / "dev_databases"
        / "california_schools"
        / "california_schools.sqlite"
    ).exists()

    layout = discover_bird_layout(tmp_path / "bird")
    assert layout.dev_json == split_dir / "dev_20240627" / "dev.json"
    assert layout.dev_databases_dir == split_dir / "dev_20240627" / "dev_databases"
    assert layout.sqlite_count == 1


def test_extract_nested_zip_without_top_folder_uses_stem(tmp_path: Path) -> None:
    """Nested zips without a shared top folder extract into a stem directory."""
    nested_db_bytes = _build_zip_bytes({"financial/financial.sqlite": b"SQLite format 3\x00"})
    outer_zip = tmp_path / "train.zip"
    outer_zip.write_bytes(
        _build_zip_bytes(
            {
                "train/train.json": b"[]",
                "train/train_databases.zip": nested_db_bytes,
            }
        )
    )

    split_dir = tmp_path / "bird" / "train"
    extract_bird_archive(outer_zip, split_dir, cleanup_zips=False)

    assert (split_dir / "train" / "train_databases" / "financial" / "financial.sqlite").exists()
    layout = discover_bird_layout(tmp_path / "bird")
    assert layout.train_json == split_dir / "train" / "train.json"
    assert layout.train_databases_dir == split_dir / "train" / "train_databases"


def test_download_file_resumes_from_part_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partial downloads resume via HTTP Range and rename atomically."""
    dest = tmp_path / "dev.zip"
    part = tmp_path / "dev.zip.part"
    part.write_bytes(b"hello ")

    seen_headers: dict[str, str] = {}

    class FakeResponse:
        status = 206
        headers = {"Content-Length": "5"}

        def __init__(self) -> None:
            self._buf = io.BytesIO(b"world")

        def read(self, size: int = -1) -> bytes:
            return self._buf.read(size)

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_: Any) -> None:
            return None

    def fake_urlopen(req: Any, timeout: int = 60) -> FakeResponse:
        seen_headers.update(dict(req.header_items()))
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    out = download_file(BIRD_URLS["dev"], dest, chunk_size=2)
    assert out == dest
    assert dest.read_bytes() == b"hello world"
    assert not part.exists()
    assert seen_headers.get("Range") == "bytes=6-"


def test_parse_args_defaults() -> None:
    """CLI defaults target dev split under data/raw/bird."""
    args = parse_args([])
    assert args.splits == ["dev"]
    assert args.raw_dir == Path("data/raw/bird")
    assert args.cleanup_zips is False
    assert args.verify_only is False
