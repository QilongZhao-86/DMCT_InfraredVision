#!/usr/bin/env python3
"""Restore the two depth checkpoints from verified GitHub Release parts."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

CHUNK_BYTES = 8 * 1024 * 1024


def digest_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def restore_one(rows: list[dict[str, str]], parts_dir: Path, output_dir: Path) -> Path:
    rows.sort(key=lambda row: int(row["part_index"]))
    final_name = rows[0]["output_filename"]
    final_size = int(rows[0]["output_size_bytes"])
    final_hash = rows[0]["output_sha256"].lower()
    if any(
        row["output_filename"] != final_name
        or int(row["output_size_bytes"]) != final_size
        or row["output_sha256"].lower() != final_hash
        for row in rows
    ):
        raise ValueError(f"Inconsistent manifest rows for {final_name}")

    parts = [parts_dir / row["asset_filename"] for row in rows]
    missing = [str(path) for path in parts if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoint parts: " + ", ".join(missing))

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / final_name
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {destination}")

    temporary = output_dir / (final_name + ".assembling")
    if temporary.exists():
        raise FileExistsError(f"Refusing to overwrite existing temporary file: {temporary}")

    final_digest = hashlib.sha256()
    final_bytes = 0
    try:
        with temporary.open("xb") as output:
            for row, part in zip(rows, parts):
                expected_size = int(row["asset_size_bytes"])
                expected_hash = row["asset_sha256"].lower()
                part_digest = hashlib.sha256()
                part_bytes = 0
                with part.open("rb") as source:
                    while chunk := source.read(CHUNK_BYTES):
                        output.write(chunk)
                        part_digest.update(chunk)
                        final_digest.update(chunk)
                        part_bytes += len(chunk)
                        final_bytes += len(chunk)
                if part_bytes != expected_size or part_digest.hexdigest() != expected_hash:
                    raise ValueError(f"Part verification failed: {part.name}")

        if final_bytes != final_size or final_digest.hexdigest() != final_hash:
            raise ValueError(f"Reconstructed checkpoint verification failed: {final_name}")
        temporary.rename(destination)
        return destination
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path("restored_depth_checkpoints"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().with_name("depth_checkpoint_parts_manifest.csv"),
    )
    args = parser.parse_args()

    with args.manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No checkpoint records found in {args.manifest}")

    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row["output_filename"], []).append(row)

    for rows_for_model in groups.values():
        destination = restore_one(rows_for_model, args.parts_dir, args.output_dir)
        size, digest = digest_file(destination)
        print(f"Restored {destination} ({size} bytes, SHA-256 {digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
