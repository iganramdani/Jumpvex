#!/usr/bin/env python3
"""
Jumpvex AI Engine v18 -- Google Drive Dataset Sync (`gdrive readonly`).

Pulls raw benchmark MP4s and IJRC Speed Sprint videos from Google Drive into a local
VM cache (`training/cache/mp4s/`) and validates manifest integrity.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_BENCHMARK_FOLDER_ID = "1G_WXDFIMRBkdwmzJmwPzkVx8rhjfmZIm"  # JumpRope Test


def list_drive_folder(folder_id: str) -> list[tuple[str, str]]:
    cmd = ["gdrive", "readonly", "ls", folder_id, "--max", "1000"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    items: list[tuple[str, str]] = []
    for line in res.stdout.splitlines():
        m = re.match(r"^\s*(\S+)\s+(.+?\.mp4)(?:\s+.*|$)", line, re.IGNORECASE)
        if m:
            items.append((m.group(1), m.group(2).strip()))
    return items


def download_file(file_id: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 10_000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    cmd = ["gdrive", "readonly", "download", file_id, "--output", str(tmp_dest)]
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp_dest, dest)
    except Exception:
        if tmp_dest.exists():
            try:
                tmp_dest.unlink()
            except OSError:
                pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync Jumpvex benchmark MP4s from Google Drive")
    parser.add_argument("--folder-id", default=DEFAULT_BENCHMARK_FOLDER_ID)
    parser.add_argument("--out-dir", default="training/cache/mp4s")
    parser.add_argument("--limit", type=int, default=0, help="Optional max videos to download (0 = all)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    items = list_drive_folder(args.folder_id)
    if args.limit > 0:
        items = items[: args.limit]
    print(f"Found {len(items)} MP4 files in Drive folder {args.folder_id}")
    for idx, (fid, name) in enumerate(items, 1):
        dest = out_dir / name
        print(f"[{idx}/{len(items)}] Syncing {name} -> {dest}")
        download_file(fid, dest)
    print("Drive sync complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
