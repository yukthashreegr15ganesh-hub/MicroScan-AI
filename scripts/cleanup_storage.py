"""
MicroScan AI - Storage Retention Cleanup Utility

Prunes generated artifacts and user upload files older than the configured
retention threshold (RESULTS_RETENTION_DAYS) while preserving SQLite records
and active files.

Safe to run manually or via daily host cron:
    python scripts/cleanup_storage.py --dry-run
    docker exec microscan-backend python /app/scripts/cleanup_storage.py --days 30
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def prune_directory(
    directory: Path,
    cutoff_timestamp: float,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Delete files older than cutoff_timestamp in directory (recursive)."""
    if not directory.exists() or not directory.is_dir():
        return 0, 0

    removed_files = 0
    reclaimed_bytes = 0

    for root, dirs, files in os.walk(directory, topdown=False):
        root_path = Path(root)
        for name in files:
            if name.startswith("."):
                continue
            file_path = root_path / name
            try:
                stat = file_path.stat()
            except OSError:
                continue

            if stat.st_mtime < cutoff_timestamp:
                reclaimed_bytes += stat.st_size
                removed_files += 1
                if not dry_run:
                    try:
                        file_path.unlink()
                    except OSError as exc:
                        print(f"[WARN] Failed to delete {file_path}: {exc}", file=sys.stderr)

        # Remove empty subdirectories (excluding root target directory)
        for dname in dirs:
            sub_dir = root_path / dname
            try:
                if not any(sub_dir.iterdir()) and not dry_run:
                    sub_dir.rmdir()
            except OSError:
                pass

    return removed_files, reclaimed_bytes


def main() -> int:
    default_days = int(os.getenv("RESULTS_RETENTION_DAYS", "30"))
    default_results = os.getenv("RESULTS_STORAGE_DIR", "./backend/results")
    default_uploads = os.getenv("UPLOAD_STORAGE_DIR", "./backend/uploads")

    parser = argparse.ArgumentParser(description="MicroScan AI retention cleanup utility")
    parser.add_argument(
        "--days",
        type=int,
        default=default_days,
        help="Delete files older than this many days (0 disables deletion)",
    )
    parser.add_argument("--results-dir", type=str, default=default_results)
    parser.add_argument("--uploads-dir", type=str, default=default_uploads)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report files that would be removed without deleting them",
    )
    args = parser.parse_args()

    if args.days <= 0:
        print("Retention cleanup skipped because --days <= 0.")
        return 0

    cutoff = time.time() - (args.days * 86400)
    targets = [Path(args.results_dir), Path(args.uploads_dir)]

    total_files = 0
    total_bytes = 0
    mode = "DRY-RUN" if args.dry_run else "CLEANUP"

    for target in targets:
        count, size_bytes = prune_directory(target, cutoff, dry_run=args.dry_run)
        total_files += count
        total_bytes += size_bytes
        print(
            f"[{mode}] {target}: {count} file(s), "
            f"{size_bytes / (1024 * 1024):.2f} MB (older than {args.days} days)"
        )

    print(
        f"[{mode}] Total: {total_files} file(s), "
        f"{total_bytes / (1024 * 1024):.2f} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
