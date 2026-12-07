"""Validate AI-08 training annotations before calibration or negative mining."""

import argparse
import csv
import math
from pathlib import Path

from extract_poses import read_verified_groups


def read_intervals(stream, durations, groups):
    """Read reviewed half-open [start_ms, end_ms) intervals in source-video time."""
    reader = csv.DictReader(stream)
    if reader.fieldnames != ["filename", "start_ms", "end_ms", "label", "reviewer"]:
        raise ValueError("Expected filename,start_ms,end_ms,label,reviewer header")
    intervals = []
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed interval on line {reader.line_num}")
        name = row["filename"].strip()
        if name not in durations or name not in groups:
            raise ValueError(f"Unknown training video or missing verified group: {name}")
        start, end = float(row["start_ms"]), float(row["end_ms"])
        label, reviewer = row["label"].strip(), row["reviewer"].strip()
        if (not math.isfinite(start) or not math.isfinite(end)
                or not 0 <= start < end <= durations[name]
                or label not in {"active", "negative"} or not reviewer):
            raise ValueError(f"Invalid interval on line {reader.line_num}")
        intervals.append(dict(filename=name, start_ms=start, end_ms=end,
                              label=label, reviewer=reviewer))
    if not intervals:
        raise ValueError("No reviewed intervals supplied")
    intervals.sort(key=lambda row: (row["filename"], row["start_ms"]))
    for previous, current in zip(intervals, intervals[1:]):
        if previous["filename"] == current["filename"] and previous["end_ms"] > current["start_ms"]:
            raise ValueError(f"Overlapping intervals: {current['filename']}")
    return intervals


def validate(dataset_dir, groups_path, intervals_path):
    """Restrict annotations to training manifest entries outside the hold-out set."""
    reserved = set()
    for line in (dataset_dir / "manifest_holdout20.tsv").read_text().splitlines():
        if line.strip():
            reserved.add(line.split("\t")[1])
    durations = {}
    for line in (dataset_dir / "manifest_all.tsv").read_text().splitlines():
        if line.strip():
            columns = line.split("\t")
            name, duration = columns[1], float(columns[6]) * 1000
            if name in reserved or not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"Invalid training manifest entry: {name}")
            durations[name] = duration
    with groups_path.open(newline="", encoding="utf-8") as stream:
        groups = read_verified_groups(stream, reserved)
    canonical = {name for name in groups if not name.endswith("#mlkit")}
    if not canonical or canonical - durations.keys():
        raise ValueError("Verified groups must reference known training videos")
    with intervals_path.open(newline="", encoding="utf-8") as stream:
        intervals = read_intervals(stream, durations, groups)
    negative = sum(row["label"] == "negative" for row in intervals)
    if negative == 0:
        raise ValueError("At least one reviewed negative interval is required for mining")
    return {"grouped_videos": len(canonical), "total_training_videos": len(durations),
            "groups": len(set(groups.values())), "intervals": len(intervals),
            "negative_intervals": negative}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("training/dataset"))
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--intervals", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = validate(args.dataset_dir, args.groups, args.intervals)
    except (ValueError, OSError, IndexError, KeyError) as exc:
        parser.exit(1, f"ANNOTATION VALIDATION FAILED: {exc}\n")
    print(f"ANNOTATION VALIDATION PASS: {summary}")


if __name__ == "__main__":
    main()
