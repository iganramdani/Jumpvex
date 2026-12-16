#!/usr/bin/env python3
"""[SIG-11] Privacy-preserving `.jvxfix` Active Learning telemetry ingestion pipeline.

Parses GZIP-compressed `.jvxfix` binary exports produced by Android
`ActiveLearningFixExporter.kt` (little-endian `JVXF` v1 header + 8-byte timestamp
+ `NUM_CHANNELS * 4`-byte float records) into clean, zero-PII JSON and/or CSV
hard-negative and missed-jump interval summaries.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from extract_poses import CHANNEL_SCHEMA_SHA256_PREFIX, NUM_CHANNELS

JVXFIX_MAGIC = b"JVXF"
SCHEMA_VERSION = 1
WINDOW_HALF_MS = 1_500
HEADER_STRUCT = struct.Struct("<4siiiiq4s")
HEADER_BYTES = HEADER_STRUCT.size  # 32 bytes
MAX_DECOMPRESSED_BYTES = 256 * 1024

LABEL_CODE_TO_NAME: dict[int, str] = {
    1: "missed_jump",
    2: "false_positive",
}
LABEL_NAME_TO_CODE: dict[str, int] = {v: k for k, v in LABEL_CODE_TO_NAME.items()}
LABEL_TO_INTERVAL_TYPE: dict[str, str] = {
    "missed_jump": "missed_jump",
    "false_positive": "hard_negative",
}

CSV_COLUMNS = (
    "sample_id",
    "interval_type",
    "label",
    "label_code",
    "schema_version",
    "num_channels",
    "frame_count",
    "center_timestamp_ms",
    "start_ms",
    "end_ms",
    "duration_ms",
    "non_finite_values",
    "max_abs_hip_bounce",
    "max_abs_ankle_bounce",
)


@dataclass(frozen=True)
class DecodedJvxFix:
    """In-memory representation of a validated `.jvxfix` active-learning window."""

    sample_id: str
    schema_version: int
    label_code: int
    label: str
    interval_type: str
    num_channels: int
    center_timestamp_ms: int
    schema_prefix_hex: str
    timestamps_ms: tuple[int, ...]
    features: tuple[tuple[float, ...], ...]


def _decompress_bounded(compressed_bytes: bytes, max_bytes: int = MAX_DECOMPRESSED_BYTES) -> bytes:
    """Decompress GZIP payload while enforcing the exact 256 KB Kotlin safety ceiling."""
    if not compressed_bytes:
        raise ValueError("Empty .jvxfix payload")
    out = bytearray()
    with gzip.GzipFile(fileobj=io.BytesIO(compressed_bytes), mode="rb") as gz:
        while True:
            chunk = gz.read(4096)
            if not chunk:
                break
            out.extend(chunk)
            if len(out) > max_bytes:
                raise ValueError(f"Decompressed .jvxfix exceeds {max_bytes} byte limit")
    return bytes(out)


def encode_jvxfix_bytes(
    timestamps_ms: list[int] | tuple[int, ...],
    features: list[list[float]] | list[tuple[float, ...]],
    center_timestamp_ms: int,
    label: str | int,
    *,
    num_channels: int = NUM_CHANNELS,
    schema_prefix: bytes = CHANNEL_SCHEMA_SHA256_PREFIX[:4],
    window_half_ms: int = WINDOW_HALF_MS,
) -> bytes:
    """Encode anonymous feature frames into a Kotlin-compatible GZIP `.jvxfix` payload."""
    if isinstance(label, str):
        if label not in LABEL_NAME_TO_CODE:
            raise ValueError(f"Unknown label name: {label}")
        label_code = LABEL_NAME_TO_CODE[label]
    else:
        label_code = int(label)
        if label_code not in LABEL_CODE_TO_NAME:
            raise ValueError(f"Unknown label code: {label_code}")

    if len(schema_prefix) < 4:
        raise ValueError("schema_prefix must contain at least 4 bytes")
    if len(timestamps_ms) != len(features):
        raise ValueError("timestamps_ms and features must have equal length")

    sliced: list[tuple[int, tuple[float, ...]]] = []
    for ts, row in zip(timestamps_ms, features):
        if len(row) == num_channels and abs(int(ts) - int(center_timestamp_ms)) <= int(window_half_ms):
            sliced.append((int(ts), tuple(float(v) for v in row)))
    if not sliced:
        raise ValueError("No valid feature frames within +-window_half_ms of center_timestamp_ms")

    rec_struct = struct.Struct(f"<q{num_channels}f")
    buf = bytearray(HEADER_BYTES + len(sliced) * rec_struct.size)
    HEADER_STRUCT.pack_into(
        buf,
        0,
        JVXFIX_MAGIC,
        SCHEMA_VERSION,
        label_code,
        num_channels,
        len(sliced),
        int(center_timestamp_ms),
        schema_prefix[:4],
    )
    offset = HEADER_BYTES
    for ts, row in sliced:
        rec_struct.pack_into(buf, offset, ts, *row)
        offset += rec_struct.size

    out = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as gz:
        gz.write(buf)
    return out.getvalue()


def decode_jvxfix_bytes(
    compressed_bytes: bytes,
    *,
    expected_num_channels: int | None = NUM_CHANNELS,
    expected_schema_prefix: bytes | None = CHANNEL_SCHEMA_SHA256_PREFIX[:4],
) -> DecodedJvxFix:
    """Decode and strictly validate a `.jvxfix` binary payload."""
    raw = _decompress_bounded(compressed_bytes)
    if len(raw) < HEADER_BYTES:
        raise ValueError(f"Truncated .jvxfix header: {len(raw)} < {HEADER_BYTES} bytes")

    magic, version, label_code, num_channels, frame_count, center_ts_ms, schema_prefix = (
        HEADER_STRUCT.unpack_from(raw, 0)
    )
    if magic != JVXFIX_MAGIC:
        raise ValueError(f"Invalid .jvxfix magic: {magic!r}")
    if version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported .jvxfix schema version: {version}")
    if label_code not in LABEL_CODE_TO_NAME:
        raise ValueError(f"Unknown .jvxfix label code: {label_code}")
    if num_channels <= 0:
        raise ValueError(f"Invalid channel count: {num_channels}")
    if expected_num_channels is not None and num_channels != expected_num_channels:
        raise ValueError(f"Channel count mismatch: got {num_channels}, expected {expected_num_channels}")
    if frame_count <= 0:
        raise ValueError(f"Invalid frame count: {frame_count}")

    record_bytes = 8 + num_channels * 4
    expected_size = HEADER_BYTES + frame_count * record_bytes
    if len(raw) != expected_size:
        raise ValueError(f"Payload size mismatch: got {len(raw)} bytes, expected {expected_size}")

    if expected_schema_prefix is not None:
        if len(expected_schema_prefix) < 4:
            raise ValueError("expected_schema_prefix must contain at least 4 bytes")
        if schema_prefix != expected_schema_prefix[:4]:
            raise ValueError(
                f"Schema prefix mismatch: got {schema_prefix.hex()}, expected {expected_schema_prefix[:4].hex()}"
            )

    rec_struct = struct.Struct(f"<q{num_channels}f")
    timestamps: list[int] = []
    rows: list[tuple[float, ...]] = []
    offset = HEADER_BYTES
    for _ in range(frame_count):
        unpacked = rec_struct.unpack_from(raw, offset)
        timestamps.append(int(unpacked[0]))
        rows.append(tuple(float(v) for v in unpacked[1:]))
        offset += record_bytes

    label = LABEL_CODE_TO_NAME[label_code]
    sample_id = f"jvxfix_{hashlib.sha256(raw).hexdigest()[:12]}"
    return DecodedJvxFix(
        sample_id=sample_id,
        schema_version=version,
        label_code=label_code,
        label=label,
        interval_type=LABEL_TO_INTERVAL_TYPE[label],
        num_channels=num_channels,
        center_timestamp_ms=int(center_ts_ms),
        schema_prefix_hex=schema_prefix.hex(),
        timestamps_ms=tuple(timestamps),
        features=tuple(rows),
    )


def summarize_jvxfix(decoded: DecodedJvxFix) -> dict[str, Any]:
    """Build a zero-PII interval summary record from a decoded `.jvxfix` window."""
    start_ms = min(decoded.timestamps_ms)
    end_ms = max(decoded.timestamps_ms)
    duration_ms = max(0, end_ms - start_ms)

    non_finite = 0
    max_abs_hip = 0.0
    max_abs_ankle = 0.0
    for row in decoded.features:
        for val in row:
            if not math.isfinite(val):
                non_finite += 1
        if len(row) > 0 and math.isfinite(row[0]):
            max_abs_hip = max(max_abs_hip, abs(row[0]))
        if len(row) > 1 and math.isfinite(row[1]):
            max_abs_ankle = max(max_abs_ankle, abs(row[1]))

    return {
        "sample_id": decoded.sample_id,
        "interval_type": decoded.interval_type,
        "label": decoded.label,
        "label_code": decoded.label_code,
        "schema_version": decoded.schema_version,
        "num_channels": decoded.num_channels,
        "frame_count": len(decoded.features),
        "center_timestamp_ms": decoded.center_timestamp_ms,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_ms": duration_ms,
        "non_finite_values": non_finite,
        "max_abs_hip_bounce": round(max_abs_hip, 6),
        "max_abs_ankle_bounce": round(max_abs_ankle, 6),
    }


def collect_jvxfix_paths(inputs: list[Path]) -> list[Path]:
    """Expand files and directories into a deterministic sorted list of `.jvxfix` files."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw_p in inputs:
        p = Path(raw_p)
        if p.is_dir():
            for child in sorted(p.rglob("*.jvxfix")):
                resolved = child.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(child)
        elif p.is_file():
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(p)
        else:
            raise FileNotFoundError(f"Input path not found: {p}")
    return found


def ingest_paths(
    inputs: list[Path],
    *,
    strict_schema: bool = True,
    skip_invalid: bool = False,
) -> dict[str, Any]:
    """Ingest one or more `.jvxfix` files or directories into a clean zero-PII report."""
    paths = collect_jvxfix_paths(inputs)
    expected_ch = NUM_CHANNELS if strict_schema else None
    expected_prefix = CHANNEL_SCHEMA_SHA256_PREFIX[:4] if strict_schema else None

    intervals: list[dict[str, Any]] = []
    rejected = 0
    for path in paths:
        try:
            decoded = decode_jvxfix_bytes(
                path.read_bytes(),
                expected_num_channels=expected_ch,
                expected_schema_prefix=expected_prefix,
            )
            intervals.append(summarize_jvxfix(decoded))
        except Exception as exc:
            if not skip_invalid:
                raise
            rejected += 1
            print(
                f"[jvxfix] WARNING: skipped invalid file ({type(exc).__name__}: {exc})",
                file=sys.stderr,
                flush=True,
            )

    hard_negatives = [r for r in intervals if r["interval_type"] == "hard_negative"]
    missed_jumps = [r for r in intervals if r["interval_type"] == "missed_jump"]
    return {
        "schema_version": SCHEMA_VERSION,
        "total_files": len(paths),
        "accepted_count": len(intervals),
        "rejected_count": rejected,
        "hard_negative_count": len(hard_negatives),
        "missed_jump_count": len(missed_jumps),
        "hard_negatives": hard_negatives,
        "missed_jumps": missed_jumps,
        "intervals": intervals,
    }


def write_summary_json(report: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return out_path


def write_summary_csv(intervals: list[dict[str, Any]], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
            writer.writeheader()
            for row in intervals:
                writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="One or more .jvxfix files or directories containing .jvxfix files",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional output path for zero-PII JSON summary")
    parser.add_argument("--csv-out", type=Path, default=None, help="Optional output path for interval summary CSV")
    parser.add_argument(
        "--no-strict-schema",
        action="store_true",
        help="Allow non-current channel counts or schema prefixes during inspection",
    )
    parser.add_argument(
        "--skip-invalid",
        action="store_true",
        help="Skip corrupt or incompatible .jvxfix files instead of failing fast",
    )
    args = parser.parse_args(argv)

    report = ingest_paths(
        args.inputs,
        strict_schema=not args.no_strict_schema,
        skip_invalid=args.skip_invalid,
    )
    if args.json_out is not None:
        write_summary_json(report, args.json_out)
    if args.csv_out is not None:
        write_summary_csv(report["intervals"], args.csv_out)

    print(
        f"[jvxfix] ingested={report['accepted_count']}/{report['total_files']} "
        f"(hard_negative={report['hard_negative_count']}, missed_jump={report['missed_jump_count']}, "
        f"rejected={report['rejected_count']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
