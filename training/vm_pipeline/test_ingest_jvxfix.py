import csv
import gzip
import io
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest_jvxfix as jvx
from extract_poses import CHANNEL_SCHEMA_SHA256_PREFIX, NUM_CHANNELS


def _build_stream(total_ms: int = 10_000, step_ms: int = 33) -> tuple[list[int], list[list[float]]]:
    timestamps: list[int] = []
    features: list[list[float]] = []
    count = (total_ms // step_ms) + 1
    for i in range(count):
        ts = i * step_ms
        phase = (ts / 1000.0) * 4.0 * math.pi
        row = [0.0] * NUM_CHANNELS
        for c in range(4):
            row[c] = float(math.sin(phase + c * 0.25) * 0.5)
        timestamps.append(ts)
        features.append(row)
    return timestamps, features


class IngestJvxFixTests(unittest.TestCase):
    def test_header_and_record_size_match_kotlin_contract(self):
        self.assertEqual(jvx.HEADER_BYTES, 32)
        self.assertEqual(jvx.SCHEMA_VERSION, 1)
        self.assertEqual(jvx.WINDOW_HALF_MS, 1_500)
        self.assertEqual(8 + NUM_CHANNELS * 4, 104)

    def test_round_trip_slices_window_and_preserves_channels(self):
        ts_all, feat_all = _build_stream()
        center_ms = 5_000
        blob = jvx.encode_jvxfix_bytes(ts_all, feat_all, center_ms, "missed_jump")
        self.assertLessEqual(len(blob), 6144)

        decoded = jvx.decode_jvxfix_bytes(blob)
        self.assertEqual(decoded.schema_version, 1)
        self.assertEqual(decoded.label, "missed_jump")
        self.assertEqual(decoded.label_code, 1)
        self.assertEqual(decoded.interval_type, "missed_jump")
        self.assertEqual(decoded.num_channels, NUM_CHANNELS)
        self.assertEqual(decoded.center_timestamp_ms, center_ms)
        self.assertEqual(decoded.schema_prefix_hex, CHANNEL_SCHEMA_SHA256_PREFIX[:4].hex())
        self.assertGreater(len(decoded.features), 80)
        self.assertLess(len(decoded.features), 100)

        by_ts = dict(zip(ts_all, feat_all))
        for ts, row in zip(decoded.timestamps_ms, decoded.features):
            self.assertLessEqual(abs(ts - center_ms), 1_500)
            self.assertEqual(len(row), NUM_CHANNELS)
            for c in range(NUM_CHANNELS):
                self.assertAlmostEqual(row[c], by_ts[ts][c], places=5)

    def test_decode_rejects_corrupt_truncated_bad_schema_and_gzip_bomb(self):
        with self.assertRaises(ValueError):
            jvx.decode_jvxfix_bytes(b"")
        with self.assertRaises(Exception):
            jvx.decode_jvxfix_bytes(b"\x01\x02\x03\x04\x05")

        ts_all, feat_all = _build_stream()
        valid = jvx.encode_jvxfix_bytes(ts_all, feat_all, 5_000, "false_positive")

        # Truncated gzip stream
        with self.assertRaises(Exception):
            jvx.decode_jvxfix_bytes(valid[: len(valid) // 2])

        # Wrong schema prefix rejected under strict validation
        bad_prefix = jvx.encode_jvxfix_bytes(
            ts_all, feat_all, 5_000, "false_positive", schema_prefix=b"\x00\x01\x02\x03"
        )
        with self.assertRaisesRegex(ValueError, "Schema prefix mismatch"):
            jvx.decode_jvxfix_bytes(bad_prefix)

        # Wrong magic rejected
        raw = bytearray(gzip.decompress(valid))
        raw[0:4] = b"NOPE"
        with self.assertRaisesRegex(ValueError, "Invalid .jvxfix magic"):
            jvx.decode_jvxfix_bytes(gzip.compress(bytes(raw)))

        # Unsupported version rejected
        raw_v = bytearray(gzip.decompress(valid))
        struct.pack_into("<i", raw_v, 4, 99)
        with self.assertRaisesRegex(ValueError, "Unsupported .jvxfix schema version"):
            jvx.decode_jvxfix_bytes(gzip.compress(bytes(raw_v)))

        # Unknown label code rejected
        raw_l = bytearray(gzip.decompress(valid))
        struct.pack_into("<i", raw_l, 8, 7)
        with self.assertRaisesRegex(ValueError, "Unknown .jvxfix label code"):
            jvx.decode_jvxfix_bytes(gzip.compress(bytes(raw_l)))

        # GZIP bomb (> 256 KB decompressed) rejected
        bomb_buf = io.BytesIO()
        with gzip.GzipFile(fileobj=bomb_buf, mode="wb") as gz:
            gz.write(b"\x00" * (jvx.MAX_DECOMPRESSED_BYTES + 1024))
        with self.assertRaisesRegex(ValueError, "limit"):
            jvx.decode_jvxfix_bytes(bomb_buf.getvalue())

    def test_cli_ingestion_writes_zero_pii_json_and_csv(self):
        ts_all, feat_all = _build_stream()
        fp_blob = jvx.encode_jvxfix_bytes(ts_all, feat_all, 4_000, "false_positive")
        mj_blob = jvx.encode_jvxfix_bytes(ts_all, feat_all, 6_000, "missed_jump")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Put a deliberate PII-like folder/filename to confirm zero path leakage in outputs
            pii_dir = root / "user_john_doe_phone_12345"
            pii_dir.mkdir()
            (pii_dir / "Jumpvex_Fix_false_positive_4000.jvxfix").write_bytes(fp_blob)
            (pii_dir / "Jumpvex_Fix_missed_jump_6000.jvxfix").write_bytes(mj_blob)
            (pii_dir / "corrupt.jvxfix").write_bytes(b"not-a-gzip")

            json_out = root / "out" / "summary.json"
            csv_out = root / "out" / "intervals.csv"

            rc = jvx.main([
                str(pii_dir),
                "--json-out", str(json_out),
                "--csv-out", str(csv_out),
                "--skip-invalid",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(json_out.is_file())
            self.assertTrue(csv_out.is_file())

            json_text = json_out.read_text(encoding="utf-8")
            csv_text = csv_out.read_text(encoding="utf-8")
            for forbidden in ("john_doe", "12345", "Jumpvex_Fix_", str(pii_dir)):
                self.assertNotIn(forbidden, json_text)
                self.assertNotIn(forbidden, csv_text)

            report = json.loads(json_text)
            self.assertEqual(report["total_files"], 3)
            self.assertEqual(report["accepted_count"], 2)
            self.assertEqual(report["rejected_count"], 1)
            self.assertEqual(report["hard_negative_count"], 1)
            self.assertEqual(report["missed_jump_count"], 1)
            self.assertEqual(report["hard_negatives"][0]["center_timestamp_ms"], 4_000)
            self.assertEqual(report["missed_jumps"][0]["center_timestamp_ms"], 6_000)

            with csv_out.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["interval_type"] for r in rows}, {"hard_negative", "missed_jump"})
            for row in rows:
                self.assertTrue(row["sample_id"].startswith("jvxfix_"))
                self.assertEqual(int(row["num_channels"]), NUM_CHANNELS)
                self.assertGreater(int(row["duration_ms"]), 2_500)


if __name__ == "__main__":
    unittest.main()
