#!/usr/bin/env python3
"""
Jumpvex AI Engine v18 — Export & Cross-Runtime Verification CLI.
Verifies `live_causal_v18.jvxmodel` header/schema hash, `studio_temporal_v18.onnx` ONNX Runtime
execution, and `golden_vectors_v18.json` parity (`atol <= 1e-4`).
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from extract_poses import CHANNEL_SCHEMA_SHA256_PREFIX, NUM_CHANNELS


def verify(models_dir: Path, golden_path: Path) -> int:
    jvx8_path = models_dir / "live_causal_v18.jvxmodel"
    onnx_path = models_dir / "studio_temporal_v18.onnx"
    assert jvx8_path.exists(), f"Missing {jvx8_path}"
    assert onnx_path.exists(), f"Missing {onnx_path}"
    assert golden_path.exists(), f"Missing {golden_path}"

    raw_jvx = jvx8_path.read_bytes()
    assert raw_jvx[:4] == b"JVX8", "Invalid JVX8 magic"
    ver, in_ch, out_ch, n_blocks, hid = struct.unpack_from("<HHHHH", raw_jvx, 4)
    file_hash = raw_jvx[14:22]
    assert ver == 2 and in_ch == NUM_CHANNELS and out_ch == 19
    assert file_hash == CHANNEL_SCHEMA_SHA256_PREFIX, "JVX8 schema hash mismatch"

    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    x = np.array(golden["raw_features"], dtype=np.float32)[None, :, :]
    exp_onnx = np.array(golden["studio_onnx_probs"], dtype=np.float32)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    logits = sess.run(["logits"], {"features": x})[0][0]
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -16, 16)))
    diff = float(np.max(np.abs(probs - exp_onnx)))
    assert diff <= 1e-4, f"ONNX golden diff {diff} > 1e-4"
    print(f"VERIFIED OK: JVX8(v{ver}, in={in_ch}, out={out_ch}, blk={n_blocks}, h={hid}) | ONNX diff={diff:.2e}")
    return 0


def verify_v20(models_dir: Path, golden_path: Path | None = None) -> int:
    jvx9_path = models_dir / "live_causal_v20.jvxmodel"
    onnx_path = models_dir / "studio_temporal_v20.onnx"
    assert jvx9_path.exists(), f"Missing {jvx9_path}"
    assert onnx_path.exists(), f"Missing {onnx_path}"

    raw_jvx = jvx9_path.read_bytes()
    assert raw_jvx[:4] == b"JVX9", f"Invalid JVX9 magic: {raw_jvx[:4]!r}"
    ver, in_ch, out_ch, n_blocks, hid = struct.unpack_from("<HHHHH", raw_jvx, 4)
    file_hash = raw_jvx[14:22]
    assert ver == 1 and in_ch == NUM_CHANNELS and out_ch == 19, (
        f"Unexpected JVX9 header: ver={ver}, in={in_ch}, out={out_ch}, blk={n_blocks}, h={hid}"
    )
    assert file_hash == CHANNEL_SCHEMA_SHA256_PREFIX, "JVX9 schema hash mismatch"

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    if golden_path is not None and golden_path.exists():
        golden = json.loads(golden_path.read_text(encoding="utf-8"))
        x = np.array(golden["raw_features"], dtype=np.float32)[None, :, :]
        logits = sess.run(None, {input_name: x})[0][0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -16, 16)))
        diff = float(np.max(np.abs(probs - np.array(golden["studio_onnx_probs"], dtype=np.float32))))
        assert diff <= 1e-4, f"ONNX v20 golden diff {diff} > 1e-4"
        print(f"VERIFIED OK: JVX9(v{ver}, in={in_ch}, out={out_ch}) | ONNX v20 diff={diff:.2e}")
    else:
        x = np.zeros((1, 32, NUM_CHANNELS), dtype=np.float32)
        logits = sess.run(None, {input_name: x})[0]
        assert logits.shape == (1, 32, 19) and np.isfinite(logits).all(), "ONNX v20 forward check failed"
        print(f"VERIFIED OK: JVX9(v{ver}, in={in_ch}, out={out_ch}) | ONNX v20 smoke shape={logits.shape}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=("v18", "v20"), default="v18")
    parser.add_argument("--models-dir", default="app/src/main/assets/models")
    parser.add_argument("--golden", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.version == "v20":
        golden = Path(args.golden) if args.golden else Path("app/src/test/resources/golden_vectors_v20.json")
        return verify_v20(Path(args.models_dir), golden)
    golden = Path(args.golden) if args.golden else Path("app/src/test/resources/golden_vectors_v18.json")
    return verify(Path(args.models_dir), golden)


if __name__ == "__main__":
    sys.exit(main())
