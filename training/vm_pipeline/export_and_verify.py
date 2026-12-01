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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", default="app/src/main/assets/models")
    parser.add_argument("--golden", default="app/src/test/resources/golden_vectors_v18.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    return verify(Path(args.models_dir), Path(args.golden))


if __name__ == "__main__":
    sys.exit(main())
