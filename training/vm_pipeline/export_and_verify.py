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
    assert len(raw_jvx) >= 22, f"JVX9 payload too small: {len(raw_jvx)} bytes"
    assert raw_jvx[:4] == b"JVX9", f"Invalid JVX9 magic: {raw_jvx[:4]!r}"
    ver, in_ch, out_ch, n_blocks, hid = struct.unpack_from("<HHHHH", raw_jvx, 4)
    file_hash = raw_jvx[14:22]
    assert ver == 1 and in_ch == NUM_CHANNELS and out_ch == 19, (
        f"Unexpected JVX9 header: ver={ver}, in={in_ch}, out={out_ch}, blk={n_blocks}, h={hid}"
    )
    assert 1 <= n_blocks <= 10 and 1 <= hid <= 512, (
        f"Unsupported JVX9 geometry: blk={n_blocks}, h={hid}"
    )
    assert file_hash == CHANNEL_SCHEMA_SHA256_PREFIX, "JVX9 schema hash mismatch"

    expected_floats = (
        2 * in_ch
        + hid * in_ch + hid
        + n_blocks * (hid * 3 + hid + hid * 5 + hid + hid * hid + hid)
        + out_ch * hid + out_ch
    )
    expected_bytes = 22 + expected_floats * 4
    assert len(raw_jvx) == expected_bytes, (
        f"JVX9 payload size mismatch: actual={len(raw_jvx)} != expected={expected_bytes} bytes"
    )
    payload_floats = np.frombuffer(raw_jvx, dtype="<f4", offset=22, count=expected_floats)
    assert np.isfinite(payload_floats).all(), "JVX9 contains non-finite normalization or weight floats"
    norm_std = payload_floats[in_ch : 2 * in_ch]
    assert (norm_std >= 1e-4).all(), f"JVX9 norm_std contains values < 1e-4: min={float(norm_std.min())}"

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    assert input_name == "features", f"ONNX v20 input name mismatch: {input_name!r} != 'features'"
    assert output_name == "logits", f"ONNX v20 output name mismatch: {output_name!r} != 'logits'"

    # Always verify dynamic T=1 edge case required by Android StudioOnnxTemporalCore
    x_t1 = np.zeros((1, 1, NUM_CHANNELS), dtype=np.float32)
    logits_t1 = sess.run([output_name], {input_name: x_t1})[0]
    assert logits_t1.shape == (1, 1, 19) and np.isfinite(logits_t1).all(), (
        f"ONNX v20 T=1 dynamic shape check failed: shape={logits_t1.shape}"
    )

    if golden_path is not None and golden_path.exists():
        golden = json.loads(golden_path.read_text(encoding="utf-8"))
        x = np.array(golden["raw_features"], dtype=np.float32)[None, :, :]
        logits = sess.run([output_name], {input_name: x})[0][0]
        assert logits.shape == (x.shape[1], 19) and np.isfinite(logits).all(), (
            f"ONNX v20 golden output invalid: shape={logits.shape}"
        )
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -16, 16)))
        diff = float(np.max(np.abs(probs - np.array(golden["studio_onnx_probs"], dtype=np.float32))))
        assert diff <= 1e-4, f"ONNX v20 golden diff {diff} > 1e-4"
        print(f"VERIFIED OK: JVX9(v{ver}, in={in_ch}, out={out_ch}, blk={n_blocks}, h={hid}) | ONNX v20 diff={diff:.2e}")
    else:
        x = np.zeros((1, 32, NUM_CHANNELS), dtype=np.float32)
        logits = sess.run([output_name], {input_name: x})[0]
        assert logits.shape == (1, 32, 19) and np.isfinite(logits).all(), "ONNX v20 forward check failed"
        print(f"VERIFIED OK: JVX9(v{ver}, in={in_ch}, out={out_ch}, blk={n_blocks}, h={hid}) | ONNX v20 smoke shape={logits.shape}")
    return 0


def verify_v22(models_dir: Path, golden_path: Path | None = None) -> int:
    """Verify AI Engine v22 JVX10 live binary (RG-LRU/minGRU) + Studio ModernTCN ONNX (<= 2.5 MB)."""
    jvx10_path = models_dir / "live_causal_v22.jvxmodel"
    onnx_ens_path = models_dir / "studio_ensemble_v20.onnx"
    onnx_single_path = models_dir / "studio_temporal_v20.onnx"
    onnx_path = onnx_ens_path if onnx_ens_path.exists() else onnx_single_path
    assert jvx10_path.exists(), f"Missing {jvx10_path}"
    assert onnx_path.exists(), f"Missing {onnx_ens_path} or {onnx_single_path}"

    raw_jvx = jvx10_path.read_bytes()
    assert len(raw_jvx) >= 24, f"JVX10 payload too small: {len(raw_jvx)} bytes"
    assert len(raw_jvx) <= 400 * 1024, f"JVX10 binary exceeds 400 KB Helio G85 Live cap: {len(raw_jvx)} bytes"
    assert raw_jvx[:4] == b"JV10", f"Invalid JVX10 magic: {raw_jvx[:4]!r}"
    ver, variant, in_ch, out_ch, n_layers, hid = struct.unpack_from("<HHHHHH", raw_jvx, 4)
    file_hash = raw_jvx[16:24]
    assert ver == 1 and variant in (1, 2) and in_ch == NUM_CHANNELS and out_ch == 19, (
        f"Unexpected JVX10 header: ver={ver}, var={variant}, in={in_ch}, out={out_ch}, L={n_layers}, h={hid}"
    )
    assert 1 <= n_layers <= 8 and 8 <= hid <= 256, (
        f"Unsupported JVX10 geometry: L={n_layers}, h={hid}"
    )
    assert file_hash == CHANNEL_SCHEMA_SHA256_PREFIX, "JVX10 schema hash mismatch"

    per_layer = hid + (hid * 4 + hid) + 3 * (hid * hid + hid) + hid
    expected_floats = 2 * in_ch + (hid * in_ch + hid) + n_layers * per_layer + hid + (out_ch * hid + out_ch)
    expected_bytes = 24 + expected_floats * 4
    assert len(raw_jvx) == expected_bytes, (
        f"JVX10 payload size mismatch: actual={len(raw_jvx)} != expected={expected_bytes} bytes"
    )
    payload_floats = np.frombuffer(raw_jvx, dtype="<f4", offset=24, count=expected_floats)
    assert np.isfinite(payload_floats).all(), "JVX10 contains non-finite normalization or weight floats"
    norm_std = payload_floats[in_ch : 2 * in_ch]
    assert (norm_std >= 1e-4).all(), f"JVX10 norm_std contains values < 1e-4: min={float(norm_std.min())}"

    onnx_size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    assert onnx_size_mb <= 2.5, f"Studio ONNX exceeds 2.5 MB gate: {onnx_size_mb:.2f} MB"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    assert input_name == "features", f"ONNX v22 input name mismatch: {input_name!r} != 'features'"
    assert output_name == "logits", f"ONNX v22 output name mismatch: {output_name!r} != 'logits'"

    for seq_len in (1, 192, 900):
        x_dyn = np.zeros((1, seq_len, NUM_CHANNELS), dtype=np.float32)
        logits_dyn = sess.run([output_name], {input_name: x_dyn})[0]
        assert logits_dyn.shape == (1, seq_len, 19) and np.isfinite(logits_dyn).all(), (
            f"ONNX v22 T={seq_len} dynamic shape check failed: shape={logits_dyn.shape}"
        )

    var_name = "RG-LRU" if variant == 1 else "minGRU"
    if golden_path is not None and golden_path.exists():
        golden = json.loads(golden_path.read_text(encoding="utf-8"))
        x = np.array(golden["raw_features"], dtype=np.float32)[None, :, :]
        logits = sess.run([output_name], {input_name: x})[0][0]
        assert logits.shape == (x.shape[1], 19) and np.isfinite(logits).all()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -16, 16)))
        diff = float(np.max(np.abs(probs - np.array(golden["studio_onnx_probs"], dtype=np.float32))))
        assert diff <= 1e-4, f"ONNX v22 golden diff {diff} > 1e-4"
        print(
            f"VERIFIED OK: JVX10({var_name}, v{ver}, in={in_ch}, out={out_ch}, L={n_layers}, h={hid}, "
            f"{len(raw_jvx)/1024:.1f}KB) | ONNX v22 ({onnx_size_mb:.2f}MB) diff={diff:.2e}"
        )
    else:
        print(
            f"VERIFIED OK: JVX10({var_name}, v{ver}, in={in_ch}, out={out_ch}, L={n_layers}, h={hid}, "
            f"{len(raw_jvx)/1024:.1f}KB) | ONNX v22 ({onnx_size_mb:.2f}MB) T=1/192/900 OK"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=("v18", "v20", "v22"), default="v18")
    parser.add_argument("--models-dir", default="app/src/main/assets/models")
    parser.add_argument("--golden", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.version == "v22":
        golden = Path(args.golden) if args.golden else Path("app/src/test/resources/golden_vectors_v22.json")
        return verify_v22(Path(args.models_dir), golden)
    if args.version == "v20":
        golden = Path(args.golden) if args.golden else Path("app/src/test/resources/golden_vectors_v20.json")
        return verify_v20(Path(args.models_dir), golden)
    golden = Path(args.golden) if args.golden else Path("app/src/test/resources/golden_vectors_v18.json")
    return verify(Path(args.models_dir), golden)


if __name__ == "__main__":
    sys.exit(main())
