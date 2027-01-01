"""Regression coverage for verification gates using isolated build output."""
import json
import subprocess
import tempfile
import unittest
import contextlib
import io
from unittest import mock
from pathlib import Path
import check_zero_gc
import verify_schema_parity


SCRIPT = Path(__file__).resolve().with_name("verify_gradle.sh")


class TestVerificationGates(unittest.TestCase):
    def test_schema_rejects_missing_consumer_and_reports_numerical_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            consumer = Path(tmp) / "consumer.py"
            consumer.write_text("from extract_poses import NUM_CHANNELS\n")
            with mock.patch.multiple(
                verify_schema_parity, PY_TRAIN_CANDIDATES=[consumer], PY_EXPORT=consumer,
                parse_kotlin_channels=lambda _: (1, ["hip"]),
                parse_python_channels=lambda _: ["hip"],
            ):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    self.assertEqual(verify_schema_parity.main(), 0)
                self.assertIn("NUMERICAL TRANSFORM PARITY NOT CHECKED", output.getvalue())
                with mock.patch.object(verify_schema_parity, "PY_EXPORT", Path(tmp) / "missing.py"):
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(verify_schema_parity.main(), 1)

    def test_layer1_contract_catches_bound_and_minivar_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kt_file = root / "KinematicSignalExtractor.kt"
            kt_file.write_text(
                "const val NUM_CHANNELS = 1\n"
                'val CHANNEL_NAMES: Array<String> = arrayOf("hipMidYNorm")\n'
                "fun f(ch: FloatArray, x: Float) {\n"
                "    ch[0] = x.coerceIn(-2f, 2f)\n"
                "}\n",
                encoding="utf-8",
            )
            mvp_file = root / "MiniVarPanel.kt"
            mvp_file.write_text("object MiniVarPanel { const val CROP_SIZE = 128 }\n", encoding="utf-8")
            jni_file = root / "JumpvexNativeBridge.kt"
            jni_file.write_text("object B { external fun nativeFoo() }\n", encoding="utf-8")
            prod_root = root / "prod"
            (prod_root / "sensors").mkdir(parents=True)
            (prod_root / "sensors/Imu.kt").write_text("val s = Sensor.TYPE_GRAVITY\n", encoding="utf-8")

            contract = {
                "jvf8_channels": [
                    {"index": 0, "name": "hipMidYNorm", "min": -3.0, "max": 3.0},
                ],
                "mini_var_panel": {
                    "source_file": str(mvp_file),
                    "constants": {"CROP_SIZE": 96},
                },
                "rust_jni_bridge": {
                    "source_file": str(jni_file),
                    "external_functions": ["nativeFoo"],
                },
                "hardware_inputs": {
                    "android_sensors": [{"type": "Sensor.TYPE_GRAVITY", "sources": ["sensors/Imu.kt"]}],
                },
            }
            errors, _ = verify_schema_parity.validate_layer1_contract(
                contract, ["hipMidYNorm"], kt_file=kt_file, prod_root=prod_root
            )
            self.assertTrue(any("bound drift" in e for e in errors), errors)
            self.assertTrue(any("CROP_SIZE" in e for e in errors), errors)

    def test_layer4_wiring_catches_new_orphan_and_write_only_ui_without_comment_fp(self):
        with tempfile.TemporaryDirectory() as tmp:
            prod = Path(tmp) / "prod"
            tests = Path(tmp) / "tests"
            (prod / "ui").mkdir(parents=True)
            (prod / "ai").mkdir(parents=True)
            tests.mkdir(parents=True)

            vm = prod / "ui/JumpRopeViewModel.kt"
            vm.write_text(
                "data class JumpRopeUiState(\n"
                "    val wiredCount: Int = 0,\n"
                "    val leakedWriteOnly: Boolean = false,\n"
                ")\n"
                "class JumpRopeViewModel {\n"
                "    fun tick(s: JumpRopeUiState) = s.copy(wiredCount = 1, leakedWriteOnly = true)\n"
                "}\n",
                encoding="utf-8",
            )
            # Include /* and // inside strings to prove string-aware comment stripping avoids FPs
            screen = prod / "ui/JumpRopeScreen.kt"
            screen.write_text(
                'const val URL = "https://example.com/*not_a_comment*/"\n'
                "fun render(s: JumpRopeUiState): Int = s.wiredCount\n",
                encoding="utf-8",
            )
            ai_file = prod / "ai/SampleEngine.kt"
            ai_file.write_text(
                "data class SampleOut(\n"
                "    val usedScore: Float = 0f,\n"
                "    val brandNewOrphan: Float = 0f,\n"
                ")\n"
                "fun consume(o: SampleOut): Float = o.usedScore\n",
                encoding="utf-8",
            )

            contract = {
                "wiring_policy": {
                    "known_vm_internal_ui_state_fields": [],
                    "tracked_orphan_debt_fields": [],
                }
            }
            errors, report = verify_schema_parity.scan_layer4_wiring(
                contract, prod_root=prod, test_root=tests, viewmodel_file=vm
            )
            self.assertEqual(report["ui_state"]["wired_ui_fields"], 1)
            self.assertEqual(report["ui_state"]["write_only"], ["leakedWriteOnly"])
            self.assertIn("ai/SampleEngine.kt::SampleOut.brandNewOrphan", report["ai_video_structs"]["new_orphan_fields"])
            self.assertTrue(any("leakedWriteOnly" in e for e in errors), errors)
            self.assertTrue(any("brandNewOrphan" in e for e in errors), errors)

    def test_write_map_and_json_mode_on_live_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            map_out = Path(tmp) / "AI_IO_CONTRACT_MAP.md"
            with mock.patch.object(verify_schema_parity, "CONTRACT_MAP_FILE", map_out):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = verify_schema_parity.main(["--write-map", "--json"])
                self.assertEqual(rc, 0, buf.getvalue())
                payload = json.loads(buf.getvalue())
                self.assertEqual(payload["status"], "PASS")
                self.assertEqual(payload["layer1"]["channels_verified"], 24)
                self.assertEqual(payload["layer1"]["bounds_verified"], 24)
                md = map_out.read_text(encoding="utf-8")
                self.assertIn("Min-Section Readiness", md)
                self.assertIn("`hipMidYNorm`", md)
                self.assertIn("`elbowRelShoulderY`", md)

    def test_check_zero_gc_avoids_false_positives(self):
        self.assertFalse(check_zero_gc.has_interpolation('val url = "https://example.com" // cost is $price'))
        self.assertFalse(check_zero_gc.has_interpolation('val price = "\\$5"'))
        self.assertTrue(check_zero_gc.has_interpolation('val msg = "fps=$fps"'))

        with tempfile.TemporaryDirectory() as tmp:
            ui_file = Path(tmp) / "CameraPreviewScreen.kt"
            ui_file.write_text("class CameraPreviewScreen {\n    fun analyzeUi() { val x = listOf(1, 2) }\n}\n")
            self.assertEqual(check_zero_gc.lint_file(ui_file, {1, 2, 3}), [])

            hot_file = Path(tmp) / "CameraProcessor.kt"
            hot_file.write_text(
                "class CameraProcessor {\n"
                "    fun computeX(a: Float) =\n"
                "        if (a > 0f) {\n"
                "            a\n"
                "        } else {\n"
                "            0f\n"
                "        }\n"
                "    fun helper() { val ok = listOf(1) }\n"
                "}\n"
            )
            self.assertEqual(check_zero_gc.lint_file(hot_file, set(range(1, 10))), [])

    def test_check_zero_gc_hot_path_file_and_iterator_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            hot_dsp = Path(tmp) / "CustomDspModule.kt"
            hot_dsp.write_text(
                "// @HotPathFile\n"
                "class CustomDspModule {\n"
                "    private val scratch = FloatArray(64)\n"
                "    init { val warmup = listOf(1, 2) }\n"
                "    private fun blendHelper(items: List<Float>, n: Int) {\n"
                "        for (i in 0 until n) { scratch[i] = 0f }\n"
                "        for (i in scratch.indices) { scratch[i] = 1f }\n"
                "        for (v in items) { scratch[0] = v }\n"
                "        val bad = listOf(1, 2)\n"
                "    }\n"
                "}\n"
            )
            violations = check_zero_gc.lint_file(hot_dsp, set(range(1, 12)))
            self.assertEqual(len(violations), 2, violations)
            self.assertTrue(any(":8:" in v for v in violations), violations)
            self.assertTrue(any(":9:" in v for v in violations), violations)

    def test_all_skipped_is_rejected_but_executed_test_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gradlew = root / "gradlew"
            for skipped, expected in ((1, 1), (0, 0)):
                gradlew.write_text(
                    "#!/bin/bash\nmkdir -p app/build/test-results/testDebugUnitTest\n"
                    "cat > app/build/test-results/testDebugUnitTest/TEST-case.xml <<'XML'\n"
                    f'<testsuite tests="1" failures="0" errors="0" skipped="{skipped}"/>\n'
                    "XML\necho 'BUILD SUCCESSFUL'\n"
                )
                gradlew.chmod(0o755)
                result = subprocess.run(
                    ["bash", str(SCRIPT), "--no-learn", "GateTest"], cwd=root,
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)


    def test_layer1_catches_python_bound_rust_export_and_asset_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kt = root / "KinematicSignalExtractor.kt"
            kt.write_text(
                "const val NUM_CHANNELS = 1\n"
                "val CHANNEL_NAMES: Array<String> = arrayOf(\"hipMidYNorm\")\n"
                "ch[0] = v.coerceIn(-3f, 3f)\n"
            )
            py = root / "extract_poses.py"
            py.write_text("ch[0] = np.clip(v, -9.0, 9.0)\n")
            mvp = root / "MiniVarPanel.kt"
            mvp.write_text("const val CROP_SIZE = 96\n")
            jni_kt = root / "JumpvexNativeBridge.kt"
            jni_kt.write_text("external fun nativeFoo()\n")
            rust_lib = root / "lib.rs"
            rust_lib.write_text('pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeBar() {}\n')
            models_dir = root / "models"
            models_dir.mkdir()
            contract = {
                "jvf8_channels": [{"index": 0, "name": "hipMidYNorm", "min": -3.0, "max": 3.0}],
                "mini_var_panel": {"source_file": str(mvp), "constants": {"CROP_SIZE": 96}},
                "rust_jni_bridge": {"source_file": str(jni_kt), "external_functions": ["nativeFoo"]},
                "required_model_assets": ["missing_model.onnx"],
                "hardware_inputs": {"android_sensors": []},
            }
            errs, _ = verify_schema_parity.validate_layer1_contract(
                contract, ["hipMidYNorm"], kt_file=kt, py_file=py, prod_root=root, rust_lib=rust_lib, models_dir=models_dir
            )
            joined = "\n".join(errs)
            self.assertIn("Python bound drift", joined)
            self.assertIn("Rust JNI lib.rs export drift", joined)
            self.assertIn("Required model asset missing", joined)

    def test_check_map_detects_stale_contract_map(self):
        orig_map = verify_schema_parity.CONTRACT_MAP_FILE
        with tempfile.TemporaryDirectory() as tmp:
            stale = Path(tmp) / "AI_IO_CONTRACT_MAP.md"
            stale.write_text("# stale map\n", encoding="utf-8")
            verify_schema_parity.CONTRACT_MAP_FILE = stale
            try:
                rc = verify_schema_parity.main(["--check-map"])
                self.assertEqual(rc, 1)
            finally:
                verify_schema_parity.CONTRACT_MAP_FILE = orig_map

    def test_check_repo_sprawl_passes_on_clean_repo(self):
        errs = verify_schema_parity.check_repo_sprawl(Path("."))
        self.assertEqual(errs, [])

    def test_check_repo_sprawl_blocks_exp_runner_and_extra_harvest_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".github/workflows").mkdir(parents=True)
            (root / "training/vm_pipeline").mkdir(parents=True)
            (root / ".github/workflows/harvest-4ref-new-oneoff.yml").write_text("name: test\n")
            (root / "training/vm_pipeline/colab_cli_exp099_2fold.py").write_text("print(1)\n")
            (root / "training/vm_pipeline/gha_merge_extra_master_v2.py").write_text("print(1)\n")
            errs = verify_schema_parity.check_repo_sprawl(root)
            joined = "\n".join(errs)
            self.assertIn("AGENTS.md", joined)
            self.assertIn("harvest-4ref-new-oneoff.yml", joined)
            self.assertIn("colab_cli_exp099_2fold.py", joined)
            self.assertIn("gha_merge_extra_master_v2.py", joined)

    def test_check_repo_sprawl_blocks_root_folder_stray_file_and_scratch_sprawl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "AGENTS.md").write_text("# Agents\n")
            (root / ".gradle").mkdir()
            (root / "build").mkdir()
            (root / "scratch_cloud").mkdir()
            (root / "quick_fix.py").write_text("print(1)\n")
            (root / "temp_bundle.zip").write_bytes(b"PK")
            (root / ".agent/scripts").mkdir(parents=True)
            (root / ".agent/scripts/debug_tmp.py").write_text("x = 1\n")
            (root / "training/vm_pipeline").mkdir(parents=True)
            (root / "training/vm_pipeline/helper_copy.py").write_text("x = 1\n")
            errs = verify_schema_parity.check_repo_sprawl(root)
            joined = "\n".join(errs)
            self.assertNotIn(".gradle", joined)
            self.assertNotIn("build/", joined)
            self.assertIn("scratch_cloud/", joined)
            self.assertIn("quick_fix.py", joined)
            self.assertIn("temp_bundle.zip", joined)
            self.assertIn(".agent/scripts/debug_tmp.py", joined)
            self.assertIn("training/vm_pipeline/helper_copy.py", joined)

    def test_multi_file_rust_scan_reads_sibling_modules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rust_dir = Path(tmp) / "src"
            rust_dir.mkdir(parents=True)
            lib_rs = rust_dir / "lib.rs"
            lib_rs.write_text("mod jni_bridge;\nmod py_bridge;\n", encoding="utf-8")
            (rust_dir / "jni_bridge.rs").write_text(
                'pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeSplitCheck() {}\n',
                encoding="utf-8",
            )
            (rust_dir / "py_bridge.rs").write_text(
                "m.add_function(wrap_pyfunction!(py_split_check, m)?)?;\n",
                encoding="utf-8",
            )
            self.assertEqual(verify_schema_parity.parse_rust_jni_exports(lib_rs), ["nativeSplitCheck"])
            self.assertEqual(verify_schema_parity.parse_rust_pyo3_exports(lib_rs), ["py_split_check"])

    def test_versionless_filename_ratchet_and_ui_layer_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "AGENTS.md").write_text("# Entrypoints\n", encoding="utf-8")
            # Legacy allowlisted versioned file should pass
            legacy_py = root / "training/vm_pipeline/train_v20.py"
            legacy_py.parent.mkdir(parents=True)
            legacy_py.write_text("# legacy\n", encoding="utf-8")
            # New versioned files (suffix and mid-name) must fail
            bad_rs = root / "app/src/main/rust/src/features_v10.rs"
            bad_rs.parent.mkdir(parents=True)
            bad_rs.write_text("// bad\n", encoding="utf-8")
            bad_py = root / "training/vm_pipeline/jvf9_extractor.py"
            bad_py.write_text("# bad\n", encoding="utf-8")
            # Strict zero-exception ui/ guard: no ui/ file may reference JumpvexNativeBridge
            self.assertEqual(verify_schema_parity.TEMP_UI_NATIVE_BRIDGE_ALLOWLIST, set())
            ui_root = root / "app/src/main/java/com/jumpropeai/ui"
            ui_root.mkdir(parents=True)
            (ui_root / "CleanScreen.kt").write_text(
                "import com.jumpropeai.ai.signal.KinematicSignalExtractor\n",
                encoding="utf-8",
            )
            (ui_root / "JumpRopeViewModel.kt").write_text(
                "import com.jumpropeai.nativebridge.JumpvexNativeBridge\n",
                encoding="utf-8",
            )
            (ui_root / "NewHudScreen.kt").write_text(
                "import com.jumpropeai.nativebridge.JumpvexNativeBridge\n",
                encoding="utf-8",
            )
            errs = verify_schema_parity.check_repo_sprawl(root)
            joined = "\n".join(errs)
            self.assertNotIn("train_v20.py", joined)
            self.assertIn("features_v10.rs", joined)
            self.assertIn("jvf9_extractor.py", joined)
            self.assertNotIn("CleanScreen.kt", joined)
            self.assertIn("JumpRopeViewModel.kt", joined)
            self.assertIn("NewHudScreen.kt", joined)

if __name__ == "__main__":
    unittest.main()
