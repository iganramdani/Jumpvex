"""Regression coverage for verification gates using isolated build output."""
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


if __name__ == "__main__":
    unittest.main()
