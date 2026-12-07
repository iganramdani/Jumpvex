"""Regression coverage for verification gates using isolated build output."""
import subprocess
import tempfile
import unittest
import contextlib
import io
from unittest import mock
from pathlib import Path
import verify_schema_parity


SCRIPT = Path(__file__).resolve().with_name("verify_gradle.sh")


class TestVerificationGates(unittest.TestCase):
    def test_schema_rejects_missing_consumer_and_reports_numerical_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            consumer = Path(tmp) / "consumer.py"
            consumer.write_text("from extract_poses import NUM_CHANNELS\n")
            with mock.patch.multiple(
                verify_schema_parity, PY_TRAIN=consumer, PY_EXPORT=consumer,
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
