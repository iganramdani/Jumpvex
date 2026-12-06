#!/usr/bin/env python3
"""Collaboration tests verifying Jumpvex agent scripts work safely under Swarm concurrency."""
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EVOLVE_SRC = os.path.join(REPO_ROOT, ".agent", "scripts", "evolve_engine.py")
VERIFY_GRADLE_SRC = os.path.join(REPO_ROOT, ".agent", "scripts", "verify_gradle.sh")
CORE_RULES_SRC = os.path.join(REPO_ROOT, ".agent", "rules", "01-jumpvex-core.md")


class TestSwarmCollaboration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.sandbox = self.tmp.name
        self.scripts_dir = os.path.join(self.sandbox, ".agent", "scripts")
        self.skills_dir = os.path.join(self.sandbox, ".agent", "skills")
        os.makedirs(self.scripts_dir, exist_ok=True)
        for skill in ("jumpvex-dsp-hardware", "jumpvex-android-ui"):
            d = os.path.join(self.skills_dir, skill)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "SKILL.md"), "w", encoding="utf-8") as f:
                f.write(f"---\nname: {skill}\ndescription: sandbox\n---\n\n# {skill}\n")

        self.evolve_bin = os.path.join(self.scripts_dir, "evolve_engine.py")
        self.verify_bin = os.path.join(self.scripts_dir, "verify_gradle.sh")
        shutil.copy2(EVOLVE_SRC, self.evolve_bin)
        shutil.copy2(VERIFY_GRADLE_SRC, self.verify_bin)

        self.mem_path = os.path.join(self.sandbox, ".agent", "MEMORY.md")
        with open(self.mem_path, "w", encoding="utf-8") as f:
            f.write(
                "# Jumpvex Long-Term Memory\n"
                "## Invariants & Traps\n"
                "- Zero-GC: pre-allocated arrays.\n"
                "## Learned (auto)\n"
            )

    def tearDown(self):
        self.tmp.cleanup()

    def test_parallel_swarm_workers_learn_and_promote_without_lost_writes(self):
        """Simulate 6 parallel Swarm workers writing lessons & promoting rules simultaneously."""
        procs = []
        for i in range(6):
            note = f"[SWARM-{i:02d}]: worker-{i} audio dsp guard verified"
            procs.append(
                subprocess.Popen(
                    [sys.executable, self.evolve_bin, "--learn", note],
                    cwd=self.sandbox,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        for p in procs:
            out, err = p.communicate(timeout=15)
            self.assertEqual(p.returncode, 0, f"learn failed: {out}\n{err}")

        with open(self.mem_path, encoding="utf-8") as f:
            mem = f.read()
        for i in range(6):
            self.assertIn(f"[SWARM-{i:02d}]: worker-{i} audio dsp guard verified", mem)

        # Now run 4 parallel promotions (including 1 duplicate) to verify lock + dedup
        promo_procs = []
        notes = [
            "[SWARM-00]: dsp rule alpha",
            "[SWARM-01]: dsp rule beta",
            "[SWARM-01]: dsp rule beta",  # intentional duplicate
            "[SWARM-02]: hud ui rule gamma",
        ]
        for note in notes:
            promo_procs.append(
                subprocess.Popen(
                    [sys.executable, self.evolve_bin, "--promote-skill", "auto", note],
                    cwd=self.sandbox,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        for p in promo_procs:
            out, err = p.communicate(timeout=15)
            self.assertEqual(p.returncode, 0, f"promote failed: {out}\n{err}")

        with open(os.path.join(self.skills_dir, "jumpvex-dsp-hardware", "SKILL.md"), encoding="utf-8") as f:
            dsp_skill = f.read()
        with open(os.path.join(self.skills_dir, "jumpvex-android-ui", "SKILL.md"), encoding="utf-8") as f:
            ui_skill = f.read()
        self.assertIn("[SWARM-00]: dsp rule alpha", dsp_skill)
        self.assertEqual(dsp_skill.count("[SWARM-01]: dsp rule beta"), 1)
        self.assertIn("[SWARM-02]: hud ui rule gamma", ui_skill)

    def test_verify_gradle_serializes_parallel_swarm_workers_and_skips_auto_learn(self):
        """Simulate 2 Swarm workers running verify_gradle.sh concurrently against a mock ./gradlew."""
        gradlew = os.path.join(self.sandbox, "gradlew")
        with open(gradlew, "w", encoding="utf-8") as f:
            f.write(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "TEST_NAME=\"$4\"\n"
                "XML_DIR=\"app/build/test-results/testDebugUnitTest\"\n"
                "mkdir -p \"$XML_DIR\"\n"
                "sleep 0.2\n"
                "if [ \"$TEST_NAME\" = \"FailWorkerTest\" ]; then\n"
                "  cat >\"$XML_DIR/TEST-Fail.xml\" <<'XML'\n"
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
                "<testsuite name=\"FailWorkerTest\" tests=\"1\" failures=\"1\" errors=\"0\">\n"
                "  <testcase classname=\"FailWorkerTest\" name=\"testBoom\"><failure message=\"boom\"/></testcase>\n"
                "</testsuite>\n"
                "XML\n"
                "  echo \"BUILD FAILED\"\n"
                "  exit 1\n"
                "fi\n"
                "cat >\"$XML_DIR/TEST-${TEST_NAME}.xml\" <<XML\n"
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
                "<testsuite name=\"${TEST_NAME}\" tests=\"1\" failures=\"0\" errors=\"0\">\n"
                "  <testcase classname=\"${TEST_NAME}\" name=\"testOk\"/>\n"
                "</testsuite>\n"
                "XML\n"
                "echo \"BUILD SUCCESSFUL\"\n"
            )
        os.chmod(gradlew, os.stat(gradlew).st_mode | stat.S_IEXEC)

        # Launch 2 passing Swarm workers in parallel; flock must serialize them cleanly
        p1 = subprocess.Popen(
            ["bash", self.verify_bin, "--swarm-worker", "WorkerATest"],
            cwd=self.sandbox,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        p2 = subprocess.Popen(
            ["bash", self.verify_bin, "--swarm-worker", "WorkerBTest"],
            cwd=self.sandbox,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        out1, err1 = p1.communicate(timeout=15)
        out2, err2 = p2.communicate(timeout=15)
        self.assertEqual(p1.returncode, 0, f"WorkerA failed: {out1}\n{err1}")
        self.assertEqual(p2.returncode, 0, f"WorkerB failed: {out2}\n{err2}")
        self.assertIn("VERIFY_GRADLE PASS", out1)
        self.assertIn("VERIFY_GRADLE PASS", out2)

        # A failing Swarm worker must NOT mutate MEMORY.md
        with open(self.mem_path, encoding="utf-8") as f:
            mem_before = f.read()
        env = os.environ.copy()
        env["JUMPVEX_SWARM_WORKER"] = "1"
        p_fail = subprocess.run(
            ["bash", self.verify_bin, "FailWorkerTest"],
            cwd=self.sandbox,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(p_fail.returncode, 0)
        with open(self.mem_path, encoding="utf-8") as f:
            mem_after = f.read()
        self.assertEqual(mem_before, mem_after, "Swarm worker should not auto-mutate MEMORY.md")

    def test_core_rules_define_swarm_coordinator_worker_contract(self):
        with open(CORE_RULES_SRC, encoding="utf-8") as f:
            rules = f.read()
        self.assertIn("Swarm Mode", rules)
        self.assertIn("Coordinator", rules)
        self.assertIn("--swarm-worker", rules)


if __name__ == "__main__":
    unittest.main()
