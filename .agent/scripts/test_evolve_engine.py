#!/usr/bin/env python3
"""Unit tests for Jumpvex evolve_engine.py using isolated TemporaryDirectory sandboxes."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evolve_engine  # noqa: E402


class TestEvolveEngine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.agent_dir = os.path.join(self.root, ".agent")
        self.skills_root = os.path.join(self.agent_dir, "skills")
        self.mem_path = os.path.join(self.agent_dir, "MEMORY.md")
        self.state_path = os.path.join(self.agent_dir, "STATE.md")
        self.xml_dir = os.path.join(self.root, "app", "build", "test-results", "testDebugUnitTest")
        os.makedirs(self.skills_root, exist_ok=True)
        os.makedirs(self.xml_dir, exist_ok=True)

        with open(self.mem_path, "w", encoding="utf-8") as f:
            f.write(
                "# Jumpvex Long-Term Memory\n"
                "## Invariants & Traps\n"
                "- Zero-GC: pre-allocated arrays.\n"
                "- Schema: 20 channels.\n"
                "## Learned (auto)\n"
            )

        for name in (
            "jumpvex-dsp-hardware",
            "jumpvex-android-ui",
            "jumpvex-release-security",
            "jumpvex-github-growth",
        ):
            d = os.path.join(self.skills_root, name)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "SKILL.md"), "w", encoding="utf-8") as f:
                f.write(f"---\nname: {name}\ndescription: test\n---\n\n# {name}\n")

        self.patcher = mock.patch.multiple(
            evolve_engine,
            ROOT=self.root,
            MEM=self.mem_path,
            STATE=self.state_path,
            SKILLS_ROOT=self.skills_root,
            XMLS=os.path.join(self.xml_dir, "TEST-*.xml"),
        )
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        self.tmp.cleanup()

    def _write_failing_xml(self, filename="TEST-Sample.xml", classname="com.jumpropeai.SampleTest", name="testFail", message="drift > 40ms"):
        xml_path = os.path.join(self.xml_dir, filename)
        with open(xml_path, "w", encoding="utf-8") as f:
            f.write(
                '<?xml version="1.0" encoding="UTF-8"?>'
                f'<testsuite name="{classname}" tests="1" failures="1" errors="0">'
                f'<testcase classname="{classname}" name="{name}">'
                f'<failure message="{message}">{message}</failure>'
                "</testcase></testsuite>"
            )

    def test_learn_explicit_note_not_dropped_when_xml_failures_exist(self):
        self._write_failing_xml()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            added = evolve_engine.learn("[AI-05]: Py3.12 CI requires mediapipe==0.10.21")
        self.assertEqual(added, 1)
        mem = evolve_engine._read_text(self.mem_path)
        self.assertIn("[AI-05]: Py3.12 CI requires mediapipe==0.10.21", mem)
        self.assertIn("[Vision/Pose]", mem)
        self.assertNotIn("testFail", mem)

    def test_learn_without_note_harvests_xml_and_deduplicates(self):
        self._write_failing_xml(classname="com.jumpropeai.audio.StftTest", name="testAudioLag", message="audio lag > 45ms")
        buf1 = io.StringIO()
        with contextlib.redirect_stdout(buf1):
            added1 = evolve_engine.learn("")
        self.assertEqual(added1, 1)
        mem1 = evolve_engine._read_text(self.mem_path)
        self.assertIn("[DSP/Audio] x1 testAudioLag: audio lag > 45ms", mem1)

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            added2 = evolve_engine.learn("")
        self.assertEqual(added2, 0)
        self.assertIn("duplicate, skipped", buf2.getvalue())

    def test_learn_compacts_memory_to_max_lines(self):
        for i in range(70):
            with contextlib.redirect_stdout(io.StringIO()):
                evolve_engine.learn(f"[SIG-99]: unique lesson number {i} for audio dsp")
        lines = evolve_engine.read_mem()
        self.assertLessEqual(len(lines), evolve_engine.MAX)
        self.assertIn("unique lesson number 69", "\n".join(lines))
        self.assertNotIn("unique lesson number 0\n", "\n".join(lines))

    def test_promote_auto_and_aliases_route_to_canonical_skills_without_junk_dirs(self):
        long_rule = (
            "[SIG-07]: Reuse OrtSession across Studio runs, cache 20-ch features in MappedByteBuffer "
            ".jvxsidecar (JVXS), and route legacy Mali/Adreno/Helio GPUs to XNNPACK via SocGpuBlacklist "
            "without cold-start stalls."
        )
        self.assertGreater(len(long_rule), 110)

        cases = [
            ("auto", long_rule, "jumpvex-dsp-hardware"),
            ("auto", "[CAM-05]: Parabolic peak interpolation resolves Rope-to-Landing ms.", "jumpvex-dsp-hardware"),
            ("dsp", "[SIG-03]: Run 80 Hz wind HPF in Rust.", "jumpvex-dsp-hardware"),
            ("UI", "[UI-01]: Render 3D rope catenary arc in SkeletonStyleRenderer.", "jumpvex-android-ui"),
            ("privacy", "[SIG-08]: .jvxfix export requires explicit consent.", "jumpvex-release-security"),
            ("growth", "[REPO-01]: Keep README above-the-fold to 4 clean badges.", "jumpvex-github-growth"),
            ("foobar", "[CAM-04]: Gate OpticalRopeTracker luma contrast.", "jumpvex-dsp-hardware"),
        ]
        for dom, rule, expected_skill in cases:
            with contextlib.redirect_stdout(io.StringIO()):
                changed = evolve_engine.promote(dom, rule)
            self.assertTrue(changed)
            skill_text = evolve_engine._read_text(os.path.join(self.skills_root, expected_skill, "SKILL.md"))
            self.assertIn(rule, skill_text)

        self.assertFalse(os.path.exists(os.path.join(self.skills_root, "foobar")))

        # Case-insensitive & whitespace-normalized deduplication
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            changed_dup = evolve_engine.promote("DSP", "  [sig-03]:  run 80 hz wind hpf in rust. ")
        self.assertFalse(changed_dup)
        self.assertIn("duplicate, skipped", buf.getvalue())

    def test_promote_custom_jumpvex_prefix_scaffolds_new_skill(self):
        with contextlib.redirect_stdout(io.StringIO()):
            changed = evolve_engine.promote("jumpvex-custom-test", "[LAB-01]: Custom invariant rule.")
        self.assertTrue(changed)
        custom_md = os.path.join(self.skills_root, "jumpvex-custom-test", "SKILL.md")
        self.assertTrue(os.path.isfile(custom_md))
        text = evolve_engine._read_text(custom_md)
        self.assertIn("name: jumpvex-custom-test", text)
        self.assertIn("[LAB-01]: Custom invariant rule.", text)

    def test_context_stays_under_20_lines_and_shows_evolution_stats(self):
        with contextlib.redirect_stdout(io.StringIO()):
            evolve_engine.promote("auto", "[SIG-02]: Unify timestamps on elapsedRealtimeNanos.")
            evolve_engine.learn("[AI-05]: Py3.12 requires mediapipe==0.10.21")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            evolve_engine.context()
        lines = buf.getvalue().splitlines()
        self.assertLessEqual(len(lines), 20)
        output = buf.getvalue()
        self.assertIn("Evolution: skills=4 promoted=1 learned=1", output)
        self.assertIn("SKILLS (4):", output)
        self.assertIn("jumpvex-dsp-hardware", output)
        self.assertIn("Recent lessons:", output)
        self.assertIn("Py3.12 requires mediapipe==0.10.21", output)

    def test_status_reports_counts_and_state_coverage(self):
        with open(self.state_path, "w", encoding="utf-8") as f:
            f.write("- Completed IDs: [SIG-02], [SIG-03], [UI-01]\n")
        with contextlib.redirect_stdout(io.StringIO()):
            evolve_engine.promote("auto", "[SIG-02]: Timestamp sync rule.")
            evolve_engine.learn("[SIG-03]: Wind HPF rule.")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            evolve_engine.status()
        out = buf.getvalue()
        self.assertIn("Skills (4):", out)
        self.assertIn("Promoted rules: 1 | MEMORY.md learned: 1", out)
        self.assertIn("Covered IDs: 2/3", out)
        self.assertIn("Uncovered IDs: [UI-01]", out)

    def test_learn_preserves_up_to_150_chars_without_truncation(self):
        note = "[SIG-07]: Legacy Mali-G52/Adreno 3xx-612 & Helio G85 GPUs stall on MediaPipe GPU; force XNNPACK via SocGpuBlacklist."
        self.assertGreater(len(note), 110)
        self.assertLessEqual(len(note), 150)
        with contextlib.redirect_stdout(io.StringIO()):
            added = evolve_engine.learn(note)
        self.assertEqual(added, 1)
        self.assertIn("SocGpuBlacklist.", evolve_engine._read_text(self.mem_path))

    def test_promote_prunes_matching_learned_entry_from_memory(self):
        with contextlib.redirect_stdout(io.StringIO()):
            evolve_engine.learn("[SIG-07]: Force XNNPACK via SocGpuBlacklist on legacy GPUs.")
            evolve_engine.learn("[AI-05]: Keep mediapipe==0.10.21 for Py3.12 CI.")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            changed = evolve_engine.promote("auto", "[SIG-07]: Force XNNPACK via SocGpuBlacklist on legacy GPUs.")
        self.assertTrue(changed)
        self.assertIn("pruned 1 from MEMORY.md", buf.getvalue())
        mem = evolve_engine._read_text(self.mem_path)
        self.assertNotIn("[SIG-07]", mem)
        self.assertIn("[AI-05]", mem)

    def test_promote_preserves_other_lessons_with_same_id(self):
        with contextlib.redirect_stdout(io.StringIO()):
            evolve_engine.learn("[AI-08]: Preserve timestamp gaps.")
            evolve_engine.learn("[AI-08]: Correct dance source labels.")
            evolve_engine.promote("auto", "[AI-08]: Correct dance source labels.")
        mem = evolve_engine._read_text(self.mem_path)
        self.assertIn("[AI-08]: Preserve timestamp gaps.", mem)
        self.assertNotIn("Correct dance source labels.", mem)

    def test_all_eight_skills_resolution(self):
        cases = [
            ("auto", "MLOps: enforce active_config experiment_id before train-model.yml", "jumpvex-mlops"),
            ("auto", "[AI-09]: Optuna epoch tuning on train_v20.py", "jumpvex-training-pipeline"),
            ("auto", "export_and_verify.py JVX9 golden-vector atol mismatch", "jumpvex-model-export-parity"),
            ("auto", "[AI-08]: calibrate_ai08.py grouped CV StrictAcc regression", "jumpvex-cv-evaluation"),
            ("auto", "extract_poses.py 20-channel schema parity drift", "feature-schema-parity"),
            ("auto", "[CAM-02]: Camera2 LEGACY luma flicker on Helio G85", "jumpvex-dsp-hardware"),
            ("auto", "[UI-04]: Compose HUD Media3 orientation lock", "jumpvex-android-ui"),
            ("auto", "R8 proguard stripped JNI release APK signing", "jumpvex-release-security"),
            ("auto", "[REPO-01]: README badge and changelog SEO", "jumpvex-github-growth"),
        ]
        for alias, note, expected in cases:
            resolved = evolve_engine.resolve_skill_name(alias, note)
            self.assertEqual(resolved, expected, f"Expected {expected} for '{note}', got {resolved}")

    def test_dynamic_disk_skill_discovery_and_auto_yaml_match(self):
        new_skill_dir = os.path.join(self.skills_root, "jumpvex-thermal-profiler")
        os.makedirs(new_skill_dir, exist_ok=True)
        with open(os.path.join(new_skill_dir, "SKILL.md"), "w", encoding="utf-8") as f:
            f.write(
                "---\n"
                "name: jumpvex-thermal-profiler\n"
                "description: Thermal throttling, SoC temperature telemetry, battery drain, and DVFS governor tuning.\n"
                "---\n\n# Jumpvex Thermal Profiler\n"
            )
        discovered = evolve_engine.discover_available_skills()
        self.assertIn("jumpvex-thermal-profiler", discovered)
        self.assertEqual(evolve_engine.resolve_skill_name("thermal-profiler", ""), "jumpvex-thermal-profiler")
        self.assertEqual(
            evolve_engine.resolve_skill_name("auto", "[THM-01]: SoC thermal throttling battery drain DVFS governor"),
            "jumpvex-thermal-profiler",
        )

    def test_skill_rule_cap_and_atomic_state_note(self):
        skill_dir = os.path.join(self.skills_root, "jumpvex-thermal-profiler")
        os.makedirs(skill_dir, exist_ok=True)
        skill_md = os.path.join(skill_dir, "SKILL.md")
        with open(skill_md, "w", encoding="utf-8") as f:
            f.write(
                "---\n"
                "name: jumpvex-thermal-profiler\n"
                "description: Thermal throttling and SoC temperature.\n"
                "---\n\n# Jumpvex Thermal Profiler\n"
            )

        # Verify MAX_SKILL_RULES cap prevents context bloat
        for i in range(evolve_engine.MAX_SKILL_RULES + 5):
            with contextlib.redirect_stdout(io.StringIO()):
                evolve_engine.promote("jumpvex-thermal-profiler", f"[THM-{i:02d}]: Unique thermal rule number {i} for SoC zone")
        content = evolve_engine._read_text(skill_md)
        promoted = [ln for ln in content.splitlines() if ln.startswith("- [THM-")]
        self.assertEqual(len(promoted), evolve_engine.MAX_SKILL_RULES)
        self.assertIn(f"[THM-{evolve_engine.MAX_SKILL_RULES + 4:02d}]", promoted[-1])
        self.assertNotIn("[THM-00]", content)

        # Verify atomic STATE.md swarm note update & 5-note cap
        with open(self.state_path, "w", encoding="utf-8") as f:
            f.write("# Jumpvex Engine v20 — Compact State Memory\n- Active Phase: v20\n")
        for i in range(7):
            with contextlib.redirect_stdout(io.StringIO()):
                evolve_engine.update_state_note(f"Completed worker step {i}")
        state_txt = evolve_engine._read_text(self.state_path)
        swarm_lines = [ln for ln in state_txt.splitlines() if ln.startswith("- **Swarm Update (")]
        self.assertEqual(len(swarm_lines), evolve_engine.MAX_SWARM_NOTES)
        self.assertIn("Completed worker step 6", swarm_lines[-1])
        self.assertNotIn("Completed worker step 0", state_txt)
        self.assertIn("- Active Phase: v20", state_txt)


if __name__ == "__main__":
    unittest.main()
