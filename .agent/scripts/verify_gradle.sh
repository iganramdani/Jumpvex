#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: bash .agent/scripts/verify_gradle.sh <test-filter>"
  exit 1
fi

TEST_FILTER="$1"
XML_DIR="app/build/test-results/testDebugUnitTest"
TMP_LOG="$(mktemp)"
trap 'rm -f "$TMP_LOG"' EXIT

rm -rf "$XML_DIR"

set +e
./gradlew :app:testDebugUnitTest --rerun --tests "$TEST_FILTER" --info >"$TMP_LOG" 2>&1
GRADLE_EXIT=$?
set -e

BUILD_OK=$(grep -c "BUILD SUCCESSFUL" "$TMP_LOG" || true)

read -r TESTS_RUN FAILURES ERRORS SKIPPED < <(python3 - "$XML_DIR" <<'PY'
import glob, os, sys, xml.etree.ElementTree as ET
xml_dir = sys.argv[1]
tests = failures = errors = skipped = 0
for p in glob.glob(os.path.join(xml_dir, "TEST-*.xml")):
    root = ET.parse(p).getroot()
    tests += int(root.attrib.get("tests", 0))
    failures += int(root.attrib.get("failures", 0))
    errors += int(root.attrib.get("errors", 0))
    skipped += int(root.attrib.get("skipped", 0))
print(tests, failures, errors, skipped)
PY
)

echo "=== verify_gradle.sh ($TEST_FILTER) ==="
grep -E "(FAILED|BUILD SUCCESSFUL|BUILD FAILED)" "$TMP_LOG" | tail -n 8 || true
if [ "$GRADLE_EXIT" -ne 0 ] || [ "$FAILURES" -gt 0 ] || [ "$ERRORS" -gt 0 ]; then
  echo "--- Diagnostics (last 20 error lines) ---"
  grep -E "(e: file://|Could not resolve|FAILURE:|> .*|AssertionError|Exception:)" "$TMP_LOG" | tail -n 20 || true
fi
echo "Summary: tests_run=${TESTS_RUN}, failures=${FAILURES}, errors=${ERRORS}, skipped=${SKIPPED}, exit=${GRADLE_EXIT}"

if [ "$GRADLE_EXIT" -ne 0 ] || [ "$BUILD_OK" -eq 0 ] || [ "$FAILURES" -gt 0 ] || [ "$ERRORS" -gt 0 ] || [ "$TESTS_RUN" -eq 0 ]; then
  echo "VERIFY_GRADLE FAIL (requires tests_run > 0, failures == 0, BUILD SUCCESSFUL)"
  exit 1
fi

echo "VERIFY_GRADLE PASS"
exit 0
