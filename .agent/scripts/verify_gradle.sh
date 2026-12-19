#!/usr/bin/env bash
set -euo pipefail

MODE="green"
AUTO_LEARN=1
if [ "${JUMPVEX_NO_LEARN:-0}" = "1" ] || [ "${JUMPVEX_SWARM_WORKER:-0}" = "1" ]; then
  AUTO_LEARN=0
fi

while [ $# -gt 0 ]; do
  case "$1" in
    --red)
      MODE="red"
      shift
      ;;
    --no-learn|--swarm-worker)
      AUTO_LEARN=0
      shift
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "Unknown option: $1"
      echo "Usage: bash .agent/scripts/verify_gradle.sh [--red] [--no-learn|--swarm-worker] <test-filter>"
      exit 1
      ;;
    *)
      break
      ;;
  esac
done

if [ $# -lt 1 ]; then
  echo "Usage: bash .agent/scripts/verify_gradle.sh [--red] [--no-learn|--swarm-worker] <test-filter>"
  exit 1
fi

TEST_FILTER="$1"
XML_DIR="app/build/test-results/testDebugUnitTest"
TMP_LOG="$(mktemp)"
trap 'rm -f "$TMP_LOG"' EXIT

if command -v flock >/dev/null 2>&1; then
  REPO_HASH="$(printf '%s' "$PWD" | md5sum | cut -d' ' -f1)"
  LOCK_FILE="${JUMPVEX_GRADLE_LOCK:-${TMPDIR:-/tmp}/jumpvex-gradle-${REPO_HASH}.lock}"
  exec 9>"$LOCK_FILE"
  flock 9
fi

rm -rf "$XML_DIR"

set +e
bash ./gradlew :app:testDebugUnitTest --rerun --tests "$TEST_FILTER" --info >"$TMP_LOG" 2>&1
GRADLE_EXIT=$?
set -e

BUILD_OK=$(grep -c "BUILD SUCCESSFUL" "$TMP_LOG" || true)

read -r TESTS_RUN FAILURES ERRORS SKIPPED < <(python3 - "$XML_DIR" <<'PY'
import glob, os, sys, xml.etree.ElementTree as ET
xml_dir = sys.argv[1]
tests = failures = errors = skipped = 0
for p in glob.glob(os.path.join(xml_dir, "TEST-*.xml")):
    try:
        root = ET.parse(p).getroot()
    except (ET.ParseError, OSError) as exc:
        print(f"[verify_gradle] WARNING: malformed XML {p}: {exc}", file=sys.stderr)
        errors += 1
        continue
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

if [ "$MODE" = "red" ]; then
  if [ "$TESTS_RUN" -gt 0 ] && { [ "$FAILURES" -gt 0 ] || [ "$ERRORS" -gt 0 ]; }; then
    echo "VERIFY_GRADLE RED CONFIRMED (expected failing test: failures=${FAILURES}, errors=${ERRORS})"
    exit 0
  fi
  echo "VERIFY_GRADLE RED FAIL (expected tests_run > 0 and failures/errors > 0; check compilation or test assertion)"
  exit 1
fi

if [ "$GRADLE_EXIT" -ne 0 ] || [ "$BUILD_OK" -eq 0 ] || [ "$FAILURES" -gt 0 ] || [ "$ERRORS" -gt 0 ] || [ "$TESTS_RUN" -le "$SKIPPED" ]; then
  if [ "$AUTO_LEARN" -eq 1 ]; then
    if [ "$FAILURES" -gt 0 ] || [ "$ERRORS" -gt 0 ]; then
      python3 .agent/scripts/evolve_engine.py --learn || true
    else
      DIAG_LINE="$(grep -E "(e: file://|Could not resolve|FAILURE:|Execution failed|Compilation error|AssertionError|Exception:)" "$TMP_LOG" | head -n 1 || true)"
      if [ -z "$DIAG_LINE" ]; then
        DIAG_LINE="${TEST_FILTER}: build/test failed (tests_run=${TESTS_RUN}, exit=${GRADLE_EXIT})"
      fi
      python3 .agent/scripts/evolve_engine.py --learn "Gradle(${TEST_FILTER}): ${DIAG_LINE}" || true
    fi
  fi
  echo "VERIFY_GRADLE FAIL (requires tests_run - skipped > 0, failures == 0, BUILD SUCCESSFUL)"
  exit 1
fi

echo "VERIFY_GRADLE PASS"
exit 0
