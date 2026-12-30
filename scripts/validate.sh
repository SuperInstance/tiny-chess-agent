#!/usr/bin/env bash
# Run every gate of the tiny chess agent and write the output to logs/.
#
# Usage: bash scripts/validate.sh
set -uo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs

run() {
  name="$1"
  shift
  echo "== $name =="
  "$@" >"logs/$name.log" 2>&1
  status=$?
  tail -n 5 "logs/$name.log"
  echo "exit $status"
  return $status
}

fail=0
run test-debug cargo test || fail=1
run test-release cargo test --release || fail=1
run clippy cargo clippy --all-targets -- -D warnings || fail=1
run fmt-check cargo fmt --all --check || fail=1
run doc env RUSTDOCFLAGS="-D warnings" cargo doc --no-deps || fail=1

if [ "$fail" -ne 0 ]; then
  echo "VALIDATION FAILED"
  exit 1
fi
echo "VALIDATION OK"
