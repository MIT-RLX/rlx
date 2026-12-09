#!/usr/bin/env bash
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Leak gate for the Metal backend.
#
# Refcount bugs are invisible to the test suite: an over-retained Objective-C
# object still produces correct numbers, so a green suite says nothing about
# whether the backend frees what it allocates. This backend hand-rolls its Metal
# bindings (`src/mtl.rs`) and messages the Objective-C runtime directly in ~160
# more places, and Cocoa's ownership rule — `new`/`alloc`/`copy` return +1,
# everything else is autoreleased — is enforced by nothing but review. It has
# already been got wrong once: eight call sites handed a +1 `MPSGraphTensorData`
# to a collection that retains it and dropped their own reference, so every one
# bottomed out at refcount 1. `leaks` found it; the suite never would.
#
# Runs each binary under `leaks --atExit`, which exits non-zero when the process
# still holds unreachable allocations at exit.
#
# Usage: crates/backends/rlx-metal/scripts/leak-check.sh [test-name ...]
set -euo pipefail

if [[ "$(uname -s)" != Darwin ]]; then
    echo "leak-check: macOS only (needs /usr/bin/leaks) — skipping"
    exit 0
fi
if ! command -v leaks >/dev/null 2>&1; then
    echo "leak-check: /usr/bin/leaks not found — skipping"
    exit 0
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"

# Default set: broad op coverage, the MPSGraph bind path (where the known leak
# lived), and a fused path that allocates per dispatch.
TESTS=("$@")
if [[ ${#TESTS[@]} -eq 0 ]]; then
    TESTS=(full_coverage_parity metal_swiglu_full_parity metal_mlp_head_parity)
fi

echo "leak-check: building test binaries…"
# Ask cargo where each test binary went rather than guessing the directory:
# cargo 1.100 moved them from target/<profile>/deps/ to
# target/<profile>/build/<pkg>/<hash>/out/, and the old guess then found none.
artifacts="$(cargo test --release -p rlx-metal --no-run --message-format=json 2>/dev/null)"
exe_for() {
    printf '%s\n' "$artifacts" | python3 -c '
import json, sys
want, path = sys.argv[1], ""
for line in sys.stdin:
    try:
        m = json.loads(line)
    except ValueError:
        continue
    if m.get("reason") == "compiler-artifact" and m.get("executable") \
            and m.get("target", {}).get("name") == want:
        path = m["executable"]
print(path)' "$1"
}

status=0
for t in "${TESTS[@]}"; do
    # The binary this build produced, so a stale one from an earlier revision
    # can't be silently measured instead.
    bin="$(exe_for "$t")"
    if [[ -z "$bin" ]]; then
        echo "leak-check: FAIL ${t} — no built binary found"
        status=1
        continue
    fi

    out="$(MallocStackLogging=1 leaks --atExit -- "${bin}" 2>&1 || true)"
    summary="$(printf '%s\n' "$out" | grep -E 'leaks for [0-9]+ total leaked bytes' | tail -1 || true)"

    if printf '%s\n' "$out" | grep -q '0 leaks for 0 total leaked bytes'; then
        echo "leak-check: ok   ${t} — ${summary#*: }"
    else
        echo "leak-check: FAIL ${t} — ${summary:-no summary line; see below}"
        # The ROOT LEAK stacks are what localise it; keep them in the log.
        printf '%s\n' "$out" | sed -n '/ROOT LEAK/,/^$/p' | head -40
        status=1
    fi
done

if [[ $status -ne 0 ]]; then
    echo
    echo "leak-check: leaks detected. Cocoa ownership: selectors starting new/alloc/copy"
    echo "return +1 and you must release; everything else is autoreleased and you must not."
fi
exit $status
