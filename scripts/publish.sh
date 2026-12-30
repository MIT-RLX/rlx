#!/usr/bin/env bash
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 The RLX Contributors.
# SPDX-License-Identifier: MIT OR Apache-2.0
# scripts/publish.sh — workspace-wide publish driver for rlx.
#
# Walks the dep graph in tier order (leaves first), publishing one
# crate at a time with rate-limit-respecting delays AND active
# polling of the sparse index until each just-published version is
# resolvable. This combination is what keeps the script safe to
# leave running unattended:
#
#   * Hard rate-limit floor: a `MIN_INTERVAL` sleep (default 65 s,
#     above the documented "1 new crate per minute" + "1 version per
#     minute" crates.io throttle).
#   * Active readiness check: after every successful `cargo publish`,
#     poll `https://index.crates.io/<partition>/<crate>` until the
#     just-uploaded version appears. Until that happens, the next
#     crate's `cargo publish` would either 404 on dep resolution or
#     get stale metadata.
#   * Skip published: before each upload, resolve that crate's effective
#     version from its Cargo.toml (`version = "…"` or
#     `version.workspace = true` → workspace.package). Skip only when
#     *that* version is already on the sparse index — so a crate bumped
#     to 0.2.2 is still published even when 0.2.1 is on crates.io.
#     Use `--no-skip-published` to force an upload attempt anyway.
#   * Registry HTTP errors (429, 408, 5xx, timeouts): parse cargo output as
#     it finishes, sleep until crates.io's "try again after <GMT>" when
#     present (+ pad), else status-specific backoff — then retry the same
#     crate automatically until it uploads. --max-retries 0 (default) never
#     gives up on retryable codes.
#   * Missing registry deps: poll the sparse index for the dependency,
#     then retry (no manual --start-crate for index lag).
#
# Crates.io documented limits (as of 2026-05):
#   * New crates:        1 per minute   (10 per 10 min)
#   * New versions:      1 per minute   (30 per 10 min)
#   * Sparse-index serve: typically <30 s, occasionally up to ~5 min
#
# Default flow:
#
#   1. Pre-flight: cargo fmt (formats, naming the files), cargo clippy -- -D warnings,
#      cargo test --workspace --release. Aborts if any fails.
#   2. Confirm prompt (skip with --yes).
#   3. Per tier, publish each crate sequentially. After each crate:
#        a. wait for the sparse index to report the new version
#           (poll interval `POLL_INTERVAL`, hard cap `POLL_TIMEOUT`),
#        b. sleep `MIN_INTERVAL` (rate-limit safety floor),
#      before issuing the next publish. After the last crate of a
#      tier the loop additionally sleeps `BETWEEN_DELAY` to let
#      downstream crates' dep resolution catch up.
#   4. Crates marked `publish = false` (pyrlx, rlx-cortexm-trainer) are
#      skipped automatically by cargo — this script lists
#      the rest. Keep the `SKIPPED` array below in sync with them:
#      `validate_tier_coverage` requires every workspace member to be either
#      in a tier or in `SKIPPED`.
#
# Usage:
#
#   scripts/publish.sh --dry-run                    # safe — no upload
#   scripts/publish.sh --list                       # tier order + per-crate versions
#   scripts/publish.sh --plan                       # crates needing publish only
#   scripts/publish.sh --no-gate                    # skip fmt/clippy/test
#   scripts/publish.sh --yes                        # skip confirm prompt
#   scripts/publish.sh --start-tier 3               # resume from tier 3
#   scripts/publish.sh --start-crate rlx-runtime    # resume from a crate
#   scripts/publish.sh --min-interval 90            # rate-limit floor (sec)
#   scripts/publish.sh --between-delay 120          # between-tier extra (sec)
#   scripts/publish.sh --poll-interval 10           # index-poll interval
#   scripts/publish.sh --poll-timeout 600           # index-poll cap (sec)
#   scripts/publish.sh --max-retries 5              # cap 429 backoff retries (0 = unlimited)
#   scripts/publish.sh --rate-limit-pad 15          # pad after server retry-after
#   scripts/publish.sh --no-skip-published          # upload even if version exists
#   scripts/publish.sh --no-verify                  # skip cargo's local rebuild
#   scripts/publish.sh --no-poll                    # disable index polling
#
# Resuming:
#
#   If a publish fails (network blip, transient crates.io error),
#   re-run with `--start-crate <name>` (or `--start-tier N`) to pick
#   up where you stopped. Already-published crates aren't revisited.
#
# Dry run:
#
#   `--dry-run` changes nothing in the tree and uploads nothing. Its
#   formatting gate only names the files a real run would format. It
#   then runs ONE `cargo publish --workspace --dry-run --allow-dirty`
#   (cargo ≥ 1.90): every publishable crate is packaged and rebuilt
#   from its package, with the workspace crates' not-yet-published
#   versions resolved locally, so non-leaf crates are verified too.
#   (Older cargo falls back to one `cargo publish --dry-run` per crate,
#   where a non-leaf crate's dep resolution fails until its leaves are
#   on crates.io; those are listed apart.) The summary names any
#   package over crates.io's 10 MB upload limit (a failure) and the
#   crates whose version is already on crates.io: their changes ship
#   only after a version bump.
#
#   A real publish checks package sizes first as well
#   (`cargo package --workspace --no-verify`), so a crate over the
#   limit stops the run before anything is uploaded, not halfway
#   through the tiers. Run `scripts/publish.sh --list` to print the
#   full tier order; `validate_publish_order` checks every
#   `[dependencies]` path dep against that order before publishing.
#
# Environment:
#
#   CARGO_REGISTRY_TOKEN — must be set, or run `cargo login` first.
#                          Not validated here; cargo errors clearly.

set -euo pipefail

DRY_RUN=0
LIST_ONLY=0
PLAN_ONLY=0
NO_GATE=0
NO_VERIFY=0
NO_POLL=0
SKIP_PUBLISHED=1
ASSUME_YES=0
MIN_INTERVAL=65          # rate-limit safety floor (sec)
BETWEEN_DELAY=90         # extra sleep at tier boundaries (sec)
POLL_INTERVAL=10         # index poll cadence (sec)
POLL_TIMEOUT=600         # max time we'll wait for the index (sec)
MAX_RETRIES=0            # 429 backoff cap when retry-after unparsed (0 = unlimited)
RATE_LIMIT_PAD=15        # extra seconds after server "try again after" time
START_TIER=0
START_CRATE=""
LAST_PUBLISH_ERR=""      # temp log from the last failed publish attempt

# Crates with `publish = false` in their Cargo.toml (cargo skips them;
# listed here for tier-coverage validation only).
#
# This is a hand-copy of what the manifests already say, so it drifts: rlx-js
# joined the workspace with `publish = false` and was never added here, and the
# symptom was a confusing "TIERS missing workspace crates: rlx-js" — a demand
# for a tier for a crate cargo will never publish. `validate_tier_coverage`
# now diffs this list against `cargo metadata` and fails loudly on divergence,
# so the next addition cannot reproduce that.
SKIPPED=(
    libm
    pyrlx
    rlx-bind
    rlx-bindgen
    rlx-capi
    rlx-corpus
    rlx-cortexm-trainer
    rlx-ffi
    rlx-js
    rlx-megakernel
    rlx-micro
    rlx-model-plugin
    rlx-web
)

# Tier definitions. Each array entry is a single tier; space-separated
# crate names within. Order within a tier matters when one member
# depends on another in the same tier (e.g. rlx-ir before rlx-flow).
# Publish order: `cargo publish` resolves every path dep in `[dependencies]`
# and `[dev-dependencies]` (including optional) against crates.io. Within
# a tier, list deps before dependents (e.g. rlx-cpu before rlx-metal).
#
# Test-only cycles on later-tier crates (rlx-metal's dev-dep on rlx-runtime,
# and rlx-autodiff/rlx-wgpu's dev-deps on the umbrella `rlx`) are declared
# PATH-ONLY with no `version =` field. cargo strips path-only dev-deps from the
# published manifest entirely, so `cargo publish` never resolves them against
# crates.io and they need no per-release pin bump — the path still wins for
# local `cargo test`. (Older releases pinned these to the previously-published
# version, which lagged one release on every bump; path-only removes that
# maintenance.) rlx-runtime's optional-dep on rlx-metal still tracks the
# workspace version — publish metal first, wait for the index, then runtime.
#
# rlx-tensor sits just after rlx-runtime: its [dependencies] are rlx-ir,
# rlx-optim, rlx-autodiff (all earlier tiers) and an optional rlx-runtime
# (the `eval` backend), so it must follow runtime; the umbrella `rlx`
# optional-dep's rlx-tensor (`tensor` feature), so it lands before `rlx`.
#
# rlx-collectives depends on rlx-ir, rlx-driver, and rlx-cpu — publish
# after the backend tier, before rlx-runtime (dev-deps on runtime only).
#
# rlx-vulkan/rlx-oneapi/rlx-qnn/rlx-cerebras are backends that rlx-runtime
# optionally depends on, so they ride in the backend tier (after rlx-cpu,
# which rlx-vulkan/rlx-oneapi depend on). rlx-webgl (rlx-ir/rlx-autodiff/
# rlx-compile) also lands there. Language bindings (everything under
# crates/bindings/, rlx-web and rlx-ffi included) are `publish = false`.
#
# rlx-torch-import's [dependencies] are rlx-ir plus optional rlx-cpu,
# rlx-runtime (the `runtime` default feature) and rlx-onnx-import (the `onnx`
# feature). Optional deps are still resolved by cargo publish, so it has to
# follow rlx-onnx-import — it rides in the same tier, listed right after it.
# rlx-unfuse (rlx-ir) rides tier 1; rlx-extend (rlx-ir/rlx-flow) tier 2.
# rlx-hwprofile / rlx-onnx-proto are dep-free leaves (tier 0). rlx-gpu-host
# (rlx-cpu/rlx-ir/rlx-compile) is consumed by the GPU backends, so it sits in
# the backend tier right after rlx-cpu and before rlx-cuda/rlx-rocm/rlx-wgpu.
# rlx-check (rlx-runtime) follows runtime.
# New-crate placements (all pinned to the workspace version):
#   rlxsl (rlx-ir) is a BUILD-dependency of rlx-gpu-kernels (tier 0) and the
#     GPU backends, so it rides tier 0 *before* rlx-gpu-kernels. Its dir has no
#     hyphen, so validate_publish_order's `rlx-*` glob skips it — cargo publish
#     still enforces the order, so keep it first.
#   rlx-dduf / rlx-hub are dep-free leaves → tier 0. rlx-mcu (rlx-libm only)
#     rides the same tier, after rlx-libm's. rlx-mlx-io (rlx-ir) → tier 1.
#   `libm` (crates/numerics/libm-shim) is the workspace's `[patch.crates-io]`
#     stand-in for crates.io's libm, forwarding to rlx-libm; publish = false
#     (SKIPPED). Published crates keep depending on crates.io's libm through
#     naga; the patch only shapes this workspace's builds.
#   rlx-pkg (rlx-ir/rlx-gguf/rlx-nemo/rlx-mlx-io/rlx-dduf) → tier 2. rlx-runtime
#     now has [dependencies] on rlx-pkg/rlx-mlx-io/rlx-dduf (+ optional rlx-xdna),
#     so all four must precede tier 7 — they do.
#   rlx-xdna (rlx-ir) is an optional rlx-runtime backend → backend tier 5.
#   rlx-distributed (rlx-ir/rlx-runtime/rlx-driver) follows runtime → tier 8.
#   rlx-geo (opt rlx-ir/rlx-cpu/rlx-wgpu) and rlx-bake (rlx-compile/rlx-pkg/opt
#     rlx-onnx-import+rlx-runtime) both need the backend/onnx tiers → tier 9.
#   rlx-gpu-dispatch (no deps) must precede rlx-gpu-kernels, which now depends
#     on it, and precedes every GPU backend — Metal and wgpu take the dispatch
#     table without the CUDA/HIP sources. Same tier 0, listed first.
#   rlx-rng has NO dependencies at all (not even rlx-ir) → tier 0. rlx-peft
#     depends on rlx-ir + rlx-runtime (+ a rlx-cpu dev-dep) → tier 8. It briefly
#     carried an rlx-linalg dependency that no source file ever imported, which
#     would have pinned it a tier lower for nothing.
#   rlx-opscope now publishes (tier 9, after rlx-runtime). It was publish=false,
#     which forced seven rlx-models crates onto a cross-workspace
#     `path = "../../../rlx/…"` dev-dependency — and since Cargo resolves
#     dev-dependencies at lock time regardless of features, that made a sibling
#     `rlx` checkout mandatory just to load that workspace.
# The first two tiers: leaf numerics with no rlx dependency, then the two
# built on them (rlx-rng / rlx-numpy / rlx-special / rlx-pocketfft below, and
# rlx-cpu, depend on rlx-libm and rlx-linux-ref). rlx-libm itself has no
# dependencies at all; rlx-ir, rlx-mcu, rlx-spectral and rlxsl (dev) take it. Comments go here, not inside
# the array: `validate_publish_order` parses it as quoted lines only.
TIERS=(
    "rlx-libm rlx-fastmath rlx-agent rlx-zlinalg"
    "rlx-linux-ref rlx-spectral"
    "rlx-ir rlxsl rlx-gguf rlx-torch-ckpt rlx-nemo rlx-gpu-dispatch rlx-gpu-kernels rlx-mlx-sys rlx-macros rlx-cortexm rlx-mcu rlx-optim rlx-hwprofile rlx-onnx-proto rlx-dduf rlx-hub rlx-fem rlx-rng rlx-program rlx-search rlx-numpy rlx-special rlx-pocketfft rlx-nnpack"
    "rlx-unfuse rlx-flow rlx-fusion rlx-driver rlx-mlx-io"
    "rlx-autodiff rlx-extend rlx-pkg"
    "rlx-compile"
    "rlx-opt"
    "rlx-cpu rlx-gpu-host rlx-wgpu rlx-cuda rlx-rocm rlx-mlx rlx-coreml rlx-tpu rlx-fpga rlx-vulkan rlx-oneapi rlx-qnn rlx-cerebras rlx-webgl rlx-xdna rlx-egpu rlx-nvrm"
    "rlx-metal rlx-stablehlo rlx-knn rlx-lbfgsb"
    "rlx-collectives rlx-runtime"
    "rlx-tensor rlx-onnx-import rlx-torch-import rlx-bbo rlx-check rlx-distributed rlx-opscope rlx-peft rlx-shader rlx-bispectrum rlx-quantc"
    "rlx-sparse rlx-linalg rlx-umap rlx-vq rlx-text rlx-gguf-convert rlx-onnx-conformance rlx-geo rlx-bake rlx-signal rlx-bounded-es"
    "rlx-onnx rlx-wsp rlx-imreg rlx-circuit rlx-arc"
    "rlx-fdm rlx-lbm rlx-bench"
    "rlx-rl"
    "rlx"
)

usage() {
    # Print the whole header comment block (line 2 through the last `#` line
    # before `set -euo pipefail`) — a hard-coded end line silently truncated
    # `--help` mid-section as the header grew.
    local last
    last="$(grep -n -m1 '^set -euo pipefail' "$0" | cut -d: -f1)"
    sed -n "2,$((last - 2))p" "$0" | sed 's/^# \{0,1\}//'
    exit 0
}

while (( $# > 0 )); do
    case "$1" in
        --dry-run)        DRY_RUN=1; shift ;;
        --list)           LIST_ONLY=1; shift ;;
        --plan)           PLAN_ONLY=1; shift ;;
        --no-gate)        NO_GATE=1; shift ;;
        --no-verify)      NO_VERIFY=1; shift ;;
        --no-poll)        NO_POLL=1; shift ;;
        --no-skip-published) SKIP_PUBLISHED=0; shift ;;
        --yes|-y)         ASSUME_YES=1; shift ;;
        --min-interval)   MIN_INTERVAL="$2"; shift 2 ;;
        --between-delay)  BETWEEN_DELAY="$2"; shift 2 ;;
        --poll-interval)  POLL_INTERVAL="$2"; shift 2 ;;
        --poll-timeout)   POLL_TIMEOUT="$2"; shift 2 ;;
        --max-retries)    MAX_RETRIES="$2"; shift 2 ;;
        --rate-limit-pad) RATE_LIMIT_PAD="$2"; shift 2 ;;
        --start-tier)     START_TIER="$2"; shift 2 ;;
        --start-crate)    START_CRATE="$2"; shift 2 ;;
        --help|-h)        usage ;;
        # Legacy aliases for the old --within-delay flag — map onto
        # --min-interval so older invocations don't silently no-op.
        --within-delay)   MIN_INTERVAL="$2"; shift 2 ;;
        *)
            echo "unknown arg: $1" >&2
            echo "run with --help for usage" >&2
            exit 2
            ;;
    esac
done

cd "$(dirname "$0")/.."

red()    { printf "\033[31m%s\033[0m\n" "$*"; }
green()  { printf "\033[32m%s\033[0m\n" "$*"; }
yellow() { printf "\033[33m%s\033[0m\n" "$*"; }
bold()   { printf "\033[1m%s\033[0m\n" "$*"; }

validate_tier_coverage() {
    local -a listed=() missing=() extra=()
    local name tier c s

    for tier in "${TIERS[@]}"; do
        for c in $tier; do
            listed+=("$c")
        done
    done

    if ! command -v jq >/dev/null 2>&1; then
        yellow "jq not found — skipping tier coverage check (install jq to enable)."
        return 0
    fi

    # Guard the hand-copy above against the manifests. `publish = false` is the
    # ground truth; `SKIPPED` only restates it, and a restatement that nobody
    # checks is a restatement that drifts. Compare the two sorted sets and say
    # exactly which way they disagree, because the downstream symptom ("TIERS
    # missing workspace crates") points at the wrong file entirely.
    local derived_unpub listed_unpub
    derived_unpub=$(
        cargo metadata --no-deps --format-version 1 2>/dev/null \
            | jq -r '.workspace_members[] as $m | .packages[]
                     | select(.id == $m)
                     | select(.publish != null and (.publish | length == 0))
                     | .name' \
            | sort
    )
    listed_unpub=$(printf '%s\n' "${SKIPPED[@]}" | sort)
    if [[ "$derived_unpub" != "$listed_unpub" ]]; then
        red "SKIPPED is out of sync with the manifests' \`publish = false\` set:"
        while IFS= read -r n; do
            [[ -n "$n" ]] && red "  + $n  has publish = false but is not in SKIPPED"
        done < <(comm -23 <(printf '%s\n' "$derived_unpub") <(printf '%s\n' "$listed_unpub"))
        while IFS= read -r n; do
            [[ -n "$n" ]] && red "  - $n  is in SKIPPED but is publishable"
        done < <(comm -13 <(printf '%s\n' "$derived_unpub") <(printf '%s\n' "$listed_unpub"))
        exit 1
    fi

    while IFS= read -r name; do
        [[ -z "$name" ]] && continue
        for s in "${SKIPPED[@]}"; do
            if [[ "$name" == "$s" ]]; then
                continue 2
            fi
        done
        local found=0
        for c in "${listed[@]}"; do
            if [[ "$name" == "$c" ]]; then
                found=1
                break
            fi
        done
        if (( ! found )); then
            missing+=("$name")
        fi
    done < <(
        cargo metadata --no-deps --format-version 1 2>/dev/null \
            | jq -r '.workspace_members[] as $m | .packages[] | select(.id == $m) | .name'
    )

    for c in "${listed[@]}"; do
        local found=0
        while IFS= read -r name; do
            [[ "$name" == "$c" ]] && found=1 && break
        done < <(
            cargo metadata --no-deps --format-version 1 2>/dev/null \
                | jq -r '.workspace_members[] as $m | .packages[] | select(.id == $m) | .name'
        )
        if (( ! found )); then
            extra+=("$c")
        fi
    done

    if (( ${#missing[@]} > 0 )); then
        red "publish.sh TIERS missing workspace crates: ${missing[*]}"
        exit 1
    fi
    if (( ${#extra[@]} > 0 )); then
        red "publish.sh TIERS list unknown workspace crates: ${extra[*]}"
        exit 1
    fi
}

validate_tier_coverage

# Every rlx-* path dep in [dependencies] must appear in an earlier tier
# (or the same tier, listed before this crate). Dev-dependencies are skipped
# here because the test-only back-edges — rlx-metal → rlx-runtime, and
# rlx-autodiff / rlx-wgpu → the umbrella `rlx` — are declared PATH-ONLY (no
# `version =` field). cargo strips path-only dev-deps from the published
# manifest, so `cargo publish` never resolves them against crates.io and they
# need no per-release pin bump. Add a `version =` to one of those back-edges
# and it immediately starts gating the publish order — keep them path-only.
validate_publish_order() {
    if ! command -v python3 >/dev/null 2>&1; then
        yellow "python3 not found — skipping publish-order check (install python3 to enable)."
        return 0
    fi
    local err
    err="$(python3 - "$PWD" 2>&1 <<'PY'
import re, sys
from pathlib import Path

root = Path(sys.argv[1])
script = (root / "scripts/publish.sh").read_text()
m = re.search(r'TIERS=\(\n((?:\s+"[^"]+"\n)+)\)', script)
if not m:
    print("could not parse TIERS from publish.sh")
    sys.exit(2)
tier_lines = re.findall(r'"([^"]+)"', m.group(1))
crate_tier = {}
for i, line in enumerate(tier_lines):
    for j, c in enumerate(line.split()):
        crate_tier[c] = (i, j)

def table_body(text: str, header_re: str):
    for hm in re.finditer(header_re, text):
        start = hm.end()
        nxt = re.search(r"(?m)^\[", text[start:])
        yield text[start : start + (nxt.start() if nxt else len(text))]

def dep_lines(body: str):
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("#"):
            continue
        m2 = re.match(r"^(rlx[a-z0-9-]*)\s*=\s*(.*)$", s)
        if m2:
            yield m2.group(1), m2.group(2)

# rlx-* entries in [workspace.dependencies] that carry a `version` field. A
# member writing `{ workspace = true }` inherits that version, so cargo keeps
# the dep in the published manifest and resolves it against crates.io.
ws_versioned = {
    name
    for body in table_body((root / "Cargo.toml").read_text(),
                           r"(?m)^\[workspace\.dependencies\]")
    for name, rhs in dep_lines(body)
    if "version" in rhs
}

def parse_rlx_deps(toml_path: Path) -> set[str]:
    # Every rlx-* dep cargo publish resolves against crates.io: [dependencies]
    # AND target-cfg dependencies (e.g. rlx-metal on Apple); optional deps too.
    text = toml_path.read_text()
    deps: set[str] = set()
    for body in table_body(text, r"(?m)^\[(?:dependencies|target\.[^\]]+\.dependencies)\]"):
        for name, _rhs in dep_lines(body):
            deps.add(name)
    return deps

def parse_resolved_rlx_dev_deps(toml_path: Path) -> set[str]:
    # [dev-dependencies] are only exempt while they are PATH-ONLY: cargo strips
    # those from the published manifest. A dev-dep carrying a `version` (directly
    # or inherited via `{ workspace = true }`) IS resolved against crates.io, so
    # it gates publish order exactly like a normal dep. Missing this is what let
    # the rlx-flow dev-dep `rlx-opt = { workspace = true }` reach a real publish
    # run and fail there with "candidate versions found which did not match".
    text = toml_path.read_text()
    deps: set[str] = set()
    for body in table_body(text, r"(?m)^\[(?:dev-dependencies|target\.[^\]]+\.dev-dependencies)\]"):
        for name, rhs in dep_lines(body):
            inherits = re.search(r"\bworkspace\s*=\s*true\b", rhs) and name in ws_versioned
            if "version" in rhs or inherits:
                deps.add(name)
    return deps

violations: list[str] = []
for toml in sorted(root.glob("crates/*/rlx-*/Cargo.toml")) + [root / "crates/rlx/Cargo.toml"]:
    name = toml.parent.name
    if name.endswith("-trainer"):
        continue
    if re.search(r"^publish\s*=\s*false", toml.read_text(), re.M):
        continue
    if name not in crate_tier:
        violations.append(f"{name} is publishable but missing from TIERS")
        continue
    my_tier, my_pos = crate_tier[name]
    for dep in sorted(parse_rlx_deps(toml)):
        if dep not in crate_tier:
            violations.append(f"{name}: path dep {dep} is not listed in TIERS")
            continue
        dep_tier, dep_pos = crate_tier[dep]
        if dep_tier > my_tier or (dep_tier == my_tier and dep_pos >= my_pos):
            violations.append(
                f"{name} (tier {dep_tier} pos {dep_pos} needs {dep} before it): "
                f"publish {dep} before {name}"
            )
    for dep in sorted(parse_resolved_rlx_dev_deps(toml)):
        if dep not in crate_tier:
            continue
        dep_tier, dep_pos = crate_tier[dep]
        if dep_tier > my_tier or (dep_tier == my_tier and dep_pos >= my_pos):
            violations.append(
                f"{name}: dev-dep {dep} carries a `version` (tier {dep_tier} "
                f"publishes after {name} tier {my_tier}) — cargo publish will try "
                f"to resolve it on crates.io. Make it path-only: "
                f'{dep} = {{ path = "..." }}'
            )

if violations:
    for v in violations:
        print(v)
    sys.exit(1)
PY
)" || true
    if [[ -n "$err" ]]; then
        red "Publish tier order does not match Cargo.toml path dependencies:"
        while IFS= read -r line; do
            [[ -n "$line" ]] && red "  $line"
        done <<< "$err"
        red "Fix scripts/publish.sh TIERS (or drop path deps from [dependencies])."
        exit 1
    fi
}

validate_publish_order

# Extract the workspace version once so the index-readiness check
# knows what to look for. Stops at the next `[…]` header so we don't
# accidentally read a version line from another table.
WORKSPACE_VERSION="$(awk '
    BEGIN              { in_block = 0 }
    /^\[workspace\.package\]/ { in_block = 1; next }
    /^\[/              { in_block = 0; next }
    in_block && $1 == "version" {
        # Line looks like:  version       = "0.2.0"
        match($0, /"[^"]+"/)
        if (RSTART > 0) {
            v = substr($0, RSTART + 1, RLENGTH - 2)
            print v
            exit
        }
    }
' Cargo.toml)"
if [[ -z "$WORKSPACE_VERSION" ]]; then
    echo "could not parse [workspace.package].version from Cargo.toml" >&2
    exit 1
fi

# ── Sparse-index helpers (needed for per-crate skip/plan checks) ─
sparse_index_path() {
    local name="$1"
    local n="${#name}"
    if   (( n == 1 )); then printf '1/%s\n'     "$name"
    elif (( n == 2 )); then printf '2/%s\n'     "$name"
    elif (( n == 3 )); then printf '3/%s/%s\n'  "${name:0:1}" "$name"
    else                    printf '%s/%s/%s\n' "${name:0:2}" "${name:2:2}" "$name"
    fi
}

# Returns 0 if the sparse index serves <version> for <crate>, 1 if
# the version isn't there yet, or 2 if the crate itself isn't in the
# index at all (pre-first-publish — perfectly fine, just means we
# should keep polling).
check_index() {
    local crate="$1"
    local version="$2"
    local url="https://index.crates.io/$(sparse_index_path "$crate")"
    local body
    body="$(curl -fsS --max-time 10 "$url" 2>/dev/null || true)"
    if [[ -z "$body" ]]; then
        return 2
    fi
    if printf '%s' "$body" | grep -Fq "\"vers\":\"$version\""; then
        return 0
    fi
    return 1
}

# Returns 0 if <crate>@<version> is already on the sparse index.
version_on_crates_io() {
    check_index "$1" "$2"
}

# Per-crate effective publish versions (explicit `version =` or workspace default).
CRATE_VERSIONS_FILE=""

load_crate_versions() {
    local all_crates="" tier c
    for tier in "${TIERS[@]}"; do
        for c in $tier; do
            all_crates+="$c "
        done
    done

    CRATE_VERSIONS_FILE="$(mktemp)"
    python3 - "$PWD" "$WORKSPACE_VERSION" "$all_crates" <<'PY' > "$CRATE_VERSIONS_FILE"
import re, sys
from pathlib import Path

root = Path(sys.argv[1])
workspace_version = sys.argv[2]
crates = sys.argv[3].split()

def crate_toml(crate: str) -> Path:
    # Umbrella `rlx` lives directly under crates/; every other crate lives
    # under crates/<group>/<crate>/ after the crate regrouping. (Nested
    # sub-crates like the cortexm trainer aren't in TIERS, so a one-level
    # group search is enough.)
    direct = root / "crates" / crate / "Cargo.toml"
    if direct.is_file():
        return direct
    matches = sorted(root.glob(f"crates/*/{crate}/Cargo.toml"))
    if matches:
        return matches[0]
    raise SystemExit(f"could not find Cargo.toml for {crate}")

def effective_version(crate: str) -> str:
    toml = crate_toml(crate)
    text = toml.read_text()
    if re.search(r"^version\.workspace\s*=\s*true", text, re.M):
        return workspace_version
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    if m:
        return m.group(1)
    raise SystemExit(f"could not parse version in {toml}")

for crate in crates:
    print(f"{crate}\t{effective_version(crate)}")
PY
}

crate_version() {
    local crate="$1"
    local ver
    ver="$(awk -F'\t' -v c="$crate" '$1 == c { print $2; exit }' "$CRATE_VERSIONS_FILE")"
    if [[ -z "$ver" ]]; then
        red "unknown crate in version map: $crate" >&2
        exit 1
    fi
    echo "$ver"
}

load_crate_versions
trap 'rm -f "${CRATE_VERSIONS_FILE:-}"' EXIT

# Crates whose effective local version is not yet on the sparse index.
crates_needing_publish() {
    local tier c ver
    for tier in "${TIERS[@]}"; do
        for c in $tier; do
            ver="$(crate_version "$c")"
            if ! version_on_crates_io "$c" "$ver"; then
                echo "$c@$ver"
            fi
        done
    done
}

list_tiers() {
    local check_index="${1:-0}"
    bold "Publish order ([workspace.package] version $WORKSPACE_VERSION):"
    local i=0 tier c ver suffix
    for tier in "${TIERS[@]}"; do
        echo "  tier $i:"
        for c in $tier; do
            ver="$(crate_version "$c")"
            suffix=""
            if (( check_index )); then
                if version_on_crates_io "$c" "$ver"; then
                    suffix="  (on crates.io)"
                else
                    suffix="  (needs publish)"
                fi
            elif [[ "$ver" != "$WORKSPACE_VERSION" ]]; then
                suffix="  (explicit version)"
            fi
            echo "    - $c@$ver$suffix"
        done
        ((i++))
    done
    echo
    bold "Skipped (publish = false):"
    for s in "${SKIPPED[@]}"; do
        case "$s" in
            pyrlx)
                echo "  - pyrlx                    (PyPI via maturin)"
                ;;
            rlx-cortexm-trainer)
                echo "  - rlx-cortexm-trainer      (binary tool; nested under crates/backends/rlx-cortexm/trainer)"
                ;;
            *)
                echo "  - $s"
                ;;
        esac
    done
    echo "  - rlx-cortexm-firmware     (no_std firmware binary; not a workspace member)"
}

print_publish_plan() {
    local -a need=()
    local entry
    while IFS= read -r entry; do
        [[ -z "$entry" ]] && continue
        need+=("$entry")
    done < <(crates_needing_publish)

    if (( ${#need[@]} == 0 )); then
        green "Nothing to publish — every listed crate is already at its local version on crates.io."
        return 0
    fi

    bold "Crates needing publish (${#need[@]}):"
    for entry in "${need[@]}"; do
        echo "  - $entry"
    done
}

if (( LIST_ONLY )); then
    list_tiers 1
    echo
    print_publish_plan
    exit 0
fi

if (( PLAN_ONLY )); then
    print_publish_plan
    exit 0
fi

# ── Pre-flight gates ────────────────────────────────────────────
if (( ! NO_GATE )); then
    # Formatting is layout only, so format rather than abort: a shared tree
    # (other sessions' uncommitted work) otherwise fails the release on files
    # nobody was asked to touch. Name what changed so it is reviewed, then
    # check, which still catches anything rustfmt itself cannot settle.
    bold "[1/3] cargo fmt"
    unformatted="$(cargo fmt --all -- --check -l 2>/dev/null || true)"
    if [[ -n "$unformatted" ]] && (( DRY_RUN )); then
        # A dry run changes nothing: name what a real run would format.
        yellow "  a real run would format:"
        printf '    %s\n' $unformatted
    elif [[ -n "$unformatted" ]]; then
        echo "  formatting:"
        printf '    %s\n' $unformatted
        cargo fmt --all
        cargo fmt --all -- --check
    fi

    bold "[2/3] cargo clippy --workspace --all-targets -- -D warnings"
    cargo clippy --workspace --all-targets -- -D warnings

    # --no-fail-fast: cargo stops at the first failing *binary* otherwise, so a
    # single early break hides every later crate's result. A release gate wants
    # the whole picture in one run; the non-zero exit still aborts the publish.
    bold "[3/3] cargo test --workspace --release --no-fail-fast"
    cargo test --workspace --release --no-fail-fast
    green "Pre-flight gates passed."
fi

# ── Confirmation ────────────────────────────────────────────────
list_tiers 1
echo
print_publish_plan
echo
if (( DRY_RUN )); then
    yellow "Mode: DRY RUN — no actual uploads, no rate-limit sleeps, no index polling."
else
    yellow "Mode: REAL PUBLISH — uploads to crates.io."
    yellow "Rate-limit floor:      ${MIN_INTERVAL}s between publishes."
    yellow "Between-tier extra:    ${BETWEEN_DELAY}s after each tier."
    if (( NO_POLL )); then
        yellow "Index polling:         DISABLED (--no-poll) — relying on fixed sleeps only."
    else
        yellow "Index polling:         every ${POLL_INTERVAL}s, hard cap ${POLL_TIMEOUT}s per crate."
    fi
    if (( MAX_RETRIES == 0 )); then
        yellow "Registry retries:        auto-wait + retry until success (unlimited)."
    else
        yellow "Registry retries:        up to ${MAX_RETRIES} backoff attempts per crate."
    fi
    yellow "Retry-after parsing:     HTTP-date + status-specific backoff (+${RATE_LIMIT_PAD}s pad)."
    if (( SKIP_PUBLISHED )); then
        yellow "Already on crates.io:    skip when local version matches index."
    else
        yellow "Already on crates.io:    still attempt upload (--no-skip-published)."
    fi
    if [[ -z "${CARGO_REGISTRY_TOKEN:-}" ]]; then
        # cargo will use ~/.cargo/credentials if no env var.
        yellow "CARGO_REGISTRY_TOKEN not set — relying on \`cargo login\` credentials."
    fi
fi
echo

if (( ! ASSUME_YES )); then
    read -p "Continue? [y/N] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        red "Aborted."
        exit 1
    fi
fi

# ── Sparse-index URL builder ────────────────────────────────────
#
# crates.io's sparse-index partitioning mirrors crates.io-index's
# git-side layout — encoded in the URL prefix so each shard stays
# small:
#
#   1 char:   /1/<crate>
#   2 chars:  /2/<crate>
#   3 chars:  /3/<first_char>/<crate>
#   4+ chars: /<first_2>/<next_2>/<crate>
#
# Names are always lower-case and hyphens are kept verbatim. See
# https://doc.rust-lang.org/cargo/reference/registry-index.html
# (sparse_index_path, check_index, version_on_crates_io are defined
# above for per-crate skip/plan checks.)

# Block until check_index says we're good or the timeout trips.
wait_for_index() {
    local crate="$1"
    local version="$2"
    if (( NO_POLL )); then
        yellow "  (--no-poll set; skipping index readiness check)"
        return 0
    fi
    local elapsed=0
    yellow "  polling https://index.crates.io/.../$crate for $version (every ${POLL_INTERVAL}s, cap ${POLL_TIMEOUT}s)..."
    while (( elapsed < POLL_TIMEOUT )); do
        if check_index "$crate" "$version"; then
            green "  index ready after ${elapsed}s — $crate@$version resolvable."
            return 0
        fi
        sleep "$POLL_INTERVAL"
        elapsed=$(( elapsed + POLL_INTERVAL ))
    done
    yellow "  index didn't report $crate@$version within ${POLL_TIMEOUT}s — continuing anyway,"
    yellow "    next crate's publish may fail dep resolution if it depends on this one."
    return 0
}

# True when a path dep was rewritten for publish but is not on crates.io yet.
is_missing_registry_dep_error() {
    local err_file="$1"
    [[ -f "$err_file" ]] || return 1
    grep -qE 'no matching package named|location searched: crates\.io index' "$err_file"
}

missing_registry_dep_name() {
    local err_file="$1"
    grep -oE 'no matching package named `[^`]+`' "$err_file" 2>/dev/null \
        | head -1 \
        | sed -E 's/no matching package named `([^`]+)`/\1/'
}

# True when cargo says this version was uploaded already. crates.io's current
# wording is "crate version `X` is already uploaded" (400); older cargo / server
# versions said "already exists".
is_already_exists_error() {
    local err_file="$1"
    [[ -f "$err_file" ]] || return 1
    grep -qiE 'already exists on crates\.io|already exists on the registry|version `[^`]+` is already uploaded' "$err_file"
}

# Last HTTP status from a `status NNN` line in cargo/crates.io output (e.g. 429).
registry_http_status_from_log() {
    local err_file="$1"
    [[ -f "$err_file" ]] || return 0
    grep -oiE 'status [0-9]{3}' "$err_file" 2>/dev/null \
        | tail -1 \
        | grep -oE '[0-9]{3}' \
        || true
}

# Transient registry / network failures — retry after a computed wait.
is_retryable_registry_error() {
    local err_file="$1"
    [[ -f "$err_file" ]] || return 1
    local status
    status="$(registry_http_status_from_log "$err_file")"
    case "$status" in
        408|429|500|502|503|504) return 0 ;;
    esac
    grep -qiE \
        'Too Many Requests|rate.?limit|published too many new crates|try again after|temporarily unavailable|service unavailable|bad gateway|gateway timeout|timed out|connection reset|connection refused|unexpected eof|broken pipe|error sending request|operation timed out|dns error' \
        "$err_file"
}

# Convert crates.io HTTP-date ("Wed, 27 May 2026 11:09:09 GMT") → epoch.
http_date_to_epoch() {
    local when="$1"
    if [[ "$(uname -s)" == Darwin ]]; then
        date -j -u -f '%a, %d %b %Y %H:%M:%S GMT' "$when" '+%s' 2>/dev/null
    else
        date -u -d "$when" '+%s' 2>/dev/null
    fi
}

# Default backoff when no explicit retry window is in the log.
registry_status_default_wait() {
    local status="$1"
    case "$status" in
        429) echo $(( MIN_INTERVAL * 2 )) ;;
        408) echo 60 ;;
        500|502|503|504) echo 90 ;;
        *) echo "$MIN_INTERVAL" ;;
    esac
}

# Seconds to wait before retrying a registry error.
# Prints: wait_seconds parsed_flag http_status
#   parsed_flag=1 → wait derived from server retry window or status default
registry_retry_wait_seconds() {
    local err_file="$1"
    local when epoch now wait parsed=0 status
    status="$(registry_http_status_from_log "$err_file")"
    wait="$(registry_status_default_wait "$status")"

    when="$(
        grep -oiE '(please )?try again after [A-Za-z]{3}, [0-9]+ [A-Za-z]+ [0-9]+ [0-9:]+ GMT' \
            "$err_file" 2>/dev/null \
            | tail -1 \
            | sed -E 's/^[Pp]lease [Tt]ry again after //; s/^[Tt]ry again after //'
    )"
    if [[ -n "$when" ]]; then
        epoch="$(http_date_to_epoch "$when" || true)"
        if [[ -n "${epoch:-}" ]]; then
            now="$(date -u '+%s')"
            wait=$(( epoch - now + RATE_LIMIT_PAD ))
            parsed=1
            if (( wait < MIN_INTERVAL )); then
                wait=$MIN_INTERVAL
            fi
            if (( wait > 86400 )); then
                wait=86400
            fi
            echo "$wait $parsed ${status:-0}"
            return 0
        fi
        if grep -qiE 'try again after|published too many new crates' "$err_file"; then
            wait=$(( MIN_INTERVAL * 2 ))
            parsed=1
            echo "$wait $parsed ${status:-0}"
            return 0
        fi
    fi

    local retry_after
    retry_after="$(
        grep -oiE 'retry-after: *[0-9]+' "$err_file" 2>/dev/null \
            | tail -1 \
            | grep -oE '[0-9]+' \
            || true
    )"
    if [[ -n "$retry_after" ]]; then
        wait=$(( retry_after + RATE_LIMIT_PAD ))
        parsed=1
        echo "$wait $parsed ${status:-0}"
        return 0
    fi

    if is_retryable_registry_error "$err_file"; then
        parsed=1
    fi
    echo "$wait $parsed ${status:-0}"
}

# Sleep with a single live countdown line — easier to watch than
# silent waits during long publishes.
sleep_with_countdown() {
    local seconds="$1"
    local label="$2"
    local remaining=$seconds
    while (( remaining > 0 )); do
        printf "\r  %s — %3ds remaining " "$label" "$remaining"
        sleep 1
        remaining=$(( remaining - 1 ))
    done
    printf "\r  %s — done.                  \n" "$label"
}

# ── Package sizes ───────────────────────────────────────────────
# crates.io refuses an upload over 10 MB (10 MiB). Reads a `cargo package` /
# `cargo publish` log ("Packaging <crate> v…" then "Packaged N files, … (X
# compressed)") and prints `<crate> <bytes>` for every package over the limit;
# returns 1 if there is one.
UPLOAD_LIMIT=$(( 10 * 1024 * 1024 ))
oversized_packages() {
    python3 - "$1" "$UPLOAD_LIMIT" <<'PY'
import re, sys
log, limit = open(sys.argv[1], errors="replace").read(), int(sys.argv[2])
units = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
crate, over = None, False
for line in log.splitlines():
    m = re.match(r"\s*Packaging (\S+) v", line)
    if m:
        crate = m.group(1)
        continue
    m = re.search(r"\(([0-9.]+)(B|KiB|MiB|GiB) compressed\)", line)
    if m and crate:
        size = float(m.group(1)) * units[m.group(2)]
        if size > limit:
            print(f"{crate} {size / (1 << 20):.1f} MiB")
            over = True
        crate = None
sys.exit(1 if over else 0)
PY
}

# Crates the log reports as already on crates.io at their version.
already_published_in_log() {
    grep -oE 'crate [A-Za-z0-9_-]+@[0-9][^ ]* already exists on crates.io index' "$1" \
        | awk '{print $2}' | sort -u
}

if (( ! DRY_RUN )); then
    bold "Package sizes (cargo package --workspace --no-verify)"
    size_log="$(mktemp)"
    cargo package --workspace --no-verify --allow-dirty >"$size_log" 2>&1 || {
        tail -20 "$size_log"; red "cargo package failed."; exit 1; }
    if ! over="$(oversized_packages "$size_log")"; then
        red "Over crates.io's 10 MB upload limit — nothing uploaded:"
        printf '    %s\n' "$over"
        red "Trim the package (\`exclude = [...]\` in its [package])."
        exit 1
    fi
    rm -f "$size_log"
    green "  every package is under the 10 MB limit."
fi

# ── Dry run: the whole workspace at once ────────────────────────
if (( DRY_RUN )) && cargo publish --help 2>/dev/null | grep -q -- '--workspace'; then
    args=(--workspace --dry-run --allow-dirty)
    if (( NO_VERIFY )); then
        args+=(--no-verify)
    fi
    bold ">> cargo publish ${args[*]}"
    dry_log="$(mktemp)"
    set +e
    cargo publish "${args[@]}" 2>&1 | tee "$dry_log"
    rc=${PIPESTATUS[0]}
    set -e
    echo
    bold "Dry-run summary:"
    packaged="$(grep -cE '^\s+Packaged ' "$dry_log" || true)"
    verified="$(grep -cE '^\s+Verifying ' "$dry_log" || true)"
    failed=0
    if (( rc != 0 )); then
        red "  cargo publish --dry-run failed:"
        grep -E '^error' -A4 "$dry_log" | head -20 | sed 's/^/    /'
        failed=1
    else
        green "  packaged ${packaged}, rebuilt from the package ${verified}."
    fi
    if ! over="$(oversized_packages "$dry_log")"; then
        red "  over crates.io's 10 MB upload limit:"
        printf '    %s\n' "$over"
        failed=1
    fi
    published="$(already_published_in_log "$dry_log")"
    if [[ -n "$published" ]]; then
        yellow "  already on crates.io at this version ($(echo "$published" | wc -l | tr -d ' ')) — their changes ship only after a version bump:"
        echo "$published" | sed 's/^/    ○ /'
    fi
    rm -f "$dry_log"
    if (( failed )); then
        exit 1
    fi
    green "Dry run passed."
    exit 0
fi

# ── Walk tiers ──────────────────────────────────────────────────
DRY_RUN_PASS=()
DRY_RUN_FAIL=()
ALREADY_ON_CRATES_IO=()
PUBLISHED_THIS_RUN=()

publish_one_attempt() {
    local crate="$1"
    local args=()
    args+=("--package" "$crate")
    if (( DRY_RUN )); then
        args+=("--dry-run" "--allow-dirty")
    fi
    # rlx-mlx-sys vendors MLX as a git submodule pinned to a clean upstream
    # commit, and `build.rs` applies the tracked `patches/` to that working
    # tree before CMake configures — so merely BUILDING the crate leaves three
    # files modified and `cargo publish` refuses with "files in the working
    # directory contain changes that were not yet committed into git".
    #
    # The dirt is build output, not uncommitted work: the patches themselves
    # are tracked, and the fix cannot live as a submodule commit because
    # `git submodule update` would discard it and the parent repo would never
    # record it. Published 0.2.16 shipped these sources pre-patched for the
    # same reason, and `apply_vendor_patches` is idempotent (it tries
    # `git apply --check --reverse` first), so a consumer building from the
    # tarball detects them as already applied and skips.
    #
    # Scoped to this one crate on purpose. A blanket `--allow-dirty` would let
    # genuinely uncommitted work ship silently from any of the other 70-odd.
    if [[ "$crate" == "rlx-mlx-sys" ]]; then
        args+=("--allow-dirty")
    fi
    if (( NO_VERIFY )); then
        args+=("--no-verify")
    fi
    bold ">> cargo publish ${args[*]}"
    local tmp_err
    tmp_err="$(mktemp)"
    LAST_PUBLISH_ERR=""
    # Do not trust cargo's exit code alone — crates.io 429 often returns 0.
    set +e
    cargo publish "${args[@]}" 2>&1 | tee "$tmp_err"
    local rc=${PIPESTATUS[0]}
    set -e

    if is_already_exists_error "$tmp_err"; then
        rm -f "$tmp_err"
        return 43
    fi

    if is_retryable_registry_error "$tmp_err"; then
        LAST_PUBLISH_ERR="$tmp_err"
        return 42
    fi

    if is_missing_registry_dep_error "$tmp_err"; then
        LAST_PUBLISH_ERR="$tmp_err"
        return 44
    fi

    if (( rc == 0 )) && ! grep -qE 'error(\[[0-9]+\])?: failed|error(\[[0-9]+\])?: failed to publish' "$tmp_err"; then
        rm -f "$tmp_err"
        return 0
    fi

    LAST_PUBLISH_ERR="$tmp_err"
    return 1
}

# 0 = published (or dry-run ok), 1 = hard failure, 2 = already on crates.io
publish_one() {
    local crate="$1"
    local version
    version="$(crate_version "$crate")"
    local attempt=1
    local backoff=$MIN_INTERVAL
    local missing_dep_attempts=0
    while true; do
        # `|| rc=$?` keeps `set -e` from aborting on non-zero returns (42/44).
        local rc=0
        publish_one_attempt "$crate" || rc=$?
        if (( rc == 0 )); then
            rm -f "${LAST_PUBLISH_ERR:-}"
            LAST_PUBLISH_ERR=""
            if (( DRY_RUN )); then
                DRY_RUN_PASS+=("$crate")
            fi
            return 0
        fi
        if (( rc == 43 )); then
            green "  $crate@$version already on crates.io (cargo confirmed) — skip."
            return 2
        fi
        if (( DRY_RUN )); then
            DRY_RUN_FAIL+=("$crate")
            yellow "  (dry-run: dep resolution failed — expected for non-leaf crates pre-publish)"
            rm -f "${LAST_PUBLISH_ERR:-}"
            LAST_PUBLISH_ERR=""
            return 0
        fi
        if (( rc == 44 )); then
            local missing=""
            if [[ -n "${LAST_PUBLISH_ERR:-}" && -f "$LAST_PUBLISH_ERR" ]]; then
                missing="$(missing_registry_dep_name "$LAST_PUBLISH_ERR")"
            fi
            if [[ -n "$missing" ]]; then
                local missing_ver
                missing_ver="$(crate_version "$missing")"
                missing_dep_attempts=$(( missing_dep_attempts + 1 ))
                yellow "  $crate: waiting for $missing@$missing_ver on sparse index (attempt $missing_dep_attempts), then retry."
                wait_for_index "$missing" "$missing_ver"
                rm -f "${LAST_PUBLISH_ERR:-}"
                LAST_PUBLISH_ERR=""
                sleep_with_countdown "$POLL_INTERVAL" "index settle after $missing"
                continue
            fi
            red "Publish blocked for $crate: dependency not on crates.io yet."
            red "  Check scripts/publish.sh tier order."
            exit 1
        fi
        if (( rc == 42 )); then
            local wait_sec=$MIN_INTERVAL parsed=0 http_status=0 when_human=""
            if [[ -n "${LAST_PUBLISH_ERR:-}" && -f "$LAST_PUBLISH_ERR" ]]; then
                read -r wait_sec parsed http_status < <(registry_retry_wait_seconds "$LAST_PUBLISH_ERR")
                if grep -qiE 'try again after' "$LAST_PUBLISH_ERR"; then
                    when_human="$(
                        grep -oiE '(please )?try again after [A-Za-z]{3}, [0-9]+ [A-Za-z]+ [0-9]+ [0-9:]+ GMT' \
                            "$LAST_PUBLISH_ERR" 2>/dev/null \
                            | tail -1 \
                            | sed -E 's/^[Pp]lease [Tt]ry again after //; s/^[Tt]ry again after //'
                    )"
                fi
                rm -f "$LAST_PUBLISH_ERR"
                LAST_PUBLISH_ERR=""
            fi
            if (( parsed )); then
                if (( http_status > 0 )); then
                    yellow "  crates.io HTTP $http_status for $crate — waiting ${wait_sec}s then retry (automatic)."
                else
                    yellow "  registry transient error for $crate — waiting ${wait_sec}s then retry (automatic)."
                fi
                if [[ -n "$when_human" ]]; then
                    yellow "    server window ends: $when_human (+${RATE_LIMIT_PAD}s pad)"
                fi
                attempt=1
                backoff=$MIN_INTERVAL
            else
                if (( MAX_RETRIES > 0 && attempt > MAX_RETRIES )); then
                    red "Publish failed for $crate after $MAX_RETRIES registry retries."
                    red "Re-run with --start-crate $crate to resume later."
                    exit 1
                fi
                wait_sec=$backoff
                if (( MAX_RETRIES > 0 )); then
                    yellow "  registry retry for $crate (attempt $attempt/$MAX_RETRIES) — backoff ${wait_sec}s."
                else
                    yellow "  registry retry for $crate (attempt $attempt) — backoff ${wait_sec}s."
                fi
                backoff=$(( backoff * 2 ))
                if (( backoff > 600 )); then
                    backoff=600
                fi
                attempt=$(( attempt + 1 ))
            fi
            sleep_with_countdown "$wait_sec" "crates.io registry cooldown"
            continue
        fi
        if [[ -n "${LAST_PUBLISH_ERR:-}" && -f "$LAST_PUBLISH_ERR" ]]; then
            red "  last cargo log: $LAST_PUBLISH_ERR"
        fi
        red "Publish failed for $crate (non-retryable, exit $rc)."
        red "Re-run with --start-crate $crate (or a later one) to resume."
        exit 1
    done
}

# Resolve start position.
skip_until_tier=$START_TIER
skip_until_crate="$START_CRATE"

for tier_idx in "${!TIERS[@]}"; do
    if (( tier_idx < skip_until_tier )); then
        continue
    fi
    tier="${TIERS[$tier_idx]}"
    bold "── Tier $tier_idx ────────────────────────────────────────"

    published_in_tier=0
    for crate in $tier; do
        version="$(crate_version "$crate")"

        # Skip past --start-crate if specified.
        if [[ -n "$skip_until_crate" ]]; then
            if [[ "$crate" != "$skip_until_crate" ]]; then
                yellow "  skip $crate (resume target: $skip_until_crate)"
                continue
            fi
            skip_until_crate=""
        fi

        # Already on crates.io at this crate's local version — no upload.
        if (( SKIP_PUBLISHED )) && (( ! DRY_RUN )); then
            if version_on_crates_io "$crate" "$version"; then
                green "  skip $crate@$version (already on crates.io)"
                ALREADY_ON_CRATES_IO+=("$crate@$version")
                continue
            fi
        fi

        # Rate-limit floor only between actual uploads (not after skips).
        if (( published_in_tier > 0 )) && (( ! DRY_RUN )); then
            sleep_with_countdown "$MIN_INTERVAL" "rate-limit floor"
        fi

        pub_rc=0
        publish_one "$crate" || pub_rc=$?
        if (( pub_rc == 2 )); then
            ALREADY_ON_CRATES_IO+=("$crate@$version")
            continue
        fi
        if (( pub_rc != 0 )); then
            exit 1
        fi

        PUBLISHED_THIS_RUN+=("$crate@$version")
        published_in_tier=$(( published_in_tier + 1 ))

        # Post-publish: poll the index until the new version is
        # actually queryable, so the *next* crate's dep resolution
        # doesn't 404. Dry runs skip this entirely.
        if (( ! DRY_RUN )); then
            wait_for_index "$crate" "$version"
        fi
    done

    # Between-tier extra delay only when this tier uploaded something.
    if (( ! DRY_RUN )) && (( tier_idx + 1 < ${#TIERS[@]} )) && (( published_in_tier > 0 )); then
        sleep_with_countdown "$BETWEEN_DELAY" "between-tier (let crates.io index settle)"
    fi
done

if (( DRY_RUN )); then
    echo
    bold "Dry-run summary:"
    green "  passed (full dry-run incl. dep resolution): ${#DRY_RUN_PASS[@]}"
    if (( ${#DRY_RUN_PASS[@]} > 0 )); then
        for c in "${DRY_RUN_PASS[@]}"; do echo "    ✓ $c"; done
    fi
    if (( ${#DRY_RUN_FAIL[@]} > 0 )); then
        yellow "  metadata + packaging ok, dep resolution fails (expected pre-publish): ${#DRY_RUN_FAIL[@]}"
        for c in "${DRY_RUN_FAIL[@]}"; do echo "    ⚠ $c"; done
        echo
        yellow "Non-leaf crates can only fully dry-run after their leaves are"
        yellow "actually published — that's why they show ⚠ above. Real publish"
        yellow "in tier order will succeed."
    fi
else
    echo
    if (( ${#PUBLISHED_THIS_RUN[@]} > 0 )); then
        green "Published this run (${#PUBLISHED_THIS_RUN[@]}):"
        for c in "${PUBLISHED_THIS_RUN[@]}"; do echo "    ✓ $c"; done
    fi
    if (( ${#ALREADY_ON_CRATES_IO[@]} > 0 )); then
        yellow "Already on crates.io — skipped (${#ALREADY_ON_CRATES_IO[@]}):"
        for c in "${ALREADY_ON_CRATES_IO[@]}"; do echo "    ○ $c"; done
    fi
    if (( ${#PUBLISHED_THIS_RUN[@]} == 0 )) && (( ${#ALREADY_ON_CRATES_IO[@]} > 0 )); then
        green "Nothing left to publish — every listed crate is already at its local version on crates.io."
    elif (( ${#PUBLISHED_THIS_RUN[@]} > 0 )); then
        green "Publish run finished."
    else
        green "All tiers processed."
    fi
fi
