#!/usr/bin/env bash
# Smoke test for the scripted GUI capture: runs a short simulation with
# `--screenshot ... hidden exit` and validates screenshots.json with python.
# Usage: [STRICT=1] tools/gui_screenshot_smoke.sh [output-dir]   (needs bin/PHOENIX_GUI.exe and a GPU/GL context)
# Windows that still scroll after growing are reported as warnings; STRICT=1 turns them into failures.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
exe="$root/bin/PHOENIX_GUI.exe"
out="${1:-$(mktemp -d)}"
shots="$out/screenshots"

[ -x "$exe" ] || { echo "missing $exe" >&2; exit 2; }
mkdir -p "$out"

timeout 120 "$exe" -start \
    --envelope pulse 0.01 add width 10 10 pos 30 0 charge 2 exponent 5 type gauss momenta 0 0 time iexp 500 1e5 0.1 \
    --initRandom 1 42 --seed 42 --threads 8 --time 200 --precision fp32 --backend cuda --N 256 256 \
    --process points every 1 ps --process cuts every 1 ps --trackPoint psi 64 64 tagname p1 fft window 64 --trackCut psi x 64 tagname v sfft tfft window 64 --trackTopology psi tagname core --matrixStats psi tagname s every 1 \
    --path "$out" --screenshot dir "$shots" after 5 ps full hidden exit
rc=$?

python -I - "$shots" "$rc" <<'PY'
import json, os, sys
shots, rc = sys.argv[1], int(sys.argv[2])
strict = os.environ.get("STRICT") == "1"
assert rc == 0, f"exit code {rc}"
m = json.load(open(os.path.join(shots, "screenshots.json")))
entries = m["entries"]
assert entries, "no entries"
files = [e["file"] for e in entries]
assert len(files) == len(set(files)), "file name collision"
for e in entries:
    p = os.path.join(shots, e["file"])
    assert os.path.getsize(p) > 0, f"empty {p}"
    if e["truncated"]:
        msg = f"still scrolls: {e['file']} (overflow {e.get('overflow_h', 0):.0f} px)"
        assert not strict, msg
        print("WARN:", msg)
    assert "##" not in e["title"], f"id leaked into title: {e['title']}"
assert "workspace.png" in files, "workspace.png missing"
assert not m["failed"], m["failed"]
print(f"OK: {len(entries)} images, {len(m['skipped'])} skipped, t={m['t']:.2f}")
PY
