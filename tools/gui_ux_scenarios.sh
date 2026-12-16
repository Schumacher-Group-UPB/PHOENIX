#!/usr/bin/env bash
# GUI UX baseline: runs scenarios S1-S8 (okf/architecture/gui-capture.md) with `--screenshot ... full hidden exit`.
# Usage: tools/gui_ux_scenarios.sh [-o <shots dir>] [S1 S2 ...]   (default: all, into $TMPDIR/gui_ux_shots/baseline)
# env: SHOTS_DIR (same as -o), RUN_DIR (run outputs and console logs)
set -u
root="$(cd "$(dirname "$0")/.." && pwd)"
exe="$root/bin/PHOENIX_GUI.exe"
shots="${SHOTS_DIR:-${TMPDIR:-/tmp}/gui_ux_shots/baseline}"
if [ "${1:-}" = "-o" ]; then shots="$2"; shift 2; fi
runs="${RUN_DIR:-${TMPDIR:-/tmp}/gui_ux_runs}"
[ -x "$exe" ] || { echo "missing $exe" >&2; exit 2; }

PULSE=(--envelope pulse 0.01 add width 10 10 pos 30 0 charge 2 exponent 5 type gauss momenta 0 0 time iexp 500 1e5 0.1
       --initRandom 1 42 --seed 42 --threads 8 --precision fp32 --backend cuda)
# NOTE: at N=128 this tracker/output combination asserts in the GUI (imgui.h:2179), hence N>=256 throughout
TRACK=(--trackPoint psi 100 100 tagname p1 fft window 64 --trackCut psi x 100 tagname v sfft tfft window 64
       --trackTopology psi tagname core --matrixStats psi tagname s every 1)

# run <scenario-dir> <screenshot-spec> <args...>
run() {
    local name="$1" spec="$2"; shift 2
    mkdir -p "$shots/$name" "$runs/$name"
    echo "== $name"
    # shellcheck disable=SC2086
    timeout 180 "$exe" "$@" --path "$runs/$name" --screenshot dir "$shots/$name" $spec full hidden exit \
        > "$runs/$name/console.log" 2>&1
    echo "   exit=$? files=$(ls "$shots/$name" | wc -l)"
}

sel=("$@"); has() { [ ${#sel[@]} -eq 0 ] && return 0; for s in "${sel[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }

# S1 Setup mode: no -start
has S1 && run S1_setup "" 

# S2 gpscalar pulse run with all trackers
has S2 && run S2_gpscalar_pulse "after 5 ps" -start "${PULSE[@]}" --time 200 --N 256 256 \
    --process points every 1 ps --process cuts every 1 ps --process stats every 1 ps "${TRACK[@]}"

# S3 gptetm (launch.json args, N reduced) with FFT mask and tracker set
has S3 && run S3_gptetm "after 12 ps" -start --precision fp32 --system gptetm gamma_c 0.15 gamma_r 0.225 g_c 3e-06 g_r 6e-06 R 0.01 \
    delta_LT 2.5e-05 g_pm 6e-07 m_eff 0.00056856 h_bar_s 0.0006582119569 --N 256 256 --L 200.0 200.0 --boundary zero --time 100 step 0.2 \
    --envelope initial_state_plus 1 add width 8.485 8.485 charge -4 type gauss+ring \
    --envelope initial_state_minus 1 add width 8.485 8.485 charge 0 type gauss+ring \
    --envelope pump_plus+pump_minus 100.0 add width 8.485 8.485 type gauss+ring \
    --initRandom 1e-07 random --process points every 1 ps --process cuts every 1 ps --process stats every 1 ps \
    --trackPoint psi_plus 100 100 tagname p1 fft window 64 --trackPoint psi_minus 60 100 tagname p2 fft window 64 \
    --trackCut psi_plus x 100 tagname v sfft tfft window 64 --trackCut psi_minus y 80 tagname h sfft tfft window 64 \
    --trackTopology psi_plus tagname core --trackTopology psi_minus tagname core \
    --matrixStats psi_plus tagname plus every 1 --matrixStats psi_minus tagname minus every 1

# S4 adaptive solver + dt schedule + timeline events (timeline file written below)
if has S4; then
    mkdir -p "$runs/S4_adaptive_timeline"
    cat > "$runs/S4_adaptive_timeline/tl.json" <<'JSON'
{"events":[{"iter":0,"t":20,"key":"gamma_c","value":"0.2","seed":0,"category":"parameter"},
           {"iter":0,"t":40,"key":"gamma_c","value":"0.1","seed":0,"category":"parameter"}]}
JSON
    run S4_adaptive_timeline "after 60 ps" -start "${PULSE[@]}" --N 256 256 --time 100 \
        --solver DP45 adaptive tol 1e-4 --timeline "$runs/S4_adaptive_timeline/tl.json" \
        --process points every 1 ps --process cuts every 1 ps --process stats every 1 ps "${TRACK[@]}"
    run S4b_dt_schedule "after 60 ps" -start "${PULSE[@]}" --N 256 256 --time 100 at 10ps step 0.02ps at 30ps step 0.005ps \
        --solver RK4 --timeline "$runs/S4_adaptive_timeline/tl.json" \
        --process points every 1 ps --process cuts every 1 ps --process stats every 1 ps "${TRACK[@]}"
fi

# S5 history output (matrices + interval movie)
has S5 && run S5_history "after end" -start "${PULSE[@]}" --N 256 256 --time 30 \
    --process output matrices every 2 ps --process output interval every 4 ps all --process points every 1 ps --process cuts every 1 ps --process stats every 1 ps \
    --trackPoint psi 100 100 tagname p1 fft window 64 --trackCut psi x 100 tagname v sfft tfft window 64 --trackTopology psi tagname core --matrixStats psi tagname s every 1

# S6 benchmark
has S6 && run S6_benchmark "after 20 ps" -start "${PULSE[@]}" --N 256 256 --time 60 --benchmark every 5 verbose \
    --process points every 1 ps --process stats every 1 ps

# S7 envelope-heavy: several envelopes of different types incl. time-dependent
has S7 && run S7_envelopes "after 5 ps" -start --threads 8 --precision fp32 --backend cuda --seed 1 --N 192 192 --time 100 \
    --envelope pulse 0.01 add width 10 10 pos 30 0 charge 2 exponent 5 type gauss momenta 0 0 time iexp 500 1e5 0.1 \
    add width 6 6 pos -30 20 charge -1 type ring momenta 0.1 0 \
    add width 12 4 pos 0 -30 type gauss momenta 0 0.05 \
    --envelope pump 5 add width 40 40 type gauss+ring --initRandom 1 42 \
    --process points every 1 ps --process cuts every 1 ps --process stats every 1 ps "${TRACK[@]}"

has S7 && run S7b_envelope_editor "after 5 ps open Envelope Editor:pulse,Mode Reference" -start "${PULSE[@]}" --N 192 192 --time 100 \
    --process points every 1 ps --process stats every 1 ps

# S8 UI scale 1.5 and the light theme (`--ui-scale`, `--theme`)
if has S8; then
    run S8_scale15 "after 5 ps" -start "${PULSE[@]}" --N 256 256 --time 100 --ui-scale 1.5 \
        --process points every 1 ps --process cuts every 1 ps --process stats every 1 ps "${TRACK[@]}"
    run S8b_light "after 5 ps" -start "${PULSE[@]}" --N 256 256 --time 100 --theme light \
        --process points every 1 ps --process cuts every 1 ps --process stats every 1 ps "${TRACK[@]}"
    run S8c_setup_scale15_light "" --ui-scale 1.5 --theme light
fi
