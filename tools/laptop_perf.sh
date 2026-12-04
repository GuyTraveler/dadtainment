#!/usr/bin/env bash
# Automated laptop play sweep: opens every game full screen with the
# autoplay bots, records the engine's frame timing (DAD_STATS) and prints
# one summary line per game: the render rate, slow frames, and hitches
# (frames over 50 ms, which show as stutter on the TV).
#   tools/laptop_perf.sh [seconds per game] [game ids...]
# Needs a release build; close play_laptop.cmd first (one engine at a time).
set -uo pipefail
cd "$(dirname "$0")/.."
secs=${1:-40}
shift || true
games=("$@")
[ ${#games[@]} -eq 0 ] && games=(popcorn francci-redux bot-arena climb lost-temple splat-squad skybound mech-city neon-knockout sky-show zombie-party holiday-cheer pet-pals number-garden lily-pond play-place kitchen game-room)
out=${DAD_PERF_OUT:-target/laptop_perf}
mkdir -p "$out"
exe="$out/dadtainment_perf.exe"
cp -f target/release/dadtainment.exe "$exe"
summary="$out/summary.txt"
echo "laptop sweep $(date '+%F %R'), ${secs}s per game, 60 fps cap" | tee "$summary"
printf '%-15s %7s %7s %7s %8s %8s\n' game fps p50ms p95ms worstms hitches | tee -a "$summary"
for g in "${games[@]}"; do
    log="$out/$g.log"
    rm -f "$log"
    DAD_GAME=$g DAD_AUTOPLAY=1 DAD_FULLSCREEN=1 DAD_STATS="$log" DAD_POSE_PORT=7890 \
        "$exe" >"$out/$g.out" 2>&1 &
    pid=$!
    sleep "$secs"
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    if [ ! -s "$log" ]; then
        printf '%-15s did not run (see %s)\n' "$g" "$out/$g.out" | tee -a "$summary"
        continue
    fi
    # Skip the first 6 s (loading), then average the rest.
    awk -v g="$g" '
        { t=$2+0; if (t < 6) next
          for (i=1;i<=NF;i++) {
            if ($i=="render") fps+= $(i+1)
            if ($i=="p50") p50+= $(i+1)
            if ($i=="p95") { if ($(i+1) > p95) p95=$(i+1) }
            if ($i=="max" && !seenmax) { if ($(i+1) > worst) worst=$(i+1); seenmax=1 }
            if ($i ~ /^hitches/) hitches+= $(i+1)
          }
          seenmax=0; n++ }
        END { if (n) printf "%-15s %7.1f %7.1f %7.1f %8.0f %8d%s\n", g, fps/n, p50/n, p95, worst, hitches, (fps/n < 55 || hitches > 3) ? " <-- check" : "" }
    ' "$log" | tee -a "$summary"
done
echo "logs: $out" | tee -a "$summary"
