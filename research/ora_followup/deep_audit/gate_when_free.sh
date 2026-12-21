#!/bin/bash
# Wait outside any GPU lock for all 85 verified interventions, then run
# exactly one offline review during a natural gap. Never relaunch a trial.
set -eu
umask 077
[[ "$PWD" == "/data1/workspace/gaoyuxuan2/ora-runtime" && "$ORA_RUNTIME" == "$PWD" ]] || exit 1
o="$PWD/followup-03-deep-audit"
p="$ORA_REPO/research/ora_followup/deep_audit"
py="$PWD/sim-v1/station/bin/python"
exec 9>>"$o/control/gate-review.lock"
flock -n 9 || exit 1
donefile="$o/control/gate-review-$PROBE_SHA.done"
while [[ ! -e "$donefile" ]]; do
    [[ ! -e followup-01/RELEASE_RESERVE && "$(git -C "$ORA_REPO" rev-parse HEAD)" == "$PROBE_SHA" ]] || exit 2
    [[ "$(df -B1 --output=avail . | tail -1)" -gt 107374182400 ]] || exit 3
    n=$(find "$o/control" -maxdepth 1 \( -name 'micro-*.json' -o -name 'combined-*.json' -o -name 'pregrasp-*.json' \) | wc -l)
    if [[ $n -ne 85 ]]; then
        [[ ! -e "$o/complete.json" ]] || exit 4
        sleep 110
        continue
    fi
    for g in 1 3 4 5 6; do
        [[ ! -e "followup-01/release-$g" ]] || continue
        if grep -q ":$(stat -c %i followup-01/job-$g.lock) " /proc/locks; then continue; fi
        log="$o/logs/gate-review-$(date +%s%N)-$g.log"
        echo "$(date -Is) $log"
        if "$py" -IBu followup-01/run_card.py "$g" "$py" -IBu "$p/gate_review.py" >"$log" 2>&1 </dev/null; then
            grep '^GATE_DONE ' "$log" >"$donefile"
            exit 0
        elif ! grep -qE 'BlockingIOError|GPU busy' "$log"; then
            echo "Review needs inspection $log"
            exit 5
        fi
    done
    sleep 5
done
