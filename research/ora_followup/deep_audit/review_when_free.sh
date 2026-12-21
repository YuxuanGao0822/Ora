#!/bin/bash
# Read-only supplementary analysis. Wait for a natural gap, then run_card
# obtains the same exclusive lock as every batch. No inference or new trials.
set -eu
umask 077
[[ "$PWD" == "/data1/workspace/gaoyuxuan2/ora-runtime" && "$ORA_RUNTIME" == "$PWD" ]] || exit 1
o="$PWD/followup-03-deep-audit"
p="$ORA_REPO/research/ora_followup/deep_audit"
py="$PWD/sim-v1/station/bin/python"
exec 9>>"$o/control/contact-review.lock"
flock -n 9 || exit 1
for n in 2 20; do
    if [[ -s "$o/control/contacts-$PROBE_SHA-$n.done" ]]; then continue; fi
    while true; do
        [[ ! -e followup-01/RELEASE_RESERVE && "$(git -C "$ORA_REPO" rev-parse HEAD)" == "$PROBE_SHA" ]] || exit 2
        [[ "$(df -B1 --output=avail . | tail -1)" -gt 107374182400 ]] || exit 3
        count=$(find "$o/control" -maxdepth 1 \( -name 'base-load_plates_into_dish_rack-*.json' -o -name 'base-hang_mug_on_mug_rack-*.json' \) | wc -l)
        if [[ $count -lt $n ]]; then sleep 110; continue; fi
        if [[ $count -ge 20 && $n -eq 2 ]]; then break; fi
        for g in 1 3 4 5 6; do
            [[ ! -e "followup-01/release-$g" ]] || continue
            if grep -q ":$(stat -c %i followup-01/job-$g.lock) " /proc/locks; then continue; fi
            log="$o/logs/contacts-$(date +%s%N)-$g.log"
            echo "$(date -Is) $n $log"
            if "$py" -IBu followup-01/run_card.py "$g" "$py" -IBu "$p/contact_review.py" >"$log" 2>&1 </dev/null; then
                grep '^CONTACT_DONE ' "$log" >"$o/control/contacts-$PROBE_SHA-$n.done"
                break 2
            elif ! grep -qE 'BlockingIOError|GPU busy' "$log"; then
                echo "Review needs inspection $log"
                exit 4
            fi
        done
        sleep 5
    done
done
