#!/bin/bash
# CPU-only lock acquisition supervisor. All workers are launched by run_card.
set -u
umask 077
case "$1" in 1|3|4|5|6) g="$1";; *) exit 1;; esac
rt=/data1/workspace/gaoyuxuan2/ora-runtime
[[ "$(pwd -P)" == "$rt" && "$ORA_RUNTIME" == "$rt" ]] || exit 1
o="$rt"/followup-03-deep-audit
p="$ORA_REPO"/research/ora_followup/deep_audit
py="$rt"/sim-v1/station/bin/python
exec 9>>"$o/control/dispatcher-$g.lock"
if [[ "${2:-}" == "handover" ]]; then
    flock -w 5100 9 || exit 1
else
    flock -n 9 || exit 1
fi
idle=0
errors=0
while [[ ! -e "$o/complete.json" ]]; do
    if [[ -e "$o/control/hold" && "$(cat "$o/control/hold")" != "investigate:433c637:physical-grasp-site-vs-encoder-frame" ]]; then exit 0; fi
    if [[ -e "$o/control/pause" && "$(cat "$o/control/pause")" != "retire:b8e111a51757ce4c1efdfb05167eda47f1c5f248" ]]; then exit 0; fi
    [[ "$(git -C "$ORA_REPO" rev-parse HEAD)" == "$PROBE_SHA" ]] || exit 2
    [[ ! -e followup-01/RELEASE_RESERVE && ! -e "followup-01/release-$g" ]] || exit 3
    [[ "$(df -B1 --output=avail . | tail -1)" -gt 107374182400 ]] || exit 4
    log="$o/logs/batch-$(date +%s%N)-$g.log"
    echo "$(date -Is) $log"
    "$py" -IBu followup-01/run_card.py "$g" "$py" -IBu "$p/batch.py" >"$log" 2>&1 </dev/null
    rc=$?
    echo "$(date -Is) status $rc"
    case "$rc" in
        0|22) exit 0;;
        20) idle=0; errors=0; sleep 3;;
        21) idle=$((idle+1)); if [[ $idle -ge 30 ]]; then exit 0; fi; sleep 105;;
        *)
            if grep -qE 'BlockingIOError|GPU busy' "$log"; then
                sleep $((45+5*g))
            else
                errors=$((errors+1))
                if [[ $errors -ge 3 ]]; then exit 5; fi
                sleep 45
            fi;;
    esac
done
