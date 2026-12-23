#!/bin/bash
# Run from ora-runtime. The card lease belongs to the shell that waits for its three children.
set -eu
phase=$1
root="$D/$phase"
logs="$D/logs/$phase"
mkdir -p "$root" "$logs"
export ST="$ORA_RUNTIME/sim-v1/station/bin/python" root logs
export module=worker
if [[ $phase = smoke* ]]; then export module=smoke; fi
export PYTHONUNBUFFERED=1 ORA_POLICY_GIB=23 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
n=0
pids=()
for g in 1 3 4 5 6; do
    python3 followup-01/run_card.py "$g" /bin/bash -c '
        pids=()
        for lane in "$@"; do
            "$ST" -Bu -m research.lifelong_memory.overnight.$module "$root" "$lane" >> "$logs/worker-$lane.log" 2>&1 &
            pids+=($!)
        done
        status=0
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        exit "$status"
    ' night "$n" "$((n+1))" "$((n+2))" >> "$logs/card-$g.log" 2>&1 &
    pids+=($!)
    n=$((n+3))
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "finished $phase status=$status" "$(date -Ins)"
exit "$status"
