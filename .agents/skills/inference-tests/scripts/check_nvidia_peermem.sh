#!/usr/bin/env bash
# Check the local GPUDirect module and optionally inspect a NIXL run's logs.
set -euo pipefail

status=0
if [[ -d /sys/module/nvidia_peermem ]] || grep -q '^nvidia_peermem ' /proc/modules; then
    echo "OK: nvidia_peermem loaded"
else
    echo "FAIL: nvidia_peermem not detected"
    status=1
fi

if [[ -n ${1:-} ]]; then
    for log in "$1/prefill.log" "$1/decode.log"; do
        if [[ ! -r $log ]]; then
            echo "FAIL: cannot read $log"
            status=1
        elif grep -q 'GPUDirect RDMA is not detected' "$log"; then
            echo "FAIL: $log reports GPUDirect RDMA is not detected"
            status=1
        elif grep -q 'GPUDirect RDMA is detected' "$log"; then
            echo "OK: $log reports GPUDirect RDMA is detected"
        else
            echo "UNKNOWN: no GPUDirect RDMA detection message in $log"
        fi
    done
fi
exit "$status"
