#!/usr/bin/env bash
# Optional single endpoint when all four masters run on this host.
set -euo pipefail
ulimit -Sn 1048576
source "$(dirname -- "${BASH_SOURCE[0]}")/config.txt" gateway
haproxy=$(/opt/conda/bin/python -c 'from ray_haproxy import get_haproxy_binary; print(get_haproxy_binary())')
exec "$haproxy" -db -f /dev/stdin < <(
    cat <<'CFG'
global
    nbthread 4
    maxconn 16384
defaults
    mode http
    option http-server-close
    option abortonclose
    option forwardfor
    retries 0
    timeout connect 10s
    timeout client 1h
    timeout server 1h
    timeout check 12s
frontend public
    bind :60011
    http-request return status 426 if { path -i /pd_register /kv_move_status }
    http-request set-header X-Forwarded-Proto http
    default_backend masters
backend masters
    balance leastconn
    option http-no-delay
    option httpchk GET /health
    http-check expect status 200
    default-server check inter 10s fall 2 rise 1
CFG
    for port in "${PD_MASTER_PORTS[@]}"; do
        echo "    server master_$port 127.0.0.1:$port"
    done
)
