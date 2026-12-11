#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/config.txt"

exec python -m lightllm.server.api_server \
    --run_mode config_server \
    --config_server_host "$CONFIG_SERVER_IP" \
    --config_server_port "$CONFIG_SERVER_PORT"
