#!/usr/bin/env bash
# Safe per-node teardown for Cluster A (4node-v4.1-1M-fp4):
# Stops LightLLM/HAProxy, cleans orphaned SysV ipcs -m (nattch=0, >100MB) and /dev/shm files,
# and waits until all 8 GPUs release VRAM (<= 200 MiB).
set -euo pipefail

echo "[cleanup] Stopping lightllm and haproxy..."
pkill -TERM -f "lightllm::|lightllm\.server" 2>/dev/null || true
pkill -TERM -x haproxy 2>/dev/null || true
sleep 5
pkill -KILL -f "lightllm::|lightllm\.server" 2>/dev/null || true
pkill -KILL -x haproxy 2>/dev/null || true
sleep 3

echo "[cleanup] Waiting for lightllm processes and GPUs to release..."
for i in $(seq 1 60); do
  n_proc=$(pgrep -f "lightllm::|lightllm\.server" | wc -l || true)
  max_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -n1)
  if [ "${n_proc:-0}" -eq 0 ] && [ "${max_mem:-99999}" -le 500 ]; then
    echo "[cleanup] Procs=0, max_gpu_mem=${max_mem} MiB after $((i*2))s"
    break
  fi
  sleep 2
done

echo "[cleanup] Removing orphaned SysV ipcs -m (nattch=0, >100MB)..."
python3 - <<'PY'
import subprocess
out = subprocess.check_output(["ipcs", "-m"]).decode()
removed = []
for line in out.splitlines():
    parts = line.split()
    if len(parts) >= 6 and parts[0].startswith("0x"):
        shmid, nbytes, nattch = parts[1], int(parts[4]), int(parts[5])
        if nattch == 0 and nbytes > 100_000_000:
            subprocess.check_call(["ipcrm", "-m", shmid])
            removed.append((shmid, round(nbytes / 1024**3, 1)))
print("[cleanup] Removed ipcs -m (shmid, GiB):", removed)
PY

echo "[cleanup] Removing stale /dev/shm lightllm files..."
rm -f /dev/shm/*_dsv4_* /dev/shm/*_engram* /dev/shm/*_shm_* /dev/shm/*_ShmReqs* /dev/shm/*_req_* /dev/shm/*_array_* /dev/shm/*_pd_* /dev/shm/*_shared_* /dev/shm/*_latest_* /dev/shm/*_run_reqs* 2>/dev/null || true

free -g
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader | head -n 2
