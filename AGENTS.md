# DeepSeek V4.1

This branch is dedicated to LightLLM development for DeepSeek V4.1.

## Formal deployments and tests

1. Push the source changes to `upstream/deepseek41`, fetch the remote branch, and resolve the full commit SHA to use.
2. Before launching a formal deployment or running a formal test, build the container image from a clean checkout of that exact commit. Run the deployment or test with the resulting image and record its digest or immutable image ID. Keep local source edits and source overlays out of formal runs.
   - Exception for the H200 development machines below: they are containers without a container runtime, so they cannot run a new image. On them, export the exact commit with `git archive`, copy the archive to the nodes, and run from the extracted tree. Record the archive's sha256 and identify the runtime environment (`/opt/conda` and the dependency directories on `PYTHONPATH`) by path and checksum. The other rules still apply: use no local edits and no overlays.
3. Save a run record in `docs/deepseek41/`. Include the full `upstream/deepseek41` commit SHA and the exact image build, deployment, and test commands used, as applicable. Record the configuration and artifact locations needed to repeat the run. Keep credentials out of Git.
4. Before starting an experiment, review relevant records under `/data6/exp_logs`. Launch LightLLM and run experiments through `exp`, and link the experiment record from the run record.

See [the run record template](docs/deepseek41/README.md) for the details to capture. Local development checks can guide iteration. Use the remote-built image workflow for formal results, or the `git archive` workflow on the H200 development machines. Judge performance results against [the serving SLA](docs/deepseek41/SLA.md).

## Current goal

Find and deliver the best-performing LightLLM deployment of `/nvme/sensetime-sensenova-v69-flash-763b-fp8-v56-step927` for this model's production traffic, scored as the largest SLA-passing replay session ratio per GPU (see [the serving SLA](docs/deepseek41/SLA.md)).

The eight H200 machines below are the **development/debug machines** available for the search — a hardware budget, not a required deployment size. The deployment topology (the PD ratio and how many machines it spans) is an **output** of the optimization, chosen to maximize per-GPU serving performance, not a fixed input. A smaller topology is a valid and preferred answer when it scores best per GPU: for example, if 1P1D on two machines performs well, delivering two machines is fine. Report the chosen topology, its per-GPU score, and the absolute capacity it delivers, and keep the recipe reproducible at that topology.

## H200 development machines

There are eight machines, each with 8x H200. **These machines will be reclaimed on 2026-12-12 (Beijing time / UTC+8).** Reach the jump host first, then each inner node from it:

| Node | Internal IP | Access |
|---|---|---|
| jump host | 10.120.0.20 (eth0) | `ssh -A -p 19009 root@180.184.148.138` |
| node 28 | 10.120.0.28 | `ssh -A -p 19009 root@180.184.148.138 "ssh -p 8090 root@10.120.0.28"` |
| node 29 | 10.120.0.29 | `ssh -A -p 19009 root@180.184.148.138 "ssh -p 8090 root@10.120.0.29"` |
| node 30 | 10.120.0.30 | `ssh -A -p 19009 root@180.184.148.138 "ssh -p 8090 root@10.120.0.30"` |
| node 31 | 10.120.0.31 | `ssh -A -p 19009 root@180.184.148.138 "ssh -p 8090 root@10.120.0.31"` |
| node 32 | 10.120.0.32 | `ssh -A -p 19009 root@180.184.148.138 "ssh -p 8090 root@10.120.0.32"` |
| node 33 | 10.120.0.33 | `ssh -A -p 19009 root@180.184.148.138 "ssh -p 8090 root@10.120.0.33"` |
| node 34 | 10.120.0.34 | `ssh -A -p 19009 root@180.184.148.138 "ssh -p 8090 root@10.120.0.34"` |

For non-interactive use, `ssh -o BatchMode=yes -J root@180.184.148.138:19009 -p 8090 root@10.120.0.<N>` also works and needs no agent forwarding.

Environment notes:

- Every machine is a container. `/nvme` is the container's writable overlay layer, not a persistent volume, so recreating the pod deletes everything under it, including the converted checkpoint. The original MXFP8 checkpoint is `/nvme/sensetime-sensenova-v69-flash-763b-mxfp8-v56-step927`. The offline B128 conversion scripts live in `/root/step927_conv/`.
- `/dev/shm` is 920 GiB, and the container memory limit is 1840 GiB. Leave `/dev/shm` to LightLLM: with DP>1, the two Engram tables take 188.8 GiB of it.
- When killing processes on these machines, use `pkill -f` patterns that cannot match the calling shell, for example `"[a]pi_server"`.
