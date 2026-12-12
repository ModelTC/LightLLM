"""Read the local D index and verify two live branches sharing a page from the water case."""
import glob
import json
import os
import urllib.request as u
import numpy as np
from lightllm.common.kv_cache.host_prefix_l2 import _compute_node_shared_meta_layout

# Only use the metadata from this deployment, even on shared hosts.
files = glob.glob("/proc/[0-9]*/fd/*")
meta = None
for f in files:
    try:
        if "lightllm_l2_nodemeta" in os.readlink(f) and os.path.samefile(f.split("/fd/")[0] + "/cwd", "."):
            meta = f
            break
    except OSError:
        continue
if not meta:
    raise RuntimeError("No node metadata for this release")
n = int(np.fromfile(meta, dtype=np.int64, count=3)[2])
_, offsets, length = _compute_node_shared_meta_layout(n, 8)
assert os.stat(meta).st_size == length
view = np.memmap(meta, mode="r", dtype=np.int8, offset=offsets["slot_retention"], shape=(n,))


def observe(branch, event):
    text = (
        " ".join(["water"] * 8170)
        + "\nCount from one to a hundred. One, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve, thirteen, fourteen,"
        + " pear" * 3200
    )
    req = u.Request(
        "http://10.120.0.42:18191/generate",
        data=json.dumps(dict(inputs=text, parameters=dict(do_sample=False, max_new_tokens=2))).encode(),
        headers={
            "Content-Type": "application/json",
            "X-Session-Id": "cluster-dev",
            "X-Agent-Branch": branch,
            "X-Agent-Event": event,
        },
    )
    with u.urlopen(req, timeout=60) as res:
        assert json.load(res)["count_output_tokens"] == 2
    print(branch, event, view[:5].tolist(), flush=True)
    return view.copy()


start = observe("case1", "continue")
child = observe("child", "continue")
only_child = observe("case1", "end")
ended = observe("child", "end")
assert np.any((start == 1) & (child == 1) & (only_child == 1) & (ended == -1))
