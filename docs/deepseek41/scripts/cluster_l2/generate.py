"""Exercise role switching or compare actual remote delta reuse with partial local hits."""
import concurrent.futures as cf
import json
import sys
import time
import urllib.request as u
import numpy as np
import xxhash
from lightllm.common.kv_cache.cluster_l2 import ClusterConfig

url = "http://10.120.0.42:18191"
cfg = ClusterConfig.from_env()


def gen(text, n):
    req = u.Request(
        url + "/generate",
        data=json.dumps(
            dict(inputs=text, parameters=dict(do_sample=False, max_new_tokens=n, ignore_eos=True, return_details=True))
        ).encode(),
        headers={"Content-Type": "application/json", "X-Session-Id": "cluster-dev", "X-Agent-Branch": "case1"},
    )
    start = time.monotonic()
    try:
        with u.urlopen(req, timeout=160) as res:
            r = json.load(res)
    except u.HTTPError as e:
        print(e.read()[:500])
        raise
    print(
        "generated",
        time.monotonic() - start,
        r["prompt_tokens"],
        r["count_output_tokens"],
        r["finish_reason"],
        r["generated_text"][0][:80],
        r["tokens"][0],
        flush=True,
    )
    assert r["count_output_tokens"] == n
    return r


if sys.argv[1] in ("burst", "pair"):
    size = 40000 if sys.argv[1] == "burst" else 6
    with cf.ThreadPoolExecutor(4) as pool:
        jobs = [
            pool.submit(gen, (" " + w) * size + " the capital of France is", 16)
            for w in ["chair", "cup", "apple", "life"]
        ]
        for j in jobs:
            j.result()
    sys.exit()
if sys.argv[1] == "decode":
    gen("Write about the capital of France in detail.", 520)
    sys.exit()
if sys.argv[1] == "short":
    gen("The capital of France is", 8)
    sys.exit()
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/nvme/sensetime-sensenova-v69-flash-763b-fp8-v56-step927", trust_remote_code=True)
text = " ".join([sys.argv[1]] * 8170) + "\nCount from one to a hundred. One, two,"
r = gen(text, 48)
ids = tok.encode(text, add_special_tokens=True)
if len(ids) != r["prompt_tokens"]:
    ids = tok.encode(text, add_special_tokens=False)
assert len(ids) == r["prompt_tokens"] and len(ids) < 8192
ids.extend(t["id"] for t in r["tokens"])
key = xxhash.xxh3_128_intdigest(np.array(ids[:8192], dtype=np.uint64)), 8192


def probe():
    results = [cfg.probe(n, [key]) for n in cfg.nodes]
    print("pages", results, flush=True)
    return results


before = probe()
full = text + r["generated_text"][0] + "\n" + " pear" * 3200 + "\nThe capital of France is"
assert (
    tok.encode(full, add_special_tokens=len(tok.encode(text, add_special_tokens=True)) == r["prompt_tokens"])[:8192]
    == ids[:8192]
)
with cf.ThreadPoolExecutor(8) as pool:
    jobs = [pool.submit(gen, full, 10) for _ in range(6)]
    results = [j.result() for j in jobs]
after = probe()
print("hit lengths", [r["tokens"][0]["prompt_cache_len"] for r in results])
assert len({tuple(t["id"] for t in r["tokens"]) for r in results}) == 1
assert any(p["ready"][0] for p in before) and sum(p["exported"] for p in after) > sum(p["exported"] for p in before)
assert any(r["tokens"][0]["prompt_cache_len"] == 8192 for r in results)
