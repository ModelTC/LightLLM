import gc
import subprocess
import sys
from unittest.mock import Mock

import pytest

from lightllm.utils.decode_gc import freeze_decode_heap


@pytest.mark.parametrize("mode,flag", [("decode", None), ("decode", "0"), ("prefill", "1"), ("normal", "1")])
def test_disabled_or_non_decode_does_not_touch_gc(monkeypatch, mode, flag):
    if flag is None:
        monkeypatch.delenv("LIGHTLLM_DECODE_GC_FREEZE", raising=False)
    else:
        monkeypatch.setenv("LIGHTLLM_DECODE_GC_FREEZE", flag)
    collect, freeze = Mock(), Mock()
    monkeypatch.setattr(gc, "collect", collect)
    monkeypatch.setattr(gc, "freeze", freeze)
    assert freeze_decode_heap(mode) == 0
    collect.assert_not_called()
    freeze.assert_not_called()


def test_decode_gc_freeze_keeps_request_cycles_collectible(monkeypatch):
    # A real freeze is process-wide. Isolate it from pytest and the rest of the suite.
    monkeypatch.setenv("LIGHTLLM_DECODE_GC_FREEZE", "1")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import gc
import weakref
from lightllm.utils.decode_gc import freeze_decode_heap

class Request:
    pass

def cycle():
    obj = Request()
    obj.ref = obj
    return weakref.ref(obj)

before = cycle()
threshold = gc.get_threshold()
assert freeze_decode_heap("decode") > 0
assert before() is None
assert gc.isenabled() and threshold == gc.get_threshold()
after = cycle()
assert freeze_decode_heap("decode") == 0
gc.collect()
assert after() is None
""",
        ],
        check=True,
        timeout=60,
    )
