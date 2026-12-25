from types import SimpleNamespace

import numpy as np
import pytest

from lightllm.server.router.model_infer.mode_backend.dp_backend import control_state


@pytest.mark.parametrize(argnames="aggressive", argvalues=[True, False])
def test_schedule_publishes_decode_bound_even_on_idle_rank(monkeypatch: pytest.MonkeyPatch, aggressive: bool):
    args = SimpleNamespace(disable_aggressive_schedule=not aggressive, router_max_wait_tokens=1)
    monkeypatch.setattr(target=control_state, name="get_env_start_args", value=lambda: args)
    scheduler = control_state.DPControlState(backend=None)
    run = control_state.RunWay

    def step(prefill: int, decode: int):
        return scheduler.select_run_way(
            dp_prefill_req_nums=np.array(object=[0, prefill]),
            dp_decode_req_nums=np.array(object=[0, decode]),
            prefill_reqs=[],
            decode_reqs=[],
        )

    assert step(prefill=0, decode=0) == run.PASS
    assert step(prefill=1, decode=5) == (run.PREFILL if aggressive else run.DECODE)
    assert step(prefill=1, decode=2) == run.PREFILL
    for count in (4, 9, 1):
        assert step(prefill=0, decode=count) == run.DECODE
        assert scheduler.max_decode_requests == count
    assert step(prefill=0, decode=0) == run.PASS
