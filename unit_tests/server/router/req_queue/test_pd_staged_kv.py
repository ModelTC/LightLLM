import random
from types import SimpleNamespace as Obj
from unittest.mock import MagicMock

import pytest
from lightllm.server.router.batch import Batch
from lightllm.server.router.pd_kv_stage import StagedReservation, stage_blocks
from lightllm.server.router.req_queue.chunked_prefill.impl_for_pd_prefill import PDPrefillQueue

CHUNK = 8192
CAP = 4409600


def settings(**changes):
    config = dict(
        run_mode="prefill",
        tp=16,
        dp=16,
        nnodes=2,
        page_size=256,
        diverse_mode=False,
        disable_chunked_prefill=False,
        pd_decode_allocation_policy="last_chunk",
        chunked_prefill_size=CHUNK,
    )
    return Obj(**dict(config, **changes))


def request(i, n, cur=0):
    return Obj(
        request_id=i,
        input_len=n,
        shm_cur_kv_len=cur,
        is_paused=False,
        is_aborted=False,
        pd_stage_end=0,
        pd_stage_ack=0,
        pd_stage_waiting=False,
        sample_params=Obj(suggested_dp_index=0, max_new_tokens=1, high_priority_request=False),
        get_tuple_tokens=lambda *a: (n + 1, 280),
    )


def setup_stage(limit=131072):
    q = PDPrefillQueue.__new__(PDPrefillQueue)
    q.args = settings()
    q.dp_index = 0
    q.max_total_tokens = CAP
    q.running_max_req_size = 64
    q.stage = StagedReservation(limit, q.args, CAP)
    q.is_busy = lambda: True
    q.router = MagicMock()
    r = request(1, 999999, 65536)
    waiting = request(2, 32000)
    q.waiting_req_list = [waiting]
    batch = Batch(1, [r], 8)
    worker = Obj(
        shm_req=r,
        args=q.args,
        mm_input_spans=[],
        paused=False,
        cur_kv_len=65536,
        hold_kv_len=65536,
        pd_resume_processed_tokens=0,
    )
    worker.get_chuncked_input_token_len = lambda: min(r.input_len, worker.cur_kv_len + CHUNK)
    return q, batch, r, worker, waiting


@pytest.mark.parametrize(
    "changes",
    [
        dict(tp=32),
        dict(run_mode="decode"),
        dict(pd_decode_allocation_policy="early"),
        dict(disable_chunked_prefill=True),
        dict(diverse_mode=True),
        dict(page_size=129),
    ],
)
def test_reject_unsupported(changes):
    with pytest.raises(ValueError):
        StagedReservation(131072, settings(**changes), CAP)


@pytest.mark.parametrize("limit,capacity", [(0, CAP), (-1, CAP), (123, CAP), (524288, 4000000)])
def test_reject_unbounded(limit, capacity):
    with pytest.raises(ValueError):
        StagedReservation(limit, settings(), capacity)


@pytest.mark.parametrize("reason", ["cache_jump", "initial", "media", "paused"])
def test_infer_decline(reason):
    q, b, r, w, new = setup_stage()
    q.stage.update(b, q, CAP - 1, 10)
    if reason == "cache_jump":
        w.hold_kv_len = r.pd_stage_end + 256
    elif reason == "initial":
        w.pd_resume_processed_tokens = None
    elif reason == "media":
        w.mm_input_spans = [(10, 16)]
    else:
        w.paused = True
    assert not stage_blocks(w)
    assert r.pd_stage_ack == -1
    q.stage.update(b, q, CAP - 1, 10.1)
    assert r.pd_stage_end == -1
    assert not q._can_add_new_req(new, CAP - 1, 8)[0]


def test_request_slots_and_no_credit_until_ack():
    q, b, r, w, new = setup_stage()
    q.stage.update(b, q, CAP - 1, 10)
    assert 0 < r.pd_stage_end < r.input_len and r.pd_stage_end % 256 == 0
    assert not q._can_add_new_req(new, CAP - 1, 8)[0]
    assert not stage_blocks(w)
    q.stage.update(b, q, CAP - 1, 10.1)
    assert not q._can_add_new_req(new, CAP - 1, 64)[0]
    assert not q.stage.used
    assert not q.stage.permits(new, CAP + q.stage.allowance, CAP)
    ok, full, count = q._can_add_new_req(new, CAP - 1, 8)
    assert ok and full > CAP and count == 9
    assert not q._can_add_new_req(request(3, 120000), full, count)[0]
    w.cur_kv_len = r.pd_stage_end
    assert stage_blocks(w)
    # No new admissions on an expired loan. Never release into a deficit.
    q.waiting_req_list.clear()
    q.stage.update(b, q, full, 50)
    assert stage_blocks(w)
    assert not q._can_add_new_req(new, full, count)[0]
    q.stage.update(b, q, CAP - 100, 51)
    assert not stage_blocks(w)
    assert r.pd_stage_end == -1


def test_expired_offer_late_ack_and_slot_reuse():
    q, b, r, w, new = setup_stage()
    q.stage.update(b, q, CAP - 1, 10)
    old = r.pd_stage_end
    q.stage.update(b, q, CAP - 1, 12)
    r.pd_stage_ack = old
    q.stage.update(b, q, CAP - 1, 13)
    assert not q.stage.allowance and not stage_blocks(w)
    assert r.pd_stage_end == -1
    replacement = request(99, 888888, 10000)
    q.stage.update(Batch(2, [replacement], 8), q, CAP - 1, 15)
    assert q.stage.request_id == 99
    replacement.is_aborted = True
    q.stage.update(None, q, 0, 16)
    assert q.stage.request_id is None and not q.stage.allowance


@pytest.mark.parametrize("limit", [65536, 131072, 262144, 524288])
def test_random_capacity_and_progress(limit):
    rng = random.Random(4401)
    for _ in range(500):
        q, b, r, w, new = setup_stage(limit)
        full = CAP - rng.randrange(1, limit)
        q.stage.update(b, q, full, 10)
        assert not stage_blocks(w)
        q.stage.update(b, q, full, 10.2)
        count = rng.randrange(1, 64)
        before = full
        for i in range(16):
            req = request(100 + i, rng.randrange(1, limit))
            ok, n, c = q._can_add_new_req(req, full, count)
            if ok:
                full, count = n, c
            # All non-staged requests can finish concurrently with the
            # staged request holding its last permitted page.
            assert full - (r.input_len - r.pd_stage_end) + 2 * CHUNK < CAP
            assert count <= 64
        while not stage_blocks(w):
            w.cur_kv_len += CHUNK
            assert w.cur_kv_len <= r.pd_stage_end
        q.stage.update(b, q, full, 100)
        if full >= CAP:
            assert stage_blocks(w)
        q.stage.update(b, q, before - 64, 101)
        assert not stage_blocks(w)


def test_adaptive_wait_for_kv_block_and_decline_late_cache_jump():
    q, b, r, w, new = setup_stage(524288)
    q.stage.adaptive = True
    q.stage.update(b, q, CAP - 50000, 10)
    assert not r.pd_stage_end
    q.stage.update(b, q, CAP - 1000, 11)
    assert r.pd_stage_end
    w.hold_kv_len = r.pd_stage_end + 1
    assert not stage_blocks(w)
    q.stage.update(b, q, CAP - 1000, 11.05)
    assert not q.stage.allowance and r.pd_stage_end == -1


@pytest.mark.parametrize("limit", [65536, 131072, 262144, 524288])
def test_adaptive_page_runway_and_actual_credit(limit):
    rng = random.Random(1074)
    for _ in range(350):
        q, b, r, w, new = setup_stage(limit)
        q.stage.adaptive = True
        r.shm_cur_kv_len = w.cur_kv_len = w.hold_kv_len = rng.randint(1, r.input_len - 1)
        full = CAP - 1
        q.stage.update(b, q, full, 10)
        end = r.pd_stage_end
        if not end:
            assert r.input_len - r.shm_cur_kv_len < 65536 + 8 * CHUNK + 256
            continue
        assert end % 256 == 0 and end - w.cur_kv_len >= 8 * CHUNK
        assert 65536 <= r.input_len - end < limit + 256
        assert not q.stage.permits(new, full + 1, CAP)
        assert not stage_blocks(w)
        q.stage.update(b, q, full, 10.05)
        assert 0 < q.stage.allowance <= min(limit, r.input_len - end) - 2 * CHUNK
        assert not q.stage.permits(new, CAP + q.stage.allowance, CAP)
        ok, full, _ = q._can_add_new_req(new, full, 3)
        assert ok and full - (r.input_len - end) + 2 * CHUNK < CAP
        w.cur_kv_len = end
        assert stage_blocks(w)
        q.stage.update(b, q, full, 13)
        assert stage_blocks(w) and not q.stage.allowance
        q.stage.update(b, q, CAP - 1000, 14)
        assert not stage_blocks(w)
