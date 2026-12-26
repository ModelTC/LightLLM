from types import SimpleNamespace

import pytest
import torch

from lightllm.common.attention.backend.kernels.gdn.mtp_state_params import (
    build_dynamic_mtp_linear_att_state_params,
)
from lightllm.common.attention.backend.kernels.gdn.replayssm.replayssm_cursor import (
    advance_cursor,
)
from lightllm.common.attention.backend.kernels.gdn.replayssm.ssm_acceptance import (
    commit_ssm_prefix,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mtp_state_params_oob_and_strided_inputs():
    canary_pool = torch.full((48,), -777, dtype=torch.int32, device="cuda")
    req_to_mtp = canary_pool[16:24]  # max_req_num = 8
    req_to_mtp.copy_(torch.tensor([2, 0, 3, 1, 2, 0, 1, 3], dtype=torch.int32, device="cuda"))
    hold_req_id = 8

    # Interleave valid requests (2, 5) with negative, >= max_req_num, and HOLD rows.
    b_req_idx = torch.tensor(
        [2, 2, -1, 5, 8, 9, 99, -50],
        dtype=torch.int32,
        device="cuda",
    )
    b_mtp_index = torch.tensor(
        [0, 1, 0, 0, 0, 0, 0, 0],
        dtype=torch.int32,
        device="cuda",
    )

    cu, conv_idx, accepted = build_dynamic_mtp_linear_att_state_params(
        b_req_idx=b_req_idx,
        b_mtp_index=b_mtp_index,
        req_to_mtp_state_index=req_to_mtp,
        hold_req_id=hold_req_id,
    )
    torch.cuda.synchronize()

    # Valid rows: row 0 (req 2, start), row 1 (req 2), row 3 (req 5, start) -> 3 valid tokens total.
    # Notice row 3 is at token offset 3 in the input batch while valid token count is 3:
    # row 0 starts at offset 0, row 3 starts at offset 3, total valid tokens = 3.
    assert conv_idx[:2].tolist() == [2, 5]
    assert all(x == hold_req_id for x in conv_idx[2:].tolist())
    assert accepted[:2].tolist() == [3 + 1, 0 + 1]
    assert all(x == 1 for x in accepted[2:].tolist())
    assert (canary_pool[:16] == -777).all()
    assert (canary_pool[24:] == -777).all()

    # Strided 1D inputs must match contiguous inputs bit-for-bit on valid compact requests.
    valid_reqs = torch.tensor([3, 3, 0, 6, 6, 6, hold_req_id, hold_req_id], dtype=torch.int32, device="cuda")
    valid_mtp = torch.tensor([0, 1, 0, 0, 1, 2, 0, 0], dtype=torch.int32, device="cuda")

    strided_reqs_buf = torch.full((16,), -99, dtype=torch.int32, device="cuda")
    strided_mtp_buf = torch.full((16,), -99, dtype=torch.int32, device="cuda")
    strided_table_buf = torch.full((16,), -99, dtype=torch.int32, device="cuda")
    strided_reqs_buf[::2] = valid_reqs
    strided_mtp_buf[::2] = valid_mtp
    strided_table_buf[::2] = req_to_mtp

    ref_cu, ref_conv, ref_acc = build_dynamic_mtp_linear_att_state_params(
        valid_reqs, valid_mtp, req_to_mtp, hold_req_id
    )
    got_cu, got_conv, got_acc = build_dynamic_mtp_linear_att_state_params(
        strided_reqs_buf[::2], strided_mtp_buf[::2], strided_table_buf[::2], hold_req_id
    )
    assert torch.equal(got_cu, ref_cu)
    assert torch.equal(got_conv, ref_conv)
    assert torch.equal(got_acc, ref_acc)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_advance_cursor_oob_and_strided_inputs():
    backing = torch.full((64,), -999, dtype=torch.int32, device="cuda")
    cursors = backing[16:22]  # cursors_num = 6, hold_req_id = 5
    cursors.copy_(torch.tensor([2, 9, 4, 1, 0, 7], dtype=torch.int32, device="cuda"))

    state = SimpleNamespace(cursors=cursors, hold_req_id=5, capacity=10)
    reqs = torch.tensor([0, -1, 1, 5, 6, 42, -8, 3], dtype=torch.int32, device="cuda")
    widths = torch.tensor([3, 4, 3, 2, 5, 5, 5, 2], dtype=torch.int32, device="cuda")
    cu = torch.zeros((reqs.numel() + 1,), dtype=torch.int32, device="cuda")
    cu[1:] = torch.cumsum(widths, dim=0)

    advance_cursor(state, reqs, cu)
    torch.cuda.synchronize()

    # req 0: 2 + 3 = 5 (<= 10)
    # req 1: 9 + 3 = 12 (> 10) -> wraps to window = 3
    # req 2: untouched = 4
    # req 3: 1 + 2 = 3
    # req 4: untouched = 0
    # req 5 (HOLD): untouched = 7
    assert cursors.tolist() == [5, 3, 4, 3, 0, 7]
    assert (backing[:16] == -999).all()
    assert (backing[22:] == -999).all()

    # Strided 1D views for cursors, reqs, and cu_seqlens.
    strided_cursors_buf = torch.full((12,), -555, dtype=torch.int32, device="cuda")
    strided_cursors = strided_cursors_buf[::2]
    strided_cursors.copy_(torch.tensor([2, 9, 4, 1, 0, 7], dtype=torch.int32, device="cuda"))
    strided_state = SimpleNamespace(cursors=strided_cursors, hold_req_id=5, capacity=10)

    strided_reqs_buf = torch.full((reqs.numel() * 2,), -555, dtype=torch.int32, device="cuda")
    strided_reqs_buf[::2] = reqs
    strided_cu_buf = torch.full((cu.numel() * 2,), -555, dtype=torch.int32, device="cuda")
    strided_cu_buf[::2] = cu

    advance_cursor(strided_state, strided_reqs_buf[::2], strided_cu_buf[::2])
    torch.cuda.synchronize()
    assert strided_cursors.tolist() == [5, 3, 4, 3, 0, 7]
    assert (strided_cursors_buf[1::2] == -555).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_commit_ssm_prefix_oob_and_strided_inputs():
    mtp_backing = torch.full((64,), -888, dtype=torch.int32, device="cuda")
    cursor_backing = torch.full((64,), -999, dtype=torch.int32, device="cuda")

    mtp_index = mtp_backing[20:26]  # mtp_num = 6, HOLD = 5
    cursors = cursor_backing[20:26]
    mtp_index.fill_(-5)
    cursors.copy_(torch.tensor([10, 12, 8, 15, 6, 77], dtype=torch.int32, device="cuda"))

    # Include valid requests (0, 3), HOLD (5), negative (-1, -12), and >= 6 (6, 50).
    reqs = torch.tensor([0, -1, 3, 5, 6, 50, -12], dtype=torch.int32, device="cuda")
    accepted = torch.tensor([2, 3, 1, 0, 4, 4, 2], dtype=torch.int32, device="cuda")
    verify_width = torch.tensor([4, 4, 3, 4, 4, 4, 4], dtype=torch.int32, device="cuda")

    commit_ssm_prefix(mtp_index, reqs, accepted, verify_width, cursors)
    torch.cuda.synchronize()

    # req 0: mtp=1, cursor = 10 - (4 - 2) = 8
    # req 3: mtp=0, cursor = 15 - (3 - 1) = 13
    # req 5 (HOLD): mtp=-1, cursor untouched = 77
    assert mtp_index.tolist() == [1, -5, -5, 0, -5, -1]
    assert cursors.tolist() == [8, 12, 8, 13, 6, 77]
    assert (mtp_backing[:20] == -888).all()
    assert (mtp_backing[26:] == -888).all()
    assert (cursor_backing[:20] == -999).all()
    assert (cursor_backing[26:] == -999).all()

    # Strided 1D views across all 5 tensor arguments.
    s_mtp_buf = torch.full((12,), -111, dtype=torch.int32, device="cuda")
    s_cur_buf = torch.full((12,), -222, dtype=torch.int32, device="cuda")
    s_mtp = s_mtp_buf[::2]
    s_cur = s_cur_buf[::2]
    s_mtp.fill_(-5)
    s_cur.copy_(torch.tensor([10, 12, 8, 15, 6, 77], dtype=torch.int32, device="cuda"))

    s_reqs_buf = torch.full((reqs.numel() * 2,), -333, dtype=torch.int32, device="cuda")
    s_acc_buf = torch.full((accepted.numel() * 2,), -333, dtype=torch.int32, device="cuda")
    s_ver_buf = torch.full((verify_width.numel() * 2,), -333, dtype=torch.int32, device="cuda")
    s_reqs_buf[::2] = reqs
    s_acc_buf[::2] = accepted
    s_ver_buf[::2] = verify_width

    commit_ssm_prefix(s_mtp, s_reqs_buf[::2], s_acc_buf[::2], s_ver_buf[::2], s_cur)
    torch.cuda.synchronize()

    assert s_mtp.tolist() == [1, -5, -5, 0, -5, -1]
    assert s_cur.tolist() == [8, 12, 8, 13, 6, 77]
    assert (s_mtp_buf[1::2] == -111).all()
    assert (s_cur_buf[1::2] == -222).all()
