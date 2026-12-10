from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightllm.common.triton_utils.autotuner import Autotuner
from lightllm.server.router.model_infer.mtp_speculative.planner.dspark import DSparkPlanner


def _make_dspark_planner(cost_table: dict[int, float], *, dp_size: int = 1, dp_group=None) -> DSparkPlanner:
    target_graph = SimpleNamespace(infer_cost_ms_by_batch_size=dict(cost_table))
    draft_model = SimpleNamespace(
        block_size=5,
        get_mtp_kv_commit_infer_costs=lambda: {},
        graph=SimpleNamespace(infer_cost_ms_by_batch_size={50: 1.85}),
    )
    backend = SimpleNamespace(
        max_draft_step=5,
        model=SimpleNamespace(graph=target_graph),
        draft_models=[draft_model],
        dp_size=dp_size,
        dp_control_group=dp_group,
        args=SimpleNamespace(dp=dp_size),
    )
    return DSparkPlanner(backend)


def test_dspark_min_survival_prob_prunes_low_confidence_rows(monkeypatch):
    # Flat baseline capture curve (like seq_len=2 on H200) where planner normally keeps full 60 rows.
    cost_table = {16: 22.00, 24: 22.02, 32: 22.04, 40: 22.06, 48: 22.08, 56: 22.10, 64: 22.12}
    # 10 requests x 5 draft steps: steps 0..2 high prob, steps 3..4 very low prob (< 0.05)
    cond_probs = np.tile(np.array([[0.90, 0.70, 0.50, 0.08, 0.10]], dtype=np.float64), (10, 1))
    # survival_scores per req: [0.90, 0.63, 0.315, 0.0252, 0.00252] -> 30 rows >= 0.05, 20 rows < 0.05

    monkeypatch.setenv("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", "0.0")
    planner_off = _make_dspark_planner(cost_table)
    planner_off._update_confidence_probs(cond_probs, req_num=10)
    planner_off._update_confidence_probs(cond_probs, req_num=10)
    plan_off = planner_off.plan([object()] * 10, origin_batch_size=60)

    monkeypatch.setenv("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", "0.05")
    planner_on = _make_dspark_planner(cost_table)
    planner_on._update_confidence_probs(cond_probs, req_num=10)
    planner_on._update_confidence_probs(cond_probs, req_num=10)
    plan_on = planner_on.plan([object()] * 10, origin_batch_size=60)

    assert plan_off.dynamic_batch_size > 40
    assert plan_on.dynamic_batch_size <= 40  # 10 base + 30 surviving drafts


def test_dspark_min_survival_prob_scales_when_req_num_drops(monkeypatch):
    cost_table = {8: 20.0, 16: 20.5, 24: 21.0, 32: 21.5, 40: 22.0, 48: 22.5, 56: 23.0, 64: 23.5}
    cond_probs = np.tile(np.array([[0.90, 0.70, 0.50, 0.08, 0.10]], dtype=np.float64), (10, 1))
    monkeypatch.setenv("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", "0.05")
    planner = _make_dspark_planner(cost_table)
    planner._update_confidence_probs(cond_probs, req_num=10)
    planner._update_confidence_probs(cond_probs, req_num=10)
    # Only 5 requests now -> scaled cap = 5 + round(30 * 5/10) = 20
    plan = planner.plan([object()] * 5, origin_batch_size=30)
    assert plan.dynamic_batch_size <= 20


def test_dspark_min_survival_prob_clamps_dp_sync_and_max_free_fill(monkeypatch):
    cost_table = {16: 22.0, 32: 22.5, 48: 23.0, 64: 23.5}
    # All draft scores below 0.5 -> cap = req_num = 10 (< smallest bucket 16!)
    cond_probs = np.tile(np.array([[0.20, 0.20, 0.20, 0.20, 0.20]], dtype=np.float64), (10, 1))
    fake_group = object()

    # 1. DP sync (simple) returning peer Q=48 must still clamp local live rows to cap=10
    monkeypatch.setenv("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", "0.5")
    monkeypatch.setenv("LIGHTLLM_DSPARK_DP_SYNC_ALGO", "simple")
    monkeypatch.setenv("LIGHTLLM_DSPARK_DP_MAX_FREE_FILL", "0")
    planner_sync = _make_dspark_planner(cost_table, dp_size=2, dp_group=fake_group)
    monkeypatch.setattr(planner_sync, "_dp_sync_simple", lambda **kwargs: 48)
    planner_sync._update_confidence_probs(cond_probs, req_num=10)
    planner_sync._update_confidence_probs(cond_probs, req_num=10)
    plan_sync = planner_sync.plan([object()] * 10, origin_batch_size=60)
    assert plan_sync.dynamic_batch_size == 10

    # 2. DP max-free-fill returning peer Q_max=64 must also respect survival cap=10
    monkeypatch.setenv("LIGHTLLM_DSPARK_DP_SYNC_ALGO", "disable")
    monkeypatch.setenv("LIGHTLLM_DSPARK_DP_MAX_FREE_FILL", "1")
    planner_fill = _make_dspark_planner(cost_table, dp_size=2, dp_group=fake_group)
    monkeypatch.setattr(planner_fill, "_dp_sync_max_free_fill", lambda **kwargs: 64)
    planner_fill._update_confidence_probs(cond_probs, req_num=10)
    planner_fill._update_confidence_probs(cond_probs, req_num=10)
    plan_fill = planner_fill.plan([object()] * 10, origin_batch_size=60)
    assert plan_fill.dynamic_batch_size == 10


def test_dspark_min_bucket_span_enables_narrow_span_slope(monkeypatch):
    cost_table = {48: 24.0, 56: 24.2, 64: 24.4}
    monkeypatch.setenv("LIGHTLLM_DSPARK_AFFINE_COST", "1")
    monkeypatch.setenv("LIGHTLLM_DSPARK_MIN_BUCKET_SPAN", "16")
    planner_16 = _make_dspark_planner(cost_table)
    for _ in range(12):
        planner_16.update_runtime(req_num=9, verify_batch_size=52, target_ms=34.0, replay_bucket=56)
        planner_16.update_runtime(req_num=10, verify_batch_size=60, target_ms=35.2, replay_bucket=64)
    _, slope_16 = planner_16._forward_affine_estimator.get()
    assert slope_16 == 0.0  # span=8 < 16

    monkeypatch.setenv("LIGHTLLM_DSPARK_MIN_BUCKET_SPAN", "8")
    planner_8 = _make_dspark_planner(cost_table)
    for _ in range(12):
        planner_8.update_runtime(req_num=9, verify_batch_size=52, target_ms=34.0, replay_bucket=56)
        planner_8.update_runtime(req_num=10, verify_batch_size=60, target_ms=35.2, replay_bucket=64)
    _, slope_8 = planner_8._forward_affine_estimator.get()
    assert slope_8 == pytest.approx(0.125, rel=1e-4)  # (10.8 - 9.8) / 8 = 0.125 ms/row


def test_dspark_invalid_env_raises(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", "1.2")
    with pytest.raises(ValueError, match="LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB"):
        _make_dspark_planner({16: 20.0})

    monkeypatch.setenv("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", "0.0")
    monkeypatch.setenv("LIGHTLLM_DSPARK_MIN_BUCKET_SPAN", "0")
    with pytest.raises(ValueError, match="LIGHTLLM_DSPARK_MIN_BUCKET_SPAN"):
        _make_dspark_planner({16: 20.0})


def test_autotuner_external_cache_fallback_only_in_readonly_level(tmp_path, monkeypatch):
    from frozendict import frozendict
    from lightllm.common.triton_utils.autotuner import AutotuneLevel

    monkeypatch.setenv("LIGHTLLM_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("lightllm.common.triton_utils.autotuner.get_triton_version", lambda: "triton_3.6.0")
    monkeypatch.setattr("lightllm.common.triton_utils.autotuner.get_current_device_name", lambda: "NVIDIA_H200")

    def dummy_fn(x, run_config=None):
        return x

    static_key = frozendict(
        {
            "hidden": 5120,
            "streams": 4,
            "x_dtype": "torch.bfloat16",
            "residual_mix_dtype": "torch.float32",
            "post_mix_dtype": "torch.float32",
        }
    )

    # Level 0 (USE_AUTOTUNE_HIS_CONFIG): falls back to bundled repo config
    monkeypatch.setattr(
        "lightllm.common.triton_utils.autotuner.get_triton_autotune_level",
        lambda: AutotuneLevel.USE_AUTOTUNE_HIS_CONFIG,
    )
    tuner_ro = Autotuner(
        kernel_name="mhc_post:v1",
        fn=dummy_fn,
        configs_gen_func=lambda: [{}],
        static_key_func=lambda x: {},
        run_key_func=lambda x: 1,
    )
    assert tuner_ro._try_load_cache(static_key) is True
    assert static_key in tuner_ro.cached_configs
    assert len(tuner_ro.cached_configs[static_key]) > 0

    # Level 1 (ADAPTIVE_AUTOTUNE): does NOT load unverified bundled config so fresh tuning runs
    monkeypatch.setattr(
        "lightllm.common.triton_utils.autotuner.get_triton_autotune_level",
        lambda: AutotuneLevel.ADAPTIVE_AUTOTUNE,
    )
    tuner_adapt = Autotuner(
        kernel_name="mhc_post:v1",
        fn=dummy_fn,
        configs_gen_func=lambda: [{}],
        static_key_func=lambda x: {},
        run_key_func=lambda x: 1,
    )
    assert tuner_adapt._try_load_cache(static_key) is True
    assert static_key not in tuner_adapt.cached_configs
