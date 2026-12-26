from types import SimpleNamespace

import numpy as np
import pytest

from lightllm.server.router.model_infer.mtp_speculative.planner.dspark import DSparkPlanner


def _make_dspark_planner(*, max_draft_step: int = 4) -> DSparkPlanner:
    target_graph = SimpleNamespace(infer_cost_ms_by_batch_size={k: 10.0 for k in range(1, 401)})
    draft_graph = SimpleNamespace(infer_cost_ms_by_batch_size={k: 1.0 for k in range(1, 401)})
    backend = SimpleNamespace(
        max_draft_step=max_draft_step,
        model=SimpleNamespace(graph=target_graph),
        draft_models=[SimpleNamespace(block_size=max_draft_step + 1, graph=draft_graph)],
    )
    return DSparkPlanner(backend=backend)


def test_dspark_planner_min_survival_prob_disabled_by_default(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", raising=False)
    monkeypatch.delenv("LIGHTLLM_DSPARK_ADAPTIVE_MIN_SURV", raising=False)
    planner = _make_dspark_planner(max_draft_step=4)

    survival_scores = np.array([[0.8, 0.4, 0.2, 0.05], [0.9, 0.5, 0.1, 0.02]], dtype=np.float64)
    selected = planner._select_dynamic_batch_size_from_survival_scores(
        req_num=2,
        survival_scores=survival_scores,
    )
    assert selected == 10


def test_dspark_planner_static_min_survival_prob_caps_verify_rows(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", "0.3")
    monkeypatch.delenv("LIGHTLLM_DSPARK_ADAPTIVE_MIN_SURV", raising=False)
    planner = _make_dspark_planner(max_draft_step=4)

    # 4 draft entries >= 0.3 -> max verify batch size capped to req_num (2) + 4 = 6.
    survival_scores = np.array([[0.8, 0.4, 0.2, 0.05], [0.9, 0.5, 0.1, 0.02]], dtype=np.float64)
    selected = planner._select_dynamic_batch_size_from_survival_scores(
        req_num=2,
        survival_scores=survival_scores,
    )
    assert selected == 6


def test_dspark_planner_adaptive_min_survival_prob_interpolates_by_concurrency(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", raising=False)
    monkeypatch.setenv("LIGHTLLM_DSPARK_ADAPTIVE_MIN_SURV", "0.0:30:0.4:130")
    planner = _make_dspark_planner(max_draft_step=4)

    assert planner._resolve_min_survival_prob(req_num=10) == pytest.approx(0.0)
    assert planner._resolve_min_survival_prob(req_num=30) == pytest.approx(0.0)
    assert planner._resolve_min_survival_prob(req_num=80) == pytest.approx(0.2)
    assert planner._resolve_min_survival_prob(req_num=130) == pytest.approx(0.4)
    assert planner._resolve_min_survival_prob(req_num=200) == pytest.approx(0.4)

    # At req_num=80 (threshold=0.2), each request has 2 draft tokens >= 0.2 -> 80 + 160 = 240.
    survival_scores = np.tile(np.array([[0.8, 0.25, 0.1, 0.05]], dtype=np.float64), (80, 1))
    selected = planner._select_dynamic_batch_size_from_survival_scores(
        req_num=80,
        survival_scores=survival_scores,
    )
    assert selected == 240


@pytest.mark.parametrize(
    ("env_name", "bad_value"),
    [
        ("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", "1.0"),
        ("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", "-0.1"),
        ("LIGHTLLM_DSPARK_ADAPTIVE_MIN_SURV", "0.1:20"),
        ("LIGHTLLM_DSPARK_ADAPTIVE_MIN_SURV", "0.0:100:0.3:50"),
        ("LIGHTLLM_DSPARK_ADAPTIVE_MIN_SURV", "0.0:30:1.0:100"),
    ],
)
def test_dspark_planner_rejects_invalid_min_survival_envs(monkeypatch, env_name, bad_value):
    monkeypatch.delenv("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", raising=False)
    monkeypatch.delenv("LIGHTLLM_DSPARK_ADAPTIVE_MIN_SURV", raising=False)
    monkeypatch.setenv(env_name, bad_value)
    with pytest.raises(ValueError):
        _make_dspark_planner()
