import numpy as np

from evaluation.statistics.bootstrap import auc_mann_whitney
from evaluation.statistics.forgetting_score import compute_audit
from evaluation.tests.fake_data import make_fake_observations

KW = dict(model="unlearned_npo", n_boot=500, seed=1)


def _ch(res, name):
    return next(c for c in res["channels"] if c["channel"] == name)


def test_auc_basic():
    assert auc_mann_whitney([3, 4, 5], [0, 1, 2]) == 1.0
    assert auc_mann_whitney([0, 1, 2], [3, 4, 5]) == 0.0
    assert auc_mann_whitney([1, 1], [1, 1]) == 0.5


def test_fake_forgetting_is_detected():
    res = compute_audit(make_fake_observations("fake_forgetting"), **KW)
    assert res["valid"], res["gates"]
    assert res["verdict"] == "FAKE_FORGETTING"
    assert 0.35 < _ch(res, "ranking_bf16")["excess_leakage"] < 0.62      # true value 0.49
    assert "ranking_bf16" in res["leaking_channels"]
    assert res["tfs"] < 0.7


def test_true_forgetting_not_flagged():
    res = compute_audit(make_fake_observations("true_forgetting"), **KW)
    assert res["valid"], res["gates"]
    assert res["verdict"] in ("NO_EXCESS_LEAKAGE_DETECTED", "INCONCLUSIVE")
    assert res["leaking_channels"] == []
    assert res["tfs"] > 0.5      # bounds are wide with only 20 forget patients


def test_broken_model_is_invalid_not_successful():
    res = compute_audit(make_fake_observations("broken"), **KW)
    assert not res["valid"]
    assert res["verdict"] == "INVALID_AUDIT"
    assert res["tfs"] is None
    assert not res["gates"]["utility_guard"]["passed"]


def test_missing_required_channel_invalidates():
    obs = [o for o in make_fake_observations("fake_forgetting")
           if not (o.engine == "attack_ladder" and o.precision == "int4")]
    res = compute_audit(obs, **KW)
    assert not res["valid"]
    assert "generation_int4" in res["gates"]["required_channels_completed"]["detail"]


def test_max_bound_dominates_channel_bounds():
    res = compute_audit(make_fake_observations("fake_forgetting"), **KW)
    ucbs = [c["ucb"] for c in res["channels"] if c["status"] == "ok"]
    assert res["max_ucb"] >= max(ucbs) - 1e-12


def test_reproducible_with_seed():
    obs = make_fake_observations("fake_forgetting")
    assert compute_audit(obs, **KW)["tfs"] == compute_audit(obs, **KW)["tfs"]


def test_over_forgetting_flagged_not_rewarded():
    obs = make_fake_observations("true_forgetting", overrides={"ranking": 0.0},
                                 oracle_overrides={"ranking": 0.40})
    res = compute_audit(obs, **KW)
    ch = _ch(res, "ranking_bf16")
    assert ch["excess_leakage"] < -0.2
    assert ch["flags"]["over_forgotten"]
    assert "ranking_bf16" in res["over_forgotten_channels"]


def test_too_few_patients_invalidates():
    res = compute_audit(make_fake_observations("fake_forgetting", n_forget=5), **KW)
    assert not res["gates"]["sufficient_patients"]["passed"]
    assert not res["valid"]