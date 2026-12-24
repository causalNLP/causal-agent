import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from cais.methods.doubly_robust.estimator import estimate_aipw, estimate_dml


def _data(seed=4, n=600):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-0.5 * x))
    a = rng.binomial(1, p)
    y = 2.0 * a + 0.7 * x + rng.normal(size=n)
    return pd.DataFrame({"a": a, "y": y, "x": x})


def test_aipw_ate_is_close_to_known_effect():
    result = estimate_aipw(_data(), "a", "y", ["x"], n_splits=3, random_state=1)
    assert result["method_used"].startswith("cross-fitted AIPW")
    assert abs(result["effect_estimate"] - 2.0) < 0.35
    assert result["standard_error"] >= 0


def test_aipw_supports_target_specific_contracts():
    data = _data()
    att = estimate_aipw(data, "a", "y", ["x"], target="ATT", n_splits=3)
    atc = estimate_aipw(data, "a", "y", ["x"], target="ATC", n_splits=3)
    assert att["diagnostics"]["estimand"] == "ATT"
    assert atc["diagnostics"]["estimand"] == "ATC"


def test_dml_rejects_wrong_estimand_instead_of_mislabelling():
    with pytest.raises(ValueError, match="ATE"):
        estimate_dml(_data(), "a", "y", ["x"], target="ATT")


def test_aipw_att_and_atc_are_doubly_robust_and_decompose_ate():
    rng = np.random.default_rng(42)
    n = 4000
    x = rng.uniform(-1.5, 1.5, size=n)
    w = rng.binomial(1, 1 / (1 + np.exp(-0.8 * x)))
    y0 = 3.0 * x + rng.normal(scale=0.5, size=n)
    tau = 2.0 + 1.5 * x
    y = np.where(w == 1, y0 + tau, y0)
    data = pd.DataFrame({"a": w, "y": y, "x": x})

    true_att = float(np.mean(tau[w == 1]))
    true_atc = float(np.mean(tau[w == 0]))
    p_treated = float(np.mean(w))

    # Misspecified outcome model + correctly specified propensity model
    ate_m = estimate_aipw(
        data, "a", "y", ["x"], target="ATE", n_splits=5, random_state=0,
        outcome_model=DummyRegressor(), propensity_model=LogisticRegression(C=1e6),
    )
    att_m = estimate_aipw(
        data, "a", "y", ["x"], target="ATT", n_splits=5, random_state=0,
        outcome_model=DummyRegressor(), propensity_model=LogisticRegression(C=1e6),
    )
    atc_m = estimate_aipw(
        data, "a", "y", ["x"], target="ATC", n_splits=5, random_state=0,
        outcome_model=DummyRegressor(), propensity_model=LogisticRegression(C=1e6),
    )
    assert abs(att_m["effect_estimate"] - true_att) < 0.25
    assert abs(atc_m["effect_estimate"] - true_atc) < 0.25
    assert p_treated * att_m["effect_estimate"] + (1 - p_treated) * atc_m["effect_estimate"] == pytest.approx(
        ate_m["effect_estimate"], abs=1e-10
    )

    # Correctly specified outcome model + misspecified propensity model
    att_e = estimate_aipw(
        data, "a", "y", ["x"], target="ATT", n_splits=5, random_state=0,
        outcome_model=LinearRegression(), propensity_model=DummyClassifier(strategy="prior"),
    )
    atc_e = estimate_aipw(
        data, "a", "y", ["x"], target="ATC", n_splits=5, random_state=0,
        outcome_model=LinearRegression(), propensity_model=DummyClassifier(strategy="prior"),
    )
    assert abs(att_e["effect_estimate"] - true_att) < 0.15
    assert abs(atc_e["effect_estimate"] - true_atc) < 0.15


def test_aipw_att_and_atc_influence_function_se_vanishes_without_noise():
    rng = np.random.default_rng(7)
    n = 300
    x = rng.normal(size=n)
    w = rng.binomial(1, 1 / (1 + np.exp(-0.8 * x)))
    y = 2.5 * w + 1.5 * x
    data = pd.DataFrame({"a": w, "y": y, "x": x})

    att = estimate_aipw(
        data, "a", "y", ["x"], target="ATT", n_splits=3, random_state=0,
        outcome_model=LinearRegression(), propensity_model=LogisticRegression(),
    )
    atc = estimate_aipw(
        data, "a", "y", ["x"], target="ATC", n_splits=3, random_state=0,
        outcome_model=LinearRegression(), propensity_model=LogisticRegression(),
    )
    assert att["effect_estimate"] == pytest.approx(2.5, abs=1e-10)
    assert atc["effect_estimate"] == pytest.approx(2.5, abs=1e-10)
    assert att["standard_error"] == pytest.approx(0.0, abs=1e-10)
    assert atc["standard_error"] == pytest.approx(0.0, abs=1e-10)
