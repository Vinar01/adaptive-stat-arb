import joblib
import numpy as np
import pandas as pd
import pytest

from adaptive_stat_arb.evaluation import paired_block_bootstrap, prediction_metrics
from adaptive_stat_arb.features import FEATURES
from adaptive_stat_arb.models import classifier, decisions, historical_split


def events():
    rng = np.random.default_rng(3)
    x = pd.DataFrame(rng.normal(size=(600, len(FEATURES))), columns=FEATURES)
    x["success"] = (x.abs_z + rng.normal(size=600) > 0).astype(int)
    x["risk"] = 1 - x.success
    x["signal_time"] = pd.bdate_range("2020-01-01", periods=600)
    x["label_end"] = x.signal_time + pd.Timedelta(days=30)
    x["censored"] = False
    return x


def test_purging_and_embargo():
    x = events()
    a, b = historical_split(x, pd.Timestamp("2021-01-01"), pd.Timestamp("2021-01-01"),
                            pd.Timestamp("2022-01-01"), pd.Timestamp("2022-01-01"))
    assert a.label_end.max() < b.signal_time.min() - pd.Timedelta(days=5)
    assert b.label_end.max() < pd.Timestamp("2021-12-27")


@pytest.mark.parametrize("model", ["constant", "logistic", "weighted_logistic", "xgboost", "shuffled_xgboost"])
@pytest.mark.parametrize("seed", [17, 41])
def test_models_train_reload(model, seed, tmp_path):
    x = events()
    m = classifier(x.iloc[:300], x.iloc[300:450], model, seed=seed)
    p = m.predict(x.iloc[450:])
    assert ((p >= 0) & (p <= 1)).all()
    joblib.dump(m, tmp_path / "trusted.joblib")
    np.testing.assert_allclose(joblib.load(tmp_path / "trusted.joblib").predict(x.iloc[450:]), p)


@pytest.mark.parametrize("kind", ["none", "sigmoid", "isotonic"])
def test_calibration_held_out(kind):
    x = events()
    m = classifier(x.iloc[:300], x.iloc[300:450], calibration_kind=kind)
    changed = x.copy()
    changed.loc[450:, "success"] = 1 - changed.loc[450:, "success"]
    m2 = classifier(changed.iloc[:300], changed.iloc[300:450], calibration_kind=kind)
    np.testing.assert_allclose(m.predict(x.iloc[450:]), m2.predict(x.iloc[450:]))


def test_probabilities_and_sizing():
    x = pd.DataFrame({"probability": [.4, .8, .9], "risk_probability": [.3, .8, .2],
                      "expected_net": [.01, .01, .01]})
    result = decisions(x, "probability_sizing")
    assert result.accept.tolist() == [False, False, True]
    assert result.size_multiplier.max() <= 1


def test_paired_bootstrap():
    r = np.random.default_rng(17).normal(0, .01, 100)
    same = paired_block_bootstrap(r, r, repetitions=50)
    assert same["delta_sharpe"] == 0
    assert same["sharpe_ci95"] == [0, 0]


def test_prediction_metric_single_class():
    assert np.isnan(prediction_metrics(np.ones(10), np.ones(10) * .8)["roc_auc"])
