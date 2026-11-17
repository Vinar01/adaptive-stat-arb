"""Chronological learning, calibration, and auditable decision rules."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from .features import FEATURES


def historical_split(events: pd.DataFrame, train_end: pd.Timestamp,
                     calibration_start: pd.Timestamp, calibration_end: pd.Timestamp,
                     test_start: pd.Timestamp, embargo_days: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    mature = events.loc[~events.censored].copy()
    gap = pd.Timedelta(days=embargo_days)
    train = mature[(mature.signal_time < train_end) & (mature.label_end < train_end)
                   & (mature.label_end < calibration_start - gap)]
    calibration = mature[(mature.signal_time >= calibration_start)
                         & (mature.signal_time < calibration_end)
                         & (mature.label_end < calibration_end)
                         & (mature.label_end < test_start - gap)]
    if not len(train) or not len(calibration):
        raise ValueError("No mature historical train/calibration observations after purging")
    if train.label_end.max() >= calibration.signal_time.min() or calibration.label_end.max() >= test_start:
        raise AssertionError("Event overlap across time split")
    return train, calibration


@dataclass
class CalibratedModel:
    estimator: object
    calibration: object | None
    kind: str

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        p = self.estimator.predict_proba(x[FEATURES])[:, 1]
        if self.calibration is None:
            return p
        if self.kind == "isotonic":
            return self.calibration.predict(p)
        logits = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))[:, None]
        return self.calibration.predict_proba(logits)[:, 1]


def classifier(train: pd.DataFrame, calibration: pd.DataFrame, model: str = "logistic",
               target: str = "success", seed: int = 17, calibration_kind: str = "sigmoid") -> CalibratedModel:
    y = train[target].to_numpy(int)
    if len(np.unique(y)) < 2:
        raise ValueError(f"Only one training class for {target}; model not estimable")
    if model in {"logistic", "weighted_logistic"}:
        estimator = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, max_iter=2000, random_state=seed,
            class_weight="balanced" if model == "weighted_logistic" else None))
    elif model in {"xgboost", "shuffled_xgboost"}:
        estimator = XGBClassifier(n_estimators=100, max_depth=2, learning_rate=.03,
                                  min_child_weight=10, subsample=.8, colsample_bytree=.8,
                                  reg_lambda=10, n_jobs=1, random_state=seed, eval_metric="logloss")
    elif model == "constant":
        estimator = DummyClassifier(strategy="prior")
    else:
        raise ValueError(model)
    if model == "shuffled_xgboost":
        # Negative control: destroy feature/label association in training only.
        y = np.random.default_rng(seed).permutation(y)
    estimator.fit(train[FEATURES], y)
    calibrator = None
    if calibration_kind != "none":
        yc = calibration[target].to_numpy(int)
        if len(np.unique(yc)) < 2:
            raise ValueError(f"Only one calibration class for {target}")
        p = estimator.predict_proba(calibration[FEATURES])[:, 1]
        if calibration_kind == "isotonic":
            calibrator = IsotonicRegression(out_of_bounds="clip").fit(p, yc)
        elif calibration_kind == "sigmoid":
            logits = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))[:, None]
            calibrator = LogisticRegression(C=1e3).fit(logits, yc)
        else:
            raise ValueError(calibration_kind)
    return CalibratedModel(estimator, calibrator, calibration_kind)


def payoff_model(train: pd.DataFrame, seed: int = 17) -> XGBRegressor:
    estimator = XGBRegressor(n_estimators=100, max_depth=2, learning_rate=.03,
                             min_child_weight=10, subsample=.8, colsample_bytree=.8,
                             reg_lambda=10, n_jobs=1, random_state=seed)
    return estimator.fit(train[FEATURES], train.net_payoff)


def decisions(predictions: pd.DataFrame, policy: str, p_min: float = .55,
              risk_max: float = .60) -> pd.DataFrame:
    out = predictions.copy()
    out["accept"] = True
    out["size_multiplier"] = 1.0
    if policy == "probability":
        out["accept"] = out.probability >= p_min
    elif policy == "risk":
        out["accept"] = out.risk_probability <= risk_max
    elif policy in {"combined", "probability_sizing"}:
        out["accept"] = (out.probability >= p_min) & (out.risk_probability <= risk_max) & (out.expected_net > 0)
        if policy == "probability_sizing":
            out["size_multiplier"] = ((out.probability - .5) * 2).clip(.1, 1.0)
    elif policy == "cusum":
        out["accept"] = ~out.break_alert
    elif policy == "regression":
        out["accept"] = out.payoff_prediction > 0
    elif policy == "random":
        # Fixed hash-independent RNG order; decisions do not depend on realized labels.
        out["accept"] = np.random.default_rng(17).random(len(out)) < .5
    elif policy != "threshold":
        raise ValueError(policy)
    return out
