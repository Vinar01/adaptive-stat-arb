"""Development-only forecast comparison on a real ETF spread (no test-period tuning)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

from adaptive_stat_arb.audit import manifest, write_json
from adaptive_stat_arb.data import load_market
from adaptive_stat_arb.discovery import fit_pair
from adaptive_stat_arb.forecasting import arma_forecasts, fit_sequence, sequence_predict, windows


def main() -> None:
    out = Path("reports/forecasting_development")
    out.mkdir(parents=True, exist_ok=True)
    data = Path("data/processed/yahoo_20261118.parquet")
    market = load_market(data)
    frame = market.close.loc["2017-01-01":"2020-12-31", ["GLD", "IAU"]].dropna()
    training = frame.loc[:"2018-12-31"]
    pair = fit_pair(training, "GLD", "IAU")
    spread = pair.spread(frame).to_numpy()
    n_train = len(training)
    n_validation = len(frame.loc[:"2019-12-31"])
    mean, std = spread[:n_train].mean(), spread[:n_train].std(ddof=1)
    scaled = (spread - mean) / std
    x, y, target_indices = windows(scaled, 24, 3)
    x_train, y_train = x[target_indices + 2 < n_train], y[target_indices + 2 < n_train]
    x_test = x[(target_indices >= n_validation) & (target_indices < len(frame))]
    ix_test = target_indices[(target_indices >= n_validation) & (target_indices < len(frame))]
    models = {"persistence": scaled[ix_test - 1],
              "ARMA_1_1": arma_forecasts(scaled[:n_train], scaled) [ix_test - n_train]}
    settings = [("LSTM_1", False, 1), ("encoder_decoder_3", True, 3)]
    training_records = []
    for name, encoder_decoder, horizon in settings:
        selected = y_train[:, :horizon]
        model, losses = fit_sequence(x_train, selected, seed=17, epochs=30,
                                     hidden=16, encoder_decoder=encoder_decoder)
        models[name] = sequence_predict(model, x_test)[:, 0]
        torch.save(model.state_dict(), out / f"{name}.pt")
        training_records.append({"model": name, "seed": 17, "epochs": 30,
                                 "final_training_loss": losses[-1], "horizon": horizon})
    rows = []
    actual = scaled[ix_test]
    for name, predicted in models.items():
        rows.append({"model": name, "test_rows": len(actual),
                     "MAE_standardized_spread": mean_absolute_error(actual, predicted),
                     "RMSE_standardized_spread": np.sqrt(mean_squared_error(actual, predicted)),
                     "direction_accuracy": np.mean(np.sign(predicted - scaled[ix_test - 1]) ==
                                                   np.sign(actual - scaled[ix_test - 1]))})
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame({"date": frame.index[ix_test], "actual": actual,
                  **{key: value for key, value in models.items()}}).to_csv(out / "predictions.csv", index=False)
    write_json(out / "manifest.json", {**manifest({"asset_pair": "GLD/IAU", "formation": "2017-2018",
        "validation": "2019", "test": "2020", "window": 24, "seed": 17}, data),
        "pair": {"a": pair.a, "b": pair.b, "beta": pair.beta,
                 "coint_p": pair.coint_p}, "training": training_records,
        "note": "Point forecasting only; no trade or return claim from this experiment"})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
