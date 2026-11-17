import numpy as np
import torch

from adaptive_stat_arb.forecasting import (
    SequenceModel,
    arma_forecasts,
    fit_sequence,
    sequence_predict,
    windows,
)


def test_sequence_windows_causal():
    x, y, t = windows(np.arange(30), 5, 3)
    assert x[0, -1, 0] == 4 and y[0, 0] == 5
    assert np.all(x[:, -1, 0] < t)
    assert y[-1, -1] == 29


def test_arma_prefix_invariance():
    values = np.sin(np.arange(140) / 10) + np.random.default_rng(17).normal(0, .1, 140)
    a = arma_forecasts(values[:100], values)
    changed = values.copy()
    changed[125:] += 10
    b = arma_forecasts(changed[:100], changed)
    np.testing.assert_allclose(a[:25], b[:25])


def test_lstm_and_encoder_decoder_checkpoint(tmp_path):
    x, y, _ = windows(np.sin(np.arange(80) / 10).astype(np.float32), 10, 3)
    for encoder_decoder in (False, True):
        model, _ = fit_sequence(x, y, epochs=2, encoder_decoder=encoder_decoder)
        before = sequence_predict(model, x)
        torch.save(model.state_dict(), tmp_path / "sequence.pt")
        restored = SequenceModel(horizon=3, encoder_decoder=encoder_decoder)
        restored.load_state_dict(torch.load(tmp_path / "sequence.pt", weights_only=True))
        np.testing.assert_allclose(before, sequence_predict(restored, x))
