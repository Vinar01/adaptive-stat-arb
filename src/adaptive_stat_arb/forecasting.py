"""Small CPU/GPU-compatible sequence models and causal ARMA forecasting."""
from __future__ import annotations

import numpy as np
import torch
from statsmodels.tsa.arima.model import ARIMA
from torch import nn


class SequenceModel(nn.Module):
    def __init__(self, hidden: int = 16, horizon: int = 1, encoder_decoder: bool = False):
        super().__init__()
        self.horizon = horizon
        self.encoder_decoder = encoder_decoder
        self.encoder = nn.LSTM(1, hidden, batch_first=True)
        self.decoder = nn.LSTM(1, hidden, batch_first=True) if encoder_decoder else None
        self.head = nn.Linear(hidden, 1 if encoder_decoder else horizon)

    def forward(self, x):
        encoded, state = self.encoder(x)
        if not self.encoder_decoder:
            return self.head(encoded[:, -1, :])
        outputs = []
        step = x[:, -1:, :]
        for _ in range(self.horizon):
            latent, state = self.decoder(step, state)
            step = self.head(latent)
            outputs.append(step[:, 0, 0])
        return torch.stack(outputs, dim=1)


def windows(values: np.ndarray, lookback: int = 24, horizon: int = 1):
    x, y, indices = [], [], []
    for t in range(lookback, len(values) - horizon + 1):
        x.append(values[t - lookback:t])
        y.append(values[t:t + horizon])
        indices.append(t)
    return np.asarray(x, dtype=np.float32)[..., None], np.asarray(y, dtype=np.float32), np.array(indices)


def fit_sequence(x: np.ndarray, y: np.ndarray, seed: int = 17, epochs: int = 30,
                 hidden: int = 16, encoder_decoder: bool = False, classification: bool = False,
                 device: str = "cpu") -> tuple[SequenceModel, list[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = SequenceModel(hidden, y.shape[1], encoder_decoder).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss() if classification else nn.MSELoss()
    xt, yt = torch.as_tensor(x, device=device), torch.as_tensor(y, dtype=torch.float32, device=device)
    history = []
    for _ in range(epochs):
        model.train()
        losses = []
        for offset in range(0, len(xt), 128):
            optimizer.zero_grad()
            loss = criterion(model(xt[offset:offset + 128]), yt[offset:offset + 128])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append(float(np.mean(losses)))
    model.eval()
    return model, history


def sequence_predict(model: SequenceModel, x: np.ndarray, device: str = "cpu") -> np.ndarray:
    with torch.no_grad():
        return model(torch.as_tensor(x, device=device)).cpu().numpy()


def arma_forecasts(train: np.ndarray, full: np.ndarray, order=(1, 0, 1)) -> np.ndarray:
    model = ARIMA(train, order=order, trend="c").fit()
    # Fixed formation parameters; forward filtering uses only observations before each prediction.
    filtered = model.apply(full, refit=False)
    return np.asarray(filtered.get_prediction(start=len(train), end=len(full) - 1).predicted_mean)


def forecast_positions(spread: np.ndarray, predictions: np.ndarray, train_end: int,
                       quantile: float = .8) -> np.ndarray:
    """Source-inspired forecast-change rule, with explicit denominator singularity guard.

    Returns close-time desired directions. An execution engine must delay them.
    The original source divides by a potentially signed/near-zero spread; retain
    the signed formula for comparison, reject near-zero denominators explicitly.
    """
    change = np.diff(spread[:train_end]) / spread[:train_end - 1]
    change = change[np.isfinite(change)]
    positive, negative = change[change > 0], change[change < 0]
    if len(positive) < 5 or len(negative) < 5:
        raise ValueError("Insufficient historical positive/negative spread changes")
    upper, lower = np.quantile(positive, quantile), np.quantile(negative, 1 - quantile)
    positions = np.zeros(len(predictions), dtype=int)
    current = 0
    for i, forecast in enumerate(predictions):
        observed = spread[train_end + i - 1]
        delta = (forecast - observed) / observed if abs(observed) > 1e-8 else 0
        if current and np.sign(forecast - observed) != current:
            current = 0
        if current == 0:
            current = 1 if delta >= upper else -1 if delta <= lower else 0
        positions[i] = current
    return positions
