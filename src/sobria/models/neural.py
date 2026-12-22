"""PyTorch families (CPU): shallow MLP on the tabular view, PatchTST-style Transformer on the
sequence view. Both use early stopping on validation MAE and restore the best weights."""

import copy
import logging
import time
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from sobria.data.features import FEATURES, SLOTS
from sobria.models.base import DataSplit, Forecaster

log = logging.getLogger(__name__)

NUMERIC = [f for f in FEATURES if f not in ("slot", "dow")]


def _seed_everything(seed: int, n_threads: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(n_threads)


def _train_loop(model: nn.Module, train_tensors: tuple[torch.Tensor, ...],
                val_fn: Callable[[], float], lr: float, batch_size: int, max_epochs: int,
                patience: int, seed: int, weight_decay: float = 0.0,
                on_epoch: Callable[[int, float], None] | None = None) -> int:
    """Generic mini-batch loop: last tensor is the target. Returns the number of epochs run."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    n = len(train_tensors[0])
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad, epoch = float("inf"), None, 0, 0
    for epoch in range(1, max_epochs + 1):  # noqa: B007
        t_epoch = time.perf_counter()
        model.train()
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            *inputs, target = (t[idx] for t in train_tensors)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*inputs), target)
            loss.backward()
            opt.step()
        score = val_fn()
        log.debug("epoch %d val MAE %.0f (%.1fs)", epoch, score, time.perf_counter() - t_epoch)
        if on_epoch is not None:
            on_epoch(epoch, score)  # may raise (e.g. optuna.TrialPruned) to stop a bad trial
        if score < best - 1e-6:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return epoch


class _MLP(nn.Module):
    def __init__(self, n_in: int, hidden: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MlpModel(Forecaster):
    """Shallow MLP (1-2 hidden layers) on standardized tabular features + one-hot slot/dow."""

    family = "mlp"
    SIZES = {"h64": [64], "h256": [256, 256], "h1024": [1024, 1024]}

    def _design(self, data: DataSplit) -> torch.Tensor:
        num = (data.X_rel[NUMERIC].to_numpy("float32") - self.mu_) / self.sd_
        slot = np.eye(SLOTS, dtype="float32")[data.tab["slot"].to_numpy()]
        dow = np.eye(7, dtype="float32")[data.tab["dow"].to_numpy()]
        return torch.from_numpy(np.hstack([num, slot, dow]))

    def fit(self, train: DataSplit, val: DataSplit) -> "MlpModel":
        _seed_everything(self.seed, self.n_threads)
        raw = train.X_rel[NUMERIC].to_numpy("float32")
        self.mu_, self.sd_ = raw.mean(0), raw.std(0) + 1e-6
        self.y_mu_, self.y_sd_ = float(train.y_rel.mean()), float(train.y_rel.std())
        x_tr = self._design(train)
        y_tr = torch.from_numpy(((train.y_rel - self.y_mu_) / self.y_sd_)
                                .astype("float32"))
        x_val = self._design(val)
        val_level = val.level
        self.net = _MLP(x_tr.shape[1], self.SIZES[self.size], self.params.get("dropout", 0.1))

        def val_mae() -> float:
            return float(np.abs(self._predict_tensor(x_val) * val_level - val.y.reshape(-1)).mean())

        self.epochs_ = _train_loop(
            self.net, (x_tr, y_tr), val_mae, lr=self.params.get("lr", 1e-3),
            batch_size=self.params.get("batch_size", 1024),
            max_epochs=self.params.get("max_epochs", 100),
            patience=self.params.get("patience", 8), seed=self.seed,
            weight_decay=self.params.get("weight_decay", 1e-5), on_epoch=self.on_epoch)
        return self

    def _predict_tensor(self, x: torch.Tensor) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            out = torch.cat([self.net(x[i:i + 65536]) for i in range(0, len(x), 65536)])
        return out.numpy().astype("float64") * self.y_sd_ + self.y_mu_

    def predict(self, data: DataSplit) -> np.ndarray:
        return (self._predict_tensor(self._design(data)) * data.level).reshape(-1, SLOTS)

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))


class _PatchTransformer(nn.Module):
    """Tokens: 7 daily patches of (normalized load, temperature) + 1 token for day D
    (temperature forecast + calendar). Pre-norm Transformer encoder, linear head -> 48."""

    def __init__(self, d_model: int, n_layers: int, n_heads: int, dropout: float,
                 n_calendar: int) -> None:
        super().__init__()
        self.past_proj = nn.Linear(2 * SLOTS, d_model)
        self.future_proj = nn.Linear(SLOTS + n_calendar, d_model)
        self.pos = nn.Parameter(torch.zeros(1, 8, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(8 * d_model, SLOTS)

    def forward(self, past_load: torch.Tensor, past_temp: torch.Tensor,
                future_temp: torch.Tensor, calendar: torch.Tensor) -> torch.Tensor:
        b = past_load.shape[0]
        past = torch.cat([past_load.view(b, 7, SLOTS), past_temp.view(b, 7, SLOTS)], dim=-1)
        tokens = torch.cat([self.past_proj(past),
                            self.future_proj(torch.cat([future_temp, calendar], -1))[:, None]], 1)
        encoded = self.encoder(tokens + self.pos)
        return self.head(encoded.reshape(b, -1))


class TransformerModel(Forecaster):
    """PatchTST-style model with per-sample normalization of the load (RevIN-like)."""

    family = "transformer"
    SIZES = {"t-small": (32, 2, 4), "t-medium": (128, 3, 8), "t-large": (256, 6, 8)}

    def _tensors(self, data: DataSplit
                 ) -> tuple[tuple[torch.Tensor, ...], tuple[np.ndarray, np.ndarray]]:
        s = data.seq
        mu = s["past_load"].mean(1, keepdims=True)
        sd = s["past_load"].std(1, keepdims=True) + 1e-3
        load = (s["past_load"] - mu) / sd
        past_t = (s["past_temp"] - self.t_mu_) / self.t_sd_
        fut_t = (s["future_temp"] - self.t_mu_) / self.t_sd_
        y = (s["y"] - mu) / sd
        as_t = [torch.from_numpy(a.astype("float32")) for a in (load, past_t, fut_t,
                                                                s["calendar"], y)]
        return tuple(as_t), (mu.astype("float64"), sd.astype("float64"))

    def fit(self, train: DataSplit, val: DataSplit) -> "TransformerModel":
        _seed_everything(self.seed, self.n_threads)
        self.t_mu_ = float(train.seq["past_temp"].mean())
        self.t_sd_ = float(train.seq["past_temp"].std())
        d_model, n_layers, n_heads = self.SIZES[self.size]
        self.net = _PatchTransformer(d_model, n_layers, n_heads,
                                     self.params.get("dropout", 0.1),
                                     train.seq["calendar"].shape[1])
        tr, _ = self._tensors(train)
        val_tensors, val_scale = self._tensors(val)
        val_inputs = val_tensors[:4]

        def val_mae() -> float:
            pred = self._forward_denorm(val_inputs, val_scale)
            return float(np.abs(pred - val.y).mean())

        default_lr = 1e-3 if d_model <= 128 else 3e-4
        self.epochs_ = _train_loop(
            self.net, tr, val_mae, lr=self.params.get("lr", default_lr),
            batch_size=self.params.get("batch_size", 64),
            max_epochs=self.params.get("max_epochs", 150),
            patience=self.params.get("patience", 15), seed=self.seed,
            weight_decay=self.params.get("weight_decay", 1e-4), on_epoch=self.on_epoch)
        return self

    def _forward_denorm(self, inputs: tuple[torch.Tensor, ...],
                        scale: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            out = torch.cat([self.net(*(t[i:i + 512] for t in inputs))
                             for i in range(0, len(inputs[0]), 512)])
        mu, sd = scale
        return out.numpy().astype("float64") * sd + mu

    def predict(self, data: DataSplit) -> np.ndarray:
        tensors, scale = self._tensors(data)
        return self._forward_denorm(tensors[:4], scale)

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))
