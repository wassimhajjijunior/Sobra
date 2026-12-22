"""Common model interface: every forecaster maps a DataSplit to a (n_days, 48) forecast."""

import io
import pickle
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sobria.data.features import FEATURES, LEVEL, LOAD_FEATURES, SLOTS, split_mask
from sobria.paths import DATA_PROCESSED


@dataclass(frozen=True)
class DataSplit:
    name: str
    tab: pd.DataFrame  # rows ordered by (day, slot)
    seq: dict[str, np.ndarray]  # arrays aligned on the same days

    @property
    def n_days(self) -> int:
        return len(self.seq["y"])

    @property
    def y(self) -> np.ndarray:
        return self.seq["y"].astype("float64")

    @property
    def X(self) -> pd.DataFrame:  # noqa: N802
        return self.tab[FEATURES]

    @property
    def level(self) -> np.ndarray:
        return self.tab[LEVEL].to_numpy("float64")

    @property
    def X_rel(self) -> pd.DataFrame:  # noqa: N802
        """Features with every load feature divided by the past-7-day level (the level itself
        stays in MW, so models still see the absolute scale). Same idea as the per-sample
        normalization of the sequence model, applied to every family for fairness."""
        x = self.tab[FEATURES].copy()
        level = self.level
        for col in LOAD_FEATURES:
            if col != LEVEL:
                x[col] = x[col].to_numpy("float64") / level
        return x

    @property
    def y_rel(self) -> np.ndarray:
        return self.tab["y"].to_numpy("float64") / self.level

    def first_days(self, n_days: int) -> "DataSplit":
        return DataSplit(self.name, self.tab.iloc[: n_days * SLOTS],
                         {k: v[:n_days] for k, v in self.seq.items()})

    def last_days(self, n_days: int) -> "DataSplit":
        return DataSplit(self.name, self.tab.iloc[-n_days * SLOTS:],
                         {k: v[-n_days:] for k, v in self.seq.items()})


def load_splits(names: tuple[str, ...] = ("train", "val", "test")) -> dict[str, DataSplit]:
    tab = pd.read_parquet(DATA_PROCESSED / "tabular.parquet")
    with np.load(DATA_PROCESSED / "sequences.npz") as npz:
        seq_all = {k: npz[k] for k in npz.files}
    out = {}
    for name in names:
        tab_mask = split_mask(tab["day"], name)
        seq_mask = split_mask(seq_all["day"], name)
        part_tab = tab.loc[tab_mask].reset_index(drop=True)
        part_seq = {k: v[seq_mask] for k, v in seq_all.items()}
        if len(part_tab) != len(part_seq["y"]) * SLOTS:
            raise ValueError(f"tabular/sequence misalignment in split {name}")
        out[name] = DataSplit(name, part_tab, part_seq)
    return out


class Forecaster(ABC):
    family: str = "base"

    def __init__(self, size: str, seed: int = 0, n_threads: int = 1, **params: Any) -> None:
        self.size = size
        self.seed = seed
        self.n_threads = n_threads
        self.params = params
        self.on_epoch: Callable[[int, float], None] | None = None  # set by HPO for pruning

    @abstractmethod
    def fit(self, train: DataSplit, val: DataSplit) -> "Forecaster": ...

    @abstractmethod
    def predict(self, data: DataSplit) -> np.ndarray:
        """Return forecasts with shape (data.n_days, 48), in MW."""

    def n_params(self) -> int:
        return 0

    def size_bytes(self) -> int:
        buffer = io.BytesIO()
        callback, self.on_epoch = self.on_epoch, None
        pickle.dump(self, buffer, protocol=pickle.HIGHEST_PROTOCOL)
        self.on_epoch = callback
        return buffer.getbuffer().nbytes

    @property
    def name(self) -> str:
        return f"{self.family}-{self.size}"


def to_days(flat: np.ndarray) -> np.ndarray:
    return np.asarray(flat, dtype="float64").reshape(-1, SLOTS)
