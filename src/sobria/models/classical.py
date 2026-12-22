"""References (naive, RTE) and scikit-learn / LightGBM families."""

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from sobria.data.features import FEATURES
from sobria.models.base import DataSplit, Forecaster, to_days

CATEGORICAL = ["slot", "dow"]
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
INTERACT_WITH_SLOT = ["temp", "hdd_d", "load_lag1", "load_lag7", "load_last_known"]


class NaiveD7(Forecaster):
    """Same half-hour one week earlier. Costs (almost) zero energy: the floor of the frontier."""

    family = "naive"

    def fit(self, train: DataSplit, val: DataSplit) -> "NaiveD7":
        return self

    def predict(self, data: DataSplit) -> np.ndarray:
        return to_days(data.tab["naive_d7"])


class RteJ1(Forecaster):
    """RTE's official day-ahead forecast (accuracy reference only; its energy cost is unknown)."""

    family = "rte"

    def fit(self, train: DataSplit, val: DataSplit) -> "RteJ1":
        return self

    def predict(self, data: DataSplit) -> np.ndarray:
        return to_days(data.tab["rte_j1"])


class SlotInteractions(BaseEstimator, TransformerMixin):
    """One-hot(slot) x selected numeric features: lets a linear model learn a different
    temperature / lag response for every half-hour (48 x len(cols) extra columns)."""

    def __init__(self, cols: list[str]) -> None:
        self.cols = cols

    def fit(self, X: pd.DataFrame, y: Any = None) -> "SlotInteractions":  # noqa: N803
        self.mean_ = X[self.cols].mean()
        self.std_ = X[self.cols].std().replace(0, 1)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        onehot = np.eye(48)[X["slot"].to_numpy()]
        z = ((X[self.cols] - self.mean_) / self.std_).to_numpy()
        return (onehot[:, :, None] * z[:, None, :]).reshape(len(X), -1)


class RidgeModel(Forecaster):
    """Sizes: 'basic' = standardized features; 'rich' = + one-hot calendar + slot interactions."""

    family = "ridge"

    def _pipeline(self) -> Pipeline:
        alpha = self.params.get("alpha", 1.0)
        if self.size == "basic":
            return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        transformers = [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("inter", SlotInteractions(INTERACT_WITH_SLOT), ["slot", *INTERACT_WITH_SLOT]),
        ]
        return make_pipeline(ColumnTransformer(transformers), Ridge(alpha=alpha))

    def fit(self, train: DataSplit, val: DataSplit) -> "RidgeModel":
        self.model = self._pipeline().fit(train.X_rel, train.y_rel)
        return self

    def predict(self, data: DataSplit) -> np.ndarray:
        return to_days(self.model.predict(data.X_rel) * data.level)

    def n_params(self) -> int:
        ridge = self.model[-1]
        return int(ridge.coef_.size + 1)


class TreeModel(Forecaster):
    """Sizes: 'tree' (single depth-limited tree), 'rf100', 'rf500'."""

    family = "forest"
    SIZES = {"tree": 1, "rf100": 100, "rf500": 500}

    def fit(self, train: DataSplit, val: DataSplit) -> "TreeModel":
        leaf = self.params.get("min_samples_leaf", 5)
        if self.size == "tree":
            self.model = DecisionTreeRegressor(
                max_depth=self.params.get("max_depth", 14), min_samples_leaf=leaf,
                random_state=self.seed)
        else:
            self.model = RandomForestRegressor(
                n_estimators=self.SIZES[self.size], min_samples_leaf=leaf,
                max_features=self.params.get("max_features", 0.5), n_jobs=self.n_threads,
                random_state=self.seed)
        self.model.fit(train.X_rel.to_numpy(), train.y_rel)
        return self

    def predict(self, data: DataSplit) -> np.ndarray:
        return to_days(self.model.predict(data.X_rel.to_numpy()) * data.level)

    def n_params(self) -> int:
        trees = [self.model] if self.size == "tree" else self.model.estimators_
        return int(sum(t.tree_.node_count for t in trees))


class LgbmModel(Forecaster):
    """Sizes = number of boosting rounds; learning rate scaled so each size is well-posed."""

    family = "lgbm"
    SIZES = {"gb200": (200, 0.1), "gb1000": (1000, 0.03), "gb3000": (3000, 0.01)}

    def fit(self, train: DataSplit, val: DataSplit) -> "LgbmModel":
        n_estimators, lr = self.SIZES[self.size]
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators, learning_rate=self.params.get("learning_rate", lr),
            num_leaves=self.params.get("num_leaves", 63),
            min_child_samples=self.params.get("min_child_samples", 20),
            subsample=self.params.get("subsample", 0.8), subsample_freq=1,
            colsample_bytree=self.params.get("colsample_bytree", 0.8),
            reg_lambda=self.params.get("reg_lambda", 1.0),
            n_jobs=self.n_threads, random_state=self.seed, verbose=-1,
        )
        self.model.fit(train.X_rel, train.y_rel, categorical_feature=["slot", "dow"])
        return self

    def predict(self, data: DataSplit) -> np.ndarray:
        return to_days(self.model.predict(data.X_rel) * data.level)

    def n_params(self) -> int:
        dump = self.model.booster_.dump_model()
        return int(sum(t["num_leaves"] * 2 - 1 for t in dump["tree_info"]))
