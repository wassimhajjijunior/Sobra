"""Model ladder: family -> class and the sizes swept (order = increasing complexity)."""

from sobria.models.base import Forecaster
from sobria.models.classical import LgbmModel, NaiveD7, RidgeModel, RteJ1, TreeModel
from sobria.models.neural import MlpModel, TransformerModel

FAMILIES: dict[str, tuple[type[Forecaster], tuple[str, ...]]] = {
    "naive": (NaiveD7, ("d7",)),
    "rte": (RteJ1, ("j1",)),
    "ridge": (RidgeModel, ("basic", "rich")),
    "forest": (TreeModel, ("tree", "rf100", "rf500")),
    "lgbm": (LgbmModel, ("gb200", "gb1000", "gb3000")),
    "mlp": (MlpModel, ("h64", "h256", "h1024")),
    "transformer": (TransformerModel, ("t-small", "t-medium", "t-large")),
}
REFERENCES = ("naive", "rte")
LADDER = ("ridge", "forest", "lgbm", "mlp", "transformer")


def build(family: str, size: str, seed: int = 0, n_threads: int = 1, **params: object
          ) -> Forecaster:
    cls, sizes = FAMILIES[family]
    if size not in sizes:
        raise ValueError(f"unknown size {size!r} for {family}; expected one of {sizes}")
    return cls(size=size, seed=seed, n_threads=n_threads, **params)


def all_configs(include_references: bool = True) -> list[tuple[str, str]]:
    families = (REFERENCES if include_references else ()) + LADDER
    return [(f, s) for f in families for s in FAMILIES[f][1]]
