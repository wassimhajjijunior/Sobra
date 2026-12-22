"""Raw snapshot -> one regular half-hourly table on a *local-time* grid (48 slots per day).

DST handling: the spring-forward day misses one hour (2 slots, linearly interpolated) and the
fall-back day has one hour twice (the two values are averaged). Every local day therefore has
exactly 48 slots, which every model (tabular or sequence) needs. Affects 2 days per year.
"""

import json
import logging

import numpy as np
import pandas as pd

from sobria.data.download import CITIES
from sobria.paths import DATA_PROCESSED, DATA_RAW

log = logging.getLogger(__name__)

TZ = "Europe/Paris"
MAX_GAP_SLOTS = 4  # interpolate gaps up to 2 h; anything longer stays NaN and is reported


def load_eco2mix() -> pd.DataFrame:
    df = pd.read_parquet(DATA_RAW / "eco2mix_national.parquet")
    df["date_heure"] = pd.to_datetime(df["date_heure"], utc=True)
    df = df.dropna(subset=["consommation"]).drop_duplicates("date_heure").set_index("date_heure")
    df = df.sort_index()[["consommation", "prevision_j1", "taux_co2"]].astype("float64")
    df.columns = ["load_mw", "rte_j1_mw", "co2_g_per_kwh"]
    return df


def load_temperature() -> pd.Series:
    """Population-weighted mean of ERA5 2 m temperature over the CITIES (degC, hourly, UTC)."""
    weights = np.array([c.population_m for c in CITIES])
    weights = weights / weights.sum()
    series = []
    for city in CITIES:
        raw = json.loads((DATA_RAW / f"era5_t2m_{city.name}.json").read_text())
        idx = pd.to_datetime(raw["hourly"]["time"]).tz_localize("UTC")
        series.append(pd.Series(raw["hourly"]["temperature_2m"], index=idx, dtype="float64"))
    stacked = pd.concat(series, axis=1)
    return (stacked * weights).sum(axis=1, min_count=len(CITIES)).rename("temp_c")


def to_local_grid(utc: pd.DataFrame) -> pd.DataFrame:
    """Re-index a UTC half-hourly frame onto a naive local grid with 48 slots per day."""
    local = utc.copy()
    local.index = local.index.tz_convert(TZ).tz_localize(None)
    local = local.groupby(level=0).mean()  # fall-back duplicates averaged
    grid = pd.date_range(local.index.min().normalize(), local.index.max().normalize()
                         + pd.Timedelta(hours=23, minutes=30), freq="30min")
    local = local.reindex(grid)
    local.index.name = "ts_local"
    return local


def build_clean() -> pd.DataFrame:
    eco = load_eco2mix()
    utc_grid = pd.date_range(eco.index.min(), eco.index.max(), freq="30min")
    eco = eco.reindex(utc_grid)
    temp = load_temperature().reindex(utc_grid).interpolate(method="time", limit=1)
    utc = eco.join(temp)
    local = to_local_grid(utc)
    local = local.interpolate(method="time", limit=MAX_GAP_SLOTS, limit_area="inside")

    first_full_day = local.index[local["load_mw"].notna()].min().normalize() + pd.Timedelta(days=1)
    local = local.loc[first_full_day:]
    last_full_day = local.index[local["load_mw"].notna()].max().normalize()
    local = local.loc[: last_full_day - pd.Timedelta(minutes=30)]

    missing = local.isna().sum()
    if missing.any():
        log.warning("remaining NaNs after interpolation:\n%s", missing[missing > 0])
    if len(local) % 48:
        raise ValueError("local grid is not made of whole days")
    return local


def main() -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    clean = build_clean()
    out = DATA_PROCESSED / "halfhourly_local.parquet"
    clean.to_parquet(out)
    log.info("wrote %s: %d rows, %s -> %s", out, len(clean), clean.index[0], clean.index[-1])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
