"""Download the raw data snapshot (RTE éCO2mix + ERA5 temperatures) and record SHA-256 checksums.

Usage: uv run python -m sobria.data.download [--force]
"""

import argparse
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from sobria.paths import CHECKSUMS, DATA_RAW

log = logging.getLogger(__name__)

ECO2MIX_URL = (
    "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "eco2mix-national-cons-def/exports/parquet"
)
ECO2MIX_FIELDS = "date_heure,consommation,prevision_j1,prevision_j,taux_co2,nature"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2011-12-01"
END_DATE = "2026-10-31"


@dataclass(frozen=True)
class City:
    name: str
    lat: float
    lon: float
    population_m: float  # metro-area population (millions, rounded INSEE 2020 orders of magnitude)


CITIES: tuple[City, ...] = (
    City("paris", 48.857, 2.352, 13.1),
    City("lyon", 45.764, 4.836, 2.3),
    City("marseille", 43.296, 5.370, 1.9),
    City("lille", 50.629, 3.057, 1.5),
    City("toulouse", 43.605, 1.444, 1.5),
    City("bordeaux", 44.838, -0.579, 1.4),
    City("nantes", 47.218, -1.554, 1.0),
    City("nice", 43.703, 7.266, 1.0),
    City("strasbourg", 48.573, 7.752, 0.85),
    City("rennes", 48.117, -1.678, 0.75),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get(url: str, params: dict[str, str], timeout: int = 300, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            if attempt == retries - 1:
                raise
            wait = 2**attempt * 5
            log.warning("request failed (%s), retrying in %ss", exc, wait)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def download_eco2mix(dest: Path) -> None:
    params = {
        "select": ECO2MIX_FIELDS,
        "where": f'date_heure >= "{START_DATE}" and date_heure <= "{END_DATE}T23:59:59"',
        "order_by": "date_heure",
        "limit": "-1",
    }
    dest.write_bytes(_get(ECO2MIX_URL, params))


def download_city_temperature(city: City, dest: Path) -> None:
    params = {
        "latitude": str(city.lat),
        "longitude": str(city.lon),
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": "temperature_2m",
        "models": "era5",
        "timezone": "GMT",
    }
    dest.write_bytes(_get(OPEN_METEO_URL, params))


def main(force: bool = False) -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    targets: dict[str, tuple[Path, object]] = {
        "eco2mix_national.parquet": (DATA_RAW / "eco2mix_national.parquet", download_eco2mix),
    }
    for city in CITIES:
        name = f"era5_t2m_{city.name}.json"
        targets[name] = (DATA_RAW / name, lambda p, c=city: download_city_temperature(c, p))

    checksums: dict[str, str] = json.loads(CHECKSUMS.read_text()) if CHECKSUMS.exists() else {}
    for name, (path, fetch) in targets.items():
        if path.exists() and not force:
            log.info("skip %s (exists)", name)
        else:
            log.info("downloading %s", name)
            fetch(path)  # type: ignore[operator]
            time.sleep(1)
        digest = sha256(path)
        if name in checksums and checksums[name] != digest and not force:
            raise ValueError(f"checksum mismatch for {name}: snapshot differs from recorded one")
        checksums[name] = digest

    CHECKSUMS.write_text(json.dumps(checksums, indent=2, sort_keys=True) + "\n")
    log.info("checksums written to %s", CHECKSUMS)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-download and overwrite checksums")
    main(force=parser.parse_args().force)
