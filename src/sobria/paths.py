from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
CHECKSUMS = ROOT / "data" / "checksums.json"
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
RUNS_DIR = RESULTS / "runs"
