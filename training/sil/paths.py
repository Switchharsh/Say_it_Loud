"""Locations of large files that live outside the repository (override with environment variables)."""
import os
from pathlib import Path

WORK = Path(os.environ.get("SIL_WORK", Path.home() / "Desktop/Projects/sil_work"))
THIRD_PARTY = WORK / "third_party"
CKPT = WORK / "checkpoints"
DATA = WORK / "data"
RUNS = WORK / "runs"
