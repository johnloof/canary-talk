"""Project paths and audio constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CLIPS_DIR = DATA_DIR / "clips"

ZENODO_DIR = RAW_DIR / "zenodo_m1_2016"
ZENODO_ANNOTATIONS = ZENODO_DIR / "annotations"
ZENODO_AUDIO = ZENODO_DIR / "audio"  # confirm after the audio zip is extracted

PHRASES_FILE = Path(__file__).resolve().parent / "phrases.json"

SAMPLE_RATE = 44_100
# Canary vocal energy sits roughly in 1-10 kHz; used for band-pass filtering.
BAND_LOW_HZ = 1_000
BAND_HIGH_HZ = 10_000
