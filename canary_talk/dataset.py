"""Loaders for the Zenodo M1-2016-spring annotated canary song dataset.

Each annotation CSV row is one segment: wave file, start/end (seconds), label.
Labels are 27 phrase classes (A, B1, B2, ... Z), plus:
  call  - a call (not song)
  SIL   - silence
  TRASH - noise / irrelevant sound

Note: the dataset's class "A" is an arbitrary label from the annotators. It is
NOT the same thing as the "sexy A-phrase" from Vallet & Kreutzer; that is
defined acoustically (see interpret.py).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import ZENODO_ANNOTATIONS

NON_SONG_LABELS = {"SIL", "TRASH", "call"}


def load_annotations(directory: Path = ZENODO_ANNOTATIONS) -> pd.DataFrame:
    """Return all annotations as one DataFrame: wave, start, end, label, duration."""
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No annotation CSVs in {directory}. Run scripts/fetch_zenodo.py first.")
    df = pd.concat((pd.read_csv(f, index_col=0) for f in files), ignore_index=True)
    df = df.rename(columns={"syll": "label"})
    df["duration"] = df["end"] - df["start"]
    return df


def song_phrases(df: pd.DataFrame) -> pd.DataFrame:
    """Only the song phrase segments (drops silence, noise and calls)."""
    return df[~df["label"].isin(NON_SONG_LABELS)]


def calls(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["label"] == "call"]
