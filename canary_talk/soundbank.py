"""Cut labelled clips out of the dataset audio into a clip bank (Milestone 1).

Layout produced:
    data/clips/<label>/<source-stem>__<start_ms>.wav
    data/clips/index.csv

Each index row describes one clip: its label, broad vocalization type
("song" or "call"), source position, duration, loudness and an SNR estimate.
The SNR compares the clip's 1-10 kHz energy with the median energy of the
same recording's silence (SIL) segments, so synthesize.py can prefer clean
clips. Clips are the original audio, unfiltered, with 5 ms fades to avoid
clicks at the cut points.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from .config import BAND_HIGH_HZ, BAND_LOW_HZ, CLIPS_DIR, ZENODO_ANNOTATIONS, ZENODO_AUDIO
from .dataset import load_annotations

SKIP_LABELS = {"SIL", "TRASH"}
MIN_CLIP_S = 0.02
FADE_S = 0.005
INDEX_NAME = "index.csv"
_EPS = 1e-12


def _db(x: float) -> float:
    return 20.0 * np.log10(max(x, _EPS))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def _fade(clip: np.ndarray, sr: int) -> np.ndarray:
    n = min(int(FADE_S * sr), clip.size // 2)
    if n == 0:
        return clip
    out = clip.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=out.dtype)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def _bandpass(audio: np.ndarray, sr: int) -> np.ndarray:
    high = min(BAND_HIGH_HZ, 0.45 * sr)
    sos = butter(4, [BAND_LOW_HZ, high], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, audio)


def _clip_rows(wave: str, segs: pd.DataFrame, audio_dir: Path, out_dir: Path) -> list[dict]:
    audio, sr = sf.read(audio_dir / wave, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    band = _bandpass(audio, sr)

    def span(row) -> slice:
        return slice(int(round(row.start * sr)), min(int(round(row.end * sr)), audio.size))

    sil = segs[segs["label"] == "SIL"]
    noise_levels = [_rms(band[span(r)]) for r in sil.itertuples()]
    noise_rms = float(np.median(noise_levels)) if noise_levels else float("nan")

    stem = Path(wave).stem
    rows = []
    for r in segs[~segs["label"].isin(SKIP_LABELS)].itertuples():
        s = span(r)
        clip = audio[s]
        if clip.size < MIN_CLIP_S * sr:
            continue
        rel = Path(r.label) / f"{stem}__{int(round(r.start * 1000)):07d}.wav"
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(target, _fade(clip, sr), sr, subtype="PCM_16")

        signal_rms = _rms(band[s])
        rows.append(
            {
                "clip_path": rel.as_posix(),
                "label": r.label,
                "vocalization": "call" if r.label == "call" else "song",
                "source_wave": wave,
                "start": r.start,
                "end": r.end,
                "duration": clip.size / sr,
                "sample_rate": sr,
                "rms_dbfs": round(_db(_rms(clip)), 2),
                "peak_dbfs": round(_db(float(np.max(np.abs(clip)))), 2),
                "snr_db": round(_db(signal_rms) - _db(noise_rms), 2) if noise_rms == noise_rms else None,
            }
        )
    return rows


def build_clip_bank(
    annotations_dir: Path = ZENODO_ANNOTATIONS,
    audio_dir: Path = ZENODO_AUDIO,
    out_dir: Path = CLIPS_DIR,
    *,
    force: bool = False,
    progress: bool = True,
) -> pd.DataFrame:
    """Build the clip bank and return its index.

    If an index already exists, it is loaded and returned unless force=True,
    in which case the previously generated label folders are deleted first.
    """
    index_path = out_dir / INDEX_NAME
    if index_path.exists() and not force:
        return load_index(out_dir)
    if not audio_dir.exists():
        raise FileNotFoundError(f"No audio at {audio_dir}. Run scripts/fetch_zenodo.py first.")

    if index_path.exists():
        # Remove only folders this module generated (listed in the old index).
        for label in pd.read_csv(index_path)["label"].unique():
            shutil.rmtree(out_dir / str(label), ignore_errors=True)
        index_path.unlink()

    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_annotations(annotations_dir)
    rows: list[dict] = []
    groups = list(df.groupby("wave", sort=True))
    for i, (wave, segs) in enumerate(groups, 1):
        rows.extend(_clip_rows(wave, segs, audio_dir, out_dir))
        if progress and (i % 50 == 0 or i == len(groups)):
            print(f"  {i}/{len(groups)} recordings, {len(rows)} clips", flush=True)

    index = pd.DataFrame(rows)
    index.to_csv(index_path, index=False)
    return index


def load_index(out_dir: Path = CLIPS_DIR) -> pd.DataFrame:
    path = out_dir / INDEX_NAME
    if not path.exists():
        raise FileNotFoundError(f"No clip bank at {out_dir}. Run `canary-talk build-bank` first.")
    return pd.read_csv(path)


def summarize(index: pd.DataFrame) -> pd.DataFrame:
    """Per-label clip counts, total duration and median SNR."""
    return (
        index.groupby("label")
        .agg(clips=("clip_path", "size"), total_s=("duration", "sum"),
             median_s=("duration", "median"), median_snr_db=("snr_db", "median"))
        .round(2)
        .sort_values("clips", ascending=False)
    )
