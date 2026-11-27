"""Song / call / other classifier for detected events (Milestone 2).

Training data is made by running the live EventDetector over the Zenodo
recordings and labelling each detected event from the hand annotations:

  song   - mostly overlaps song phrase segments
  call   - mostly overlaps "call" segments
  other  - mostly overlaps TRASH, or mostly unannotated (the annotators marked
           it as silence, so it's not a canary vocalization they recognized),
           plus every event from data/negatives/train (speech, see
           scripts/make_negatives.py)

So the classifier is trained on exactly the kind of events it sees live. Each
file is also processed in AUGMENTED_COPIES degraded versions (background noise,
and room reverb in about half), because the lab recordings are far cleaner than
a home microphone.

Limitation: all training audio is one male canary in one lab room. Expect
lower accuracy on other birds, microphones and rooms until Teach mode (M4)
adds your own recordings.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .capture import detect_events
from .config import DATA_DIR, ZENODO_ANNOTATIONS, ZENODO_AUDIO
from .dataset import NON_SONG_LABELS
from .features import FEATURE_VERSION, event_features, feature_names

MODELS_DIR = DATA_DIR / "models"
MODEL_PATH = MODELS_DIR / "song_call.joblib"
TRAINING_SET_PATH = MODELS_DIR / "training_events.csv"
CLASSES = ("song", "call", "other")
MIN_VOCAL_OVERLAP_S = 0.08  # events containing this much annotated song/call count as vocal


@dataclass
class Prediction:
    label: str  # one of CLASSES
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)


# -- training data ------------------------------------------------------------------


def label_event(start: float, end: float, ann: pd.DataFrame) -> str:
    """Label a detected event by its overlap with annotation segments.

    "other" means no canary vocalization is present. An event containing at
    least MIN_VOCAL_OVERLAP_S of annotated song or call takes whichever of the
    two it overlaps more, even if most of the event is unannotated sound (the
    sensitive detector often joins a call with faint cage noise around it).
    """
    ov = (np.minimum(ann["end"], end) - np.maximum(ann["start"], start)).clip(lower=0).to_numpy()
    is_call = (ann["syll"] == "call").to_numpy()
    is_song = (~ann["syll"].isin(NON_SONG_LABELS)).to_numpy()
    call_s, song_s = ov[is_call].sum(), ov[is_song].sum()
    if call_s + song_s < MIN_VOCAL_OVERLAP_S:
        return "other"
    return "call" if call_s > song_s else "song"


# Augmentation: the dataset is a quiet lab (song ~-27 dBFS over a ~-73 dBFS floor,
# ~46 dB SNR, no audible room echo). Homes are noisier and more reverberant, so
# each recording is also processed in degraded copies. Gain alone makes no
# difference (the detector and features are level-relative), so the copies
# spend their variety on SNR and reverb.
AUGMENTED_COPIES = 3
AUG_GAIN_DB = (-25.0, 0.0)
AUG_SNR_DB = (0.0, 35.0)  # relative to typical song level (calls are ~11 dB quieter)
AUG_REVERB_PROB = 0.5
AUG_RT60_S = (0.2, 0.8)
TYPICAL_SONG_DBFS = -27.0
NEGATIVE_PAD_S = 1.0
NEGATIVES_DIR = DATA_DIR / "negatives" / "train"


def colored_noise(n: int, sr: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Unit-RMS noise: white, pink (1/f), brown (1/f^2), or mains hum (50/60 Hz harmonics)."""
    if kind == "hum":
        t = np.arange(n) / sr
        f0 = rng.choice([50.0, 60.0])
        x = sum(rng.uniform(0.2, 1.0) / k * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.3))
                for k in range(1, 30))
        x = x + 0.1 * rng.normal(size=n)
    else:
        spec = np.fft.rfft(rng.normal(size=n))
        f = np.fft.rfftfreq(n, 1 / sr)
        f[0] = f[1] if n > 1 else 1.0
        exponent = {"white": 0.0, "pink": 0.5, "brown": 1.0}[kind]
        x = np.fft.irfft(spec / f ** exponent, n)
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-12)).astype("float32")


def room_impulse_response(sr: int, rt60: float, rng: np.random.Generator) -> np.ndarray:
    """Synthetic room response: direct sound, a few early reflections (2-20 ms),
    and an exponentially decaying diffuse tail whose high frequencies die
    faster (air and furnishing absorption). Unit energy."""
    n = max(2, int(1.2 * rt60 * sr))
    t = np.arange(n) / sr
    tail = rng.normal(size=n) * np.exp(-6.908 * t / rt60)  # -60 dB at rt60
    # High-frequency damping: blend in a low-passed tail that takes over over time.
    smooth = np.convolve(tail, np.ones(4) / 4, mode="same")
    w = np.clip(t / rt60, 0, 1) * rng.uniform(0.3, 1.0)
    h = (1 - w) * tail + w * smooth
    h *= rng.uniform(0.2, 0.6) / (np.sqrt(np.sum(h ** 2)) + 1e-12)  # direct-to-reverb ratio
    h[0] += 1.0
    for _ in range(int(rng.integers(2, 6))):
        h[min(n - 1, int(rng.uniform(0.002, 0.02) * sr))] += rng.uniform(0.2, 0.6) * rng.choice([-1, 1])
    return (h / np.sqrt(np.sum(h ** 2))).astype("float32")


def augment(audio: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Optional room reverb, random gain, and background noise at a random SNR; never clips."""
    from scipy.signal import fftconvolve

    if rng.random() < AUG_REVERB_PROB:
        wet = fftconvolve(audio, room_impulse_response(sr, rng.uniform(*AUG_RT60_S), rng))[: len(audio)]
        audio = wet * (np.abs(audio).max() / (np.abs(wet).max() + 1e-12))
    gain_db = rng.uniform(*AUG_GAIN_DB)
    snr_db = rng.uniform(*AUG_SNR_DB)
    kind = str(rng.choice(["white", "pink", "brown", "hum"]))
    noise_dbfs = TYPICAL_SONG_DBFS + gain_db - snr_db
    out = audio * 10 ** (gain_db / 20) + colored_noise(len(audio), sr, kind, rng) * 10 ** (noise_dbfs / 20)
    peak = np.abs(out).max()
    return (out / peak * 0.99 if peak > 0.99 else out).astype("float32")


def _array_blocks(audio: np.ndarray, size: int = 4096):
    for i in range(0, len(audio), size):
        yield audio[i:i + size]


def _featurizer(feature_set: str):
    if feature_set == "phone":
        from .portable import phone_feature_names, phone_features

        return phone_features, phone_feature_names()
    return event_features, feature_names()


def _events_for_file(args: tuple) -> list[dict]:
    """Detect and featurize events in one file and its augmented copies.

    csv=None marks a negative (non-canary) file: every event is "other".
    args = (path, csv, seed[, feature_set]); feature_set "desktop" (default) or "phone".
    """
    path, csv, seed = args[:3]
    featurize, names = _featurizer(args[3] if len(args) > 3 else "desktop")
    rng = np.random.default_rng(seed)
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    ann = pd.read_csv(csv, index_col=0) if csv is not None else None
    offset = 0.0
    if ann is None:
        # TTS/system sounds start instantly: pad so the detector can learn a floor,
        # and add a faint floor so digital silence doesn't make the threshold ~-200 dB.
        pad = np.zeros(int(NEGATIVE_PAD_S * sr), dtype="float32")
        audio = np.concatenate([pad, audio, pad])
        audio += colored_noise(len(audio), sr, "white", rng) * 10 ** (-80 / 20)
        offset = NEGATIVE_PAD_S

    rows = []
    for variant in range(1 + AUGMENTED_COPIES):
        x = audio if variant == 0 else augment(audio, sr, rng)
        for ev in detect_events(_array_blocks(x), sr):
            label = "other" if ann is None else label_event(ev.start - offset, ev.end - offset, ann)
            rows.append({"wave": path.name, "source": "zenodo" if ann is not None else "negative",
                         "variant": variant, "start": round(ev.start, 3), "end": round(ev.end, 3),
                         "label": label, **dict(zip(names, featurize(ev.audio, sr)))})
    return rows


META_COLUMNS = ["wave", "source", "variant", "start", "end", "label"]


def build_training_set(audio_dir: Path = ZENODO_AUDIO, annotations_dir: Path = ZENODO_ANNOTATIONS,
                       negatives_dir: Path = NEGATIVES_DIR, workers: int | None = None,
                       progress: bool = True, feature_set: str = "desktop") -> pd.DataFrame:
    jobs: list[tuple[Path, Path | None, int]] = []
    for wav in sorted(audio_dir.glob("*.wav")):
        csv = annotations_dir / f"{wav.stem}.csv"
        if csv.exists():
            jobs.append((wav, csv, len(jobs), feature_set))
    if not jobs:
        raise FileNotFoundError(f"No audio/annotation pairs in {audio_dir}. Run scripts/fetch_zenodo.py.")
    negatives = sorted(negatives_dir.glob("*.wav")) if negatives_dir.exists() else []
    if not negatives and progress:
        print("  warning: no negative examples (run scripts/make_negatives.py); "
              "speech and household sounds may be mistaken for song")
    jobs += [(wav, None, len(jobs) + i, feature_set) for i, wav in enumerate(negatives)]

    rows: list[dict] = []
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, file_rows in enumerate(pool.map(_events_for_file, jobs, chunksize=2), 1):
            rows.extend(file_rows)
            if progress and (i % 100 == 0 or i == len(jobs)):
                print(f"  {i}/{len(jobs)} files, {len(rows)} events", flush=True)
    return pd.DataFrame(rows, columns=META_COLUMNS + _featurizer(feature_set)[1])


# -- training -----------------------------------------------------------------------


def _new_model():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                          class_weight="balanced", random_state=0)


# Your own bird's labelled clips (Teach mode) count this many times a lab event:
# they come from the bird, microphone and room the app will actually be used in.
USER_WEIGHT = 5.0


def user_training_rows(root: Path | None = None) -> pd.DataFrame:
    """Feature rows for clips labelled in Teach mode. Grouped by recording session
    ("wave" = user:<session>) so cross-validation holds out whole sessions."""
    from .teach import TEACH_DIR, labelled_clips

    rows = []
    for path, label in labelled_clips(root or TEACH_DIR):
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        rows.append({"wave": f"user:{path.parent.parent.name}", "source": "user", "variant": 0,
                     "start": 0.0, "end": round(len(audio) / sr, 3), "label": label,
                     **dict(zip(feature_names(), event_features(audio.mean(axis=1), sr)))})
    return pd.DataFrame(rows, columns=META_COLUMNS + feature_names())


def _weights(df: pd.DataFrame) -> np.ndarray:
    return np.where(df["source"].to_numpy() == "user", USER_WEIGHT, 1.0)


def cross_validate(df: pd.DataFrame, folds: int = 5) -> dict:
    """Grouped CV: whole files are held out (with their augmented copies), so
    events from one recording never appear in both train and test. Teach-mode
    clips are held out by recording session."""
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import GroupKFold

    X, y, groups = df[feature_names()].to_numpy(), df["label"].to_numpy(), df["wave"].to_numpy()
    w = _weights(df)
    pred = np.empty_like(y)
    for train, test in GroupKFold(n_splits=folds).split(X, y, groups):
        pred[test] = _new_model().fit(X[train], y[train], sample_weight=w[train]).predict(X[test])
    labels = [c for c in CLASSES if c in set(y)]

    def report(mask):
        return classification_report(y[mask], pred[mask], labels=labels, digits=3, zero_division=0)

    lab = (df["source"] != "user").to_numpy()
    clean = (df["variant"] == 0).to_numpy() & lab
    text = ("All events:\n" + report(np.ones(len(y), bool))
            + "\nLab recordings, original audio:\n" + report(clean)
            + "\nLab recordings, noisy / echoey copies:\n" + report(lab & ~clean))
    user = ~lab
    if user.any():
        n_sessions = df.loc[user, "wave"].nunique()
        text += f"\nYour bird ({user.sum()} labelled clips, {n_sessions} session(s), held out by session):\n"
        text += report(user)
        if n_sessions < 2:
            text += ("(With one session, these clips were only ever tested by a model that hadn't seen\n"
                     " any of your labels. Record a second session to measure how much they help.)\n")
    return {
        "report": classification_report(y, pred, labels=labels, output_dict=True, zero_division=0),
        "user_report": (classification_report(y[user], pred[user], labels=labels, output_dict=True,
                                               zero_division=0) if user.any() else None),
        "report_text": text,
        "confusion": {"labels": labels, "matrix": confusion_matrix(y, pred, labels=labels).tolist()},
    }


def train(rebuild_data: bool = False, progress: bool = True) -> dict:
    """Build (or reuse) the training set, cross-validate, fit on all data, save."""
    import joblib

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if TRAINING_SET_PATH.exists() and not rebuild_data:
        df = pd.read_csv(TRAINING_SET_PATH)
        if list(df.columns) != META_COLUMNS + feature_names():
            df = None  # features changed since the cache was made
    else:
        df = None
    if df is None:
        df = build_training_set(progress=progress)
        df.to_csv(TRAINING_SET_PATH, index=False)

    user = user_training_rows()
    if not user.empty:
        df = pd.concat([df, user], ignore_index=True)
    cv = cross_validate(df)
    model = _new_model().fit(df[feature_names()].to_numpy(), df["label"].to_numpy(), sample_weight=_weights(df))
    meta = {
        "feature_version": FEATURE_VERSION,
        "feature_names": feature_names(),
        "classes": list(model.classes_),
        "class_counts": df["label"].value_counts().to_dict(),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_data": "Zenodo 4736597 (one male canary, M1-2016-spring)"
                         + (f" + {len(user)} Teach-mode clips" if not user.empty else ""),
        "user_clips": int(len(user)),
        "cv_macro_f1": cv["report"]["macro avg"]["f1-score"],
    }
    joblib.dump({"model": model, "meta": meta}, MODEL_PATH)
    (MODELS_DIR / "song_call.json").write_text(json.dumps({**meta, "cv": cv["report"],
                                                           "confusion": cv["confusion"]}, indent=2))
    return {"meta": meta, "cv": cv, "n_events": len(df)}


# -- inference ----------------------------------------------------------------------


class Classifier:
    def __init__(self, path: Path = MODEL_PATH):
        import joblib

        if not path.exists():
            raise FileNotFoundError(f"No trained model at {path}. Run `canary-talk train` first.")
        bundle = joblib.load(path)  # only load model files this project created (pickle format)
        meta = bundle["meta"]
        if meta["feature_version"] != FEATURE_VERSION:
            raise RuntimeError("Model was trained with older features. Run `canary-talk train --rebuild`.")
        self.model, self.meta = bundle["model"], meta

    def predict(self, audio: np.ndarray, sr: int) -> Prediction:
        proba = self.model.predict_proba(event_features(audio, sr)[None, :])[0]
        probs = {str(c): float(p) for c, p in zip(self.model.classes_, proba)}
        best = max(probs, key=probs.get)
        return Prediction(best, probs[best], probs)
