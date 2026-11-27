"""How well does the classifier work on a DIFFERENT canary, and how much do
Teach-mode labels from that bird help?

Data: canary "llb3" from the TweetyNet dataset (Cohen et al. 2022, Dryad
doi:10.5061/dryad.xgxd254f4, CC0), extracted into data/raw/dryad_tweetynet/:
llb3_annot.csv (one row per song syllable, 20 numeric syllable classes, no
calls) and llb3_songs/*.wav (44.1 kHz, recorded 2018-04-23 .. 2018-05-03).
Only the 2,655 annotated WAVs are used: un-annotated files may contain
unlabelled song, so they can't serve as "other".

Pipeline:
1. Every annotated file goes through capture.detect_events and
   features.event_features, the same calls the app makes. Events are labelled
   with classify.label_event: song if they contain >= MIN_VOCAL_OVERLAP_S of
   annotated syllables, otherwise "other".
   The recordings were pre-trimmed by the authors' software to start at song
   onset (median first syllable at 0.02 s), so a bare file would make the
   detector learn its noise floor from song during its 0.5 s warm-up. A live
   microphone hears the room before the bird sings, so each file gets 1.0 s of
   synthetic room tone in front of it. The room tone matches the file's own
   noise spectrum: the mean power spectrum of its quietest 10% of frames, with
   random phase. Event times are shifted back before labelling.
2. Sessions are recording days (from the file names). The first TRAIN_DAYS
   days are the Teach pool, and the remaining days are the held-out test set.
3. "other" test examples: llb3 has almost no non-vocal events, so the test set
   also gets the held-out negatives in data/negatives/test (TTS speech, macOS
   system sounds, synthetic household tones; never used in training). Each is
   mixed twice into room tone from a random llb3 test-day file, at a peak level
   0..20 dB below that file's peak. They are reported separately and labelled
   as such.
4. Baseline: classify._new_model() fit in memory on
   data/models/training_events.csv (the lab bird + augmentation + negatives).
   Nothing under data/models is loaded as a model or written.
5. Teach curve: k labelled llb3 events from the training days are added with
   weight USER_WEIGHT, then the model is retrained and evaluated on the test
   days. Like teach.record(), the pool excludes events the baseline calls
   "other" with confidence >= DISCARD_OTHER_ABOVE (Teach mode doesn't save
   those). Events are picked at random (3 seeds), or least confident first
   with the baseline confidence, as in teach.review_queue("uncertain").

Usage:
    .venv/bin/python -I scripts/evaluate_teach.py [--workers 16] [--reuse]

Writes per-event features and results to /tmp/canary_teach/ only.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import istft, stft

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from canary_talk.capture import detect_events  # noqa: E402
from canary_talk.classify import (  # noqa: E402
    CLASSES, META_COLUMNS, TRAINING_SET_PATH, USER_WEIGHT, _array_blocks, _new_model, label_event,
)
from canary_talk.config import BAND_HIGH_HZ, BAND_LOW_HZ, DATA_DIR, SAMPLE_RATE  # noqa: E402
from canary_talk.features import event_features, feature_names  # noqa: E402
from canary_talk.teach import DISCARD_OTHER_ABOVE  # noqa: E402

DRYAD_DIR = DATA_DIR / "raw" / "dryad_tweetynet"
ANNOT_CSV = DRYAD_DIR / "llb3_annot.csv"
SONGS_DIR = DRYAD_DIR / "llb3_songs"
NEG_TEST_DIR = DATA_DIR / "negatives" / "test"
OUT_DIR = Path("/tmp/canary_teach")
PAD_S = 1.0
TRAIN_DAYS = 7  # 2018-04-23 .. 04-29 -> Teach pool; 04-30 .. 05-03 -> test
KS = (10, 25, 50, 100, 250, None)  # None = all
SEEDS = (0, 1, 2)
NEG_COPIES = 2


def day_of(name: str) -> str:
    return "-".join(name.split("_")[2:5])  # llb3_0002_2018_04_23_14_18_03.wav -> 2018-04-23


# -- audio helpers ------------------------------------------------------------------


def load_mono(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly
        g = np.gcd(sr, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype("float32")
    return audio


def room_tone(audio: np.ndarray, seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Noise with the mean power spectrum of the file's quietest 10% of frames
    (ranked by 1-10 kHz energy), random phase."""
    f, _, Z = stft(audio, fs=SAMPLE_RATE, nperseg=1024)
    P = np.abs(Z) ** 2
    band = (f >= BAND_LOW_HZ) & (f <= BAND_HIGH_HZ)
    e = P[band].sum(axis=0)
    quiet = e <= np.percentile(e, 10)
    mag = np.sqrt(P[:, quiet].mean(axis=1))
    n_frames = int(seconds * SAMPLE_RATE / 512) + 4
    phase = np.exp(2j * np.pi * rng.random((len(f), n_frames)))
    _, x = istft(mag[:, None] * phase, fs=SAMPLE_RATE, nperseg=1024)
    return x[: int(seconds * SAMPLE_RATE)].astype("float32")


def _detect(x: np.ndarray):
    return list(detect_events(_array_blocks(x), SAMPLE_RATE))


# -- workers ------------------------------------------------------------------------


def llb3_file(args: tuple[Path, pd.DataFrame, int]) -> tuple[list[dict], dict]:
    path, ann, seed = args
    rng = np.random.default_rng(seed)
    audio = load_mono(path)
    x = np.concatenate([room_tone(audio, PAD_S, rng), audio])
    events = _detect(x)
    rows = []
    song_ann = ann["end"] - ann["start"]
    detected = np.zeros(len(ann))
    for ev in events:
        s, e = ev.start - PAD_S, ev.end - PAD_S
        ov = (np.minimum(ann["end"], e) - np.maximum(ann["start"], s)).clip(lower=0).to_numpy()
        detected += ov
        rows.append({"wave": path.name, "source": "llb3", "variant": 0, "start": round(s, 3),
                     "end": round(e, 3), "label": label_event(s, e, ann), "song_s": float(ov.sum()),
                     "day": day_of(path.name),
                     **dict(zip(feature_names(), event_features(ev.audio, SAMPLE_RATE)))})
    cov = {"wave": path.name, "day": day_of(path.name), "ann_s": float(song_ann.sum()),
           "covered_s": float(np.minimum(detected, song_ann.to_numpy()).sum()), "n_events": len(events)}
    return rows, cov


def negative_file(args: tuple[Path, Path, int, int]) -> list[dict]:
    """A held-out non-canary sound mixed into llb3 room tone, 0..20 dB below the
    host file's peak. Every event is "other"."""
    neg_path, host_path, copy, seed = args
    rng = np.random.default_rng(seed)
    neg, host = load_mono(neg_path), load_mono(host_path)
    gain_db = rng.uniform(-20.0, 0.0)
    neg = neg / (np.abs(neg).max() + 1e-12) * np.abs(host).max() * 10 ** (gain_db / 20)
    tone = room_tone(host, len(neg) / SAMPLE_RATE + 2 * PAD_S + 0.1, rng)
    x = tone.copy()
    i = int(PAD_S * SAMPLE_RATE)
    x[i:i + len(neg)] += neg
    rows = []
    for ev in _detect(x):
        rows.append({"wave": f"{neg_path.name}#{copy}", "source": "negative_test", "variant": copy,
                     "start": round(ev.start, 3), "end": round(ev.end, 3), "label": "other",
                     "song_s": 0.0, "day": "neg", "kind": neg_path.name.split("_")[0],
                     "gain_db": round(gain_db, 1),
                     **dict(zip(feature_names(), event_features(ev.audio, SAMPLE_RATE)))})
    return rows


# -- evaluation ---------------------------------------------------------------------


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    out = {"n": len(y), "acc": float((y == p).mean())}
    for c in CLASSES:
        m = y == c
        out[f"rec_{c}"] = float((p[m] == c).mean()) if m.any() else np.nan
        pm = p == c
        out[f"prec_{c}"] = float((y[pm] == c).mean()) if pm.any() else np.nan
    return out


def evaluate(model, test: pd.DataFrame, cov: pd.DataFrame) -> dict:
    """Event-level metrics on llb3 test days and on test negatives, plus song-time
    recall (annotated syllable seconds inside events predicted song / all annotated
    seconds, so it includes detector misses) and the share of files with any song
    prediction."""
    p = model.predict(test[feature_names()].to_numpy())
    y = test["label"].to_numpy()
    is_bird = (test["source"] == "llb3").to_numpy()
    out = {"all": metrics(y, p), "bird": metrics(y[is_bird], p[is_bird])}
    neg = ~is_bird
    out["neg_other_rate"] = float((p[neg] == "other").mean())
    out["neg_pred"] = pd.Series(p[neg]).value_counts().to_dict()
    bird = test[is_bird].assign(pred=p[is_bird])
    out["song_time_recall"] = float(bird.loc[bird.pred == "song", "song_s"].sum() / cov["ann_s"].sum())
    files_song = set(bird.loc[bird.pred == "song", "wave"])
    out["files_with_song"] = len(files_song) / len(cov)
    out["confusion"] = pd.crosstab(pd.Series(y, name="true"), pd.Series(p, name="pred"))
    out["pred"] = p
    return out


def fit(lab: pd.DataFrame, user: pd.DataFrame | None = None, weight: float = USER_WEIGHT):
    df = lab if user is None or user.empty else pd.concat([lab, user], ignore_index=True)
    w = np.where(df["source"].to_numpy() == "user", weight, 1.0)
    return _new_model().fit(df[feature_names()].to_numpy(), df["label"].to_numpy(), sample_weight=w)


def as_user(rows: pd.DataFrame) -> pd.DataFrame:
    """Teach-mode rows: grouped by session (= day), weighted via source == "user"."""
    u = rows[META_COLUMNS + feature_names()].copy()
    u["source"] = "user"
    u["wave"] = "user:" + rows["day"]
    return u


def pct(v: float) -> str:
    return "  -  " if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:5.1f}"


# -- main ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--reuse", action="store_true", help="reuse /tmp/canary_teach event features")
    args = ap.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ev_path, cov_path = OUT_DIR / "events.csv", OUT_DIR / "coverage.csv"

    annot = pd.read_csv(ANNOT_CSV)
    print(f"llb3 annotations: {len(annot)} syllables, labels {sorted(annot['label'].unique())}")
    annot = annot.rename(columns={"onset_s": "start", "offset_s": "end"})
    annot["syll"] = annot["label"].astype(str)  # numeric syllable ids: all song (no calls / SIL / TRASH)
    files = sorted(annot["audio_file"].unique())
    days = sorted({day_of(f) for f in files})
    train_days, test_days = days[:TRAIN_DAYS], days[TRAIN_DAYS:]
    print(f"{len(files)} annotated files over {len(days)} days; Teach pool days {train_days[0]}..{train_days[-1]}, "
          f"test days {test_days[0]}..{test_days[-1]}")

    if args.reuse and ev_path.exists():
        ev, cov = pd.read_csv(ev_path), pd.read_csv(cov_path)
    else:
        rates = {sf.info(SONGS_DIR / f).samplerate for f in files}
        print(f"sample rates: {sorted(rates)} (resampled to {SAMPLE_RATE} if different)")
        groups = {f: g[["start", "end", "syll"]].reset_index(drop=True) for f, g in annot.groupby("audio_file")}
        jobs = [(SONGS_DIR / f, groups[f], i) for i, f in enumerate(files)]
        test_files = [f for f in files if day_of(f) in test_days]
        negs = sorted(NEG_TEST_DIR.glob("*.wav"))
        hosts = np.random.default_rng(123)
        neg_jobs = [(n, SONGS_DIR / test_files[hosts.integers(len(test_files))], c, 10_000 + 10 * i + c)
                    for i, n in enumerate(negs) for c in range(NEG_COPIES)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            res = list(pool.map(llb3_file, jobs, chunksize=4))
            neg_rows = [r for rows in pool.map(negative_file, neg_jobs, chunksize=2) for r in rows]
        ev = pd.DataFrame([r for rows, _ in res for r in rows] + neg_rows)
        cov = pd.DataFrame([c for _, c in res])
        ev.to_csv(ev_path, index=False)
        cov.to_csv(cov_path, index=False)
    t_feat = time.time() - t0
    print(f"Detection + features: {t_feat:.0f} s, {len(ev)} events")

    bird = ev[ev.source == "llb3"]
    print("\nllb3 events per day (label counts):")
    print(pd.crosstab(bird["day"], bird["label"], margins=True).to_string())
    tot = cov.groupby(cov.day.isin(test_days))[["ann_s", "covered_s"]].sum()
    print(f"Detector coverage of annotated syllable time: Teach-pool days "
          f"{tot.loc[False, 'covered_s'] / tot.loc[False, 'ann_s']:.1%}, test days "
          f"{tot.loc[True, 'covered_s'] / tot.loc[True, 'ann_s']:.1%}")
    negs = ev[ev.source == "negative_test"]
    print(f"Test negatives: {len(negs)} events from {negs.wave.nunique()} mixes "
          f"({negs.groupby('kind').size().to_dict()})")

    lab = pd.read_csv(TRAINING_SET_PATH)
    if list(lab.columns) != META_COLUMNS + feature_names():
        raise SystemExit("training_events.csv columns differ from current features; rebuild first.")
    leak = set(lab["wave"]) & {p.name for p in NEG_TEST_DIR.glob("*.wav")}
    if leak:
        raise SystemExit(f"test negatives in training set: {sorted(leak)[:5]}")

    test = ev[(ev.source == "negative_test") | ev.day.isin(test_days)].reset_index(drop=True)
    test_cov = cov[cov.day.isin(test_days)]
    pool_all = bird[bird.day.isin(train_days)].reset_index(drop=True)
    print(f"\nLab training set: {len(lab)} events {lab.label.value_counts().to_dict()}")
    print(f"Test set: {len(test)} events = llb3 test days {(test.source == 'llb3').sum()} "
          f"{test.loc[test.source == 'llb3', 'label'].value_counts().to_dict()} "
          f"+ negatives {(test.source != 'llb3').sum()} (other); {len(test_cov)} test files")

    # baseline
    t1 = time.time()
    base = fit(lab)
    b = evaluate(base, test, test_cov)
    print(f"\n=== Baseline (lab only, fit in {time.time() - t1:.0f} s) ===")
    print(f"llb3 test events: acc {pct(b['bird']['acc'])}  song recall {pct(b['bird']['rec_song'])}  "
          f"song precision {pct(b['bird']['prec_song'])}  other recall {pct(b['bird']['rec_other'])} "
          f"(n_other={int((test[test.source == 'llb3'].label == 'other').sum())})")
    print(f"all test events (incl. negatives): acc {pct(b['all']['acc'])}  song prec {pct(b['all']['prec_song'])}  "
          f"other recall {pct(b['all']['rec_other'])}")
    print(f"negatives called other: {pct(b['neg_other_rate'])}  {b['neg_pred']}")
    print(f"song-time recall {pct(b['song_time_recall'])}  files with >=1 song event {pct(b['files_with_song'])}")
    print("confusion (rows true, cols predicted), all test events:\n" + b["confusion"].to_string())
    bt = test[test.source == "llb3"].assign(pred=b["pred"][(test.source == "llb3").to_numpy()])
    bt["dur_bin"] = pd.cut(bt["end"] - bt["start"], [0, 0.2, 0.5, 1, 2, 5.1])
    print("baseline on llb3 song events by duration (n, predicted-class share):")
    print(pd.crosstab(bt.loc[bt.label == 'song', 'dur_bin'], bt.loc[bt.label == 'song', 'pred'],
                      normalize="index", margins=False).round(3).assign(
        n=bt[bt.label == 'song'].groupby('dur_bin', observed=False).size()).to_string())

    # Teach pool: what teach.record() would keep, with baseline confidence
    proba = base.predict_proba(pool_all[feature_names()].to_numpy())
    classes = list(base.classes_)
    pool_all["conf"] = proba.max(axis=1)
    pool_all["pred"] = np.array(classes)[proba.argmax(axis=1)]
    dropped = (pool_all.pred == "other") & (pool_all.conf >= DISCARD_OTHER_ABOVE)
    pool = pool_all[~dropped].reset_index(drop=True)
    print(f"\nTeach pool: {len(pool_all)} training-day events; Teach mode would discard {int(dropped.sum())} "
          f"confident-'other' ({pool_all.loc[dropped, 'label'].value_counts().to_dict()}); "
          f"pool {len(pool)} {pool.label.value_counts().to_dict()}; baseline agreement with labels in pool "
          f"{(pool.pred == pool.label).mean():.1%}")
    uncertain = pool.sort_values(["conf", "day", "wave", "start"]).reset_index(drop=True)

    results = []

    def run(strategy, k, seed, weight, rows):
        m = fit(lab, as_user(rows), weight)
        r = evaluate(m, test, test_cov)
        results.append({"strategy": strategy, "k": k if k is not None else len(pool), "seed": seed,
                        "weight": weight, "n_user_song": int((rows.label == "song").sum()),
                        "n_user_other": int((rows.label == "other").sum()),
                        "acc_bird": r["bird"]["acc"], "song_rec": r["bird"]["rec_song"],
                        "song_prec_all": r["all"]["prec_song"], "other_rec_bird": r["bird"]["rec_other"],
                        "neg_other": r["neg_other_rate"], "acc_all": r["all"]["acc"],
                        "song_time_rec": r["song_time_recall"], "files_song": r["files_with_song"],
                        "pred_call_bird": float((r["pred"][(test.source == "llb3").to_numpy()] == "call").mean())})

    t2 = time.time()
    for k in KS:
        if k is None:
            run("all", None, 0, USER_WEIGHT, pool)
            continue
        for s in SEEDS:
            run("random", k, s, USER_WEIGHT, pool.sample(n=k, random_state=s))
        run("uncertain", k, 0, USER_WEIGHT, uncertain.head(k))
    for w in (1.0, 20.0):
        for s in SEEDS:
            run("random", 50, s, w, pool.sample(n=50, random_state=s))
        run("uncertain", 50, 0, w, uncertain.head(50))
    res = pd.DataFrame(results)
    res.to_csv(OUT_DIR / "teach_curve.csv", index=False)
    print(f"\n=== Teach curve ({len(res)} fits in {time.time() - t2:.0f} s) ===")
    cols = ["acc_bird", "song_rec", "other_rec_bird", "neg_other", "song_prec_all", "acc_all",
            "song_time_rec", "files_song", "pred_call_bird"]
    g = res.groupby(["weight", "strategy", "k"])
    mean, lo, hi = g[cols].mean(), g[cols].min(), g[cols].max()
    users = g[["n_user_song", "n_user_other"]].mean()
    print("values in %: mean [min..max over seeds] (random = 3 seeds; uncertain/all = 1 run)")
    print(f"baseline (k=0): " + "  ".join(f"{c} {pct(v)}" for c, v in [
        ("acc_bird", b['bird']['acc']), ("song_rec", b['bird']['rec_song']),
        ("other_rec_bird", b['bird']['rec_other']), ("neg_other", b['neg_other_rate']),
        ("song_prec_all", b['all']['prec_song']), ("acc_all", b['all']['acc']),
        ("song_time_rec", b['song_time_recall']), ("files_song", b['files_with_song'])]))
    for key in mean.index:
        parts = []
        for c in cols:
            if lo.loc[key, c] == hi.loc[key, c]:
                parts.append(f"{c} {pct(mean.loc[key, c])}")
            else:
                parts.append(f"{c} {pct(mean.loc[key, c])} [{pct(lo.loc[key, c]).strip()}..{pct(hi.loc[key, c]).strip()}]")
        print(f"w={key[0]:g} {key[1]:9s} k={key[2]:5d} (song {users.loc[key, 'n_user_song']:.0f}, "
              f"other {users.loc[key, 'n_user_other']:.0f}): " + "  ".join(parts))
    print(f"\nTotal runtime {time.time() - t0:.0f} s; outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
