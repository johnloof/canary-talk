"""Out-of-distribution evaluation of the song / call / other classifier.

Grouped CV in classify.py only measures in-distribution accuracy (same lab,
same augmentation recipe). This script measures what happens on data the
model has never seen:

  a. held-out Zenodo recordings (~20%, chosen by a seeded shuffle of the
     sorted file names), original audio, labelled with classify.label_event;
  b. the same recordings degraded beyond the training augmentation range
     (gain -30 dB with SNR 0/5/10 dB for each noise kind, and synthetic
     reverb with RT60 0.3 / 0.5 s);
  c. data/negatives/test (held-out TTS voices = speech_*, macOS alert sounds
     = system_*, synthetic household tones from a separate seed = tonal_*), clean, noisy and reverberant: everything should be "other";
  d. confidence of wrong predictions.

The evaluation model is trained in memory on the cached training set
(data/models/training_events.csv) minus the held-out waves, with
classify._new_model(), so it matches production except for the held-out data.
Nothing under data/models is written. Per-event results go to /tmp/canary_ood/.

Usage:
    .venv/bin/python scripts/evaluate_ood.py [--holdout 0.2] [--seed 0] [--workers 15]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import fftconvolve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from canary_talk.capture import FRAME_S, detect_events  # noqa: E402
from canary_talk.classify import (  # noqa: E402
    CLASSES, META_COLUMNS, NEGATIVE_PAD_S, TRAINING_SET_PATH, TYPICAL_SONG_DBFS,
    _array_blocks, _events_for_file, _new_model, colored_noise, label_event,
)
from canary_talk.config import DATA_DIR, ZENODO_ANNOTATIONS, ZENODO_AUDIO  # noqa: E402
from canary_talk.dataset import NON_SONG_LABELS  # noqa: E402
from canary_talk.features import event_features, feature_names  # noqa: E402

OUT_DIR = Path("/tmp/canary_ood")
NEG_TEST_DIR = DATA_DIR / "negatives" / "test"
NOISE_KINDS = ("white", "pink", "brown", "hum")

# Condition = (name, gain_db, snr_db or None, noise kind or None, rt60_s or None).
# SNR is relative to TYPICAL_SONG_DBFS, exactly like classify.augment(), so the
# noise level is noise_dbfs = TYPICAL_SONG_DBFS + gain_db - snr_db.
# Training augmentation range: gain -25..0 dB, SNR 5..35 dB.
CANARY_CONDITIONS = [("original", 0.0, None, None, None),
                     ("gain-30 (no added noise)", -30.0, None, None, None)]
CANARY_CONDITIONS += [(f"gain-30 snr{snr:g} {kind}", -30.0, float(snr), kind, None)
                      for snr in (10, 5, 0) for kind in NOISE_KINDS]
CANARY_CONDITIONS += [("gain0 snr0 pink", 0.0, 0.0, "pink", None),
                      ("reverb rt60=0.3", 0.0, None, None, 0.3),
                      ("reverb rt60=0.5", 0.0, None, None, 0.5),
                      ("reverb0.5 gain-30 snr10 pink", -30.0, 10.0, "pink", 0.5)]

NEGATIVE_CONDITIONS = [("clean", 0.0, None, None, None)]
NEGATIVE_CONDITIONS += [(f"snr{snr:g} {kind}", 0.0, float(snr), kind, None)
                        for snr in (10, 0) for kind in NOISE_KINDS]
NEGATIVE_CONDITIONS += [("gain-30 snr10 pink", -30.0, 10.0, "pink", None),
                        ("reverb rt60=0.5", 0.0, None, None, 0.5)]


# -- degradation --------------------------------------------------------------------


def reverb_ir(sr: int, rt60: float, rng: np.random.Generator) -> np.ndarray:
    """Synthetic room impulse response: Gaussian noise with an exponential decay
    reaching -60 dB at rt60, plus a unit direct path; unit energy."""
    n = int(1.2 * rt60 * sr)
    t = np.arange(n) / sr
    h = rng.normal(size=n) * np.exp(-6.908 * t / rt60)  # ln(1000) = 6.908 -> -60 dB amplitude
    h[0] = np.abs(h).max() * 3.0  # direct sound a little stronger than the early reflections
    return (h / np.sqrt(np.sum(h ** 2))).astype("float32")


def degrade(audio: np.ndarray, sr: int, cond: tuple, rng: np.random.Generator) -> np.ndarray:
    _, gain_db, snr_db, kind, rt60 = cond
    x = audio
    if rt60 is not None:
        wet = fftconvolve(x, reverb_ir(sr, rt60, rng))[: len(x)]
        # keep the same peak level as the dry signal, so only the reverb changes
        x = wet * (np.abs(x).max() / (np.abs(wet).max() + 1e-12))
    x = x * 10 ** (gain_db / 20)
    if snr_db is not None:
        noise_dbfs = TYPICAL_SONG_DBFS + gain_db - snr_db
        x = x + colored_noise(len(x), sr, kind, rng) * 10 ** (noise_dbfs / 20)
    peak = np.abs(x).max()
    return (x / peak * 0.99 if peak > 0.99 else x).astype("float32")


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha1("|".join(map(str, parts)).encode()).digest()[:8], "little")


# -- workers ------------------------------------------------------------------------


def _ann_kind(ann: pd.DataFrame) -> np.ndarray:
    return np.where(ann["syll"] == "call", "call",
                    np.where(ann["syll"] == "TRASH", "other",
                             np.where(ann["syll"].isin(NON_SONG_LABELS), "sil", "song")))


def eval_file(args: tuple[Path, Path | None, list[tuple]]) -> tuple[list[dict], list[dict]]:
    """Detect + featurize one file under several conditions.

    csv=None marks a negative: padded with 1 s of silence + a -80 dBFS floor,
    exactly like classify._events_for_file, and every event is "other".
    Returns (event rows, per-condition detection-coverage rows).
    """
    path, csv, conditions = args
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    ann = pd.read_csv(csv, index_col=0) if csv is not None else None
    offset = 0.0
    if ann is None:
        rng = np.random.default_rng(_seed(path.name, "floor"))
        pad = np.zeros(int(NEGATIVE_PAD_S * sr), dtype="float32")
        audio = np.concatenate([pad, audio, pad])
        audio += colored_noise(len(audio), sr, "white", rng) * 10 ** (-80 / 20)
        offset = NEGATIVE_PAD_S

    rows, coverage = [], []
    for cond in conditions:
        rng = np.random.default_rng(_seed(path.name, cond[0]))
        x = audio if cond[0] in ("original", "clean") else degrade(audio, sr, cond, rng)
        events = list(detect_events(_array_blocks(x), sr))
        for ev in events:
            label = "other" if ann is None else label_event(ev.start - offset, ev.end - offset, ann)
            rows.append({"wave": path.name, "source": "zenodo" if ann is not None else "negative",
                         "condition": cond[0], "start": round(ev.start, 3), "end": round(ev.end, 3),
                         "label": label, **dict(zip(feature_names(), event_features(ev.audio, sr)))})
        if ann is not None:
            # Detection coverage: fraction of annotated song / call time inside a detected event.
            n = int(np.ceil(len(x) / sr / FRAME_S)) + 1
            detected = np.zeros(n, bool)
            for ev in events:
                detected[int((ev.start - offset) / FRAME_S):int(np.ceil((ev.end - offset) / FRAME_S))] = True
            kinds = _ann_kind(ann)
            for kind in ("song", "call"):
                tot = cov = 0
                for s, e in ann.loc[kinds == kind, ["start", "end"]].to_numpy():
                    a, b = int(s / FRAME_S), int(np.ceil(e / FRAME_S))
                    tot += b - a
                    cov += detected[a:b].sum()
                coverage.append({"wave": path.name, "condition": cond[0], "kind": kind,
                                 "frames": tot, "covered": int(cov)})
    return rows, coverage


# -- helpers ------------------------------------------------------------------------


def zenodo_pairs() -> list[tuple[Path, Path]]:
    """All (wav, csv) pairs, in the same order (= same seeds) as build_training_set."""
    return [(w, ZENODO_ANNOTATIONS / f"{w.stem}.csv") for w in sorted(ZENODO_AUDIO.glob("*.wav"))
            if (ZENODO_ANNOTATIONS / f"{w.stem}.csv").exists()]


def check_against_cache(rows: pd.DataFrame, cached: pd.DataFrame, what: str) -> None:
    """Assert recomputed event rows equal the cached ones (same events, same features)."""
    keys = ["wave", "variant", "start", "end"]
    a = rows.sort_values(keys).reset_index(drop=True)
    b = cached.sort_values(keys).reset_index(drop=True)
    ok = (len(a) == len(b) and (a[keys + ["label"]].to_numpy() == b[keys + ["label"]].to_numpy()).all()
          and np.allclose(a[feature_names()].to_numpy(float), b[feature_names()].to_numpy(float),
                          rtol=1e-4, atol=1e-4))
    if not ok:
        raise SystemExit(f"Cache check FAILED ({what}): recomputed {len(a)} events vs {len(b)} cached. "
                         "The cached training set does not match the current code; aborting.")
    print(f"  cache check OK ({what}): {len(a)} events identical")


def class_table(y: np.ndarray, p: np.ndarray, conf: np.ndarray) -> dict:
    out = {"n": len(y), "acc": float((y == p).mean()) if len(y) else np.nan}
    for c in CLASSES:
        m = y == c
        out[f"rec_{c}"] = float((p[m] == c).mean()) if m.any() else np.nan
        out[f"n_{c}"] = int(m.sum())
    wrong = y != p
    out["n_wrong"] = int(wrong.sum())
    out["wrong_conf_med"] = float(np.median(conf[wrong])) if wrong.any() else np.nan
    out["wrong_conf>0.9"] = float((conf[wrong] > 0.9).mean()) if wrong.any() else np.nan
    return out


def fmt(v, pct=True) -> str:
    if isinstance(v, float) and np.isnan(v):
        return "  -  "
    return f"{100 * v:5.1f}" if pct else f"{v}"


# -- main ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--verify-train-files", type=int, default=4,
                    help="recompute this many training files (incl. augmented copies) to check the cache")
    args = ap.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. held-out split -----------------------------------------------------------
    pairs = zenodo_pairs()
    names = [w.name for w, _ in pairs]
    held = set(random.Random(args.seed).sample(names, round(args.holdout * len(names))))
    print(f"Held out {len(held)} of {len(names)} Zenodo recordings (seed {args.seed}).")

    # 2. evaluation model from the cached training set ---------------------------
    cached = pd.read_csv(TRAINING_SET_PATH)
    if list(cached.columns) != META_COLUMNS + feature_names():
        raise SystemExit("Cached training set has different columns from the current features; "
                         "rebuild with `canary-talk train --rebuild` first.")
    if set(cached.loc[cached.source == "zenodo", "wave"]) != set(names):
        raise SystemExit("Cached training set waves differ from the audio directory.")
    neg_test = sorted(NEG_TEST_DIR.glob("*.wav"))
    leak = set(cached["wave"]) & {p.name for p in neg_test}
    if leak:
        raise SystemExit(f"Test negatives found in training set: {sorted(leak)[:5]}")
    train_df = cached[~cached["wave"].isin(held)]
    print(f"Training eval model on {len(train_df)} cached events "
          f"({train_df.wave.nunique()} files incl. negatives, all variants).")

    # 3. jobs: held-out files x conditions, test negatives x conditions, and a few
    #    training files through _events_for_file to verify the cache
    jobs = [(w, c, CANARY_CONDITIONS) for w, c in pairs if w.name in held]
    jobs += [(p, None, NEGATIVE_CONDITIONS) for p in neg_test]
    train_idx = [i for i, n in enumerate(names) if n not in held]
    verify = [(pairs[i][0], pairs[i][1], i)  # seed = job index, as in build_training_set
              for i in random.Random(args.seed + 1).sample(train_idx, args.verify_train_files)]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        vfut = [pool.submit(_events_for_file, v) for v in verify]
        model = _new_model().fit(train_df[feature_names()].to_numpy(), train_df["label"].to_numpy())
        results = list(pool.map(eval_file, jobs, chunksize=1))
        vrows = [r for f in vfut for r in f.result()]
    print(f"Detection + features done in {time.time() - t0:.0f} s.")

    ev = pd.DataFrame([r for rows, _ in results for r in rows])
    cov = pd.DataFrame([r for _, c in results for r in c])

    # cache equivalence checks
    if verify:
        vdf = pd.DataFrame(vrows, columns=META_COLUMNS + feature_names())
        check_against_cache(vdf, cached[cached.wave.isin(vdf.wave.unique())],
                            f"{len(verify)} training files, all 3 variants, via _events_for_file")
    orig = ev[ev.condition == "original"].assign(variant=0)
    check_against_cache(orig[META_COLUMNS + feature_names()],
                        cached[cached.wave.isin(held) & (cached.variant == 0)],
                        f"{len(held)} held-out files, original audio, via this script's pipeline")

    proba = model.predict_proba(ev[feature_names()].to_numpy())
    classes = np.array([str(c) for c in model.classes_])
    ev["pred"] = classes[proba.argmax(axis=1)]
    ev["conf"] = proba.max(axis=1)
    for i, c in enumerate(classes):
        ev[f"p_{c}"] = proba[:, i]
    ev["group"] = np.where(ev.source == "zenodo", "canary",
                           np.where(ev.wave.str.startswith("speech_"), "speech",
                                    np.where(ev.wave.str.startswith("tonal_"), "tonal", "system")))
    ev.drop(columns=[c for c in feature_names() if c not in ("duration", "repetition_rate", "onset_rate")]
            ).to_csv(OUT_DIR / "events.csv", index=False)

    # -- report ----------------------------------------------------------------
    pd.set_option("display.width", 200)
    can = ev[ev.group == "canary"]
    print("\n=== (a, b) Held-out canary recordings ===")
    print("Accuracy / per-class recall (%), events detected, detection coverage of annotated time (%),")
    print("and the confidence of wrong predictions. Training range: gain -25..0 dB, SNR 5..35 dB, no reverb.")
    hdr = (f"{'condition':30s} {'n':>5s} {'acc':>5s} {'rSong':>5s} {'rCall':>5s} {'rOth':>5s} "
           f"{'nS/nC/nO':>12s} {'covS':>5s} {'covC':>5s} {'nWrg':>5s} {'cfMed':>5s} {'cf>.9':>5s}")
    print(hdr)
    for cond in CANARY_CONDITIONS:
        d = can[can.condition == cond[0]]
        t = class_table(d.label.to_numpy(), d.pred.to_numpy(), d.conf.to_numpy())
        cv = cov[cov.condition == cond[0]].groupby("kind")[["frames", "covered"]].sum()
        cs, cc = (cv.loc[k, "covered"] / cv.loc[k, "frames"] for k in ("song", "call"))
        print(f"{cond[0]:30s} {t['n']:5d} {fmt(t['acc'])} {fmt(t['rec_song'])} {fmt(t['rec_call'])} "
              f"{fmt(t['rec_other'])} {t['n_song']:>4d}/{t['n_call']:>3d}/{t['n_other']:>3d} "
              f"{fmt(cs)} {fmt(cc)} {t['n_wrong']:5d} {t['wrong_conf_med']:5.2f} {fmt(t['wrong_conf>0.9'])}")

    print("\nConfusion (rows = true label, cols = predicted), selected conditions:")
    for name in ["original", "gain-30 snr10 pink", "gain-30 snr0 white", "gain-30 snr0 hum",
                 "reverb rt60=0.5"]:
        d = can[can.condition == name]
        print(f"  {name}:")
        print(pd.crosstab(d.label, d.pred).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
              .to_string().replace("\n", "\n    ").join(["    ", ""]))

    neg = ev[ev.group != "canary"]
    print("\n=== (c) Test negatives (should all be 'other') ===")
    print("Fraction of detected events predicted song / call / other (%), events, files with >=1 non-other event.")
    print(f"{'group':7s} {'condition':22s} {'n':>4s} {'song':>5s} {'call':>5s} {'other':>5s} {'files':>7s} "
          f"{'cfMed(wrong)':>12s}")
    nfiles = {g: sum(p.name.startswith(f"{g}_") for p in neg_test) for g in ("speech", "system", "tonal")}
    for g in ("speech", "system", "tonal"):
        for cond in NEGATIVE_CONDITIONS:
            d = neg[(neg.group == g) & (neg.condition == cond[0])]
            fr = d.pred.value_counts(normalize=True).reindex(list(CLASSES), fill_value=0.0)
            bad = d[d.pred != "other"]
            med = f"{bad.conf.median():.2f}" if len(bad) else "-"
            print(f"{g:7s} {cond[0]:22s} {len(d):4d} {fmt(fr['song'])} {fmt(fr['call'])} {fmt(fr['other'])} "
                  f"{bad.wave.nunique():>3d}/{nfiles[g]:<3d} {med:>12s}")

    print("\nSystem sounds: events predicted song/call (all conditions), per file:")
    sysd = neg[(neg.group == "system")]
    agg = sysd.groupby("wave").agg(
        events=("pred", "size"), song=("pred", lambda s: int((s == "song").sum())),
        call=("pred", lambda s: int((s == "call").sum())),
        dur_med=("duration", "median"), rep_rate_med=("repetition_rate", "median"),
        p_song_max=("p_song", "max"), p_call_max=("p_call", "max"))
    clean = sysd[sysd.condition == "clean"]
    agg["clean_preds"] = clean.groupby("wave").apply(
        lambda d: ",".join(f"{p}({c:.2f})" for p, c in zip(d.pred, d.conf)), include_groups=False)
    print(agg.round(2).to_string())

    print("\nSpeech: non-other predictions by voice (all conditions, top 12):")
    sp = neg[(neg.group == "speech")]
    sv = sp.groupby("wave").agg(events=("pred", "size"), song=("pred", lambda s: int((s == "song").sum())),
                                call=("pred", lambda s: int((s == "call").sum())))
    print(sv[(sv.song + sv.call) > 0].sort_values("song", ascending=False).head(12).to_string())
    print("Speech non-other by condition (song/call counts):")
    print(sp[sp.pred != "other"].groupby(["condition", "pred"]).size().unstack(fill_value=0).to_string())

    print("\n=== (d) Calibration: max-probability of predictions ===")
    bins = [0.0, 0.5, 0.7, 0.9, 0.99, 1.0001]
    lab = ["<.5", ".5-.7", ".7-.9", ".9-.99", ">=.99"]
    for name, d in [("canary original", can[can.condition == "original"]),
                    ("canary degraded (all b)", can[can.condition != "original"]),
                    ("negatives clean", neg[neg.condition == "clean"]),
                    ("negatives degraded", neg[neg.condition != "clean"])]:
        wrong = d.pred != d.label
        h_w = pd.cut(d.conf[wrong], bins, labels=lab, right=False).value_counts().reindex(lab)
        h_a = pd.cut(d.conf, bins, labels=lab, right=False)
        acc_by_bin = (d.pred == d.label).groupby(h_a, observed=False).mean().reindex(lab)
        n_by_bin = h_a.value_counts().reindex(lab)
        print(f"  {name}: {int(wrong.sum())} wrong of {len(d)}")
        print(f"    wrong-pred confidence histogram: " + "  ".join(f"{k}:{v}" for k, v in h_w.items()))
        print(f"    accuracy by confidence bin:      " + "  ".join(
            f"{k}:{fmt(a).strip()}%(n={n})" for k, a, n in zip(lab, acc_by_bin, n_by_bin)))

    print(f"\nPer-event results: {OUT_DIR / 'events.csv'}")
    print(f"Total runtime: {time.time() - t0:.0f} s ({args.workers} workers)")


if __name__ == "__main__":
    main()
