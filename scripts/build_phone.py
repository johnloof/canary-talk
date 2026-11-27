"""Build the assets and test vectors for the iPhone web app (phone/), see docs/phone_app.md.

    python scripts/build_phone.py            # train phone model, export everything
    python scripts/build_phone.py --no-train # reuse data/models/phone_model.joblib

Writes:
    phone/assets/params.json, model.json, phrases.json, clips.json, clips/*.m4a, ATTRIBUTION.txt
    phone_tests/vectors.json   (Python reference outputs for the JavaScript port)
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from canary_talk import calltype, capture, courtship, interpret  # noqa: E402
from canary_talk.classify import META_COLUMNS, MODELS_DIR, _new_model  # noqa: E402
from canary_talk.config import CLIPS_DIR, ZENODO_AUDIO  # noqa: E402
from canary_talk.portable import (PHONE_FEATURE_VERSION, PHONE_HOP, PHONE_NFFT, PHONE_NMELS,  # noqa: E402
                                  mel_matrix, phone_feature_names, phone_features)

PHONE_DIR = ROOT / "phone"
ASSETS = PHONE_DIR / "assets"
TESTS_DIR = ROOT / "phone_tests"
TRAIN_SET = MODELS_DIR / "phone_training_events.csv"
MODEL_PATH = MODELS_DIR / "phone_model.joblib"
RATES = (44100, 48000)
SR = 44100


# -- model ------------------------------------------------------------------------------


def train_model() -> object:
    import joblib
    from sklearn.metrics import classification_report
    from sklearn.model_selection import GroupKFold

    df = pd.read_csv(TRAIN_SET)
    names = phone_feature_names()
    assert list(df.columns) == META_COLUMNS + names, "phone training set is stale; rebuild it"
    X, y, g = df[names].to_numpy(), df["label"].to_numpy(), df["wave"].to_numpy()
    pred = np.empty_like(y)
    for tr, te in GroupKFold(5).split(X, y, g):
        pred[te] = _new_model().fit(X[tr], y[tr]).predict(X[te])
    print("Phone model, grouped CV (held-out recordings):")
    print(classification_report(y, pred, digits=3))
    model = _new_model().fit(X, y)
    joblib.dump({"model": model, "feature_version": PHONE_FEATURE_VERSION, "feature_names": names}, MODEL_PATH)
    return model


def export_model(model) -> dict:
    trees = []
    for it in model._predictors:
        triple = []
        for pred in it:
            n = pred.nodes
            triple.append({"f": n["feature_idx"].astype(int).tolist(),
                           "t": [float(v) for v in n["num_threshold"]],
                           "l": n["left"].astype(int).tolist(), "r": n["right"].astype(int).tolist(),
                           "leaf": n["is_leaf"].astype(int).tolist(), "v": [float(v) for v in n["value"]]})
        trees.append(triple)
    return {"classes": [str(c) for c in model.classes_],
            "baseline": [float(v) for v in np.asarray(model._baseline_prediction).ravel()],
            "n_features": len(phone_feature_names()), "feature_names": phone_feature_names(),
            "feature_version": PHONE_FEATURE_VERSION, "trees": trees}


def js_predict(mj: dict, x: np.ndarray) -> np.ndarray:
    """Re-implementation of the JS predictor, to check the export against sklearn."""
    raw = np.array(mj["baseline"], dtype=float)
    for triple in mj["trees"]:
        for k, t in enumerate(triple):
            i = 0
            while not t["leaf"][i]:
                i = t["l"][i] if x[t["f"][i]] <= t["t"][i] else t["r"][i]
            raw[k] += t["v"][i]
    e = np.exp(raw - raw.max())
    return e / e.sum()


# -- params -----------------------------------------------------------------------------


def rate_params(sr: int) -> dict:
    from scipy.signal import butter, sosfilt_zi

    hop = int(round(capture.FRAME_S * sr))
    freqs = np.fft.rfftfreq(capture.N_FFT, 1 / sr)
    high = min(capture.BAND_HIGH_HZ, 0.45 * sr)
    edges = np.linspace(capture.BAND_LOW_HZ, high, capture.N_BANDS + 1)
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = np.nonzero((freqs >= lo) & (freqs < hi))[0]
        bands.append([int(idx[0]), int(idx[-1]) + 1])
    sos = butter(4, [capture.BAND_LOW_HZ, high], btype="bandpass", fs=sr, output="sos")
    ntaps = 2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    return {"hop": hop, "detector_bands": bands, "mel": mel_matrix(sr).tolist(),
            "bandpass": {"sos": sos.tolist(), "zi": sosfilt_zi(sos).tolist(), "padlen": int(3 * ntaps)}}


def export_params() -> dict:
    from canary_talk import conversation, synthesize

    return {
        "version": 1,
        "rates": {str(sr): rate_params(sr) for sr in RATES},
        "detector": {"frame_s": capture.FRAME_S, "warmup_s": capture.WARMUP_S, "on_margin_db": capture.ON_MARGIN_DB,
                     "off_margin_db": capture.OFF_MARGIN_DB, "n_fft": capture.N_FFT,
                     "smooth_frames": capture.SMOOTH_FRAMES, "floor_tau_s": capture.FLOOR_TAU_S,
                     "floor_relearn_percentile": capture.FLOOR_RELEARN_PERCENTILE,
                     "merge_gap_s": capture.MERGE_GAP_S, "min_event_s": capture.MIN_EVENT_S,
                     "max_event_s": capture.MAX_EVENT_S, "pad_s": capture.PAD_S},
        "features": {"n_fft": PHONE_NFFT, "hop": PHONE_HOP, "n_mels": PHONE_NMELS, "eps": 1e-10,
                     "band_low_hz": capture.BAND_LOW_HZ, "band_high_hz": capture.BAND_HIGH_HZ},
        "repetition": {"env_hop": 64, "fmin": 2.0, "fmax": 50.0},
        "calltype": {"drop_db": calltype.DROP_DB, "smooth_ms": calltype.SMOOTH_MS,
                     "min_note_ms": calltype.MIN_NOTE_MS, "bridge_ms": calltype.BRIDGE_MS,
                     "repeated_min_notes": calltype.REPEATED_MIN_NOTES,
                     "repeated_max_notes": calltype.REPEATED_MAX_NOTES,
                     "repeated_max_note_ms": calltype.REPEATED_MAX_NOTE_MS,
                     "repeated_gap_ms": list(calltype.REPEATED_GAP_MS), "single_note_ms": list(calltype.SINGLE_NOTE_MS)},
        "courtship": {"min_rate": courtship.MIN_RATE, "drop_db": courtship.DROP_DB,
                      "min_bandwidth_hz": courtship.MIN_BANDWIDTH_HZ, "max_fmin_hz": courtship.MAX_FMIN_HZ,
                      "min_duration_s": courtship.MIN_DURATION_S, "hold_percentile": courtship.HOLD_PERCENTILE,
                      "noise_margin_db": courtship.NOISE_MARGIN_DB, "min_depth_db": courtship.MIN_DEPTH_DB,
                      "min_consistency": courtship.MIN_CONSISTENCY, "window_s": courtship.WINDOW_S,
                      "hop_s": courtship.HOP_S, "nfft": courtship._NFFT, "stft_hop": courtship._STFT_HOP,
                      "fmin_hz": courtship._FMIN, "fmax_hz": courtship._FMAX, "phase_bins": 24},
        "interpret": {"min_confidence": interpret.MIN_CONFIDENCE, "answer_window_s": interpret.ANSWER_WINDOW_S,
                      "song_reply_window_s": interpret.SONG_REPLY_WINDOW_S,
                      "lonely_window_s": interpret.LONELY_WINDOW_S, "lonely_min_calls": interpret.LONELY_MIN_CALLS,
                      "call_notes": interpret.CALL_NOTES, "single_call_phrases": list(interpret.SINGLE_CALL_PHRASES)},
        "conversation": {"open_after_s": conversation.OPEN_AFTER_S, "min_gap_s": 60.0 / synthesize.MAX_PLAYS_PER_MINUTE,
                         "defaults": conversation.ConversationSettings().to_dict()},
        "playback": {"max_plays_per_minute": synthesize.MAX_PLAYS_PER_MINUTE, "max_volume": synthesize.MAX_VOLUME,
                     "default_volume": synthesize.DEFAULT_VOLUME, "echo_tail_s": 0.7},
    }


# -- clips ------------------------------------------------------------------------------


def export_clips(per_song_label: int = 5, n_calls: int = 24, n_a: int = 16) -> dict:
    from canary_talk.courtship import load_courtship_index
    from canary_talk.soundbank import load_index
    from canary_talk.synthesize import (A_PHRASE_TARGET_S, COURTSHIP_INTRO_S, HIGHPASS_HZ, LEAD_SILENCE_S,
                                        LONELY_GAP_S, OUTPUT_PEAK_DBFS, ROOM_TONE_DBFS, TARGET_RMS_DBFS,
                                        SongModel, Synthesizer, select_clean)

    full = load_index()
    clean = select_clean(full)
    rng = np.random.default_rng(0)
    out_dir = ASSETS / "clips"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)

    picks = []
    for label, g in clean[clean["vocalization"] == "song"].groupby("label"):
        g = g[(g["duration"] >= 0.3) & (g["duration"] <= 2.0)].nlargest(40, "snr_db")
        for r in g.sample(min(per_song_label, len(g)), random_state=0).itertuples():
            picks.append((r, "song"))
    calls = clean[(clean["label"] == "call") & clean["duration"].between(0.2, 0.45)].nlargest(80, "snr_db")
    for r in calls.sample(min(n_calls, len(calls)), random_state=0).itertuples():
        picks.append((r, "call"))
    scored = load_courtship_index()
    if scored is not None:
        a = clean[clean["clip_path"].isin(scored.loc[scored["a_phrase"].astype(bool), "clip_path"])]
        for r in a.nlargest(60, "snr_db").sample(min(n_a, len(a)), random_state=0).itertuples():
            picks.append((r, "a_phrase"))

    synth = Synthesizer(index=full, clips_dir=CLIPS_DIR)
    clips, counters = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for r, kind in picks:
            audio = synth._load_clip(r)  # loudness-normalised to TARGET_RMS_DBFS
            peak = np.abs(audio).max()
            if peak > 0.99:
                audio = audio * (0.99 / peak)
            n = counters.get((kind, r.label), 0)
            counters[(kind, r.label)] = n + 1
            cid = f"{kind}_{r.label}_{n:02d}"
            wav = Path(tmp) / f"{cid}.wav"
            sf.write(wav, audio, SR, subtype="PCM_16")
            subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", "64000", str(wav),
                            str(out_dir / f"{cid}.m4a")], check=True, capture_output=True)
            clips.append({"id": cid, "file": f"clips/{cid}.m4a", "label": str(r.label), "kind": kind,
                          "duration": round(len(audio) / SR, 3)})
    model = SongModel.from_index(full)
    return {"sample_rate": SR, "target_rms_dbfs": TARGET_RMS_DBFS, "room_tone_dbfs": ROOM_TONE_DBFS,
            "highpass_hz": HIGHPASS_HZ, "output_peak_dbfs": OUTPUT_PEAK_DBFS, "lead_silence_s": LEAD_SILENCE_S,
            "clips": clips,
            "song_model": {"starts": {k: int(v) for k, v in model.starts.items()},
                           "transitions": {k: {kk: int(vv) for kk, vv in v.items()} for k, v in model.transitions.items()},
                           "gaps": [round(float(x), 4) for x in rng.choice(model.gaps, 200)]},
            "call_gaps": [round(float(x), 3) for x in rng.choice(synth._call_gaps, 100)],
            "a_phrase_target_s": A_PHRASE_TARGET_S, "courtship_intro_s": COURTSHIP_INTRO_S,
            "lonely_gap_s": list(LONELY_GAP_S)}


ATTRIBUTION = """Canary recordings: "Labeled songs of domestic canary M1-2016-spring (Serinus canaria)",
J. Giraudon, N. Trouvain, A. Cazala, C. Del Negro, X. Hinaut (2021), Zenodo, doi:10.5281/zenodo.4736597.
License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Clips were cut, loudness-normalised
and compressed for this app.
"""


# -- test vectors -----------------------------------------------------------------------


def b64(x: np.ndarray) -> str:
    return base64.b64encode(np.asarray(x, dtype="<f4").tobytes()).decode()


def test_vectors(model, mj: dict) -> dict:
    from scipy.signal import sosfiltfilt

    from canary_talk.features import repetition_rate

    rng = np.random.default_rng(42)
    ix = pd.read_csv(CLIPS_DIR / "index.csv")
    scored = courtship.load_courtship_index()

    def clip(label=None, a_phrase=False):
        if a_phrase:
            path = scored.loc[scored["a_phrase"].astype(bool), "clip_path"].iloc[3]
        else:
            path = ix[(ix["label"] == label) & (ix["snr_db"] > 30)]["clip_path"].iloc[2]
        a, _ = sf.read(CLIPS_DIR / path, dtype="float32")
        return a, path

    t = np.arange(SR) / SR
    pulses = np.zeros(SR, np.float32)
    for k in range(20):
        s = int(k * SR / 20)
        n = int(0.02 * SR)
        pulses[s:s + n] += (0.1 * np.sin(2 * np.pi * 4000 * t[:n]) * np.hanning(n)).astype(np.float32)
    snippets = {"pulses_20hz": pulses, "noise": (rng.normal(0, 0.01, SR // 2)).astype(np.float32),
                "tiny": rng.normal(0, 0.01, 300).astype(np.float32)}
    for name, (label, a_phr) in {"song_A": ("A", False), "song_J1": ("J1", False), "song_Z": ("Z", False),
                                 "call": ("call", False), "a_phrase": (None, True)}.items():
        snippets[name] = clip(label, a_phr)[0]

    out = {"sample_rate": SR, "items": []}
    p44 = rate_params(SR)
    sos = np.array(p44["bandpass"]["sos"])
    for name, x in snippets.items():
        f = phone_features(x, SR)
        item = {"name": name, "audio": b64(x), "n": len(x),
                "features": f.tolist(), "repetition_rate": float(repetition_rate(x, SR)),
                "proba_sklearn": model.predict_proba(f[None, :])[0].tolist(),
                "proba_export": js_predict(mj, f).tolist(),
                "call_shape": vars(calltype.call_shape(x, SR)),
                "a_phrases": [vars(a) | {"duration": a.duration} for a in courtship.find_a_phrases(x, SR)]}
        if len(x) > 27:
            y = sosfiltfilt(sos, x.astype(np.float64))
            item["filtfilt_head"] = y[:50].tolist()
            item["filtfilt_tail"] = y[-50:].tolist()
            item["filtfilt_mean_abs"] = float(np.abs(y).mean())
        st = courtship.phrase_stats(x[: int(courtship.WINDOW_S * SR)], SR) if len(x) >= 64 else None
        if st:
            item["phrase_stats_first_window"] = vars(st)
        out["items"].append(item)
        assert np.allclose(item["proba_sklearn"], item["proba_export"], atol=1e-9), name

    # Detector on 12 s of a real recording.
    wav = ZENODO_AUDIO / "390_marron1_June_14_2016_34518590.wav"
    a, _ = sf.read(wav, dtype="float32")
    a = a[: 12 * SR]
    det = capture.EventDetector(SR)
    evs = []
    for i in range(0, len(a), 4096):
        evs += det.process(a[i:i + 4096])
    evs += det.flush()
    out["detector"] = {"audio": b64(a), "n": len(a), "block": 4096,
                       "events": [{"start": e.start, "end": e.end, "n_samples": len(e.audio),
                                   "peak_db_above_floor": e.peak_db_above_floor} for e in evs]}
    # Detector: louder room (floor re-learning).
    n = 20 * SR
    x = rng.normal(0, 0.0003, n).astype(np.float32)
    x[5 * SR:] *= 10
    tt = np.arange(int(0.3 * SR)) / SR
    call = (0.05 * np.sin(2 * np.pi * (3000 + 3000 * tt) * tt) * np.hanning(len(tt))).astype(np.float32)
    for c in (2.0, 12.0, 16.0):
        x[int(c * SR):int(c * SR) + len(call)] += call
    det = capture.EventDetector(SR)
    evs = []
    for i in range(0, len(x), 4096):
        evs += det.process(x[i:i + 4096])
    evs += det.flush()
    out["detector_louder_room"] = {"audio": b64(x), "n": len(x), "block": 4096,
                                   "events": [{"start": e.start, "end": e.end, "n_samples": len(e.audio)} for e in evs]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-train", action="store_true")
    args = ap.parse_args()
    import joblib

    ASSETS.mkdir(parents=True, exist_ok=True)
    TESTS_DIR.mkdir(exist_ok=True)
    model = joblib.load(MODEL_PATH)["model"] if args.no_train else train_model()
    mj = export_model(model)
    (ASSETS / "model.json").write_text(json.dumps(mj, separators=(",", ":")))
    (ASSETS / "params.json").write_text(json.dumps(export_params(), separators=(",", ":")))
    shutil.copy(ROOT / "canary_talk" / "phrases.json", ASSETS / "phrases.json")
    (ASSETS / "clips.json").write_text(json.dumps(export_clips(), indent=1))
    (ASSETS / "ATTRIBUTION.txt").write_text(ATTRIBUTION)
    (TESTS_DIR / "vectors.json").write_text(json.dumps(test_vectors(model, mj)))
    for p in sorted(ASSETS.rglob("*")):
        if p.is_file() and p.parent.name != "clips":
            print(f"{p.relative_to(ROOT)}: {p.stat().st_size / 1e3:.0f} kB")
    clips = list((ASSETS / "clips").glob("*.m4a"))
    print(f"phone/assets/clips: {len(clips)} files, {sum(p.stat().st_size for p in clips) / 1e6:.2f} MB")
    print(f"phone_tests/vectors.json: {(TESTS_DIR / 'vectors.json').stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
