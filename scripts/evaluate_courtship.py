"""Evaluate the courtship A-phrase detector on all Zenodo recordings (~30 s).

Runs the live event detector + courtship.find_a_phrases over every recording and
compares against the annotated class-"A" phrases. Class A is the annotators' label,
not a confirmed A-phrase label, but it matches the published A-syllable acoustics
(Suthers et al. 2012), so it is the best available reference.

Usage:
    python scripts/evaluate_courtship.py
"""
import os
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from canary_talk.capture import detect_events, file_blocks
from canary_talk.courtship import find_a_phrases, MIN_DURATION_S
from canary_talk.config import ZENODO_AUDIO, ZENODO_ANNOTATIONS

def run(wav):
    blocks, sr = file_blocks(ZENODO_AUDIO/wav); out = []
    for ev in detect_events(blocks, sr):
        for s in find_a_phrases(ev.audio, sr):
            out.append(dict(wave=wav, start=ev.start+s.start, end=ev.start+s.end, rate=s.rate, bw=s.bandwidth_hz, fmin=s.fmin_hz))
    return out

def merge_phrases(ann, label="A", gap=0.1):
    a = ann[ann.syll == label].sort_values("start"); ph = []
    for r in a.itertuples():
        if ph and r.start - ph[-1][1] <= gap: ph[-1][1] = r.end
        else: ph.append([r.start, r.end])
    return ph

if __name__ == "__main__":
    wavs = sorted(p.name for p in ZENODO_AUDIO.glob("*.wav"))
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool: det = pd.DataFrame([r for rs in pool.map(run, wavs, chunksize=4) for r in rs])
    ann = {w: pd.read_csv(ZENODO_ANNOTATIONS/w.replace(".wav", ".csv"), index_col=0) for w in wavs}
    # Precision: what annotated labels do detected segments overlap (by time)?
    labels_over = []
    for r in det.itertuples():
        a = ann[r.wave]; ov = (np.minimum(a.end, r.end) - np.maximum(a.start, r.start)).clip(lower=0)
        tot = ov.groupby(a.syll).sum(); labels_over.append(tot.idxmax() if tot.sum() > 0 else "none")
    det["main_label"] = labels_over
    print(f"Detected A-phrase segments: {len(det)} in {det.wave.nunique()} recordings")
    print("Annotated label they mostly overlap:", det.main_label.value_counts().to_dict())
    print(f"Precision vs class A: {(det.main_label=='A').mean():.1%}")
    # Recall over annotated class-A phrases
    rows = []
    for w in wavs:
        d = det[det.wave == w]
        for s, e in merge_phrases(ann[w]):
            hit = ((d.start < e) & (d.end > s)).any() if len(d) else False
            rows.append(dict(dur=e-s, hit=hit))
    rc = pd.DataFrame(rows)
    print(f"\nAnnotated class-A phrases: {len(rc)}; recall overall {rc.hit.mean():.1%}")
    rc["bin"] = pd.cut(rc.dur, [0, 0.5, 1.0, 1.5, 10], labels=["<0.5s", "0.5-1s", "1-1.5s", ">1.5s"])
    print(rc.groupby("bin", observed=True).hit.agg(["size", "mean"]).rename(columns={"size": "n", "mean": "recall"}).round(3).to_string())
    print("\nDetected segment measurements (median [10-90%]):")
    for c, scale, unit in (("rate", 1, "/s"), ("bw", 1000, " kHz"), ("fmin", 1000, " kHz")):
        q = det[c].quantile([.1, .5, .9]) / scale; print(f"  {c}: {q[.5]:.2f}{unit} [{q[.1]:.2f}-{q[.9]:.2f}]")
    print("  duration:", (det.end-det.start).quantile([.1,.5,.9]).round(2).tolist())
