"""Courtship "A-phrase" ("sexy syllable") detector (Milestone 3).

Female canaries respond most strongly to song phrases whose syllables are both
fast and wide-band (Vallet & Kreutzer 1995 and later work; see THRESHOLDS
below). Singing them is hard: across normal song there is a trade-off where
fast phrases are narrow and wide phrases are slow, so these phrases stand out
by beating it.

The detector slides a window over a song event and measures, per window:

- rate:       syllable repetition rate from envelope autocorrelation
              (features.repetition_rate)
- depth_db:   how deep the gaps are when the envelope is folded at that rate.
              Real syllable rhythms give 17-52 dB on the Zenodo phrase classes;
              a wrong period (or ripple inside a long note, which fools the
              autocorrelation) gives ~4-10 dB.
- consistency: how well each individual cycle matches the average cycle. In
              short windows a wrong period can fold to >10 dB depth by chance
              (seen on slow Z/M/D phrases); those cycles don't match each other.
- bandwidth:  frequency span of the syllables. A fast sweep spreads its energy
              thinly, so "dominant frequency" badly underestimates it; instead
              this takes a 95th-percentile "hold" spectrum over the window's loud
              frames (every frequency the sweep keeps revisiting, but not one-off
              broadband clicks) and measures the contiguous
              span around its peak within DROP_DB (30 dB, as in Suthers et al.
              2012) that is also NOISE_MARGIN_DB above each frequency's noise
              floor; without that, background noise widens narrow phrases.
- fmin:       lowest frequency of that span.

Windows meeting all thresholds are merged into A-phrase segments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import repetition_rate

# -- thresholds ----------------------------------------------------------------------
# Suthers, Vallet & Kreutzer 2012 (J Exp Biol 215:2950, Methods): an A-syllable's
# "repetition rate exceeds 15 syllables s-1", it "contains two notes and extends to
# low frequencies below about 2 kHz"; fundamental bandwidth measured "at 30 dB below
# the peak amplitude of power spectra". Their A-syllable types measured
# 17.8+-1.9 syll/s, 4.3+-0.7 kHz bandwidth, 1.34+-0.20 kHz minimum frequency.
MIN_RATE = 15.0  # direct from the paper
DROP_DB = 30.0  # direct: bandwidth measured 30 dB below the spectral peak
MIN_BANDWIDTH_HZ = 3_000.0  # inference: ~1.5 SD below the 4.3 kHz mean; above 2 kHz "non-sexy" stimuli
MAX_FMIN_HZ = 2_200.0  # "below about 2 kHz", with margin for 2-6 kHz synthetic A-phrases (Pasteau 2009)
# Minimum span of qualifying window centres (0.1 s = 3 consecutive 50 ms-hop windows).
# No paper gives a minimum length (natural sexy phrases average ~1.5 s, Pasteau 2009).
# On the Zenodo recordings every false positive was a single isolated window: precision
# vs. annotated class A is 88.7% with no minimum and ~98% for any minimum >= 0.1 s,
# while recall falls steadily above that (70% at 0.1 s, 42% at 0.5 s).
MIN_DURATION_S = 0.1
HOLD_PERCENTILE = 95.0  # robust to broadband clicks (see sweep_span)
NOISE_MARGIN_DB = 12.0  # bandwidth only counts frequencies this far above their noise floor
MIN_DEPTH_DB = 10.0  # rejects false periods (see module docstring)
MIN_CONSISTENCY = 0.6  # each cycle must resemble the average cycle
# Not checked: the two-note (rising then falling FM) syllable structure.

WINDOW_S = 0.4
HOP_S = 0.05
_NFFT = 256  # 5.8 ms: resolves fast sweeps
_STFT_HOP = 32
_FMIN, _FMAX = 500.0, 10_000.0


@dataclass
class PhraseStats:
    rate: float
    depth_db: float
    consistency: float
    bandwidth_hz: float
    fmin_hz: float
    fmax_hz: float

    def is_a_phrase(self) -> bool:
        return (self.rate >= MIN_RATE and self.depth_db >= MIN_DEPTH_DB
                and self.consistency >= MIN_CONSISTENCY and self.bandwidth_hz >= MIN_BANDWIDTH_HZ and self.fmin_hz <= MAX_FMIN_HZ)


@dataclass
class APhrase:
    start: float
    end: float
    rate: float  # medians over the segment's windows
    bandwidth_hz: float
    fmin_hz: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def periodicity(audio: np.ndarray, sr: int, rate: float, phase_bins: int = 24) -> tuple[float, float]:
    """(depth_db, consistency) of the power envelope folded at period 1/rate.

    depth_db: max - min of the cycle-averaged envelope (deep gaps between syllables).
    consistency: median correlation of each individual cycle with the average
    cycle; high for a real trill, low when a wrong period folds by chance.
    """
    if rate <= 0:
        return 0.0, 0.0
    hop = max(1, int(0.0005 * sr))
    n = len(audio) // hop
    env_db = 10 * np.log10(np.mean(np.square(audio[: n * hop].reshape(n, hop)), axis=1) + 1e-20)
    period = (sr / hop) / rate
    cycles = int(n // period)
    if cycles < 3 or period < phase_bins / 4:
        return 0.0, 0.0
    # Resample each cycle onto phase_bins points.
    grid = (np.arange(cycles)[:, None] + (np.arange(phase_bins) + 0.5)[None, :] / phase_bins) * period
    per_cycle = np.interp(grid, np.arange(n), env_db)
    profile_power = (10 ** (per_cycle / 10)).mean(axis=0)
    profile_db = 10 * np.log10(profile_power + 1e-20)
    depth = float(profile_db.max() - profile_db.min())
    centered = per_cycle - per_cycle.mean(axis=1, keepdims=True)
    ref = profile_db - profile_db.mean()
    denom = np.linalg.norm(centered, axis=1) * np.linalg.norm(ref) + 1e-12
    consistency = float(np.median(centered @ ref / denom))
    return depth, consistency


def sweep_span(audio: np.ndarray, sr: int, drop_db: float = DROP_DB) -> tuple[float, float, float]:
    """(bandwidth, fmin, fmax) in Hz of the contiguous max-hold spectral span around its peak."""
    n = 1 + (len(audio) - _NFFT) // _STFT_HOP
    if n < 4:
        return 0.0, 0.0, 0.0
    idx = np.arange(n)[:, None] * _STFT_HOP + np.arange(_NFFT)[None, :]
    S = 10 * np.log10(np.abs(np.fft.rfft(audio[idx] * np.hanning(_NFFT), axis=1)) ** 2 + 1e-20)
    f = np.fft.rfftfreq(_NFFT, 1 / sr)
    band = (f >= _FMIN) & (f <= min(_FMAX, sr / 2))
    S, f = S[:, band], f[band]
    # Per-frequency noise floor: a fast sweep only briefly visits each frequency, so
    # the median over the window's frames is mostly background.
    floor = np.median(S, axis=0)
    frame_peak = S.max(axis=1)
    S = S[frame_peak > frame_peak.max() - 20.0]  # loud frames only
    # "Hold" = a high percentile rather than the max: a syllable sweep returns to each
    # frequency once per syllable (~10% of frames), while a click (e.g. the bird
    # hitting its perch) lights every frequency in only ~2% of frames.
    hold = np.convolve(np.percentile(S, HOLD_PERCENTILE, axis=0), np.ones(3) / 3, mode="same")
    k = int(hold.argmax())
    # Count a frequency only if it's within drop_db of the peak AND clearly above its
    # own noise floor (max-hold of pure noise sits ~8 dB above its median).
    thr = np.maximum(hold[k] - drop_db, np.convolve(floor, np.ones(3) / 3, mode="same") + NOISE_MARGIN_DB)
    lo = hi = k
    while lo > 0 and hold[lo - 1] >= thr[lo - 1]:
        lo -= 1
    while hi < len(hold) - 1 and hold[hi + 1] >= thr[hi + 1]:
        hi += 1
    return float(f[hi] - f[lo]), float(f[lo]), float(f[hi])


def phrase_stats(audio: np.ndarray, sr: int) -> PhraseStats:
    audio = np.asarray(audio, dtype="float32")
    rate = repetition_rate(audio, sr)
    bw, lo, hi = sweep_span(audio, sr)
    depth, consistency = periodicity(audio, sr, rate)
    return PhraseStats(rate, depth, consistency, bw, lo, hi)


def find_a_phrases(audio: np.ndarray, sr: int) -> list[APhrase]:
    """A-phrase segments within an event (times relative to the event start)."""
    audio = np.asarray(audio, dtype="float32")
    win, hop = int(WINDOW_S * sr), int(HOP_S * sr)
    if len(audio) < win:
        starts = [0]
        win = len(audio)
    else:
        starts = list(range(0, len(audio) - win + 1, hop))
    hits = [(s, phrase_stats(audio[s:s + win], sr)) for s in starts]

    # Runs of consecutive qualifying windows. Windows overlap, so runs separated by a
    # single failing window overlap too; merge those before the duration check.
    runs: list[list[tuple[int, PhraseStats]]] = []
    current: list[tuple[int, PhraseStats]] = []
    for s, st in hits:
        if st.is_a_phrase():
            current.append((s, st))
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    merged: list[list[tuple[int, PhraseStats]]] = []
    for run in runs:
        if merged and run[0][0] <= merged[-1][-1][0] + win:
            merged[-1].extend(run)
        else:
            merged.append(run)

    # Boundaries from window centres: a window already qualifies with only part of the
    # phrase inside, so the union of windows overshoots by up to ~0.35 s per side,
    # while the first/last qualifying centres sit within ~0.05 s of the true edges.
    segments: list[APhrase] = []
    for run in merged:
        start = (run[0][0] + win / 2) / sr
        end = (run[-1][0] + win / 2) / sr
        if end - start >= MIN_DURATION_S:
            segments.append(APhrase(start, end,
                                    float(np.median([x.rate for _, x in run])),
                                    float(np.median([x.bandwidth_hz for _, x in run])),
                                    float(np.median([x.fmin_hz for _, x in run]))))
    return segments


# -- clip bank scoring (for playback of "Look at me!") ------------------------------------

COURTSHIP_INDEX = "courtship.csv"


def _score_clip(args: tuple[str, str]) -> dict:
    import soundfile as sf

    clips_dir, rel = args
    audio, sr = sf.read(f"{clips_dir}/{rel}", dtype="float32")
    segs = find_a_phrases(audio, sr)
    longest = max(segs, key=lambda s: s.duration) if segs else None
    return {"clip_path": rel, "a_phrase": longest is not None,
            "a_start": longest.start if longest else None, "a_end": longest.end if longest else None,
            "rate": longest.rate if longest else None, "bandwidth_hz": longest.bandwidth_hz if longest else None,
            "fmin_hz": longest.fmin_hz if longest else None}


def score_clip_bank(clips_dir=None, force: bool = False, progress: bool = True):
    """Run the A-phrase detector over song clips; saves and returns data/clips/courtship.csv."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    import pandas as pd

    from .config import CLIPS_DIR
    from .soundbank import load_index

    clips_dir = Path(clips_dir or CLIPS_DIR)
    out = clips_dir / COURTSHIP_INDEX
    if out.exists() and not force:
        return pd.read_csv(out)
    index = load_index(clips_dir)
    song = index[(index["vocalization"] == "song") & (index["duration"] >= WINDOW_S)]
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as pool:
        jobs = [(str(clips_dir), p) for p in song["clip_path"]]
        for i, row in enumerate(pool.map(_score_clip, jobs, chunksize=16), 1):
            rows.append(row)
            if progress and i % 2000 == 0:
                print(f"  courtship scan: {i}/{len(jobs)} clips", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


def load_courtship_index(clips_dir=None):
    from pathlib import Path

    import pandas as pd

    from .config import CLIPS_DIR

    path = Path(clips_dir or CLIPS_DIR) / COURTSHIP_INDEX
    return pd.read_csv(path) if path.exists() else None
