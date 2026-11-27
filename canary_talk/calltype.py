"""Single vs repeated canary calls, by counting notes.

Lerch et al. 2011 (Anim Cogn 14:203-211), who built a system that answers
canaries automatically:
  "canary single calls have typical duration of 200-350 ms, separated by
   several seconds of silence, whereas repeated calls consist of a series of
   3-5 very brief acoustic events (~25 ms) separated by short silent frames
   (~45 ms)."
  "According to Mulligan and Olsen (1969), repeated calls reflect bird
   excitement; it is probable that they serve as a signal of danger."
Single calls are the contact call (Amy et al. 2015: "SCs are the contact calls
consisting of a single note").

On the Zenodo lab bird's 530 clean calls, 88% are one note (median 275 ms), and
none look like repeated calls, so the repeated-call rule is set from the
published description and synthetic tests, not from recordings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .config import BAND_HIGH_HZ, BAND_LOW_HZ

DROP_DB = 20.0  # a note is where the 1 ms envelope is within this of the call's peak
SMOOTH_MS = 3
MIN_NOTE_MS = 8
BRIDGE_MS = 8  # gaps shorter than this don't split a note

# Repeated call: 3-5 notes of ~25 ms with ~45 ms gaps (Lerch et al. 2011), with margins.
REPEATED_MIN_NOTES, REPEATED_MAX_NOTES = 3, 7
REPEATED_MAX_NOTE_MS = 60.0
REPEATED_GAP_MS = (20.0, 100.0)
# Single call: one note, typically 200-350 ms (Lerch et al. 2011), with margins.
SINGLE_NOTE_MS = (120.0, 500.0)


@dataclass
class CallShape:
    kind: str  # "single", "repeated" or "unclear"
    notes: int
    note_ms: float  # median note duration
    gap_ms: float | None  # median gap between notes


def note_spans(audio: np.ndarray, sr: int) -> list[tuple[int, int]]:
    """(start_ms, end_ms) of the notes in a call."""
    audio = np.asarray(audio, dtype="float64")
    if len(audio) < 64:
        return []
    high = min(BAND_HIGH_HZ, 0.45 * sr)
    band = sosfiltfilt(butter(4, [BAND_LOW_HZ, high], btype="bandpass", fs=sr, output="sos"), audio)
    hop = max(1, int(0.001 * sr))
    n = len(band) // hop
    power = np.mean(band[: n * hop].reshape(n, hop) ** 2, axis=1)
    env = 10 * np.log10(np.convolve(power, np.ones(SMOOTH_MS) / SMOOTH_MS, mode="same") + 1e-20)
    on = env > env.max() - DROP_DB
    spans: list[list[int]] = []
    i = 0
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            if spans and i - spans[-1][1] <= BRIDGE_MS:
                spans[-1][1] = j
            else:
                spans.append([i, j])
            i = j
        else:
            i += 1
    return [(s, e) for s, e in spans if e - s >= MIN_NOTE_MS]


def call_shape(audio: np.ndarray, sr: int) -> CallShape:
    spans = note_spans(audio, sr)
    if not spans:
        return CallShape("unclear", 0, 0.0, None)
    durs = [e - s for s, e in spans]
    gaps = [spans[k + 1][0] - spans[k][1] for k in range(len(spans) - 1)]
    note_ms = float(np.median(durs))
    gap_ms = float(np.median(gaps)) if gaps else None
    if (REPEATED_MIN_NOTES <= len(spans) <= REPEATED_MAX_NOTES and note_ms <= REPEATED_MAX_NOTE_MS
            and gap_ms is not None and REPEATED_GAP_MS[0] <= gap_ms <= REPEATED_GAP_MS[1]):
        kind = "repeated"
    elif len(spans) == 1 and SINGLE_NOTE_MS[0] <= note_ms <= SINGLE_NOTE_MS[1]:
        kind = "single"
    else:
        kind = "unclear"
    return CallShape(kind, len(spans), note_ms, gap_ms)
