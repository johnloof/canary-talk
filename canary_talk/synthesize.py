"""English phrase -> canary audio, assembled from real recorded clips (Milestone 1).

How a phrase is rendered depends on its vocalization type:

- song:          a sequence of song phrases. Phrase order follows a first-order
                 Markov chain learned from the real recordings, and the pauses
                 between phrases are sampled from real pauses.
- contact_call:  1-3 clips from the dataset's "call" class, spaced like real
                 call bouts. Tentative: the dataset doesn't say which type of
                 call these are.
- single calls:  "I hear you!" / "I heard your song." = one call; "Is anyone
                 there?" = 4-6 calls 2-4 s apart (isolated birds call more).
- a_phrase:      courtship ("Look at me!"): a short song, then ~1.5 s of real
                 A-phrase clips (found by courtship.score_clip_bank; natural sexy
                 phrases average ~1.5 s and longer ones elicit more female
                 displays, Pasteau et al. 2009), then a closing song phrase,
                 like the songs used in playback studies.

Other vocalization types have no source clips yet (see UnsupportedPhrase).

Safety: only clean clips are used (no clipping, decent SNR), every clip is
loudness-normalized, output peaks are limited, phrases marked
playback_caution need explicit confirmation, and playback is rate-limited
across runs via a small log file.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from .config import CLIPS_DIR, DATA_DIR, SAMPLE_RATE
from .courtship import load_courtship_index
from .soundbank import load_index
from .vocabulary import Phrase, load_phrases

SUPPORTED_VOCALIZATIONS = {"song", "contact_call", "a_phrase",
                           "single_call_reply", "single_call_after_song", "single_call_bout"}
# Single calls (contact calls) are one sound with several meanings; the delivery differs.
SINGLE_CALL_KINDS = {"single_call_reply": (1, 1), "single_call_after_song": (1, 1), "single_call_bout": (4, 6)}
LONELY_GAP_S = (2.0, 4.0)  # "separated by several seconds of silence" (Lerch et al. 2011)
A_PHRASE_TARGET_S = 1.5
COURTSHIP_INTRO_S = 2.0

# Clip quality
MIN_SNR_DB = 20.0
MAX_PEAK_DBFS = -0.1  # at or above this, the clip is treated as clipped
MIN_CLEAN_CLIPS = 5  # below this, fall back to the best non-clipped clips

# Level and timing
TARGET_RMS_DBFS = -24.0
OUTPUT_PEAK_DBFS = -3.0
LEAD_SILENCE_S = 0.2
ROOM_TONE_DBFS = -70.0  # faint pink noise under everything: no digital silence in the gaps
HIGHPASS_HZ = 700.0  # removes room hum below canary vocal range; reduces noise gating at gaps
SONG_SEQUENCE_MAX_GAP_S = 0.5  # consecutive phrases closer than this belong to one song
CALL_BOUT_MAX_GAP_S = 2.0
DEFAULT_SONG_SECONDS = 6.0

# Playback limits
MAX_PLAYS_PER_MINUTE = 4
MAX_VOLUME = 0.8
DEFAULT_VOLUME = 0.5
PLAYBACK_LOG = DATA_DIR / "playback_log.json"


class UnsupportedPhrase(Exception):
    """The phrase's vocalization type has no clips in the bank yet."""


class ConfirmationRequired(Exception):
    """The phrase is marked playback_caution and was not confirmed."""


class RateLimited(Exception):
    """Too many playbacks in the last minute."""


def _db_to_amp(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def find_phrase(query: str, phrases: dict[str, Phrase]) -> Phrase:
    """Look up a phrase by id or by its English text (case/punctuation-insensitive)."""
    if query in phrases:
        return phrases[query]

    def norm(s: str) -> str:
        return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())

    q = norm(query)
    for p in phrases.values():
        if norm(p.english) == q:
            return p
    raise KeyError(f"Unknown phrase {query!r}. Run `canary-talk phrases` to list them.")


def select_clean(index: pd.DataFrame) -> pd.DataFrame:
    """Keep clips that are not clipped and have SNR >= MIN_SNR_DB.

    For labels with fewer than MIN_CLEAN_CLIPS passing clips, keep the
    highest-SNR non-clipped clips instead, so no label disappears.
    """
    unclipped = index[index["peak_dbfs"] < MAX_PEAK_DBFS]
    parts = []
    for _, group in unclipped.groupby("label"):
        clean = group[group["snr_db"] >= MIN_SNR_DB]
        if len(clean) < MIN_CLEAN_CLIPS:
            clean = group.nlargest(MIN_CLEAN_CLIPS, "snr_db")
        parts.append(clean)
    return pd.concat(parts) if parts else unclipped.iloc[0:0]


@dataclass
class SongModel:
    """Phrase-order Markov chain and real inter-phrase gaps."""

    starts: dict[str, int]
    transitions: dict[str, dict[str, int]]
    gaps: np.ndarray

    @classmethod
    def from_index(cls, index: pd.DataFrame) -> "SongModel":
        song = index[index["vocalization"] == "song"].sort_values(["source_wave", "start"])
        starts: dict[str, int] = defaultdict(int)
        transitions: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        gaps = []
        for _, rec in song.groupby("source_wave"):
            labels, st, en = rec["label"].tolist(), rec["start"].to_numpy(), rec["end"].to_numpy()
            starts[labels[0]] += 1
            for i in range(1, len(labels)):
                gap = st[i] - en[i - 1]
                if gap < SONG_SEQUENCE_MAX_GAP_S:
                    transitions[labels[i - 1]][labels[i]] += 1
                    gaps.append(max(gap, 0.0))
                else:
                    starts[labels[i]] += 1
        if not starts:
            raise ValueError("Clip bank contains no song clips.")
        return cls(dict(starts), {k: dict(v) for k, v in transitions.items()}, np.asarray(gaps or [0.05]))

    def next_label(self, current: str | None, rng: np.random.Generator, allowed: set[str]) -> str:
        counts = self.transitions.get(current, {}) if current else {}
        counts = {k: v for k, v in counts.items() if k in allowed}
        if not counts:  # song start, dead end, or only unusable successors
            counts = {k: v for k, v in self.starts.items() if k in allowed}
        labels = list(counts)
        p = np.array([counts[k] for k in labels], dtype=float)
        return labels[rng.choice(len(labels), p=p / p.sum())]


class Synthesizer:
    def __init__(
        self,
        index: pd.DataFrame | None = None,
        clips_dir: Path = CLIPS_DIR,
        phrases: dict[str, Phrase] | None = None,
        seed: int | None = None,
        courtship: pd.DataFrame | None = None,
    ):
        self.clips_dir = clips_dir
        full = load_index(clips_dir) if index is None else index
        self.full_index = full  # phrase order and timing are learned from all clips
        self.index = select_clean(full)  # only clean clips are played
        self.phrases = load_phrases() if phrases is None else phrases
        self.rng = np.random.default_rng(seed)
        self._song_model: SongModel | None = None
        self._call_gaps = self._real_call_gaps(full)
        scored = load_courtship_index(clips_dir) if courtship is None else courtship
        if scored is None or scored.empty:
            self.a_phrase_clips = self.index.iloc[0:0]
        else:  # clean clips the detector found an A-phrase in
            flagged = scored.loc[scored["a_phrase"].astype(bool), "clip_path"]
            self.a_phrase_clips = self.index[self.index["clip_path"].isin(flagged)]

    @staticmethod
    def _real_call_gaps(index: pd.DataFrame) -> np.ndarray:
        calls = index[index["label"] == "call"].sort_values(["source_wave", "start"])
        gaps = []
        for _, rec in calls.groupby("source_wave"):
            g = rec["start"].to_numpy()[1:] - rec["end"].to_numpy()[:-1]
            gaps.extend(g[(g > 0) & (g < CALL_BOUT_MAX_GAP_S)])
        return np.asarray(gaps or [0.9])

    @property
    def song_model(self) -> SongModel:
        if self._song_model is None:
            self._song_model = SongModel.from_index(self.full_index)
        return self._song_model

    def is_supported(self, phrase: Phrase) -> bool:
        if phrase.vocalization == "song":
            return bool((self.index["vocalization"] == "song").any())
        if phrase.vocalization == "contact_call" or phrase.vocalization in SINGLE_CALL_KINDS:
            return bool((self.index["label"] == "call").any())
        if phrase.vocalization == "a_phrase":
            return len(self.a_phrase_clips) > 0 and bool((self.index["vocalization"] == "song").any())
        return False

    def _load_clip(self, row) -> np.ndarray:
        audio, sr = sf.read(self.clips_dir / row.clip_path, dtype="float32", always_2d=False)
        if sr != SAMPLE_RATE:
            raise ValueError(f"{row.clip_path}: sample rate {sr}, expected {SAMPLE_RATE}")
        rms = float(np.sqrt(np.mean(np.square(audio)))) or 1e-12
        return audio * (_db_to_amp(TARGET_RMS_DBFS) / rms)

    def _pick_clip(self, label: str) -> np.ndarray:
        candidates = self.index[self.index["label"] == label]
        return self._load_clip(candidates.iloc[self.rng.integers(len(candidates))])

    def _silence(self, seconds: float) -> np.ndarray:
        return np.zeros(int(round(seconds * SAMPLE_RATE)), dtype="float32")

    def _render_song(self, seconds: float) -> list[np.ndarray]:
        allowed = set(self.index.loc[self.index["vocalization"] == "song", "label"])
        parts, total, label = [], 0.0, None
        while total < seconds:
            label = self.song_model.next_label(label, self.rng, allowed)
            clip = self._pick_clip(label)
            gap = self._silence(float(self.rng.choice(self.song_model.gaps)))
            parts += [clip, gap]
            total += (clip.size + gap.size) / SAMPLE_RATE
        return parts[:-1]

    def _render_calls(self, n_range: tuple[int, int] = (1, 3), gaps: tuple[float, float] | None = None
                      ) -> list[np.ndarray]:
        parts = []
        for i in range(int(self.rng.integers(n_range[0], n_range[1] + 1))):
            if i:
                gap = self.rng.uniform(*gaps) if gaps else float(self.rng.choice(self._call_gaps))
                parts.append(self._silence(gap))
            parts.append(self._pick_clip("call"))
        return parts

    def _render_courtship(self) -> list[np.ndarray]:
        parts = self._render_song(COURTSHIP_INTRO_S)
        parts.append(self._silence(float(self.rng.choice(self.song_model.gaps))))
        total = 0.0
        while total < A_PHRASE_TARGET_S:  # consecutive A-phrase clips form one long phrase
            clip = self._load_clip(self.a_phrase_clips.iloc[self.rng.integers(len(self.a_phrase_clips))])
            parts.append(clip)
            total += clip.size / SAMPLE_RATE
        parts.append(self._silence(float(self.rng.choice(self.song_model.gaps))))
        allowed = set(self.index.loc[self.index["vocalization"] == "song", "label"])
        parts.append(self._pick_clip(self.song_model.next_label(None, self.rng, allowed)))
        return parts

    def render(self, phrase: Phrase | str, seconds: float = DEFAULT_SONG_SECONDS) -> np.ndarray:
        """Return mono float32 audio at SAMPLE_RATE, peak-limited to OUTPUT_PEAK_DBFS."""
        if isinstance(phrase, str):
            phrase = find_phrase(phrase, self.phrases)
        if not self.is_supported(phrase):
            raise UnsupportedPhrase(
                f"No clips for '{phrase.vocalization}' ({phrase.english!r}). "
                + ("Run `canary-talk build-bank` to scan the clip bank for courtship A-phrases."
                   if phrase.vocalization == "a_phrase" else
                   "The Zenodo dataset only has song and unlabelled calls; this sound "
                   "needs xeno-canto recordings or recordings of your own bird.")
            )
        if phrase.vocalization == "song":
            parts = self._render_song(seconds)
        elif phrase.vocalization == "a_phrase":
            parts = self._render_courtship()
        elif phrase.vocalization in SINGLE_CALL_KINDS:
            n = SINGLE_CALL_KINDS[phrase.vocalization]
            parts = self._render_calls(n, LONELY_GAP_S if n[1] > 1 else None)
        else:
            parts = self._render_calls()
        lead = self._silence(LEAD_SILENCE_S)
        audio = np.concatenate([lead, *parts, lead])
        # Real recordings never contain exact zeros; room tone keeps the background
        # continuous across gaps (and the result inside the classifier's training range).
        from .classify import colored_noise

        audio = audio + colored_noise(len(audio), SAMPLE_RATE, "pink", self.rng) * _db_to_amp(ROOM_TONE_DBFS)
        sos = butter(4, HIGHPASS_HZ, btype="highpass", fs=SAMPLE_RATE, output="sos")
        audio = sosfiltfilt(sos, audio).astype("float32")
        peak = float(np.max(np.abs(audio)))
        limit = _db_to_amp(OUTPUT_PEAK_DBFS)
        if peak > limit:
            audio *= limit / peak
        return audio


class PlaybackLimiter:
    """Allows at most MAX_PLAYS_PER_MINUTE plays, tracked in a JSON file across runs."""

    def __init__(self, path: Path = PLAYBACK_LOG, max_per_minute: int = MAX_PLAYS_PER_MINUTE, clock=time.time):
        self.path, self.max, self.clock = path, max_per_minute, clock

    def _recent(self) -> list[float]:
        try:
            stamps = json.loads(self.path.read_text())
        except (FileNotFoundError, ValueError):
            stamps = []
        now = self.clock()
        return [t for t in stamps if now - t < 60]

    def remaining(self) -> int:
        return max(0, self.max - len(self._recent()))

    def retry_after(self) -> float:
        recent = self._recent()
        return 0.0 if len(recent) < self.max else max(0.0, 60 - (self.clock() - min(recent)))

    def check_and_record(self) -> None:
        recent = self._recent()
        if len(recent) >= self.max:
            wait = 60 - (self.clock() - min(recent))
            raise RateLimited(f"Played {len(recent)} times in the last minute; wait {wait:.0f}s.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(recent + [self.clock()]))


def _play_audio(audio: np.ndarray, sr: int) -> None:
    import sounddevice as sd  # imported lazily: needs an audio device

    sd.play(audio, sr)
    sd.wait()


def play(
    audio: np.ndarray,
    phrase: Phrase,
    *,
    confirmed: bool = False,
    volume: float = DEFAULT_VOLUME,
    limiter: PlaybackLimiter | None = None,
) -> None:
    """Play rendered audio to the speakers, enforcing caution, volume and rate limits.

    volume is a digital gain capped at MAX_VOLUME. Actual loudness also depends
    on the system volume and speakers, which this can't control.
    """
    if phrase.playback_caution and not confirmed:
        raise ConfirmationRequired(f"'{phrase.id}' can stress or excite a bird; confirm before playing.")
    if not 0.0 < volume <= MAX_VOLUME:
        raise ValueError(f"volume must be in (0, {MAX_VOLUME}]")
    (limiter or PlaybackLimiter()).check_and_record()
    _play_audio(audio * volume, SAMPLE_RATE)


def save(audio: np.ndarray, path: Path) -> None:
    sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
