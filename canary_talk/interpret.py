"""Map a classifier prediction (plus call shape and situation) to an English phrase.

Song: "song", or "Look at me!" when it contains a courtship A-phrase.

Calls (see calltype.py and phrases.json for sources):
- repeated call (3-5 very short notes) -> "Something's not right!" (agitation)
- single call: one sound with several meanings, so the situation decides:
    just after the app called            -> "I hear you! I'm over here."
    just after a song (app's or bird's)  -> "I heard your song."
    several calls in a minute, no answer -> "Is anyone there? I'm all alone."
    otherwise                            -> "I'm here! Where are you?" (could also be "I'm uneasy")
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .calltype import CallShape
from .classify import Prediction
from .courtship import APhrase
from .vocabulary import Phrase

MIN_CONFIDENCE = 0.6
COURTSHIP_PHRASE_ID = "courtship_a_phrase"

# Classifier label -> phrase id when there's no better information.
LABEL_TO_PHRASE = {"song": "song", "call": "contact"}

ANSWER_WINDOW_S = 5.0  # a call this soon after the app's call is an answer
SONG_REPLY_WINDOW_S = 5.0  # a call this soon after a song ends responds to it
LONELY_WINDOW_S = 60.0
LONELY_MIN_CALLS = 4  # single calls within LONELY_WINDOW_S, with no answer from the app

CALL_NOTES = {
    "contact": "could also mean \"I'm uneasy\": it's the same call",
    "contact_reply": "answering the app's call",
    "song_reply": "right after a song",
    "lonely_contact": "calling again and again with no answer",
    "agitation_trill": "a repeated call: excited or alarmed",
}
SINGLE_CALL_PHRASES = ("contact", "contact_reply", "song_reply", "lonely_contact")


class Context:
    """Recent sounds (the bird's and the app's), for situation-dependent captions."""

    def __init__(self):
        self.app_call_end: float | None = None
        self.song_end: float | None = None
        self.app_said_at: float | None = None
        self.single_calls: deque[float] = deque(maxlen=50)

    def said(self, vocalization: str, start: float, duration: float) -> None:
        end = start + duration
        self.app_said_at = start
        if vocalization in ("song", "a_phrase"):
            self.song_end = end
        else:
            self.app_call_end = end

    def heard(self, label: str, start: float, duration: float, own_playback: bool = False) -> None:
        if own_playback:
            return
        if label == "song":
            self.song_end = start + duration

    def single_call_phrase(self, start: float) -> str:
        self.single_calls.append(start)
        if self.app_call_end is not None and 0 <= start - self.app_call_end <= ANSWER_WINDOW_S:
            return "contact_reply"
        if self.song_end is not None and 0 <= start - self.song_end <= SONG_REPLY_WINDOW_S:
            return "song_reply"
        recent = [t for t in self.single_calls if start - t <= LONELY_WINDOW_S]
        unanswered = self.app_said_at is None or start - self.app_said_at > LONELY_WINDOW_S
        if len(recent) >= LONELY_MIN_CALLS and unanswered:
            return "lonely_contact"
        return "contact"


@dataclass
class Interpretation:
    prediction: Prediction
    phrase: Phrase | None  # None: unsure, or not a canary vocalization
    tentative: bool = False
    a_phrases: list[APhrase] = field(default_factory=list)
    call_shape: CallShape | None = None
    note: str = ""

    @property
    def text(self) -> str:
        p = self.prediction
        if p.confidence < MIN_CONFIDENCE:
            top = sorted(p.probabilities.items(), key=lambda kv: -kv[1])[:2]
            return "(unsure: " + ", ".join(f"{k} {v:.0%}" for k, v in top) + ")"
        if self.phrase is None:
            return "(not a canary vocalization)"
        suffix = f" ({self.note})" if self.note else ""
        if self.a_phrases:
            a = max(self.a_phrases, key=lambda x: x.duration)
            suffix = (f" (courtship A-phrase: {a.duration:.1f}s at {a.rate:.0f}/s, "
                      f"{a.bandwidth_hz / 1000:.1f} kHz wide, down to {a.fmin_hz / 1000:.1f} kHz)")
        return f'"{self.phrase.english}"{suffix}'


def interpret(pred: Prediction, phrases: dict[str, Phrase], a_phrases: list[APhrase] | None = None,
              call_shape: CallShape | None = None, context: Context | None = None,
              start: float = 0.0) -> Interpretation:
    """a_phrases: courtship segments in the event (courtship.find_a_phrases).
    call_shape: from calltype.call_shape, for events classified as calls.
    context/start: situation tracking for single-call captions (optional)."""
    if pred.confidence < MIN_CONFIDENCE:
        return Interpretation(pred, None)
    if pred.label == "song" and a_phrases:
        return Interpretation(pred, phrases.get(COURTSHIP_PHRASE_ID), a_phrases=list(a_phrases))
    if pred.label == "call":
        if call_shape is not None and call_shape.kind == "repeated":
            pid = "agitation_trill"
        elif context is not None:
            pid = context.single_call_phrase(start)
        else:
            pid = "contact"
        phrase = phrases.get(pid) or phrases.get("contact")
        return Interpretation(pred, phrase, tentative=pid in SINGLE_CALL_PHRASES, call_shape=call_shape,
                              note=CALL_NOTES.get(phrase.id if phrase else "", ""))
    phrase_id = LABEL_TO_PHRASE.get(pred.label)
    phrase = phrases.get(phrase_id) if phrase_id else None
    return Interpretation(pred, phrase)
