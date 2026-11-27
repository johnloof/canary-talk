"""Map a classifier prediction to an English phrase."""

from __future__ import annotations

from dataclasses import dataclass, field

from .classify import Prediction
from .courtship import APhrase
from .vocabulary import Phrase

MIN_CONFIDENCE = 0.6
COURTSHIP_PHRASE_ID = "courtship_a_phrase"

# Classifier label -> phrase id. "call" -> contact is a best guess: the
# training data doesn't distinguish contact from alarm or other calls.
LABEL_TO_PHRASE = {"song": "song", "call": "contact"}
TENTATIVE = {"call"}


@dataclass
class Interpretation:
    prediction: Prediction
    phrase: Phrase | None  # None: unsure, or not a canary vocalization
    tentative: bool = False
    a_phrases: list[APhrase] = field(default_factory=list)

    @property
    def text(self) -> str:
        p = self.prediction
        if p.confidence < MIN_CONFIDENCE:
            top = sorted(p.probabilities.items(), key=lambda kv: -kv[1])[:2]
            return "(unsure: " + ", ".join(f"{k} {v:.0%}" for k, v in top) + ")"
        if self.phrase is None:
            return "(not a canary vocalization)"
        suffix = " (best guess: call type unknown)" if self.tentative else ""
        if self.a_phrases:
            a = max(self.a_phrases, key=lambda x: x.duration)
            suffix = (f" (courtship A-phrase: {a.duration:.1f}s at {a.rate:.0f}/s, "
                      f"{a.bandwidth_hz / 1000:.1f} kHz wide, down to {a.fmin_hz / 1000:.1f} kHz)")
        return f'"{self.phrase.english}"{suffix}'


def interpret(pred: Prediction, phrases: dict[str, Phrase],
              a_phrases: list[APhrase] | None = None) -> Interpretation:
    """a_phrases: courtship segments found in the event (courtship.find_a_phrases).
    A confident song containing one is reported as courtship ("Look at me!")."""
    if pred.confidence < MIN_CONFIDENCE:
        return Interpretation(pred, None)
    if pred.label == "song" and a_phrases:
        return Interpretation(pred, phrases.get(COURTSHIP_PHRASE_ID), a_phrases=list(a_phrases))
    phrase_id = LABEL_TO_PHRASE.get(pred.label)
    phrase = phrases.get(phrase_id) if phrase_id else None
    return Interpretation(pred, phrase, tentative=pred.label in TENTATIVE)
