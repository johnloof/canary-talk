"""Conversation policy: decide whether and how to answer what the bird just said.

Pure logic (no audio, no threads) so it can be tested directly. The live
engine (live.py) feeds it every `heard` event and plays whatever it returns.

Rules:
- call            -> one call back, "I hear you!" (canaries trade single calls;
                     Lerch et al. 2011 ran exactly such call exchanges)
- repeated call   -> no reply (it signals excitement or danger; answering
                     could escalate a stressed bird)
- song            -> a short song back (countersinging)
- courtship song  -> by default ordinary song; "Look at me!" only if the user
                     chose it and confirmed (it can trigger breeding behaviour)
- the app opens the conversation (contact call by default, or song, or waits
  for the bird), and calls again if the bird has been quiet for
  `prompt_after_s` seconds (0 = never)
- never answer: our own playback picked up by the mic, non-canary sounds, or
  sounds the classifier was unsure about
- one reply at a time; at least `min_gap_s` between replies (so conversation
  never trips the 4-plays-per-minute welfare limit); stops after `max_replies`
  or `max_minutes`.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

COURTSHIP_REPLIES = ("song", "none", "courtship")
OPENERS = ("contact", "song", "none")
OPEN_AFTER_S = 1.0  # let the detector learn the room before the first call


@dataclass
class ConversationSettings:
    reply_to_calls: bool = True
    reply_to_song: bool = True
    courtship_reply: str = "song"
    volume: float = 0.4
    min_delay_s: float = 0.8
    max_delay_s: float = 2.0
    song_seconds: float = 4.0
    max_replies: int = 20
    max_minutes: float = 10.0
    record: bool = True
    open_with: str = "contact"
    prompt_after_s: float = 60.0

    def validate(self, max_volume: float = 0.8) -> None:
        if self.courtship_reply not in COURTSHIP_REPLIES:
            raise ValueError(f"courtship_reply must be one of {COURTSHIP_REPLIES}")
        if not 0.0 < self.volume <= max_volume:
            raise ValueError(f"volume must be in (0, {max_volume}]")
        if not 0.0 <= self.min_delay_s <= self.max_delay_s <= 10.0:
            raise ValueError("need 0 <= min_delay_s <= max_delay_s <= 10")
        if not 2.0 <= self.song_seconds <= 20.0:
            raise ValueError("song_seconds must be 2-20")
        if not 1 <= self.max_replies <= 200:
            raise ValueError("max_replies must be 1-200")
        if not 0.5 <= self.max_minutes <= 120:
            raise ValueError("max_minutes must be 0.5-120")
        if self.open_with not in OPENERS:
            raise ValueError(f"open_with must be one of {OPENERS}")
        if not (self.prompt_after_s == 0 or 20 <= self.prompt_after_s <= 600):
            raise ValueError("prompt_after_s must be 0 (never) or 20-600")

    @property
    def needs_confirmation(self) -> bool:
        return self.courtship_reply == "courtship"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Reply:
    phrase_id: str
    delay_s: float
    in_reply_to: str | None  # None: the app is starting or re-starting the conversation
    seconds: float | None = None  # song length, for song replies


@dataclass
class ConversationPolicy:
    settings: ConversationSettings
    started_at: float
    min_gap_s: float = 15.0  # 60 s / 4 plays per minute
    rng: random.Random = field(default_factory=random.Random)
    replies: int = 0
    last_reply_at: float | None = None
    pending: Reply | None = None
    opened: bool = False
    last_bird_at: float | None = None  # last canary sound heard (not our own playback)

    @property
    def ends_at(self) -> float:
        return self.started_at + self.settings.max_minutes * 60.0

    def finished(self, now: float) -> str | None:
        """Why the conversation is over, or None if it should continue."""
        if self.replies >= self.settings.max_replies:
            return f"reached the limit of {self.settings.max_replies} replies"
        if now >= self.ends_at:
            return f"reached the {self.settings.max_minutes:g}-minute limit"
        return None

    def choose_phrase(self, heard: dict) -> str | None:
        if heard.get("own_playback") or heard.get("unsure"):
            return None
        label = heard.get("label")
        if label == "call":
            if heard.get("phrase_id") == "agitation_trill":
                return None  # don't answer an excited/alarmed bird; that could escalate it
            return "contact_reply" if self.settings.reply_to_calls else None
        if label == "song":
            if heard.get("courtship"):
                return {"song": "song", "none": None, "courtship": "courtship_a_phrase"}[self.settings.courtship_reply]
            return "song" if self.settings.reply_to_song else None
        return None

    def decide(self, heard: dict, now: float) -> Reply | None:
        """A reply to schedule for this heard event, or None."""
        if self.pending is not None or self.finished(now):
            return None
        phrase = self.choose_phrase(heard)
        if phrase is None:
            return None
        if self.last_reply_at is not None and now - self.last_reply_at < self.min_gap_s:
            return None
        s = self.settings
        reply = Reply(phrase, self.rng.uniform(s.min_delay_s, s.max_delay_s), heard["id"],
                      s.song_seconds if phrase == "song" else None)
        self.pending = reply
        return reply

    def heard(self, heard: dict) -> None:
        """Track when the bird last made a (canary) sound."""
        if not heard.get("own_playback") and not heard.get("unsure") and heard.get("label") in ("song", "call"):
            self.last_bird_at = float(heard.get("time", 0.0)) + float(heard.get("duration", 0.0))

    def initiative(self, now: float) -> Reply | None:
        """The app's own turn: open the conversation, or call again after a silence."""
        s = self.settings
        if self.pending is not None or self.finished(now) or s.open_with == "none":
            return None
        if self.last_reply_at is not None and now - self.last_reply_at < self.min_gap_s:
            return None
        phrase = s.open_with
        if not self.opened:
            if now - self.started_at < OPEN_AFTER_S:
                return None
            self.opened = True
        else:
            if s.prompt_after_s <= 0:
                return None
            last = max(t for t in (self.started_at, self.last_reply_at, self.last_bird_at) if t is not None)
            if now - last < s.prompt_after_s:
                return None
        reply = Reply(phrase, 0.0, None, s.song_seconds if phrase == "song" else None)
        self.pending = reply
        return reply

    def replied(self, now: float) -> None:
        """The pending reply was played."""
        self.replies += 1
        self.last_reply_at = now
        self.pending = None

    def dropped(self) -> None:
        """The pending reply was not played (busy, rate-limited, stopped...)."""
        self.pending = None

    def status(self) -> dict:
        return {"replies": self.replies, "max_replies": self.settings.max_replies,
                "started_at": self.started_at, "ends_at": self.ends_at,
                "settings": self.settings.to_dict()}
