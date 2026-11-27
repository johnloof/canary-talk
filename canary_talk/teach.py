"""Teach mode: record your own bird and label what it says (Milestone 4).

Everything lives under data/teach/ (git-ignored):

    sessions/<YYYYmmdd-HHMMSS>/clips/<n>.wav   detected sounds from one recording session
    sessions/<YYYYmmdd-HHMMSS>/events.csv      one row per clip: time, model prediction, ...
    notes.csv                                  timestamped context notes ("cat at window")
    labels.csv                                 your labels: clip, label, call type, context

Privacy: sounds the classifier confidently calls "other" (most often people
talking) are not saved unless keep_other=True, and any clip can be deleted
while labelling.

Labels are used by `canary-talk train` (song / call / other, weighted above the
lab data) and kept with call types and context for the meaning models (M5).
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .config import DATA_DIR

TEACH_DIR = DATA_DIR / "teach"
LABELS = ("song", "call", "other")
CALL_TYPES = ("contact", "alarm", "begging", "female_trill", "anxiety", "scold", "unknown")
DISCARD_OTHER_ABOVE = 0.8  # don't keep confident "other" events (privacy) unless asked
NOTE_WINDOW_S = 120.0  # notes within this many seconds of a clip are shown while labelling

EVENT_FIELDS = ["clip", "wall_time", "start_s", "duration_s", "pred_label", "confidence",
                "p_song", "p_call", "p_other", "a_phrase"]
LABEL_FIELDS = ["clip", "label", "call_type", "courtship", "context", "labeled_at"]
NOTE_FIELDS = ["wall_time", "note"]


def _root(root: Path | None) -> Path:
    """Teach-mode data folder; resolved at call time so TEACH_DIR can be redirected."""
    return TEACH_DIR if root is None else Path(root)


def _append_row(path: Path, fields: list[str], row: dict) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def _read(path: Path, fields: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=fields)
    return pd.read_csv(path, keep_default_na=False)


# -- recording ------------------------------------------------------------------------


@dataclass
class RecordSummary:
    session: Path
    detected: int
    saved: int
    discarded_other: int


def new_session(root: Path | None = None, now: Callable[[], float] = time.time,
                started: float | None = None) -> Path:
    name = datetime.fromtimestamp(now() if started is None else started).strftime("%Y%m%d-%H%M%S")
    path = _root(root) / "sessions" / name
    suffix = 1
    while path.exists():
        path = _root(root) / "sessions" / f"{name}-{suffix}"
        suffix += 1
    (path / "clips").mkdir(parents=True)
    return path


class Recorder:
    """Saves classified events into one Teach-mode session (used by `teach record`
    and by the web app's listening/conversation modes)."""

    def __init__(self, session: Path, started: float, *, keep_other: bool = False):
        self.session, self.started, self.keep_other = session, started, keep_other
        self.counts = {"detected": 0, "saved": 0, "discarded": 0}

    def save(self, ev, sr: int, pred, a_phrase: bool = False) -> dict | None:
        """Save one event; returns its events.csv row, or None if discarded for privacy."""
        self.counts["detected"] += 1
        if pred.label == "other" and pred.confidence >= DISCARD_OTHER_ABOVE and not self.keep_other:
            self.counts["discarded"] += 1
            return None
        rel = Path("clips") / f"{self.counts['saved']:05d}.wav"
        sf.write(self.session / rel, ev.audio, sr, subtype="PCM_16")
        row = {"clip": f"{self.session.name}/{rel.as_posix()}", "wall_time": round(self.started + ev.start, 2),
               "start_s": round(ev.start, 2), "duration_s": round(ev.duration, 2),
               "pred_label": pred.label, "confidence": round(pred.confidence, 3),
               **{f"p_{k}": round(pred.probabilities.get(k, 0.0), 3) for k in LABELS},
               "a_phrase": int(a_phrase)}
        _append_row(self.session / "events.csv", EVENT_FIELDS, row)
        self.counts["saved"] += 1
        return row


def record(blocks: Iterable[np.ndarray], sr: int, *, root: Path | None = None, keep_other: bool = False,
           classifier=None, now: Callable[[], float] = time.time,
           on_event: Callable[[dict], None] | None = None) -> RecordSummary:
    """Detect sounds in an audio stream and save them as clips for labelling.

    Wall times are the session start time plus each event's offset in the stream
    (so files and live microphones are handled the same way).
    """
    from .capture import EventDetector
    from .classify import Classifier
    from .courtship import find_a_phrases

    classifier = classifier or Classifier()
    started = now()
    rec = Recorder(new_session(root, now, started=started), started, keep_other=keep_other)

    def handle(ev) -> None:
        pred = classifier.predict(ev.audio, sr)
        a = bool(find_a_phrases(ev.audio, sr)) if pred.label == "song" else False
        row = rec.save(ev, sr, pred, a)
        if row and on_event:
            on_event(row)

    detector = EventDetector(sr)
    try:
        for block in blocks:
            for ev in detector.process(block):
                handle(ev)
    except KeyboardInterrupt:
        pass  # Ctrl-C ends recording; the sound in progress is still saved below
    for ev in detector.flush():
        handle(ev)
    counts = rec.counts
    return RecordSummary(rec.session, counts["detected"], counts["saved"], counts["discarded"])


# -- notes ----------------------------------------------------------------------------


def add_note(text: str, *, root: Path | None = None, now: Callable[[], float] = time.time) -> dict:
    row = {"wall_time": round(now(), 2), "note": text.strip()}
    _append_row(_root(root) / "notes.csv", NOTE_FIELDS, row)
    return row


def notes_near(wall_time: float, notes: pd.DataFrame, window_s: float = NOTE_WINDOW_S) -> list[str]:
    if notes.empty:
        return []
    near = notes[(notes["wall_time"].astype(float) - wall_time).abs() <= window_s]
    out = []
    for r in near.sort_values("wall_time").itertuples():
        dt = float(r.wall_time) - wall_time
        out.append(f"{'+' if dt >= 0 else '-'}{abs(dt):.0f}s: {r.note}")
    return out


# -- clips and labels -----------------------------------------------------------------


def all_events(root: Path | None = None) -> pd.DataFrame:
    frames = [_read(p, EVENT_FIELDS) for p in sorted((_root(root) / "sessions").glob("*/events.csv"))]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=EVENT_FIELDS)
    df = pd.concat(frames, ignore_index=True)
    return df[[(_root(root) / "sessions" / c).exists() for c in df["clip"]]]  # skip deleted clips


def load_labels(root: Path | None = None) -> pd.DataFrame:
    """Latest label per clip (re-labelling a clip overrides the earlier label)."""
    df = _read(_root(root) / "labels.csv", LABEL_FIELDS)
    if df.empty:
        return df
    df = df.drop_duplicates("clip", keep="last")
    return df[[(_root(root) / "sessions" / c).exists() for c in df["clip"]]]


def save_label(clip: str, label: str, *, call_type: str = "", courtship: bool | None = None,
               context: str = "", root: Path | None = None) -> None:
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    if call_type and call_type not in CALL_TYPES:
        raise ValueError(f"call_type must be one of {CALL_TYPES}")
    _append_row(_root(root) / "labels.csv", LABEL_FIELDS, {
        "clip": clip, "label": label, "call_type": call_type if label == "call" else "",
        "courtship": "" if courtship is None else int(courtship), "context": context.strip(),
        "labeled_at": datetime.now().isoformat(timespec="seconds")})


def delete_clip(clip: str, root: Path | None = None) -> None:
    """Delete a clip's audio (e.g. it contains people talking). Rows pointing to it are ignored."""
    (_root(root) / "sessions" / clip).unlink(missing_ok=True)


def review_queue(order: str = "uncertain", root: Path | None = None) -> pd.DataFrame:
    """Unlabelled clips. "uncertain" puts the model's least confident guesses first,
    which is where a label teaches the model most; "time" is chronological."""
    events = all_events(root)
    labelled = set(load_labels(root)["clip"])
    q = events[~events["clip"].isin(labelled)].copy()
    if order == "uncertain":
        return q.sort_values(["confidence", "wall_time"], key=lambda s: s.astype(float))
    if order == "time":
        return q.sort_values("wall_time", key=lambda s: s.astype(float))
    raise ValueError("order must be 'uncertain' or 'time'")


def stats(root: Path | None = None) -> dict:
    events, labels = all_events(root), load_labels(root)
    out = {"sessions": len(list((_root(root) / "sessions").glob("*"))) if (_root(root) / "sessions").exists() else 0,
           "clips": len(events), "labelled": len(labels),
           "labels": labels["label"].value_counts().to_dict() if not labels.empty else {},
           "call_types": (labels.loc[labels["label"] == "call", "call_type"].replace("", "unknown")
                          .value_counts().to_dict() if not labels.empty else {})}
    if not labels.empty:  # how often the model already agreed with you
        m = labels.merge(events[["clip", "pred_label"]], on="clip")
        out["model_agreement"] = float((m["label"] == m["pred_label"]).mean()) if len(m) else None
    return out


def labelled_clips(root: Path | None = None) -> Iterator[tuple[Path, str]]:
    for r in load_labels(root).itertuples():
        yield _root(root) / "sessions" / r.clip, r.label


# -- interactive labelling ------------------------------------------------------------

KEYS = {"s": "song", "c": "call", "o": "other"}
CALL_KEYS = {str(i + 1): t for i, t in enumerate(CALL_TYPES)}
HELP = ("[s]ong  [c]all  [o]ther  [r]eplay  [k] skip  [d]elete clip  [q]uit")


def label_loop(queue: pd.DataFrame, *, root: Path | None = None,
               ask: Callable[[str], str] = input, play: Callable[[Path], None] | None = None,
               say: Callable[[str], None] = print, limit: int | None = None) -> dict:
    """Walk through queued clips, play each, and save the answers.

    ask/play/say are injectable so the loop can be scripted in tests.
    Returns counts of what happened.
    """
    notes = _read(_root(root) / "notes.csv", NOTE_FIELDS)
    done = {"labelled": 0, "skipped": 0, "deleted": 0}
    for i, r in enumerate(queue.itertuples()):
        if limit is not None and i >= limit:
            break
        path = _root(root) / "sessions" / r.clip
        when = datetime.fromtimestamp(float(r.wall_time)).strftime("%Y-%m-%d %H:%M:%S")
        courtship = " [model heard a courtship A-phrase]" if str(r.a_phrase) == "1" else ""
        say(f"\n({i + 1}/{len(queue)}) {when}  {float(r.duration_s):.1f}s  "
            f"model: {r.pred_label} {float(r.confidence):.0%}{courtship}")
        for n in notes_near(float(r.wall_time), notes):
            say(f"    note {n}")
        if play:
            play(path)
        while True:
            key = ask(HELP + " > ").strip().lower()[:1]
            if key == "r" and play:
                play(path)
                continue
            if key == "q":
                return done
            if key == "k":
                done["skipped"] += 1
                break
            if key == "d":
                delete_clip(r.clip, root)
                done["deleted"] += 1
                break
            if key in KEYS:
                label = KEYS[key]
                call_type = ""
                if label == "call":
                    menu = "  ".join(f"[{k}] {t}" for k, t in CALL_KEYS.items())
                    call_type = CALL_KEYS.get(ask(f"call type: {menu} > ").strip(), "unknown")
                court = None
                if label == "song":
                    court = ask("courtship / 'look at me' song? [y/n/enter=don't know] > ").strip().lower()[:1]
                    court = {"y": True, "n": False}.get(court)
                context = ask("context (optional, e.g. 'cat at window') > ")
                save_label(r.clip, label, call_type=call_type, courtship=court, context=context, root=root)
                done["labelled"] += 1
                break
            say("?? " + HELP)
    return done


def play_clip(path: Path) -> None:
    import sounddevice as sd

    audio, sr = sf.read(path, dtype="float32")
    sd.play(audio * 0.5, sr)
    sd.wait()
