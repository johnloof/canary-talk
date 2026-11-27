"""Conversation policy: settings validation and the pure reply-decision logic.

No audio, threads or files: ConversationPolicy is driven with explicit `now` values.
"""

import random

import pytest

from canary_talk.conversation import COURTSHIP_REPLIES, ConversationPolicy, ConversationSettings, Reply

T0 = 1_700_000_000.0


def heard(id="h1", label="call", **kw):
    ev = {"type": "heard", "id": id, "label": label, "confidence": 0.95, "unsure": False,
          "own_playback": False, "courtship": None}
    ev.update(kw)
    return ev


COURTSHIP = {"duration": 0.9, "rate": 21.0, "bandwidth_hz": 4300, "fmin_hz": 1000}


def policy(**settings):
    min_gap = settings.pop("min_gap_s", 15.0)
    return ConversationPolicy(ConversationSettings(**settings), started_at=T0, min_gap_s=min_gap,
                              rng=random.Random(0))


# -- settings ---------------------------------------------------------------------------


def test_default_settings_are_valid():
    s = ConversationSettings()
    s.validate()
    assert s.courtship_reply == "song"  # the safe default
    assert not s.needs_confirmation


@pytest.mark.parametrize("bad", [
    {"courtship_reply": "loud"},
    {"volume": 0.0},
    {"volume": -0.1},
    {"volume": 0.81},
    {"min_delay_s": -0.1},
    {"min_delay_s": 3.0, "max_delay_s": 2.0},
    {"max_delay_s": 10.5},
    {"song_seconds": 1.9},
    {"song_seconds": 20.1},
    {"max_replies": 0},
    {"max_replies": 201},
    {"max_minutes": 0.4},
    {"max_minutes": 121},
])
def test_validate_rejects_bad_fields(bad):
    with pytest.raises(ValueError):
        ConversationSettings(**bad).validate()


def test_validate_respects_max_volume_argument():
    ConversationSettings(volume=0.5).validate(max_volume=0.5)
    with pytest.raises(ValueError):
        ConversationSettings(volume=0.5).validate(max_volume=0.4)


@pytest.mark.parametrize("ok", [
    {"volume": 0.8}, {"min_delay_s": 0.0, "max_delay_s": 0.0}, {"max_delay_s": 10.0},
    {"song_seconds": 2.0}, {"song_seconds": 20.0}, {"max_replies": 1}, {"max_replies": 200},
    {"max_minutes": 0.5}, {"max_minutes": 120},
] + [{"courtship_reply": c} for c in COURTSHIP_REPLIES])
def test_validate_accepts_boundaries(ok):
    ConversationSettings(**ok).validate()


def test_needs_confirmation_only_for_courtship():
    assert ConversationSettings(courtship_reply="courtship").needs_confirmation
    assert not ConversationSettings(courtship_reply="song").needs_confirmation
    assert not ConversationSettings(courtship_reply="none").needs_confirmation


def test_to_dict_round_trips():
    s = ConversationSettings(volume=0.3, max_replies=5)
    assert ConversationSettings(**s.to_dict()) == s


# -- decide -----------------------------------------------------------------------------


def test_call_gets_contact_reply():
    p = policy(min_delay_s=0.8, max_delay_s=2.0)
    r = p.decide(heard("h7", "call"), T0 + 1)
    assert isinstance(r, Reply)
    assert r.phrase_id == "contact_reply"  # one call back: "I hear you!"
    assert r.in_reply_to == "h7"
    assert r.seconds is None
    assert 0.8 <= r.delay_s <= 2.0
    assert p.pending is r


def test_song_gets_song_reply_with_song_seconds():
    p = policy(song_seconds=5.5)
    r = p.decide(heard("h2", "song"), T0 + 1)
    assert r.phrase_id == "song"
    assert r.seconds == 5.5


@pytest.mark.parametrize("choice, expected", [("song", "song"), ("none", None),
                                              ("courtship", "courtship_a_phrase")])
def test_courtship_song_reply(choice, expected):
    p = policy(courtship_reply=choice)
    r = p.decide(heard("h3", "song", courtship=COURTSHIP), T0 + 1)
    if expected is None:
        assert r is None
        assert p.pending is None
    else:
        assert r.phrase_id == expected


def test_courtship_song_answered_even_if_reply_to_song_off():
    # courtship_reply governs courtship songs independently of reply_to_song
    p = policy(reply_to_song=False, courtship_reply="song")
    assert p.decide(heard("h1", "song", courtship=COURTSHIP), T0 + 1).phrase_id == "song"


def test_reply_to_calls_false():
    p = policy(reply_to_calls=False)
    assert p.decide(heard("h1", "call"), T0 + 1) is None
    assert p.decide(heard("h2", "song"), T0 + 1).phrase_id == "song"


def test_reply_to_song_false():
    p = policy(reply_to_song=False)
    assert p.decide(heard("h1", "song"), T0 + 1) is None
    assert p.decide(heard("h2", "call"), T0 + 1).phrase_id == "contact_reply"


@pytest.mark.parametrize("ev", [
    heard(label="call", own_playback=True),
    heard(label="song", own_playback=True),
    heard(label="call", unsure=True),
    heard(label="song", unsure=True),
    heard(label="other"),
    heard(label=None),
])
def test_never_answers_own_playback_unsure_or_other(ev):
    p = policy()
    assert p.decide(ev, T0 + 1) is None
    assert p.pending is None


def test_one_pending_reply_at_a_time():
    p = policy()
    first = p.decide(heard("h1", "call"), T0 + 1)
    assert first is not None
    assert p.decide(heard("h2", "call"), T0 + 2) is None
    assert p.pending is first


def test_min_gap_enforced():
    p = policy(min_gap_s=15.0)
    p.decide(heard("h1"), T0 + 1)
    p.replied(T0 + 2)
    assert p.decide(heard("h2"), T0 + 2 + 14.9) is None
    assert p.pending is None
    r = p.decide(heard("h3"), T0 + 2 + 15.0)
    assert r is not None and r.in_reply_to == "h3"


def test_dropped_does_not_start_gap():
    p = policy()
    p.decide(heard("h1"), T0 + 1)
    p.dropped()
    assert p.pending is None
    assert p.replies == 0
    assert p.last_reply_at is None
    assert p.decide(heard("h2"), T0 + 1.5) is not None


def test_replied_bookkeeping():
    p = policy()
    p.decide(heard("h1"), T0 + 1)
    p.replied(T0 + 3)
    assert p.replies == 1
    assert p.last_reply_at == T0 + 3
    assert p.pending is None


def test_finished_after_max_replies():
    p = policy(max_replies=2, min_gap_s=0.0)
    for i in range(2):
        assert p.finished(T0 + i) is None
        assert p.decide(heard(f"h{i}"), T0 + i) is not None
        p.replied(T0 + i)
    assert "2 replies" in p.finished(T0 + 5)
    assert p.decide(heard("h9"), T0 + 5) is None


def test_finished_after_max_minutes():
    p = policy(max_minutes=1.0)
    assert p.ends_at == T0 + 60
    assert p.finished(T0 + 59.9) is None
    assert "1-minute" in p.finished(T0 + 60)
    assert p.decide(heard("h1"), T0 + 61) is None


def test_delay_within_bounds_and_seeded():
    a = [policy(min_delay_s=0.5, max_delay_s=1.5).decide(heard(), T0).delay_s for _ in range(3)]
    assert all(0.5 <= d <= 1.5 for d in a)
    assert len(set(a)) == 1  # same seed -> same delay


def test_status_shape():
    p = policy(max_replies=7, max_minutes=2.0)
    p.decide(heard(), T0 + 1)
    p.replied(T0 + 2)
    st = p.status()
    assert set(st) == {"replies", "max_replies", "started_at", "ends_at", "settings"}
    assert st["replies"] == 1
    assert st["max_replies"] == 7
    assert st["started_at"] == T0
    assert st["ends_at"] == T0 + 120
    assert st["settings"] == ConversationSettings(max_replies=7, max_minutes=2.0).to_dict()


# -- the app's own turn (opening and calling again after silence) -----------------------

from canary_talk.conversation import OPEN_AFTER_S  # noqa: E402


def _policy(**kw):
    from canary_talk.conversation import ConversationPolicy, ConversationSettings

    return ConversationPolicy(ConversationSettings(**kw), started_at=1000.0, min_gap_s=15.0)


def test_app_opens_with_contact_after_warmup():
    p = _policy()
    assert p.initiative(1000.0 + OPEN_AFTER_S / 2) is None  # detector still learning the room
    r = p.initiative(1000.0 + OPEN_AFTER_S)
    assert r.phrase_id == "contact" and r.in_reply_to is None and r.delay_s == 0.0
    assert p.initiative(1002.0) is None  # one pending at a time


def test_app_opens_with_song():
    p = _policy(open_with="song", song_seconds=5.0)
    r = p.initiative(1001.0)
    assert r.phrase_id == "song" and r.seconds == 5.0


def test_wait_for_bird_never_takes_initiative():
    p = _policy(open_with="none")
    assert p.initiative(1001.0) is None
    assert p.initiative(5000.0) is None


def test_calls_again_only_after_silence():
    p = _policy(prompt_after_s=60.0)
    p.initiative(1001.0)
    p.replied(1003.0)
    assert p.initiative(1050.0) is None  # 47 s since our call
    p.heard({"label": "call", "time": 1040.0, "duration": 0.5, "own_playback": False})
    assert p.initiative(1090.0) is None  # bird spoke 49.5 s ago
    r = p.initiative(1101.0)
    assert r is not None and r.phrase_id == "contact"


def test_own_playback_and_other_sounds_do_not_count_as_the_bird():
    p = _policy(prompt_after_s=60.0)
    p.initiative(1001.0)
    p.replied(1001.0)
    p.heard({"label": "call", "time": 1050.0, "duration": 0.5, "own_playback": True})
    p.heard({"label": "other", "time": 1055.0, "duration": 0.5, "own_playback": False})
    p.heard({"label": "song", "time": 1056.0, "duration": 1.0, "unsure": True})
    assert p.initiative(1062.0) is not None


def test_prompt_after_zero_means_open_only():
    p = _policy(prompt_after_s=0.0)
    assert p.initiative(1001.0) is not None
    p.replied(1001.0)
    assert p.initiative(9999.0) is None


def test_initiative_respects_limits():
    p = _policy(max_replies=1)
    p.initiative(1001.0)
    p.replied(1001.0)
    assert p.finished(1001.0) and p.initiative(2000.0) is None


def test_opener_settings_validation():
    import pytest
    from canary_talk.conversation import ConversationSettings

    with pytest.raises(ValueError):
        ConversationSettings(open_with="shout").validate()
    for bad in (5.0, 10.0, 601.0, -1.0):
        with pytest.raises(ValueError):
            ConversationSettings(prompt_after_s=bad).validate()
    ConversationSettings(prompt_after_s=0.0).validate()
    ConversationSettings(prompt_after_s=20.0).validate()


def test_agitation_trill_is_not_answered():
    from canary_talk.conversation import ConversationPolicy, ConversationSettings

    p = ConversationPolicy(ConversationSettings(), started_at=0.0)
    h = {"id": "h1", "label": "call", "phrase_id": "agitation_trill", "time": 1.0, "duration": 0.3}
    assert p.decide(h, 2.0) is None
