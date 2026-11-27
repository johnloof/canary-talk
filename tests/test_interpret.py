import pytest

from canary_talk.classify import Prediction
from canary_talk.interpret import MIN_CONFIDENCE, interpret
from canary_talk.vocabulary import load_phrases


@pytest.fixture(scope="module")
def phrases():
    return load_phrases()


def _pred(label, conf):
    rest = (1 - conf) / 2
    probs = {c: (conf if c == label else rest) for c in ("song", "call", "other")}
    return Prediction(label, conf, probs)


def test_low_confidence_is_unsure(phrases):
    it = interpret(Prediction("song", 0.45, {"song": 0.45, "call": 0.40, "other": 0.15}), phrases)
    assert it.phrase is None
    assert it.text.startswith("(unsure")
    assert "song 45%" in it.text and "call 40%" in it.text
    assert "other" not in it.text  # only the top two


def test_other_is_not_canary(phrases):
    it = interpret(_pred("other", 0.9), phrases)
    assert it.phrase is None
    assert it.text == "(not a canary vocalization)"


def test_call_maps_to_contact_tentative(phrases):
    it = interpret(_pred("call", 0.8), phrases)
    assert it.phrase == phrases["contact"]
    assert it.tentative
    assert it.text.startswith(f'"{phrases["contact"].english}"')
    assert "uneasy" in it.text  # single calls can mean either; the caption says so


def test_song_maps_to_song_phrase(phrases):
    it = interpret(_pred("song", 0.95), phrases)
    assert it.phrase == phrases["song"]
    assert not it.tentative
    assert it.text == f'"{phrases["song"].english}"'


def test_confidence_threshold_boundary(phrases):
    assert interpret(_pred("song", MIN_CONFIDENCE), phrases).phrase == phrases["song"]
    assert interpret(_pred("song", MIN_CONFIDENCE - 0.01), phrases).text.startswith("(unsure")


# -- courtship A-phrases ----------------------------------------------------------------

from canary_talk.courtship import APhrase  # noqa: E402
from canary_talk.interpret import COURTSHIP_PHRASE_ID  # noqa: E402


def _a_phrases():
    return [APhrase(start=0.2, end=0.8, rate=17.0, bandwidth_hz=4000.0, fmin_hz=1300.0),
            APhrase(start=1.0, end=2.5, rate=19.0, bandwidth_hz=4300.0, fmin_hz=1200.0)]


def test_song_with_a_phrase_is_courtship(phrases):
    it = interpret(_pred("song", 0.9), phrases, _a_phrases())
    assert COURTSHIP_PHRASE_ID == "courtship_a_phrase"
    assert it.phrase == phrases["courtship_a_phrase"]
    assert it.phrase.english == "Look at me!"
    assert not it.tentative
    assert it.a_phrases == _a_phrases()
    assert it.text.startswith('"Look at me!"')
    assert "courtship A-phrase" in it.text
    assert "19/s" in it.text  # the longest segment's rate
    assert "1.5s" in it.text


def test_song_with_empty_a_phrases_is_song(phrases):
    it = interpret(_pred("song", 0.9), phrases, [])
    assert it.phrase == phrases["song"]
    assert it.text == f'"{phrases["song"].english}"'


def test_call_with_a_phrases_is_still_contact(phrases):
    it = interpret(_pred("call", 0.9), phrases, _a_phrases())
    assert it.phrase == phrases["contact"]
    assert it.tentative
    assert "courtship" not in it.text


def test_low_confidence_with_a_phrases_is_unsure(phrases):
    it = interpret(_pred("song", MIN_CONFIDENCE - 0.1), phrases, _a_phrases())
    assert it.phrase is None
    assert it.text.startswith("(unsure")


# -- call shapes and situations ---------------------------------------------------------

from canary_talk.calltype import CallShape  # noqa: E402
from canary_talk.interpret import ANSWER_WINDOW_S, LONELY_MIN_CALLS, Context  # noqa: E402

SINGLE = CallShape("single", 1, 270.0, None)
REPEATED = CallShape("repeated", 4, 25.0, 45.0)


def test_repeated_call_is_agitation(phrases):
    it = interpret(_pred("call", 0.9), phrases, call_shape=REPEATED, context=Context(), start=10.0)
    assert it.phrase.id == "agitation_trill" and not it.tentative
    assert "repeated call" in it.text


def test_single_call_answering_the_app(phrases):
    ctx = Context()
    ctx.said("contact_call", start=100.0, duration=0.5)
    it = interpret(_pred("call", 0.9), phrases, call_shape=SINGLE, context=ctx, start=100.5 + ANSWER_WINDOW_S - 1)
    assert it.phrase.id == "contact_reply"
    it = interpret(_pred("call", 0.9), phrases, call_shape=SINGLE, context=ctx, start=100.5 + ANSWER_WINDOW_S + 5)
    assert it.phrase.id != "contact_reply"


def test_single_call_after_song(phrases):
    ctx = Context()
    ctx.heard("song", start=50.0, duration=4.0)
    assert interpret(_pred("call", 0.9), phrases, call_shape=SINGLE, context=ctx, start=55.0).phrase.id == "song_reply"
    ctx2 = Context()
    ctx2.heard("song", start=50.0, duration=4.0, own_playback=True)  # our own playback doesn't count as the bird's song
    assert interpret(_pred("call", 0.9), phrases, call_shape=SINGLE, context=ctx2, start=55.0).phrase.id == "contact"


def test_many_unanswered_calls_are_lonely(phrases):
    ctx = Context()
    ids = [interpret(_pred("call", 0.9), phrases, call_shape=SINGLE, context=ctx, start=10.0 * k).phrase.id
           for k in range(LONELY_MIN_CALLS)]
    assert ids[:-1] == ["contact"] * (LONELY_MIN_CALLS - 1)
    assert ids[-1] == "lonely_contact"
    ctx.said("contact_call", start=35.0, duration=0.5)  # the app answered within the minute -> not lonely
    assert interpret(_pred("call", 0.9), phrases, call_shape=SINGLE, context=ctx, start=48.0).phrase.id == "contact"
