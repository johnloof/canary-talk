import pytest

from canary_talk.config import ZENODO_ANNOTATIONS
from canary_talk.vocabulary import load_phrases


def test_phrases_load():
    phrases = load_phrases()
    assert "contact" in phrases
    assert phrases["alarm"].playback_caution


@pytest.mark.skipif(not ZENODO_ANNOTATIONS.exists(), reason="run scripts/fetch_zenodo.py first")
def test_annotations_load():
    from canary_talk.dataset import load_annotations, song_phrases

    df = load_annotations()
    assert {"wave", "start", "end", "label", "duration"} <= set(df.columns)
    assert df["wave"].nunique() == 459
    assert song_phrases(df)["label"].nunique() == 27
