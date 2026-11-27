import numpy as np
import pandas as pd
import pytest

from canary_talk import classify
from canary_talk.classify import Classifier, Prediction, augment, colored_noise, label_event
from canary_talk.features import FEATURE_VERSION, event_features, feature_names

SR = 44_100


@pytest.fixture
def ann():
    rows = [
        (0.0, 1.0, "SIL"),
        (1.0, 2.0, "A"),
        (2.0, 2.5, "B"),
        (2.5, 3.0, "SIL"),
        (3.0, 3.3, "call"),
        (3.3, 4.0, "SIL"),
        (4.0, 4.5, "TRASH"),
        (4.5, 6.0, "SIL"),
    ]
    return pd.DataFrame([dict(wave="w.wav", start=s, end=e, syll=l) for s, e, l in rows])


@pytest.mark.parametrize("start,end,expected", [
    (1.0, 2.5, "song"),     # all song
    (0.9, 2.1, "song"),     # mostly song, a little silence
    (2.9, 3.35, "call"),    # mostly call
    (3.0, 3.3, "call"),
    (0.0, 0.9, "other"),    # silence only
    (0.0, 1.2, "song"),     # mostly silence, but contains 0.2 s of song
    (0.0, 1.05, "other"),   # only 0.05 s of song at the edge: below MIN_VOCAL_OVERLAP_S
    (2.6, 6.0, "call"),     # a call joined with TRASH and silence is still a call
    (4.0, 4.5, "other"),    # TRASH
    (3.9, 4.6, "other"),    # TRASH plus silence
    (10.0, 11.0, "other"),  # outside all annotations
    (2.3, 3.15, "song"),    # song 0.2 s beats call 0.15 s
])
def test_label_event(ann, start, end, expected):
    assert label_event(start, end, ann) == expected


def test_label_event_call_beats_song(ann):
    # call 0.3 s vs song 0.1 s
    assert label_event(2.4, 3.3, ann) == "call"


@pytest.mark.parametrize("kind", ["white", "pink", "brown", "hum"])
def test_colored_noise_unit_rms(kind):
    x = colored_noise(SR // 2, SR, kind, np.random.default_rng(1))
    assert x.dtype == np.float32
    assert len(x) == SR // 2
    assert np.sqrt(np.mean(x.astype(float) ** 2)) == pytest.approx(1.0, rel=1e-3)


def test_colored_noise_spectral_tilt():
    rng = np.random.default_rng(0)
    n = SR

    def low_frac(x):
        p = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / SR)
        return p[f < 500].sum() / p.sum()

    w, p, b = (low_frac(colored_noise(n, SR, k, rng)) for k in ("white", "pink", "brown"))
    assert w < p < b


def _full_scale():
    t = np.arange(SR) / SR
    return np.sin(2 * np.pi * 4000 * t).astype("float32")


@pytest.mark.parametrize("seed", range(10))
def test_augment_never_clips(seed):
    out = augment(_full_scale(), SR, np.random.default_rng(seed))
    assert np.abs(out).max() <= np.float32(0.99)
    assert out.dtype == np.float32


def test_augment_reproducible_and_changes_signal():
    x = _full_scale() * 0.3
    a = augment(x, SR, np.random.default_rng(42))
    b = augment(x, SR, np.random.default_rng(42))
    c = augment(x, SR, np.random.default_rng(43))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.shape == x.shape
    assert not np.allclose(a, x)


# -- Classifier against a tiny model in tmp_path (never touches data/) ---------------


def _tiny_model_path(tmp_path, feature_version=FEATURE_VERSION):
    import joblib
    from sklearn.linear_model import LogisticRegression

    t = np.arange(int(0.3 * SR)) / SR
    rng = np.random.default_rng(0)
    X, y = [], []
    for i in range(6):
        X.append(event_features((0.1 * np.sin(2 * np.pi * (3000 + 200 * i) * t)).astype("float32"), SR))
        y.append("song")
        X.append(event_features(rng.normal(0, 0.1, len(t)).astype("float32"), SR))
        y.append("other")
    model = LogisticRegression(max_iter=2000).fit(np.array(X), y)
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "meta": {"feature_version": feature_version,
                                          "feature_names": feature_names(),
                                          "classes": list(model.classes_)}}, path)
    return path


def test_classifier_predict(tmp_path):
    clf = Classifier(_tiny_model_path(tmp_path))
    t = np.arange(int(0.3 * SR)) / SR
    pred = clf.predict((0.1 * np.sin(2 * np.pi * 3500 * t)).astype("float32"), SR)
    assert isinstance(pred, Prediction)
    assert pred.label in classify.CLASSES
    assert set(pred.probabilities) == {"song", "other"}
    assert sum(pred.probabilities.values()) == pytest.approx(1.0)
    assert pred.confidence == max(pred.probabilities.values())
    assert pred.label == "song"


def test_classifier_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        Classifier(tmp_path / "nope.joblib")


def test_classifier_rejects_old_features(tmp_path):
    with pytest.raises(RuntimeError):
        Classifier(_tiny_model_path(tmp_path, feature_version=FEATURE_VERSION - 1))


@pytest.mark.parametrize("rt60", [0.2, 0.5, 0.8])
def test_room_impulse_response_decay(rt60):
    from canary_talk.classify import room_impulse_response

    sr = 44_100
    h = room_impulse_response(sr, rt60, np.random.default_rng(0)).astype(float)
    assert np.isclose(np.sum(h ** 2), 1.0, atol=1e-4)
    assert abs(h[0]) == np.abs(h).max()  # direct sound is the strongest tap
    # Schroeder backward integration: energy decay curve; fit -5..-25 dB, extrapolate to -60.
    edc = 10 * np.log10(np.cumsum((h[1:] ** 2)[::-1])[::-1] / np.sum(h[1:] ** 2))
    t = np.arange(len(edc)) / sr
    sel = (edc <= -5) & (edc >= -25)
    slope = np.polyfit(t[sel], edc[sel], 1)[0]
    assert abs(-60 / slope - rt60) / rt60 < 0.25
