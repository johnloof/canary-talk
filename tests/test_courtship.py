import numpy as np
import pytest

from canary_talk.courtship import (
    MAX_FMIN_HZ, MIN_BANDWIDTH_HZ, MIN_CONSISTENCY, MIN_DEPTH_DB, MIN_DURATION_S, MIN_RATE,
    WINDOW_S, PhraseStats, find_a_phrases, periodicity, phrase_stats, sweep_span,
)

SR = 44_100
NOISE = 1e-4


# -- synthetic signals ----------------------------------------------------------------

def sweep(f0, f1, dur, amp=0.1):
    n = int(dur * SR)
    f = np.linspace(f0, f1, n)
    return amp * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.hanning(n)


def two_note():
    gap = np.zeros(int(0.003 * SR))
    return np.concatenate([sweep(5500, 1300, 0.015), gap, sweep(1600, 1400, 0.012)])


def noise(dur, seed=0, sd=NOISE):
    return np.random.default_rng(seed).normal(0, sd, int(dur * SR))


def train(syllable, rate, dur=1.0, seed=0):
    """Syllables every SR/rate samples over dur seconds, on low background noise."""
    x = noise(dur, seed)
    step = SR / rate
    k = 0
    while int(k * step) + len(syllable) <= len(x):
        s = int(k * step)
        x[s:s + len(syllable)] += syllable
        k += 1
    return x.astype("float32")


def a_phrase(dur=1.0, seed=0):
    return train(two_note(), 20.0, dur, seed)


def fast_narrow(dur=1.0, seed=1):
    return train(sweep(4500, 3500, 0.030), 20.0, dur, seed)


def z_like(dur=1.0, seed=2):
    """Long harmonic notes (~0.2 s, 2.7/s) with 40 Hz amplitude ripple."""
    n = int(0.2 * SR)
    t = np.arange(n) / SR
    note = sum(np.sin(2 * np.pi * h * 2000 * t) / h for h in (1, 2, 3))
    note = 0.05 * note * (1 + 0.5 * np.sin(2 * np.pi * 40 * t)) * np.hanning(n)
    return train(note, 2.7, dur, seed)


# -- phrase_stats / is_a_phrase -------------------------------------------------------

def test_two_note_train_is_a_phrase():
    st = phrase_stats(a_phrase(), SR)
    assert st.is_a_phrase(), st
    assert st.rate == pytest.approx(20.0, rel=0.05)
    assert st.depth_db >= MIN_DEPTH_DB
    assert st.consistency >= MIN_CONSISTENCY
    assert MIN_BANDWIDTH_HZ <= st.bandwidth_hz <= 6000
    assert 800 <= st.fmin_hz <= MAX_FMIN_HZ
    assert st.fmax_hz > st.fmin_hz


@pytest.mark.parametrize("name, audio, failing", [
    ("fast-narrow", lambda: fast_narrow(), "bandwidth"),
    ("wide-slow-6", lambda: train(sweep(6000, 1500, 0.030), 6.0), "rate"),
    ("wide-slow-13", lambda: train(sweep(6000, 1500, 0.030), 13.0), "rate"),
    ("wide-high", lambda: train(sweep(8000, 4000, 0.030), 20.0), "fmin"),
    ("z-like", lambda: z_like(), "depth"),
])
def test_negative_cases_not_a_phrase(name, audio, failing):
    st = phrase_stats(audio(), SR)
    assert not st.is_a_phrase(), (name, st)
    if failing == "bandwidth":
        assert st.bandwidth_hz < MIN_BANDWIDTH_HZ
    elif failing == "rate":
        assert st.rate < MIN_RATE
    elif failing == "fmin":
        assert st.fmin_hz > MAX_FMIN_HZ
    elif failing == "depth":
        assert st.depth_db < MIN_DEPTH_DB or st.consistency < MIN_CONSISTENCY


def test_is_a_phrase_thresholds_inclusive():
    st = PhraseStats(MIN_RATE, MIN_DEPTH_DB, MIN_CONSISTENCY, MIN_BANDWIDTH_HZ, MAX_FMIN_HZ, 6000.0)
    assert st.is_a_phrase()
    assert not PhraseStats(MIN_RATE - 0.1, MIN_DEPTH_DB, MIN_CONSISTENCY, MIN_BANDWIDTH_HZ,
                           MAX_FMIN_HZ, 6000.0).is_a_phrase()
    assert not PhraseStats(MIN_RATE, MIN_DEPTH_DB, MIN_CONSISTENCY, MIN_BANDWIDTH_HZ,
                           MAX_FMIN_HZ + 1, 6000.0).is_a_phrase()


# -- periodicity ----------------------------------------------------------------------

def pulse_train(rate, dur=1.0):
    t = np.arange(int(dur * SR)) / SR
    gate = ((t * rate) % 1.0) < 0.3
    x = 0.1 * np.sin(2 * np.pi * 4000 * t) * gate + noise(dur)
    return x.astype("float32")


def test_periodicity_true_rate_deep_and_consistent():
    depth, cons = periodicity(pulse_train(20.0), SR, 20.0)
    assert depth > MIN_DEPTH_DB
    assert cons > MIN_CONSISTENCY


def test_periodicity_wrong_rate_inconsistent():
    _, cons = periodicity(pulse_train(20.0), SR, 20.0 * 1.37)
    assert cons < MIN_CONSISTENCY


@pytest.mark.parametrize("rate", [0.0, -5.0])
def test_periodicity_nonpositive_rate(rate):
    assert periodicity(pulse_train(20.0), SR, rate) == (0.0, 0.0)


def test_periodicity_too_few_cycles():
    # 0.1 s at 20/s is only 2 cycles
    assert periodicity(pulse_train(20.0, dur=0.1), SR, 20.0) == (0.0, 0.0)


# -- sweep_span -----------------------------------------------------------------------

def test_sweep_span_pure_tone_narrow():
    t = np.arange(int(0.4 * SR)) / SR
    x = 0.1 * np.sin(2 * np.pi * 3000 * t) + noise(0.4)
    bw, lo, hi = sweep_span(x, SR)
    bin_hz = SR / 256
    assert bw < 1000
    assert lo - bin_hz <= 3000 <= hi + bin_hz


def test_sweep_span_wide_sweep():
    x = train(sweep(6000, 1500, 0.030), 20.0, dur=0.4)
    bw, lo, hi = sweep_span(x, SR)
    assert bw >= 0.8 * 4500
    assert lo <= 1500 + 500
    assert hi >= 6000 - 500


def test_sweep_span_noise_does_not_widen_narrow_trill():
    """Regression: broadband background noise used to widen narrow phrases."""
    x = fast_narrow(dur=0.4).astype("float64")
    sig_rms = np.sqrt(np.mean(x ** 2))
    x = x + noise(0.4, seed=7, sd=sig_rms * 10 ** (-10 / 20))
    bw, _, _ = sweep_span(x, SR)
    assert bw < MIN_BANDWIDTH_HZ
    assert not phrase_stats(x, SR).is_a_phrase()


def test_sweep_span_too_short():
    assert sweep_span(np.zeros(100), SR) == (0.0, 0.0, 0.0)


# -- find_a_phrases -------------------------------------------------------------------

def test_find_a_phrases_locates_embedded_phrase():
    """Regression: bounds used to be the union of 0.4 s windows (~0.15-0.35 s overshoot)."""
    x = np.concatenate([noise(0.5, seed=3), a_phrase(1.0), fast_narrow(1.0)]).astype("float32")
    segs = find_a_phrases(x, SR)
    assert len(segs) == 1, segs
    s = segs[0]
    assert s.start == pytest.approx(0.5, abs=0.15)
    assert s.end == pytest.approx(1.5, abs=0.15)
    assert s.duration >= MIN_DURATION_S
    assert s.rate == pytest.approx(20.0, rel=0.05)
    assert s.bandwidth_hz >= MIN_BANDWIDTH_HZ
    assert s.fmin_hz <= MAX_FMIN_HZ


def test_find_a_phrases_none_in_negative_signal():
    x = np.concatenate([noise(0.5, seed=4), fast_narrow(1.0), z_like(1.0)]).astype("float32")
    assert find_a_phrases(x, SR) == []


def test_find_a_phrases_end_of_long_phrase_isolated():
    """A 1.0 s phrase in noise is found once, with roughly the right duration."""
    x = np.concatenate([noise(0.5, seed=3), a_phrase(1.0), noise(0.5, seed=4)]).astype("float32")
    segs = find_a_phrases(x, SR)
    assert len(segs) == 1, segs
    assert segs[0].start == pytest.approx(0.5, abs=0.15)
    assert segs[0].end == pytest.approx(1.5, abs=0.15)


def test_find_a_phrases_short_burst_not_reported():
    """Regression: bounds used to overshoot, so too-short bursts passed MIN_DURATION_S."""
    x = np.concatenate([noise(0.5, seed=5), a_phrase(0.15), noise(0.5, seed=6)]).astype("float32")
    assert find_a_phrases(x, SR) == []


def test_find_a_phrases_short_phrase_bounds():
    x = np.concatenate([noise(0.5, seed=5), a_phrase(0.3), noise(0.5, seed=6)]).astype("float32")
    segs = find_a_phrases(x, SR)
    assert len(segs) == 1
    assert segs[0].start == pytest.approx(0.5, abs=0.1)
    assert segs[0].end == pytest.approx(0.8, abs=0.1)


def test_find_a_phrases_brief_dropout_merged():
    """Regression: a ~60 ms gap inside a phrase must not split it in two."""
    x = np.concatenate([noise(0.3, seed=8), a_phrase(0.8, seed=9), noise(0.06, seed=10),
                        a_phrase(0.8, seed=11), noise(0.3, seed=12)]).astype("float32")
    segs = find_a_phrases(x, SR)
    assert len(segs) == 1, segs
    assert segs[0].start == pytest.approx(0.3, abs=0.15)
    assert segs[0].end == pytest.approx(0.3 + 0.8 + 0.06 + 0.8, abs=0.15)


@pytest.mark.parametrize("dur", [0.0, 0.01, WINDOW_S / 2])
def test_find_a_phrases_short_input_no_crash(dur):
    x = a_phrase(dur) if dur > 0 else np.zeros(0, dtype="float32")
    segs = find_a_phrases(x, SR)
    assert segs == []
