import numpy as np
import pytest

from canary_talk.calltype import call_shape

SR = 44_100


def note(ms, f0=3500.0, f1=5000.0):
    t = np.arange(int(ms / 1000 * SR)) / SR
    f = f0 + (f1 - f0) * t / max(t[-1], 1e-9)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.hanning(len(t))


def build(parts, seed=0):
    rng = np.random.default_rng(seed)
    x = [rng.normal(0, 1e-4, int(0.05 * SR))]
    for ms, gap in parts:
        x += [0.1 * note(ms), rng.normal(0, 1e-4, int(gap / 1000 * SR))]
    return np.concatenate(x).astype("float32")


@pytest.mark.parametrize("ms", [200, 275, 350])
def test_single_call(ms):
    s = call_shape(build([(ms, 50)]), SR)
    assert s.kind == "single" and s.notes == 1


@pytest.mark.parametrize("n,ms,gap", [(3, 25, 45), (4, 25, 45), (5, 30, 60)])
def test_repeated_call_matches_lerch_description(n, ms, gap):
    """Lerch et al. 2011: 3-5 very brief events (~25 ms) separated by ~45 ms silences."""
    s = call_shape(build([(ms, gap)] * n), SR)
    assert s.kind == "repeated" and s.notes == n
    assert s.gap_ms == pytest.approx(gap, abs=15)


@pytest.mark.parametrize("parts", [
    [(130, 15), (130, 50)],  # two-note call (common in the lab bird): neither type
    [(40, 15)] * 10,  # fast song-like run: too many notes, gaps too short
    [(3, 50)],  # a click
])
def test_other_shapes_are_unclear(parts):
    assert call_shape(build(parts), SR).kind == "unclear"


def test_silence_and_tiny_input():
    assert call_shape(np.zeros(SR // 2, dtype="float32"), SR).kind == "unclear"
    assert call_shape(np.zeros(10, dtype="float32"), SR).kind == "unclear"
