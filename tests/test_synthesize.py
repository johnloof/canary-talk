import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from canary_talk import synthesize as syn
from canary_talk.vocabulary import load_phrases

SR = 44_100


def _bank(tmp_path):
    """Two fake recordings: song A->B->A (+ a noisy C), and a call bout."""
    rows = []

    def clip(label, wave, start, dur, snr=40.0, peak=-6.0, amp=0.1):
        rel = f"{label}/{wave}_{int(start * 1000)}.wav"
        (tmp_path / label).mkdir(exist_ok=True)
        t = np.arange(int(dur * SR)) / SR
        sf.write(tmp_path / rel, (amp * np.sin(2 * np.pi * 3000 * t)).astype("float32"), SR)
        rows.append(dict(clip_path=rel, label=label, vocalization="call" if label == "call" else "song",
                         source_wave=wave, start=start, end=start + dur, duration=dur,
                         sample_rate=SR, rms_dbfs=-20, peak_dbfs=peak, snr_db=snr))

    for i in range(6):  # enough clean clips per label to avoid the fallback
        clip("A", f"r{i}", 0.0, 0.5)
        clip("B", f"r{i}", 0.55, 0.4)
        clip("A", f"r{i}", 1.0, 0.5)
        clip("call", f"c{i}", 0.0, 0.3)
        clip("call", f"c{i}", 1.0, 0.3)
    clip("C", "noisy", 0.0, 0.5, snr=5.0)  # only C clip is unclipped but noisy -> fallback keeps it
    clip("D", "bad", 0.0, 0.5, peak=0.0)  # clipped -> always dropped
    return pd.DataFrame(rows)


@pytest.fixture
def synth(tmp_path):
    return syn.Synthesizer(index=_bank(tmp_path), clips_dir=tmp_path, seed=0)


def test_select_clean_drops_clipped_and_keeps_fallback(synth):
    labels = set(synth.index["label"])
    assert "D" not in labels
    assert "C" in labels  # fallback: best available clip for a label with no clean ones


def test_song_model_learns_real_order_and_gaps(synth):
    model = synth.song_model
    assert model.transitions["A"] == {"B": 6}
    assert model.transitions["B"] == {"A": 6}
    assert np.allclose(model.gaps, 0.05)


def test_render_song(synth):
    audio = synth.render("song", seconds=3.0)
    assert audio.dtype == np.float32
    assert len(audio) / SR >= 3.0
    assert np.max(np.abs(audio)) <= 10 ** (syn.OUTPUT_PEAK_DBFS / 20) + 1e-6


def test_render_by_english_text(synth):
    audio = synth.render("i'm here!  WHERE are you")
    n_calls = round((len(audio) / SR - 2 * syn.LEAD_SILENCE_S + 0.7) / 1.0)  # 0.3 s calls, 0.7 s gaps
    assert 1 <= n_calls <= 3


def test_unsupported_and_unknown(synth):
    with pytest.raises(syn.UnsupportedPhrase):
        synth.render("alarm")
    with pytest.raises(KeyError):
        synth.render("hello canary")


def test_play_requires_confirmation_and_caps_volume(monkeypatch, tmp_path):
    played = []
    monkeypatch.setattr(syn, "_play_audio", lambda a, sr: played.append(a))
    phrases = load_phrases()
    limiter = syn.PlaybackLimiter(tmp_path / "log.json")
    audio = np.ones(10, dtype="float32")

    with pytest.raises(syn.ConfirmationRequired):
        syn.play(audio, phrases["alarm"], limiter=limiter)
    with pytest.raises(ValueError):
        syn.play(audio, phrases["song"], volume=1.0, limiter=limiter)
    assert not played

    syn.play(audio, phrases["alarm"], confirmed=True, volume=0.5, limiter=limiter)
    assert np.allclose(played[0], 0.5)


def test_rate_limiter_persists_across_instances(tmp_path):
    now = [1000.0]
    path = tmp_path / "log.json"
    for _ in range(syn.MAX_PLAYS_PER_MINUTE):
        syn.PlaybackLimiter(path, clock=lambda: now[0]).check_and_record()
    with pytest.raises(syn.RateLimited):
        syn.PlaybackLimiter(path, clock=lambda: now[0]).check_and_record()
    now[0] += 61
    syn.PlaybackLimiter(path, clock=lambda: now[0]).check_and_record()


def _courtship_df(index, labels):
    return pd.DataFrame({"clip_path": index["clip_path"], "a_phrase": index["label"].isin(labels)})


def test_courtship_unsupported_without_scored_clips(tmp_path):
    index = _bank(tmp_path)
    synth = syn.Synthesizer(index=index, clips_dir=tmp_path, seed=0, courtship=_courtship_df(index, []))
    assert not synth.is_supported(synth.phrases["courtship_a_phrase"])
    with pytest.raises(syn.UnsupportedPhrase, match="build-bank"):
        synth.render("courtship_a_phrase")


def test_courtship_render_contains_a_phrase_block(tmp_path):
    index = _bank(tmp_path)
    synth = syn.Synthesizer(index=index, clips_dir=tmp_path, seed=0, courtship=_courtship_df(index, ["B"]))
    assert synth.is_supported(synth.phrases["courtship_a_phrase"])
    assert set(synth.a_phrase_clips["label"]) == {"B"}
    audio = synth.render("Look at me!")
    # intro song + >= A_PHRASE_TARGET_S of A-phrase clips (0.4 s each -> 4 clips) + closing phrase
    assert len(audio) / SR >= syn.COURTSHIP_INTRO_S + syn.A_PHRASE_TARGET_S


def test_render_has_room_tone_not_digital_silence(synth):
    audio = synth.render("song", seconds=2.0)
    assert np.mean(audio == 0.0) < 0.001
    lead = audio[: int(0.1 * SR)]  # the leading pause is room tone, not loud
    assert 20 * np.log10(np.sqrt(np.mean(lead ** 2))) < syn.ROOM_TONE_DBFS + 3
