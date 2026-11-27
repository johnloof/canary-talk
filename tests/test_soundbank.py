import numpy as np
import pandas as pd
import soundfile as sf

from canary_talk.soundbank import build_clip_bank, load_index, summarize

SR = 44_100


def _make_dataset(tmp_path):
    """One 2 s recording: quiet noise, a 3 kHz 'song' phrase, a 'call', noise."""
    rng = np.random.default_rng(0)
    audio = (rng.normal(0, 0.001, 2 * SR)).astype("float32")
    t = np.arange(int(0.5 * SR)) / SR
    audio[int(0.5 * SR):int(1.0 * SR)] += 0.3 * np.sin(2 * np.pi * 3000 * t)
    audio[int(1.2 * SR):int(1.7 * SR)] += 0.2 * np.sin(2 * np.pi * 5000 * t)

    audio_dir, ann_dir = tmp_path / "audio", tmp_path / "ann"
    audio_dir.mkdir(), ann_dir.mkdir()
    sf.write(audio_dir / "rec1.wav", audio, SR)
    pd.DataFrame(
        {
            "wave": ["rec1.wav"] * 6,
            "start": [0.0, 0.5, 1.0, 1.2, 1.7, 1.99],
            "end": [0.5, 1.0, 1.2, 1.7, 1.99, 2.0],
            "syll": ["SIL", "A", "SIL", "call", "TRASH", "B1"],  # B1 is too short (10 ms)
        }
    ).to_csv(ann_dir / "rec1.csv")
    return ann_dir, audio_dir


def test_build_clip_bank(tmp_path):
    ann_dir, audio_dir = _make_dataset(tmp_path)
    out = tmp_path / "clips"
    index = build_clip_bank(ann_dir, audio_dir, out, progress=False)

    assert sorted(index["label"]) == ["A", "call"]  # SIL/TRASH skipped, short clip dropped
    assert dict(zip(index["label"], index["vocalization"])) == {"A": "song", "call": "call"}
    assert (index["snr_db"] > 30).all()
    for row in index.itertuples():
        clip, sr = sf.read(out / row.clip_path)
        assert sr == SR
        assert abs(clip.size / SR - 0.5) < 1e-3
        assert abs(clip[0]) < 1e-3 and abs(clip[-1]) < 1e-3  # faded edges

    pd.testing.assert_frame_equal(load_index(out), index)
    assert summarize(index).loc["A", "clips"] == 1


def test_rebuild_requires_force(tmp_path):
    ann_dir, audio_dir = _make_dataset(tmp_path)
    out = tmp_path / "clips"
    build_clip_bank(ann_dir, audio_dir, out, progress=False)
    stray = out / "A" / "stale.wav"
    stray.write_bytes(b"")

    build_clip_bank(ann_dir, audio_dir, out, progress=False)  # no-op: index exists
    assert stray.exists()
    build_clip_bank(ann_dir, audio_dir, out, force=True, progress=False)
    assert not stray.exists()
