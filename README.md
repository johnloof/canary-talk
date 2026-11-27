# Canary Talk

Listens to canary vocalizations and shows a plain-English interpretation, and
plays canary sounds chosen from a list of English phrases.

Canaries don't have words. Their sounds signal a context or state (alarm,
contact, courtship, begging). The app maps sounds to a small set of meanings
with a confidence level; see `canary_talk/phrases.json`.

## Setup

```bash
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/fetch_zenodo.py        # ~856 MB audio + annotations
canary-talk build-bank                # cut ~14k labelled clips; scan them for A-phrases
pytest
canary-talk phrases                   # lists phrases and which are playable
```

## Speak

```bash
canary-talk speak song                          # play ~6 s of assembled song
canary-talk speak "Where are you? I'm here."    # by English text or by id (contact)
canary-talk speak song --seconds 10 --seed 3 --out song.wav   # write a file instead
```

Songs follow phrase order and pauses learned from the real recordings. Only
clips without distortion and with good signal-to-noise are used. Playback is
limited to 4 per minute, digital volume is capped at 0.8 (the default is 0.5),
and caution phrases ask for confirmation (`--yes` skips the question).
Currently playable: `song` and `contact`. The contact sound uses the dataset's
unlabelled calls, so it's a best guess.

## iPhone app (runs entirely on the phone)

`phone/` is a self-contained web app: listening, captions, speaking and
conversation all run in the browser (JavaScript ports of the Python pipeline,
checked against it with test vectors). Nothing is sent anywhere. It's published
with GitHub Pages (`.github/workflows/pages.yml` publishes only `phone/`).

On the iPhone: open the site in Safari, tap **Share → Add to Home Screen**, then
open it from the home screen (works offline after the first visit). Keep the
screen on while it listens, and put the phone near the cage.

Rebuild the phone assets after retraining or changing the vocabulary:

```bash
python scripts/build_phone.py         # phone model, settings, clips, test vectors
python -m http.server 8811            # then open http://127.0.0.1:8811/phone_tests/dsp_test.html
```
Bump `VERSION` in `phone/sw.js` whenever files in `phone/` change, so installed
copies update. The app's spec is in `docs/phone_app.md`.

## Browser app

```bash
canary-talk web --open        # http://127.0.0.1:8765/
```

One page with everything:

- **Speak:** pick a phrase from a drop-down (unavailable ones are listed and
  greyed out), read its warning if it has one and tick "I understand", set the
  volume, then *Preview here* (only you hear it, in the browser) or *Play to bird*.
- **Listen:** live captions of every sound, with a ▶ button to replay what the
  bird said. Its sounds are saved as Teach-mode clips (non-canary sounds aren't).
- **Conversation:** the app answers your bird by itself: calls with a contact
  call, song with song, courtship with ordinary song unless you choose and confirm
  "Look at me!". It waits until the bird has finished, never answers its own
  playback (the microphone hears the speaker), keeps to 4 plays a minute, and
  stops after a set number of replies or minutes.
- **Stop everything** button, device pickers, and a feed of everything heard and said.

All audio uses the microphone and speakers of the computer running the app; the
browser is a remote control. To use it from a phone on your Wi-Fi:
`canary-talk web --host 0.0.0.0` and open `http://<computer's IP>:8765/`
(there's no login, so only on a network you trust).
For testing without a bird: `canary-talk web --demo-file some.wav --no-audio-out`.
The API is described in `docs/web_api.md`.

## Listen

```bash
python scripts/make_negatives.py      # macOS: speech + synthetic household tones for "other"
canary-talk train                     # ~1.5 min; saves data/models/song_call.joblib
canary-talk listen --list-devices
canary-talk listen                    # live microphone; Ctrl-C to stop
canary-talk listen --file recording.wav --show-other --log heard.csv
```

Each detected sound is labelled song, call or other, then printed with its
English meaning. Long songs are captioned in 5 s chunks. The detector scores
12 frequency bands separately, so tonal calls stand out from broadband noise.
The classifier is trained on one lab canary (plus copies with added noise and
room echo, synthetic speech and household tones), so expect it to be less
accurate on your bird and room until Teach mode (M4).
`python scripts/evaluate_ood.py` measures accuracy on held-out recordings, heavier
noise, echo, and non-canary sounds the model never saw (about 1 min).

## Courtship ("Look at me!")

Song containing a courtship A-phrase ("sexy syllables") is captioned
`song*  "Look at me!"` with its measurements. An A-phrase is a run of syllables
repeated faster than 15/s, each sweeping at least 3 kHz (measured 30 dB below the
peak, as in Suthers et al. 2012) and reaching down to 2.2 kHz or lower
(`canary_talk/courtship.py` documents each threshold and its source).

On the Zenodo recordings it agrees with the annotated class "A" phrases
(97.6% precision, 70% recall; `python scripts/evaluate_courtship.py`) and its
measurements (21/s, 4.1 kHz, down to 1.0 kHz) match published A-syllables.
It only applies to sounds the classifier calls song: on its own it also fires
on clock ticks, ringtones and some speech. Heavy noise makes it miss phrases
rather than invent them.

`canary-talk speak "Look at me!"` plays a short song, ~1.5 s of real A-phrases
found in the clip bank, and a closing phrase. It asks for confirmation first,
because this song can trigger breeding behavior in females.

## Teach mode: your own bird

Every model here learned from one lab canary. Teach mode adapts it to your bird,
microphone and room:

```bash
canary-talk teach record                  # Ctrl-C to stop; saves each detected sound as a clip
canary-talk teach note "cat at window"    # from another terminal: timestamp what's happening
canary-talk teach label                   # least-confident clips first; plays each one
canary-talk teach stats
canary-talk train                         # includes your labels, weighted 5x the lab data
```

While labelling you mark each clip as song, call (with its type: contact, alarm,
begging, female trill, anxiety, scold) or other, whether a song sounded like
courtship, and optional context. Notes within 2 minutes of a clip are shown.
Use headphones, so your bird doesn't hear its own alarm calls replayed.

Privacy: sounds the model is confident aren't canary (usually people talking) are
not saved unless you pass `--keep-other`, and `[d]` deletes a clip while labelling.
Everything stays in `data/teach/` on this machine (git-ignored).

`train` reports accuracy on your clips separately, holding out whole recording
sessions; you need at least two sessions to see how much your labels help.
Call-type labels are stored for the meaning models (milestone 5).

## Data

| Source | Contents | License |
|---|---|---|
| [Zenodo 4736597](https://zenodo.org/record/4736597) | 459 songs (~3 h) from one domestic male; 27 phrase classes + call/SIL/TRASH | CC-BY-4.0 |
| [Dryad TweetyNet canaries](https://datadryad.org/dataset/doi:10.5061/dryad.xgxd254f4) | 3 birds, 11.4 GB (not downloaded) | see record |
| [xeno-canto Serinus canaria](https://xeno-canto.org/species/Serinus-canaria) | ~160 wild recordings, tagged song/call/alarm | per recording; API v3 needs a key |

Raw data lives in `data/raw/` and is git-ignored.

## Layout

```
canary_talk/
  config.py      paths, audio constants
  dataset.py     Zenodo annotation loader
  vocabulary.py  English phrase list (phrases.json)
  capture.py     mic input + event detection
  features.py    spectrogram, syllable rate, bandwidth
  classify.py    song/call/other classifier (M5: call types)
  courtship.py   A-phrase (courtship) detector
  interpret.py   vocalization -> English phrase
  soundbank.py   cut clips from dataset audio        (M1)
  synthesize.py  English phrase -> audio playback    (M1)
  teach.py       Teach mode: record + label your own bird
  app.py         CLI: phrases | build-bank | train | listen | speak | teach | web
  live.py        live engine for the web app (listen, record, speak, converse)
  conversation.py  when and how to answer the bird
  web/           FastAPI server + static browser front end
scripts/fetch_zenodo.py  scripts/make_negatives.py
scripts/evaluate_ood.py  scripts/evaluate_courtship.py
```

## Milestones

1. ✅ Clip bank + Speak mode (song and contact call)
2. ✅ Live mic detection and a song / call / other classifier
3. ✅ Courtship A-phrase detection and playback
4. ✅ Teach mode: record and label your own bird (`canary-talk teach`)
5. Train the call-type and meaning models on the combined data
6. ✅ Browser app with speak, listen and conversation modes (`canary-talk web`)
7. ✅ iPhone web app that runs entirely on the phone (`phone/`)

## Bird welfare

Playback is capped in volume and rate. Alarm and courtship sounds require
confirmation, because they can stress a bird or trigger breeding behavior.

Dataset citation: Giraudon, Trouvain, Cazala, Del Negro, Hinaut (2021),
*Labeled songs of domestic canary M1-2016-spring (Serinus canaria)*, Zenodo.
