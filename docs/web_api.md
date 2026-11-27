# Canary Talk web app: API contract

`canary-talk web` starts a local server (default http://127.0.0.1:8765). All audio
input and output happens on the machine running the server (its microphone and
speakers); the browser is a control panel. Static files are served from
`canary_talk/web/static/` (`index.html`, `app.js`, `style.css`), with no build step.

All JSON. Times are Unix epoch seconds (float). Errors use FastAPI's shape:
`{"detail": "message"}` (plus extra keys where noted).

## REST

### `GET /api/phrases`
```json
[{"id": "contact", "english": "Where are you? I'm here.", "vocalization": "contact_call",
  "evidence": "anecdotal", "notes": "...", "playable": true, "unavailable_reason": null,
  "caution": false, "warning": null, "has_length": false,
  "recognition": "By sound: a call with one note of about 0.2-0.35 s.",
  "sources": ["Lerch et al. 2011, ..."]}]
```
- `playable=false` → `unavailable_reason` explains (e.g. "No recordings of this sound yet").
- `caution=true` → `warning` is a sentence to show prominently; playing needs `confirmed=true`.
- `has_length=true` (song only) → the `seconds` parameter applies (2-20, default 6).
- Order: as in phrases.json.

### `GET /api/status` → Status object
```json
{"mode": "idle" | "listening" | "conversation",
 "listening": false, "recording": false, "session": null,
 "source": "microphone" | "demo: <file name>", "audio_out": true, "playing": false,
 "plays_left": 4, "plays_per_minute": 4, "max_volume": 0.8, "default_volume": 0.5,
 "input_device": null, "output_device": null,
 "conversation": null | {"replies": 0, "max_replies": 20, "started_at": 0.0, "ends_at": 0.0,
                         "settings": {...ConversationSettings}},
 "host_warning": null | "string"}
```

### `GET /api/devices`
```json
{"inputs":  [{"index": 0, "name": "MacBook Pro Microphone", "default": true}],
 "outputs": [{"index": 1, "name": "MacBook Pro Speakers", "default": true}]}
```
Empty lists (plus `"error": "..."`) if audio devices can't be queried.

### `POST /api/devices` `{"input_device": int|null, "output_device": int|null}` → Status
Only allowed while idle (409 otherwise).

### `POST /api/speak`
Request:
```json
{"phrase_id": "song", "volume": 0.5, "seconds": 6.0, "confirmed": false,
 "target": "bird" | "preview"}
```
- `target="preview"`: renders audio only for the browser (nothing plays on the
  speakers, no rate limit, no confirmation needed). Response
  `{"ok": true, "audio_url": "/audio/preview/<token>.wav", "duration": 6.4}`.
- `target="bird"`: plays on the server's speakers. Response
  `{"ok": true, "said": <Said event>}`.
- Errors: 400 unknown/unplayable phrase or bad volume/seconds;
  409 `{"detail": "...", "needs_confirmation": true}` if caution and not confirmed;
  429 `{"detail": "...", "retry_after": 12.3}` rate-limited;
  409 `{"detail": "..."}` if something is already playing.

### `POST /api/listen/start` `{"record": true}` → Status
Starts the microphone (or demo file), captions every sound. `record=true` saves
the bird's sounds as Teach-mode clips (non-canary sounds are not saved).
409 if already listening.

### `POST /api/listen/stop` → Status (also ends a conversation)

### `GET /api/conversation/defaults` → ConversationSettings
```json
{"reply_to_calls": true, "reply_to_song": true,
 "courtship_reply": "song" | "none" | "courtship",
 "volume": 0.4, "min_delay_s": 0.8, "max_delay_s": 2.0,
 "song_seconds": 4.0, "max_replies": 20, "max_minutes": 10, "record": true,
 "open_with": "contact" | "song" | "none", "prompt_after_s": 60}
```

### `POST /api/conversation/start` `{...ConversationSettings, "confirmed": bool}` → Status
Starts listening if needed. Unless `open_with="none"`, the app speaks first (about 1 s
after start) and calls again after `prompt_after_s` seconds of silence from the bird
(0 = never; otherwise 20-600). Then it replies to the bird automatically. App-initiated
plays are `said` events with `reason="conversation"` and `in_reply_to=null`.
`courtship_reply="courtship"` requires `confirmed=true` (409 with
`needs_confirmation: true` otherwise). 400 on invalid settings.

### `POST /api/conversation/stop` → Status (keeps listening)
### `POST /api/stop` → Status (stops playback, conversation and listening)

### Audio files (`audio/wav`)
- `/audio/preview/<token>.wav`, `/audio/said/<file>.wav`, `/audio/clips/<session>/clips/<file>.wav`
  (always use the URLs given in responses/events rather than building them)

## WebSocket `/ws`
Server → client JSON messages. On connect the server sends a `status` message
and the last 50 `heard`/`said` events (oldest first) so a reload restores the feed.

```json
{"type": "status", ...Status}

{"type": "heard", "id": "h17", "time": 1764100000.1, "duration": 0.42,
 "label": "song" | "call" | "other", "confidence": 0.97,
 "text": "\"Where are you? I'm here.\" (best guess: call type unknown)",
 "phrase_id": "contact" | null, "english": "Where are you? I'm here." | null,
 "tentative": true, "unsure": false,
 "courtship": null | {"duration": 0.9, "rate": 21.0, "bandwidth_hz": 4300, "fmin_hz": 1000},
 "clip_url": "/audio/clips/<session>/clips/00012.wav" | null,
 "own_playback": false,
 "call_type": null | {"kind": "single" | "repeated" | "unclear", "notes": 1, "note_ms": 270, "gap_ms": null}}

{"type": "said", "id": "s4", "time": 1764100002.0, "phrase_id": "contact",
 "english": "Where are you? I'm here.", "duration": 1.9,
 "reason": "manual" | "conversation", "in_reply_to": "h17" | null,
 "audio_url": "/audio/said/s4.wav"}

{"type": "notice", "level": "info" | "warning" | "error", "message": "..."}
```
- `own_playback=true`: the microphone picked up the app's own playback; shown
  dimmed, never answered.
- `unsure=true`: confidence below the caption threshold; `text` starts with "(unsure".
- Events with `label="other"` are sent too (UI may hide them by default).
