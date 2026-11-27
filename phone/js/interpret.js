// Map a classifier prediction (plus call shape and situation) to an English phrase.
// Port of canary_talk/interpret.py (the reference). Constants come from
// params.json "interpret" when given, else the Python defaults below.
//
// Song: "song", or "Look at me!" when it contains a courtship A-phrase.
// Calls:
//  - repeated call (3-5 very short notes)  -> "Something's not right!" (agitation)
//  - single call: the situation decides:
//      just after the app called            -> "I hear you! I'm over here."
//      just after a song (app's or bird's)  -> "I heard your song."
//      several calls in a minute, no answer -> "Is anyone there? I'm all alone."
//      otherwise                            -> "I'm here! Where are you?"

export const DEFAULTS = Object.freeze({
  min_confidence: 0.6,
  answer_window_s: 5.0,
  song_reply_window_s: 5.0,
  lonely_window_s: 60.0,
  lonely_min_calls: 4,
  call_notes: {
    contact: "could also mean \"I'm uneasy\": it's the same call",
    contact_reply: "answering the app's call",
    song_reply: 'right after a song',
    lonely_contact: 'calling again and again with no answer',
    agitation_trill: 'a repeated call: excited or alarmed',
  },
  single_call_phrases: ['contact', 'contact_reply', 'song_reply', 'lonely_contact'],
});

export const COURTSHIP_PHRASE_ID = 'courtship_a_phrase';
const LABEL_TO_PHRASE = { song: 'song', call: 'contact' };
const SINGLE_CALLS_MAX = 50; // deque(maxlen=50)

function config(cfg) {
  return { ...DEFAULTS, ...(cfg || {}) };
}

/** phrases: Map(id -> phrase), plain object keyed by id, or phrases.json ({phrases: [...]}) / array. */
export function phraseMap(phrases) {
  if (phrases instanceof Map) return phrases;
  if (Array.isArray(phrases)) return new Map(phrases.map((p) => [p.id, p]));
  if (phrases && Array.isArray(phrases.phrases)) return new Map(phrases.phrases.map((p) => [p.id, p]));
  return new Map(Object.entries(phrases || {}));
}

/** Recent sounds (the bird's and the app's), for situation-dependent captions. */
export class Context {
  constructor(cfg) {
    this.cfg = config(cfg);
    this.appCallEnd = null;
    this.songEnd = null;
    this.appSaidAt = null;
    this.singleCalls = [];
  }

  said(vocalization, start, duration) {
    const end = start + duration;
    this.appSaidAt = start;
    if (vocalization === 'song' || vocalization === 'a_phrase') this.songEnd = end;
    else this.appCallEnd = end;
  }

  heard(label, start, duration, ownPlayback = false) {
    if (ownPlayback) return;
    if (label === 'song') this.songEnd = start + duration;
  }

  singleCallPhrase(start) {
    const c = this.cfg;
    this.singleCalls.push(start);
    if (this.singleCalls.length > SINGLE_CALLS_MAX) this.singleCalls.shift();
    if (this.appCallEnd !== null && start - this.appCallEnd >= 0 && start - this.appCallEnd <= c.answer_window_s) {
      return 'contact_reply';
    }
    if (this.songEnd !== null && start - this.songEnd >= 0 && start - this.songEnd <= c.song_reply_window_s) {
      return 'song_reply';
    }
    const recent = this.singleCalls.filter((t) => start - t <= c.lonely_window_s);
    const unanswered = this.appSaidAt === null || start - this.appSaidAt > c.lonely_window_s;
    if (recent.length >= c.lonely_min_calls && unanswered) return 'lonely_contact';
    return 'contact';
  }
}

const pct = (v) => `${Math.round(v * 100)}%`;

/** Caption text, as Interpretation.text in Python. */
function captionText(pred, phrase, aPhrases, note, cfg) {
  if (pred.confidence < cfg.min_confidence) {
    const top = Object.entries(pred.probabilities || {})
      .sort((a, b) => b[1] - a[1]) // stable: ties keep class order, like Python's sorted
      .slice(0, 2);
    return '(unsure: ' + top.map(([k, v]) => `${k} ${pct(v)}`).join(', ') + ')';
  }
  if (!phrase) return '(not a canary vocalization)';
  let suffix = note ? ` (${note})` : '';
  if (aPhrases && aPhrases.length) {
    const a = aPhrases.reduce((best, x) => (x.duration > best.duration ? x : best), aPhrases[0]);
    suffix = ` (courtship A-phrase: ${a.duration.toFixed(1)}s at ${a.rate.toFixed(0)}/s, `
      + `${(a.bandwidthHz / 1000).toFixed(1)} kHz wide, down to ${(a.fminHz / 1000).toFixed(1)} kHz)`;
  }
  return `"${phrase.english}"${suffix}`;
}

function result(pred, phrase, { tentative = false, aPhrases = [], callShape = null, note = '' } = {}, cfg) {
  return {
    phrase: phrase || null,
    text: captionText(pred, phrase, aPhrases, note, cfg),
    tentative,
    note,
    aPhrases,
    callShape,
  };
}

/**
 * pred: {label, confidence, probabilities}; aPhrases: findAPhrases(); callShape: callShape()
 * (calls only); ctx/start: situation tracking for single-call captions (optional).
 * Returns {phrase|null, text, tentative, note, aPhrases, callShape}.
 */
export function interpret(pred, phrases, aPhrases = [], callShape = null, ctx = null, start = 0.0, cfgIn = null) {
  const cfg = config(cfgIn || (ctx && ctx.cfg));
  const map = phraseMap(phrases);
  if (pred.confidence < cfg.min_confidence) return result(pred, null, {}, cfg);
  if (pred.label === 'song' && aPhrases && aPhrases.length) {
    return result(pred, map.get(COURTSHIP_PHRASE_ID), { aPhrases: [...aPhrases] }, cfg);
  }
  if (pred.label === 'call') {
    let pid;
    if (callShape && callShape.kind === 'repeated') pid = 'agitation_trill';
    else if (ctx) pid = ctx.singleCallPhrase(start);
    else pid = 'contact';
    const phrase = map.get(pid) || map.get('contact') || null;
    return result(pred, phrase, {
      tentative: cfg.single_call_phrases.includes(pid),
      callShape,
      note: (phrase && cfg.call_notes[phrase.id]) || '',
    }, cfg);
  }
  const phraseId = LABEL_TO_PHRASE[pred.label];
  return result(pred, phraseId ? map.get(phraseId) : null, {}, cfg);
}
