// English phrase -> canary audio, assembled from real recorded clips.
// Port of the playable subset of canary_talk/synthesize.py:
//   song                   Markov chain over song phrases (clips.json song_model), real gaps
//   contact_call           1-3 calls spaced like real call bouts (call_gaps)
//   single_call_reply      1 call   ("I hear you! I'm over here.")
//   single_call_after_song 1 call   ("I heard your song.")
//   single_call_bout       4-6 calls lonely_gap_s apart ("Is anyone there?")
//   a_phrase               courtship: ~courtship_intro_s of song, A-phrase clips until
//                          a_phrase_target_s, then one closing song phrase
// Output: lead silence, faint pink room tone, 4th-order Butterworth high-pass applied
// forward and backward (zero phase, like sosfiltfilt), peak limited.

import { phraseMap } from './interpret.js';

export const SINGLE_CALL_KINDS = {
  single_call_reply: [1, 1],
  single_call_after_song: [1, 1],
  single_call_bout: [4, 6],
};
export const DEFAULT_SONG_SECONDS = 6.0;

const dbToAmp = (db) => 10 ** (db / 20);

export class UnsupportedPhrase extends Error {}

/** Look up a phrase by id or English text (case/punctuation-insensitive). */
export function findPhrase(query, phrases) {
  const map = phraseMap(phrases);
  if (map.has(query)) return map.get(query);
  const norm = (s) => String(s).toLowerCase().replace(/[^a-z0-9 ]/g, ' ').split(/\s+/).filter(Boolean).join(' ');
  const q = norm(query);
  for (const p of map.values()) if (norm(p.english) === q) return p;
  throw new Error(`Unknown phrase "${query}"`);
}

/** Butterworth high-pass as biquad sections (RBJ cookbook, bilinear transform). */
function butterHighpassSections(order, fc, sr) {
  const sections = [];
  const w0 = (2 * Math.PI * fc) / sr;
  const cosw = Math.cos(w0);
  const sinw = Math.sin(w0);
  for (let k = 0; k < order / 2; k++) {
    const q = 1 / (2 * Math.cos((Math.PI * (2 * k + 1)) / (2 * order)));
    const alpha = sinw / (2 * q);
    const a0 = 1 + alpha;
    sections.push({
      b0: (1 + cosw) / 2 / a0, b1: -(1 + cosw) / a0, b2: (1 + cosw) / 2 / a0,
      a1: (-2 * cosw) / a0, a2: (1 - alpha) / a0,
    });
  }
  return sections;
}

function biquadInPlace(x, s, reverse) {
  let z1 = 0;
  let z2 = 0;
  const n = x.length;
  for (let j = 0; j < n; j++) {
    const i = reverse ? n - 1 - j : j;
    const v = x[i];
    const y = s.b0 * v + z1; // transposed direct form II
    z1 = s.b1 * v - s.a1 * y + z2;
    z2 = s.b2 * v - s.a2 * y;
    x[i] = y;
  }
}

export class Synth {
  /**
   * clipsJson: assets/clips.json; phrases: phrases.json (or a Map/array of phrases);
   * decodedBuffers: Map<clip id, Float32Array> at clipsJson.sample_rate (missing clips are skipped);
   * rng: () => [0, 1)
   */
  constructor(clipsJson, phrases, decodedBuffers, rng = Math.random) {
    this.cfg = clipsJson;
    this.sr = clipsJson.sample_rate || 44100;
    this.phrases = phraseMap(phrases);
    this.rng = rng;
    this.buffers = decodedBuffers instanceof Map ? decodedBuffers : new Map(Object.entries(decodedBuffers || {}));
    const have = (c) => this.buffers.has(c.id) && this.buffers.get(c.id).length > 0;
    const clips = (clipsJson.clips || []).filter(have);
    this.songClips = clips.filter((c) => c.kind === 'song');
    this.callClips = clips.filter((c) => c.kind === 'call');
    this.aPhraseClips = clips.filter((c) => c.kind === 'a_phrase');
    this.songByLabel = new Map();
    for (const c of this.songClips) {
      if (!this.songByLabel.has(c.label)) this.songByLabel.set(c.label, []);
      this.songByLabel.get(c.label).push(c);
    }
    const sm = clipsJson.song_model || {};
    this.starts = sm.starts || {};
    this.transitions = sm.transitions || {};
    this.songGaps = sm.gaps && sm.gaps.length ? sm.gaps : [0.05];
    this.callGaps = clipsJson.call_gaps && clipsJson.call_gaps.length ? clipsJson.call_gaps : [0.9];
    this.lonelyGap = clipsJson.lonely_gap_s || [2.0, 4.0];
    this.aPhraseTarget = clipsJson.a_phrase_target_s ?? 1.5;
    this.courtshipIntro = clipsJson.courtship_intro_s ?? 2.0;
    this._normCache = new Map();
  }

  isSupported(phrase) {
    if (typeof phrase === 'string') phrase = this.phrases.get(phrase);
    if (!phrase) return false;
    const v = phrase.vocalization;
    if (v === 'song') return this.songClips.length > 0;
    if (v === 'contact_call' || v in SINGLE_CALL_KINDS) return this.callClips.length > 0;
    if (v === 'a_phrase') return this.aPhraseClips.length > 0 && this.songClips.length > 0;
    return false;
  }

  // -- random helpers -------------------------------------------------------------
  _int(lo, hi) { return lo + Math.min(hi - lo, Math.floor(this.rng() * (hi - lo + 1))); }
  _choice(arr) { return arr[Math.min(arr.length - 1, Math.floor(this.rng() * arr.length))]; }
  _uniform(lo, hi) { return lo + (hi - lo) * this.rng(); }
  _weighted(counts) {
    const keys = Object.keys(counts);
    const total = keys.reduce((s, k) => s + counts[k], 0);
    let r = this.rng() * total;
    for (const k of keys) {
      r -= counts[k];
      if (r < 0) return k;
    }
    return keys[keys.length - 1];
  }

  // -- clips ----------------------------------------------------------------------
  /** Clip audio normalised to target_rms_dbfs (AAC decoding can shift the level slightly). */
  _clip(c) {
    let a = this._normCache.get(c.id);
    if (!a) {
      const raw = this.buffers.get(c.id);
      let ss = 0;
      for (let i = 0; i < raw.length; i++) ss += raw[i] * raw[i];
      const rms = Math.sqrt(ss / raw.length) || 1e-12;
      const k = dbToAmp(this.cfg.target_rms_dbfs ?? -24) / rms;
      a = new Float32Array(raw.length);
      for (let i = 0; i < raw.length; i++) a[i] = raw[i] * k;
      this._normCache.set(c.id, a);
    }
    return a;
  }

  _silence(seconds) { return new Float32Array(Math.max(0, Math.round(seconds * this.sr))); }

  _nextLabel(current) {
    const allowed = (k) => this.songByLabel.has(k);
    const filter = (counts) => Object.fromEntries(Object.entries(counts || {}).filter(([k, v]) => allowed(k) && v > 0));
    let counts = current ? filter(this.transitions[current]) : {};
    if (!Object.keys(counts).length) counts = filter(this.starts); // song start, dead end, unusable successors
    if (!Object.keys(counts).length) counts = Object.fromEntries([...this.songByLabel.keys()].map((k) => [k, 1]));
    return this._weighted(counts);
  }

  _renderSong(seconds) {
    const parts = [];
    let total = 0;
    let label = null;
    while (total < seconds) {
      label = this._nextLabel(label);
      const clip = this._clip(this._choice(this.songByLabel.get(label)));
      const gap = this._silence(this._choice(this.songGaps));
      parts.push(clip, gap);
      total += (clip.length + gap.length) / this.sr;
    }
    return parts.slice(0, -1);
  }

  _renderCalls([lo, hi] = [1, 3], gaps = null) {
    const parts = [];
    const n = this._int(lo, hi);
    for (let i = 0; i < n; i++) {
      if (i) parts.push(this._silence(gaps ? this._uniform(gaps[0], gaps[1]) : this._choice(this.callGaps)));
      parts.push(this._clip(this._choice(this.callClips)));
    }
    return parts;
  }

  _renderCourtship() {
    const parts = this._renderSong(this.courtshipIntro);
    parts.push(this._silence(this._choice(this.songGaps)));
    let total = 0;
    while (total < this.aPhraseTarget) { // consecutive A-phrase clips form one long phrase
      const clip = this._clip(this._choice(this.aPhraseClips));
      parts.push(clip);
      total += clip.length / this.sr;
    }
    parts.push(this._silence(this._choice(this.songGaps)));
    parts.push(this._clip(this._choice(this.songByLabel.get(this._nextLabel(null)))));
    return parts;
  }

  _pinkNoise(n) {
    // Paul Kellet's economy pink filter on white noise, scaled to unit RMS.
    const out = new Float32Array(n);
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const w = this.rng() * 2 - 1;
      b0 = 0.99765 * b0 + w * 0.0990460;
      b1 = 0.96300 * b1 + w * 0.2965164;
      b2 = 0.57000 * b2 + w * 1.0526913;
      const v = b0 + b1 + b2 + w * 0.1848;
      out[i] = v;
      ss += v * v;
    }
    const k = 1 / (Math.sqrt(ss / Math.max(1, n)) + 1e-12);
    for (let i = 0; i < n; i++) out[i] *= k;
    return out;
  }

  /** Mono Float32Array at this.sr, peak-limited to output_peak_dbfs. Throws UnsupportedPhrase. */
  render(phraseOrId, seconds = DEFAULT_SONG_SECONDS) {
    const phrase = typeof phraseOrId === 'string' ? findPhrase(phraseOrId, this.phrases) : phraseOrId;
    if (!this.isSupported(phrase)) {
      throw new UnsupportedPhrase(`"${phrase.english}" is not available yet: there are no recordings of this sound in the app.`);
    }
    let parts;
    const v = phrase.vocalization;
    if (v === 'song') parts = this._renderSong(seconds || DEFAULT_SONG_SECONDS);
    else if (v === 'a_phrase') parts = this._renderCourtship();
    else if (v in SINGLE_CALL_KINDS) {
      const n = SINGLE_CALL_KINDS[v];
      parts = this._renderCalls(n, n[1] > 1 ? this.lonelyGap : null);
    } else parts = this._renderCalls();

    const lead = this._silence(this.cfg.lead_silence_s ?? 0.2);
    const all = [lead, ...parts, lead];
    const n = all.reduce((s, p) => s + p.length, 0);
    const audio = new Float64Array(n);
    let pos = 0;
    for (const p of all) {
      audio.set(p, pos);
      pos += p.length;
    }
    // Faint room tone: no digital silence in the gaps (as in the Python version).
    const noise = this._pinkNoise(n);
    const tone = dbToAmp(this.cfg.room_tone_dbfs ?? -70);
    for (let i = 0; i < n; i++) audio[i] += noise[i] * tone;
    // Zero-phase high-pass: forward then backward through each section.
    const sections = butterHighpassSections(4, this.cfg.highpass_hz ?? 700, this.sr);
    for (const s of sections) biquadInPlace(audio, s, false);
    for (const s of sections) biquadInPlace(audio, s, true);
    let peak = 0;
    for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(audio[i]));
    const limit = dbToAmp(this.cfg.output_peak_dbfs ?? -3);
    const k = peak > limit ? limit / peak : 1;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = audio[i] * k;
    return out;
  }
}
