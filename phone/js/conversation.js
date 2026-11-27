// Conversation policy: decide whether and how to answer what the bird just said.
// Port of canary_talk/conversation.py (the reference). Pure logic, no audio.
//
// - call            -> one call back, "I hear you!"
// - repeated call   -> no reply (excited or alarmed bird; answering could escalate it)
// - song            -> a short song back (countersinging)
// - courtship song  -> ordinary song by default; "Look at me!" only if chosen and confirmed
// - the app opens the conversation (contact call by default, or song, or waits for
//   the bird) and calls again after `prompt_after_s` seconds of silence (0 = never)
// - never answer own playback, non-canary sounds, or unsure sounds
// - one reply at a time; at least minGapS between replies; stops after
//   max_replies or max_minutes.

export const COURTSHIP_REPLIES = ['song', 'none', 'courtship'];
export const OPENERS = ['contact', 'song', 'none'];
export let OPEN_AFTER_S = 1.0; // let the detector learn the room before the first call

const PY_DEFAULTS = Object.freeze({
  reply_to_calls: true,
  reply_to_song: true,
  courtship_reply: 'song',
  volume: 0.4,
  min_delay_s: 0.8,
  max_delay_s: 2.0,
  song_seconds: 4.0,
  max_replies: 20,
  max_minutes: 10.0,
  record: true,
  open_with: 'contact',
  prompt_after_s: 60.0,
});

/** Apply params.json "conversation" (open_after_s; defaults come via defaultSettings). */
export function configureConversation(conv) {
  if (conv && typeof conv.open_after_s === 'number') OPEN_AFTER_S = conv.open_after_s;
}

/** Default settings (params.conversation.defaults if given). */
export function defaultSettings(conv) {
  return { ...PY_DEFAULTS, ...((conv && conv.defaults) || {}) };
}

/** Throws Error with a readable message if the settings are invalid. */
export function validateSettings(s, maxVolume = 0.8) {
  const num = (v) => typeof v === 'number' && Number.isFinite(v);
  for (const k of ['volume', 'min_delay_s', 'max_delay_s', 'song_seconds', 'max_replies', 'max_minutes', 'prompt_after_s']) {
    if (!num(s[k])) throw new Error(`${k} must be a number`);
  }
  if (!COURTSHIP_REPLIES.includes(s.courtship_reply)) {
    throw new Error(`courtship_reply must be one of ${COURTSHIP_REPLIES.join(', ')}`);
  }
  if (!(s.volume > 0 && s.volume <= maxVolume)) throw new Error(`volume must be in (0, ${maxVolume}]`);
  if (!(s.min_delay_s >= 0 && s.min_delay_s <= s.max_delay_s && s.max_delay_s <= 10)) {
    throw new Error('need 0 <= min_delay_s <= max_delay_s <= 10');
  }
  if (!(s.song_seconds >= 2 && s.song_seconds <= 20)) throw new Error('song_seconds must be 2-20');
  if (!(Number.isInteger(s.max_replies) && s.max_replies >= 1 && s.max_replies <= 200)) {
    throw new Error('max_replies must be 1-200');
  }
  if (!(s.max_minutes >= 0.5 && s.max_minutes <= 120)) throw new Error('max_minutes must be 0.5-120');
  if (!OPENERS.includes(s.open_with)) throw new Error(`open_with must be one of ${OPENERS.join(', ')}`);
  if (!(s.prompt_after_s === 0 || (s.prompt_after_s >= 20 && s.prompt_after_s <= 600))) {
    throw new Error('prompt_after_s must be 0 (never) or 20-600');
  }
}

export const needsConfirmation = (s) => s.courtship_reply === 'courtship';

/** Python's f"{x:g}" for the numbers we show (integers without ".0"). */
const g = (x) => String(Number(x.toPrecision(6)));

export class ConversationPolicy {
  /** Reply = {phraseId, delayS, inReplyTo: string|null, seconds: number|null} */
  constructor(settings, startedAt, minGapS = 15.0, rng = Math.random) {
    this.settings = { ...settings };
    this.startedAt = startedAt;
    this.minGapS = minGapS;
    this.rng = rng;
    this.replies = 0;
    this.lastReplyAt = null;
    this.pending = null;
    this.opened = false;
    this.lastBirdAt = null; // last canary sound heard (not our own playback)
  }

  get endsAt() {
    return this.startedAt + this.settings.max_minutes * 60.0;
  }

  /** Why the conversation is over, or null if it should continue. */
  finished(now) {
    if (this.replies >= this.settings.max_replies) return `reached the limit of ${this.settings.max_replies} replies`;
    if (now >= this.endsAt) return `reached the ${g(this.settings.max_minutes)}-minute limit`;
    return null;
  }

  choosePhrase(heard) {
    if (heard.own_playback || heard.unsure) return null;
    const label = heard.label;
    if (label === 'call') {
      if (heard.phrase_id === 'agitation_trill') return null; // don't answer an excited/alarmed bird
      return this.settings.reply_to_calls ? 'contact_reply' : null;
    }
    if (label === 'song') {
      if (heard.courtship) {
        return { song: 'song', none: null, courtship: 'courtship_a_phrase' }[this.settings.courtship_reply] ?? null;
      }
      return this.settings.reply_to_song ? 'song' : null;
    }
    return null;
  }

  /** A reply to schedule for this heard event, or null. */
  decide(heard, now) {
    if (this.pending !== null || this.finished(now)) return null;
    const phrase = this.choosePhrase(heard);
    if (phrase === null) return null;
    if (this.lastReplyAt !== null && now - this.lastReplyAt < this.minGapS) return null;
    const s = this.settings;
    const delay = s.min_delay_s + (s.max_delay_s - s.min_delay_s) * this.rng();
    const reply = { phraseId: phrase, delayS: delay, inReplyTo: heard.id, seconds: phrase === 'song' ? s.song_seconds : null };
    this.pending = reply;
    return reply;
  }

  /** Track when the bird last made a (canary) sound. */
  heard(heard) {
    if (!heard.own_playback && !heard.unsure && (heard.label === 'song' || heard.label === 'call')) {
      this.lastBirdAt = Number(heard.time || 0) + Number(heard.duration || 0);
    }
  }

  /** The app's own turn: open the conversation, or call again after a silence. */
  initiative(now) {
    const s = this.settings;
    if (this.pending !== null || this.finished(now) || s.open_with === 'none') return null;
    if (this.lastReplyAt !== null && now - this.lastReplyAt < this.minGapS) return null;
    const phrase = s.open_with;
    if (!this.opened) {
      if (now - this.startedAt < OPEN_AFTER_S) return null;
      this.opened = true;
    } else {
      if (s.prompt_after_s <= 0) return null;
      const last = Math.max(...[this.startedAt, this.lastReplyAt, this.lastBirdAt].filter((t) => t !== null));
      if (now - last < s.prompt_after_s) return null;
    }
    const reply = { phraseId: phrase, delayS: 0.0, inReplyTo: null, seconds: phrase === 'song' ? s.song_seconds : null };
    this.pending = reply;
    return reply;
  }

  /** The pending reply was played. */
  replied(now) {
    this.replies += 1;
    this.lastReplyAt = now;
    this.pending = null;
  }

  /** The pending reply was not played (busy, rate-limited, stopped...). */
  dropped() {
    this.pending = null;
  }

  status() {
    return {
      replies: this.replies,
      max_replies: this.settings.max_replies,
      started_at: this.startedAt,
      ends_at: this.endsAt,
      settings: { ...this.settings },
    };
  }
}
