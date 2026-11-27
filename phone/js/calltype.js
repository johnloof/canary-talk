// Single vs repeated calls by counting notes: port of canary_talk/calltype.py.

import { sosfiltfilt, pairwiseSum, convolveSame3 } from "./dsp.js";

/** (start_ms, end_ms) of the notes in a call (calltype.note_spans). */
export function noteSpans(audio, sr, params) {
  const cp = params.calltype;
  if (audio.length < 64) return [];
  const rp = params.rates[String(sr)];
  if (!rp) throw new Error(`no parameters for sample rate ${sr}`);
  // Python converts to float64 before filtering, so the odd extension is in float64.
  const band = sosfiltfilt(rp.bandpass, audio, false);
  const hop = Math.max(1, Math.trunc(0.001 * sr));
  const n = Math.floor(band.length / hop);
  if (n < cp.min_note_ms || n < 3) return []; // no span can reach min_note_ms frames
  const power = new Float64Array(n), sq = new Float64Array(hop);
  for (let i = 0; i < n; i++) {
    const o = i * hop;
    for (let j = 0; j < hop; j++) { const v = band[o + j]; sq[j] = v * v; }
    power[i] = pairwiseSum(sq, 0, hop) / hop;
  }
  if (cp.smooth_ms !== 3) throw new Error("calltype: only smooth_ms = 3 is implemented");
  const sm = convolveSame3(power);
  const env = new Float64Array(n);
  let mx = -Infinity;
  for (let i = 0; i < n; i++) { env[i] = 10 * Math.log10(sm[i] + 1e-20); if (env[i] > mx) mx = env[i]; }
  const thr = mx - cp.drop_db;
  const spans = [];
  let i = 0;
  while (i < n) {
    if (env[i] > thr) {
      let j = i;
      while (j < n && env[j] > thr) j++;
      if (spans.length && i - spans[spans.length - 1][1] <= cp.bridge_ms) spans[spans.length - 1][1] = j;
      else spans.push([i, j]);
      i = j;
    } else {
      i++;
    }
  }
  return spans.filter(([s, e]) => e - s >= cp.min_note_ms);
}

function medianNum(a) {
  const s = a.slice().sort((x, y) => x - y), h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
}

/** calltype.call_shape -> {kind, notes, noteMs, gapMs} */
export function callShape(audio, sr, params) {
  const cp = params.calltype;
  const spans = noteSpans(audio, sr, params);
  if (!spans.length) return { kind: "unclear", notes: 0, noteMs: 0.0, gapMs: null };
  const durs = spans.map(([s, e]) => e - s);
  const gaps = [];
  for (let k = 0; k < spans.length - 1; k++) gaps.push(spans[k + 1][0] - spans[k][1]);
  const noteMs = medianNum(durs);
  const gapMs = gaps.length ? medianNum(gaps) : null;
  let kind;
  if (cp.repeated_min_notes <= spans.length && spans.length <= cp.repeated_max_notes
      && noteMs <= cp.repeated_max_note_ms && gapMs !== null
      && cp.repeated_gap_ms[0] <= gapMs && gapMs <= cp.repeated_gap_ms[1]) kind = "repeated";
  else if (spans.length === 1 && cp.single_note_ms[0] <= noteMs && noteMs <= cp.single_note_ms[1]) kind = "single";
  else kind = "unclear";
  return { kind, notes: spans.length, noteMs, gapMs };
}
