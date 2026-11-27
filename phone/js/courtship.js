// Courtship "A-phrase" detector: port of canary_talk/courtship.py.

import {
  getRealFFT, hannSymmetric, percentileSelect, medianSelect, medianSorted, convolveSame3, pairwiseSum, pairwiseSumF32,
  pyFloorDiv, interpUniform, F32_1E_20,
} from "./dsp.js";
import { repetitionRate } from "./features.js";

const fround = Math.fround;
const _winCache = new Map();
function hannS(n) {
  let w = _winCache.get(n);
  if (!w) { w = hannSymmetric(n); _winCache.set(n, w); }
  return w;
}

/** courtship.periodicity(audio, sr, rate) -> [depthDb, consistency]. audio is float32. */
export function periodicity(audio, sr, rate, phaseBins = 24) {
  if (rate <= 0) return [0.0, 0.0];
  const hop = Math.max(1, Math.trunc(0.0005 * sr));
  const n = Math.floor(audio.length / hop);
  // env_db is computed in float32 by NumPy (float32 input): emulate it.
  const envDb = new Float64Array(n), sq = new Float64Array(hop);
  for (let i = 0; i < n; i++) {
    const o = i * hop;
    for (let j = 0; j < hop; j++) { const v = audio[o + j]; sq[j] = fround(v * v); }
    const m = fround(pairwiseSumF32(sq, 0, hop) / hop);
    envDb[i] = fround(10 * fround(Math.log10(fround(m + F32_1E_20))));
  }
  const period = (sr / hop) / rate;
  const cycles = Math.trunc(pyFloorDiv(n, period));
  if (cycles < 3 || period < phaseBins / 4) return [0.0, 0.0];
  const P = phaseBins;
  const perCycle = new Float64Array(cycles * P);
  for (let c = 0; c < cycles; c++) {
    for (let b = 0; b < P; b++) {
      const g = (c + (b + 0.5) / P) * period;
      perCycle[c * P + b] = interpUniform(g, envDb, n);
    }
  }
  const profPow = new Float64Array(P);
  for (let c = 0; c < cycles; c++) for (let b = 0; b < P; b++) profPow[b] += Math.pow(10, perCycle[c * P + b] / 10);
  const profDb = new Float64Array(P);
  let mx = -Infinity, mn = Infinity;
  for (let b = 0; b < P; b++) {
    profDb[b] = 10 * Math.log10(profPow[b] / cycles + 1e-20);
    if (profDb[b] > mx) mx = profDb[b];
    if (profDb[b] < mn) mn = profDb[b];
  }
  const depth = mx - mn;
  const refMean = pairwiseSum(profDb, 0, P) / P;
  const ref = new Float64Array(P);
  let refSq = 0;
  for (let b = 0; b < P; b++) { ref[b] = profDb[b] - refMean; refSq += ref[b] * ref[b]; }
  const refNorm = Math.sqrt(refSq);
  const cons = new Float64Array(cycles), row = new Float64Array(P), rowSq = new Float64Array(P);
  for (let c = 0; c < cycles; c++) {
    const rm = pairwiseSum(perCycle, c * P, P) / P;
    let dot = 0;
    for (let b = 0; b < P; b++) {
      row[b] = perCycle[c * P + b] - rm;
      rowSq[b] = row[b] * row[b];
      dot += row[b] * ref[b];
    }
    const denom = Math.sqrt(pairwiseSum(rowSq, 0, P)) * refNorm + 1e-12;
    cons[c] = dot / denom;
  }
  cons.sort();
  return [depth, medianSorted(cons)];
}

const dB = (q) => 10 * Math.log10(q);

/** courtship.sweep_span(audio, sr) -> [bandwidth, fmin, fmax] (Hz). */
export function sweepSpan(audio, sr, params) {
  const cp = params.courtship, NFFT = cp.nfft, HOP = cp.stft_hop;
  const n = 1 + Math.floor((audio.length - NFFT) / HOP);
  if (n < 4) return [0.0, 0.0, 0.0];
  const fft = getRealFFT(NFFT), win = hannS(NFFT);
  const val = 1.0 / (NFFT * (1 / sr)); // np.fft.rfftfreq
  const fTop = Math.min(cp.fmax_hz, sr / 2);
  let kLo = -1, kHi = -1;
  for (let k = 0; k <= NFFT / 2; k++) {
    const f = k * val;
    if (f >= cp.fmin_hz && f <= fTop) { if (kLo < 0) kLo = k; kHi = k + 1; }
  }
  const nb = kHi - kLo;
  // Python works on S = 10*log10(|X|^2 + 1e-20). That map is monotone, so order statistics
  // (median, percentile neighbours, frame maxima) are taken on Q = |X|^2 + 1e-20 and only
  // the selected values are converted to dB: identical results, ~100x fewer log10 calls.
  // Q is stored frequency-major for the per-frequency statistics.
  const S = new Float64Array(nb * n);
  const framePeak = new Float64Array(n);
  const spec = new Float64Array(NFFT / 2 + 1);
  for (let t = 0; t < n; t++) {
    fft.power(audio, t * HOP, NFFT, win, spec);
    let pk = -Infinity;
    for (let j = 0; j < nb; j++) {
      const v = spec[kLo + j] + 1e-20;
      S[j * n + t] = v;
      if (v > pk) pk = v;
    }
    framePeak[t] = dB(pk);
  }
  let gpk = -Infinity;
  for (let t = 0; t < n; t++) if (framePeak[t] > gpk) gpk = framePeak[t];
  const loudIdx = [];
  for (let t = 0; t < n; t++) if (framePeak[t] > gpk - 20.0) loudIdx.push(t);
  const nl = loudIdx.length;
  const floor = new Float64Array(nb), hold0 = new Float64Array(nb);
  const col = new Float64Array(n), loudCol = new Float64Array(nl);
  for (let j = 0; j < nb; j++) {
    const base = j * n;
    for (let t = 0; t < n; t++) col[t] = S[base + t];
    for (let i = 0; i < nl; i++) loudCol[i] = S[base + loudIdx[i]];
    floor[j] = medianSelect(col, 0, n, dB);
    hold0[j] = percentileSelect(loudCol, cp.hold_percentile, 0, nl, dB);
  }
  const hold = convolveSame3(hold0);
  const floorS = convolveSame3(floor);
  let k = 0;
  for (let j = 1; j < nb; j++) if (hold[j] > hold[k]) k = j;
  const thr = new Float64Array(nb);
  const top = hold[k] - cp.drop_db;
  for (let j = 0; j < nb; j++) { const b = floorS[j] + cp.noise_margin_db; thr[j] = top > b ? top : b; }
  let lo = k, hi = k;
  while (lo > 0 && hold[lo - 1] >= thr[lo - 1]) lo--;
  while (hi < nb - 1 && hold[hi + 1] >= thr[hi + 1]) hi++;
  const fLo = (kLo + lo) * val, fHi = (kLo + hi) * val;
  return [fHi - fLo, fLo, fHi];
}

/** courtship.phrase_stats -> {rate, depthDb, consistency, bandwidthHz, fminHz, fmaxHz}. audio float32. */
export function phraseStats(audio, sr, params) {
  const rate = repetitionRate(audio, sr, params);
  const [bw, lo, hi] = sweepSpan(audio, sr, params);
  const [depth, consistency] = periodicity(audio, sr, rate, params.courtship.phase_bins || 24);
  return { rate, depthDb: depth, consistency, bandwidthHz: bw, fminHz: lo, fmaxHz: hi };
}

export function isAPhrase(st, params) {
  const cp = params.courtship;
  return st.rate >= cp.min_rate && st.depthDb >= cp.min_depth_db && st.consistency >= cp.min_consistency
    && st.bandwidthHz >= cp.min_bandwidth_hz && st.fminHz <= cp.max_fmin_hz;
}

function medianNum(a) {
  return medianSorted(Float64Array.from(a).sort());
}

/** courtship.find_a_phrases -> [{start, end, duration, rate, bandwidthHz, fminHz}] (s, relative to event). */
export function findAPhrases(audio, sr, params) {
  const cp = params.courtship;
  if (!(audio instanceof Float32Array)) audio = Float32Array.from(audio);
  let win = Math.trunc(cp.window_s * sr);
  const hop = Math.trunc(cp.hop_s * sr);
  let starts;
  if (audio.length < win) {
    starts = [0];
    win = audio.length;
  } else {
    starts = [];
    for (let s = 0; s <= audio.length - win; s += hop) starts.push(s);
  }
  const hits = starts.map((s) => [s, phraseStats(audio.subarray(s, s + win), sr, params)]);

  const runs = [];
  let current = [];
  for (const h of hits) {
    if (isAPhrase(h[1], params)) current.push(h);
    else if (current.length) { runs.push(current); current = []; }
  }
  if (current.length) runs.push(current);
  const merged = [];
  for (const run of runs) {
    const last = merged[merged.length - 1];
    if (last && run[0][0] <= last[last.length - 1][0] + win) last.push(...run);
    else merged.push(run.slice());
  }
  const segments = [];
  for (const run of merged) {
    const start = (run[0][0] + win / 2) / sr;
    const end = (run[run.length - 1][0] + win / 2) / sr;
    if (end - start >= cp.min_duration_s) {
      segments.push({
        start, end, duration: end - start,
        rate: medianNum(run.map((x) => x[1].rate)),
        bandwidthHz: medianNum(run.map((x) => x[1].bandwidthHz)),
        fminHz: medianNum(run.map((x) => x[1].fminHz)),
      });
    }
  }
  return segments;
}
