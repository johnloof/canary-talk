// Runs the Python reference vectors through the JavaScript DSP modules.
import { sosfiltfilt, FFT } from "../phone/js/dsp.js";
import { EventDetector } from "../phone/js/detector.js";
import { phoneFeatures, repetitionRate } from "../phone/js/features.js";
import { Classifier } from "../phone/js/model.js";
import { callShape } from "../phone/js/calltype.js";
import { findAPhrases, phraseStats, sweepSpan, periodicity } from "../phone/js/courtship.js";

const tbody = document.querySelector("#table tbody");
let passed = 0, failed = 0;

function report(name, ok, detail = "") {
  if (ok) passed++; else failed++;
  const tr = document.createElement("tr");
  const cls = ok ? "pass" : "fail";
  tr.innerHTML = `<td>${name}</td><td class="${cls}">${ok ? "PASS" : "FAIL"}</td><td></td>`;
  tr.lastChild.textContent = detail;
  tbody.appendChild(tr);
}

function timing(text) {
  const li = document.createElement("li");
  li.textContent = text;
  document.getElementById("timings").appendChild(li);
}

function decodeF32(b64) {
  const bin = atob(b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Float32Array(u8.buffer); // little-endian on all supported platforms
}

/** Max error summary; ok when every |a-b| <= max(rel*|b|, abs). */
function compareArrays(a, b, rel, abs) {
  if (a.length !== b.length) return { ok: false, detail: `length ${a.length} vs ${b.length}` };
  let ok = true, worst = 0, worstI = -1, maxRel = 0;
  for (let i = 0; i < b.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    const tol = Math.max(rel * Math.abs(b[i]), abs);
    if (!(d <= tol)) ok = false;
    const r = d / Math.max(tol, 1e-300);
    if (r > worst || Number.isNaN(r)) { worst = r; worstI = i; }
    if (Math.abs(b[i]) > abs) maxRel = Math.max(maxRel, d / Math.abs(b[i]));
  }
  const detail = worstI >= 0
    ? `max rel err ${maxRel.toExponential(2)}; worst [${worstI}] js=${a[worstI]} py=${b[worstI]} (err/tol ${worst.toExponential(2)})`
    : "empty";
  return { ok, detail };
}

function close(a, b, rel, abs) {
  return Math.abs(a - b) <= Math.max(rel * Math.abs(b), abs);
}

// Synchronous XHR on purpose: the whole test then runs before the load event, so
// `chrome --headless --dump-dom` captures the result without virtual time (which
// would freeze performance.now() and make the timings meaningless).
function loadJson(url) {
  const xhr = new XMLHttpRequest();
  xhr.open("GET", url, false);
  xhr.send();
  if (xhr.status !== 200) throw new Error(`${url}: ${xhr.status}`);
  return JSON.parse(xhr.responseText);
}

function runDetector(params, sr, audio, block) {
  const det = new EventDetector(params, sr);
  const evs = [];
  for (let i = 0; i < audio.length; i += block) evs.push(...det.process(audio.subarray(i, i + block)));
  evs.push(...det.flush());
  return evs;
}

function checkEvents(name, evs, ref, checkPeak) {
  let ok = evs.length === ref.length;
  const notes = [`${evs.length} events (py ${ref.length})`];
  for (let i = 0; i < Math.min(evs.length, ref.length); i++) {
    const e = evs[i], r = ref[i];
    const good = Math.abs(e.start - r.start) <= 1e-9 && Math.abs(e.end - r.end) <= 1e-9 && e.audio.length === r.n_samples;
    let peakOk = true;
    if (checkPeak && r.peak_db_above_floor !== undefined) peakOk = close(e.peakDbAboveFloor, r.peak_db_above_floor, 1e-6, 1e-9);
    if (!good || !peakOk) {
      ok = false;
      notes.push(`#${i}: js ${e.start}-${e.end} n=${e.audio.length} peak=${e.peakDbAboveFloor} vs py ${r.start}-${r.end} n=${r.n_samples} peak=${r.peak_db_above_floor}`);
    }
  }
  if (checkPeak && ok) {
    let mx = 0;
    for (let i = 0; i < evs.length; i++) mx = Math.max(mx, Math.abs(evs[i].peakDbAboveFloor - ref[i].peak_db_above_floor));
    notes.push(`max |peak err| ${mx.toExponential(2)} dB`);
  }
  report(name, ok, notes.join("; "));
}

function main() {
  const params = loadJson("../phone/assets/params.json");
  const modelJson = loadJson("../phone/assets/model.json");
  const vectors = loadJson("./vectors.json");
  const sr = vectors.sample_rate;
  const clf = new Classifier(modelJson);
  const bp = params.rates[String(sr)].bandpass;

  // FFT sanity check against a direct DFT.
  {
    const n = 64, re = new Float64Array(n), im = new Float64Array(n);
    for (let i = 0; i < n; i++) { re[i] = Math.sin(i * 0.37) + 0.1 * i; im[i] = Math.cos(i * 1.3); }
    const r0 = re.slice(), i0 = im.slice();
    new FFT(n).transform(re, im);
    let err = 0;
    for (let k = 0; k < n; k++) {
      let sr_ = 0, si = 0;
      for (let t = 0; t < n; t++) {
        const a = (-2 * Math.PI * k * t) / n;
        sr_ += r0[t] * Math.cos(a) - i0[t] * Math.sin(a);
        si += r0[t] * Math.sin(a) + i0[t] * Math.cos(a);
      }
      err = Math.max(err, Math.abs(sr_ - re[k]), Math.abs(si - im[k]));
    }
    report("fft vs direct DFT (n=64)", err < 1e-10, `max abs err ${err.toExponential(2)}`);
  }

  for (const it of vectors.items) {
    const x = decodeF32(it.audio);
    const nm = it.name;
    if (x.length !== it.n) report(`${nm}: audio decode`, false, `${x.length} vs ${it.n}`);

    const f = phoneFeatures(x, sr, params);
    const cf = compareArrays(f, it.features, 1e-6, 1e-9);
    report(`${nm}: features (74)`, cf.ok, cf.detail);

    const rr = repetitionRate(x, sr, params);
    report(`${nm}: repetition_rate`, Math.abs(rr - it.repetition_rate) <= 1e-6, `js ${rr} py ${it.repetition_rate}`);

    const pred = clf.predict(f);
    const cp = compareArrays(pred.proba, it.proba_sklearn, 0, 1e-6);
    report(`${nm}: probabilities (JS features) vs sklearn`, cp.ok, `${pred.label} ${pred.confidence.toFixed(4)}; ${cp.detail}`);
    const cp2 = compareArrays(clf.predict(Float64Array.from(it.features)).proba, it.proba_sklearn, 0, 1e-9);
    report(`${nm}: probabilities (Python features) vs sklearn`, cp2.ok, cp2.detail);

    if (it.filtfilt_head) {
      const y = sosfiltfilt(bp, Float64Array.from(x), false);
      const h = compareArrays(y.subarray(0, 50), it.filtfilt_head, 1e-9, 1e-12);
      const t = compareArrays(y.subarray(y.length - 50), it.filtfilt_tail, 1e-9, 1e-12);
      let ma = 0;
      for (let i = 0; i < y.length; i++) ma += Math.abs(y[i]);
      ma /= y.length;
      const mok = close(ma, it.filtfilt_mean_abs, 1e-9, 1e-12);
      report(`${nm}: sosfiltfilt`, h.ok && t.ok && mok,
        `head: ${h.detail} | tail: ${t.detail} | mean_abs js ${ma} py ${it.filtfilt_mean_abs}`);
    }

    const cs = callShape(x, sr, params), rc = it.call_shape;
    const csOk = cs.kind === rc.kind && cs.notes === rc.notes && cs.noteMs === rc.note_ms
      && (cs.gapMs === rc.gap_ms || (cs.gapMs === null && rc.gap_ms === null));
    report(`${nm}: call_shape`, csOk, `js ${JSON.stringify(cs)} py ${JSON.stringify(rc)}`);

    const ap = findAPhrases(x, sr, params), ra = it.a_phrases;
    let apOk = ap.length === ra.length;
    for (let i = 0; apOk && i < ap.length; i++) {
      const a = ap[i], r = ra[i];
      apOk = Math.abs(a.start - r.start) <= 1e-9 && Math.abs(a.end - r.end) <= 1e-9
        && close(a.rate, r.rate, 1e-6, 1e-9) && close(a.bandwidthHz, r.bandwidth_hz, 1e-6, 1e-9)
        && close(a.fminHz, r.fmin_hz, 1e-6, 1e-9);
    }
    report(`${nm}: a_phrases`, apOk, `js ${JSON.stringify(ap)} py ${JSON.stringify(ra)}`);

    if (it.phrase_stats_first_window) {
      const win = Math.trunc(params.courtship.window_s * sr);
      const st = phraseStats(x.subarray(0, win), sr, params), r = it.phrase_stats_first_window;
      const pairs = [["rate", "rate"], ["depthDb", "depth_db"], ["consistency", "consistency"],
        ["bandwidthHz", "bandwidth_hz"], ["fminHz", "fmin_hz"], ["fmaxHz", "fmax_hz"]];
      const c = compareArrays(pairs.map(([a]) => st[a]), pairs.map(([, b]) => r[b]), 1e-6, 1e-9);
      report(`${nm}: phrase_stats_first_window`, c.ok, `${c.detail}; js ${JSON.stringify(st)}`);
    }
  }

  // Detector vectors, at the reference block size and others (results must not depend on it).
  for (const key of ["detector", "detector_louder_room"]) {
    const d = vectors[key];
    const audio = decodeF32(d.audio);
    for (const block of [d.block, 128, 1000, 441, audio.length]) {
      checkEvents(`${key}: events (block ${block})`, runDetector(params, sr, audio, block), d.events, true);
    }
  }

  // 48 kHz parameters: just check the detector runs and finds the events of a resampled-ish signal.
  {
    const p48 = params.rates["48000"];
    const det = new EventDetector(params, 48000);
    report("detector 48 kHz params", det.hop === p48.hop && det.hop === 480, `hop ${det.hop}`);
  }

  // -- timings -------------------------------------------------------------------------
  const det = vectors.detector;
  const audio = decodeF32(det.audio);
  const t0 = performance.now();
  const evs = runDetector(params, sr, audio, 4096);
  const t1 = performance.now();
  timing(`detector: ${(audio.length / sr).toFixed(1)} s of audio (${Math.floor(audio.length / 441)} frames) in ${(t1 - t0).toFixed(1)} ms`);
  const long = evs.find((e) => e.audio.length === 220500) || evs[0];
  const reps = 5;
  // warm-up
  phoneFeatures(long.audio, sr, params); findAPhrases(long.audio, sr, params);
  let ta = performance.now();
  for (let i = 0; i < reps; i++) phoneFeatures(long.audio, sr, params);
  let tb = performance.now();
  timing(`phoneFeatures on ${(long.audio.length / sr).toFixed(2)} s event: ${((tb - ta) / reps).toFixed(1)} ms`);
  ta = performance.now();
  for (let i = 0; i < reps; i++) findAPhrases(long.audio, sr, params);
  tb = performance.now();
  timing(`findAPhrases on ${(long.audio.length / sr).toFixed(2)} s event: ${((tb - ta) / reps).toFixed(1)} ms`);
  {
    // Breakdown of one findAPhrases call: per-window parts, summed over all windows.
    const win = Math.trunc(params.courtship.window_s * sr), hop = Math.trunc(params.courtship.hop_s * sr);
    const parts = { repetitionRate: 0, sweepSpan: 0, periodicity: 0 };
    for (let s = 0; s + win <= long.audio.length; s += hop) {
      const w = long.audio.subarray(s, s + win);
      let t = performance.now();
      const r = repetitionRate(w, sr, params);
      parts.repetitionRate += performance.now() - t; t = performance.now();
      sweepSpan(w, sr, params);
      parts.sweepSpan += performance.now() - t; t = performance.now();
      periodicity(w, sr, r);
      parts.periodicity += performance.now() - t;
    }
    timing(`  breakdown: ${Object.entries(parts).map(([k, v]) => `${k} ${v.toFixed(1)} ms`).join(", ")}`);
  }
  ta = performance.now();
  for (let i = 0; i < reps; i++) callShape(long.audio, sr, params);
  tb = performance.now();
  timing(`callShape on ${(long.audio.length / sr).toFixed(2)} s event: ${((tb - ta) / reps).toFixed(1)} ms`);
  const feats = phoneFeatures(long.audio, sr, params);
  ta = performance.now();
  for (let i = 0; i < 100; i++) clf.predict(feats);
  tb = performance.now();
  timing(`Classifier.predict: ${((tb - ta) / 100).toFixed(3)} ms`);
}

try {
  main();
} catch (e) {
  report("exception", false, String((e && e.stack) || e));
} finally {
  document.getElementById("status").textContent = "done";
  document.getElementById("result").textContent = `RESULT: ${passed} passed, ${failed} failed`;
}
