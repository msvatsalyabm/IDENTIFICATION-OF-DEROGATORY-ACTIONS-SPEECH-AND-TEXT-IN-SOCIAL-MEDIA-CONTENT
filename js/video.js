/* video.js — turns a video clip into a fixed-size "motion fingerprint" (40 numbers)
 * that the action model learns from. Everything runs in the browser on a <canvas>.
 *
 * How: sample FRAMES frames evenly across the clip -> shrink to 32x32 grey ->
 * absolute difference between consecutive frames ->
 *   - per-cell (4x4 grid) mean motion and how much it varies over time   (32 numbers)
 *   - overall motion mean / std / max / burstiness / jitter               (5 numbers)
 *   - how far the centre of motion wanders                                (3 numbers)
 *
 * This is a simple, honest BASELINE: it sees *how much and where things move*, not what a
 * gesture means. When you have a lot of real data you can swap in a pretrained video/pose
 * model — the rest of the app (training, saving, fusion) stays the same.
 */
(function (G) {
  const DDA = (G.DDA = G.DDA || {});
  const S = 32, GRID = 4, CELL = S / GRID, FRAMES = 24;

  function framesToFeatures(frames) {
    const T = frames.length - 1;
    if (T < 2) throw new Error("Not enough frames to measure motion.");
    const cells = Array.from({ length: T }, () => new Float64Array(GRID * GRID));
    const gm = new Float64Array(T), cx = new Float64Array(T), cy = new Float64Array(T);
    for (let t = 0; t < T; t++) {
      let tot = 0, sx = 0, sy = 0;
      for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
        const d = Math.abs(frames[t + 1][y * S + x] - frames[t][y * S + x]);
        cells[t][Math.floor(y / CELL) * GRID + Math.floor(x / CELL)] += d / (CELL * CELL);
        tot += d; sx += d * x; sy += d * y;
      }
      gm[t] = tot / (S * S);
      cx[t] = tot > 1e-6 ? sx / tot / S : 0.5;
      cy[t] = tot > 1e-6 ? sy / tot / S : 0.5;
    }
    const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
    const std = (a) => { const m = mean(a); return Math.sqrt(mean(Array.from(a, (v) => (v - m) ** 2))); };
    const f = [];
    for (let c = 0; c < GRID * GRID; c++) f.push(mean(cells.map((r) => r[c])));
    for (let c = 0; c < GRID * GRID; c++) f.push(std(cells.map((r) => r[c])));
    const gmean = mean(gm), gmax = Math.max(...gm);
    f.push(gmean, std(gm), gmax, Math.min(20, gmax / (gmean + 1e-6)));
    let jitter = 0; for (let t = 1; t < T; t++) jitter += Math.abs(gm[t] - gm[t - 1]);
    f.push(jitter / (T - 1));
    f.push(std(cx), std(cy));
    let step = 0; for (let t = 1; t < T; t++) step += Math.hypot(cx[t] - cx[t - 1], cy[t] - cy[t - 1]);
    f.push(step / (T - 1));
    return f; // 40 numbers
  }

  function seek(video, t) {
    return new Promise((resolve, reject) => {
      const to = setTimeout(() => reject(new Error("Timed out reading a video frame.")), 10000);
      video.onseeked = () => { clearTimeout(to); resolve(); };
      video.onerror = () => { clearTimeout(to); reject(new Error("The browser could not decode this video.")); };
      video.currentTime = t;
    });
  }

  async function openVideo(file) {
    const url = URL.createObjectURL(file);
    const v = document.createElement("video");
    v.muted = true; v.preload = "auto"; v.playsInline = true; v.src = url;
    await new Promise((res, rej) => {
      const to = setTimeout(() => rej(new Error("Timed out opening the video.")), 15000);
      v.onloadedmetadata = () => { clearTimeout(to); res(); };
      v.onerror = () => { clearTimeout(to); rej(new Error("The browser cannot play this video format (try MP4/H.264 or WebM).")); };
    });
    if (!isFinite(v.duration)) { // some recorded WebM files report Infinity
      v.currentTime = 1e101;
      await new Promise((r) => setTimeout(r, 300));
      v.currentTime = 0;
    }
    return { v, url };
  }

  async function extractFeatures(file, { frames = FRAMES, maxSeconds = 12, from = 0, to = null, onProgress } = {}) {
    const { v, url } = await openVideo(file);
    try {
      const dur = to != null ? to - from : Math.min(v.duration || maxSeconds, maxSeconds);
      const cv = document.createElement("canvas"); cv.width = cv.height = S;
      const ctx = cv.getContext("2d", { willReadFrequently: true });
      const out = [];
      for (let i = 0; i < frames; i++) {
        await seek(v, from + (dur * i) / frames);
        ctx.drawImage(v, 0, 0, S, S);
        const px = ctx.getImageData(0, 0, S, S).data, g = new Float32Array(S * S);
        for (let p = 0; p < S * S; p++) g[p] = (0.299 * px[p * 4] + 0.587 * px[p * 4 + 1] + 0.114 * px[p * 4 + 2]) / 255;
        out.push(g);
        if (onProgress) onProgress((i + 1) / frames);
      }
      return { features: framesToFeatures(out), duration: v.duration };
    } finally { URL.revokeObjectURL(url); }
  }

  /* Synthetic placeholder clips: a blob drifting slowly ("neutral") vs jumping around fast
   * ("derogatory_action"). This ONLY exists so the pipeline can be trained and tested before
   * you have collected real videos — it says nothing about real derogatory gestures. */
  function demoFeatures(label, rnd) {
    const frames = [];
    let x = 8 + rnd() * 16, y = 8 + rnd() * 16;
    const fast = label !== "neutral", ph = rnd() * 6.28;
    for (let t = 0; t < FRAMES; t++) {
      if (fast) { const a = rnd() * 6.28, r = 7 + rnd() * 7; x += Math.cos(a) * r; y += Math.sin(a) * r; }
      else { x += Math.sin(ph + t * 0.4) * 1.2; y += Math.cos(ph + t * 0.3) * 1.0; }
      x = Math.min(26, Math.max(6, x)); y = Math.min(26, Math.max(6, y));
      const g = new Float32Array(S * S);
      for (let j = 0; j < S; j++) for (let i = 0; i < S; i++) {
        g[j * S + i] = Math.exp(-((i - x) ** 2 + (j - y) ** 2) / 30) + (rnd() - 0.5) * 0.04;
      }
      frames.push(g);
    }
    return framesToFeatures(frames);
  }

  DDA.video = { framesToFeatures, extractFeatures, demoFeatures, FEATURE_COUNT: 40 };
})(typeof window !== "undefined" ? window : globalThis);
