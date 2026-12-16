/* classifier.js — small, dependency-free ML used by all three models.
 *
 *  - SoftmaxRegression : multi-class logistic regression (Adam, L2, class-balanced)
 *  - TextClassifier    : word + bigram + char-n-gram TF-IDF  ->  SoftmaxRegression
 *                        (char n-grams make it robust to typos / half-typed words)
 *  - VectorClassifier  : standardised dense features -> SoftmaxRegression (used for video)
 *  - evaluate()        : honest metrics (hold-out for n>=30, leave-one-out otherwise)
 */
(function (G) {
  const DDA = (G.DDA = G.DDA || {});

  // ---------- helpers ----------
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function shuffle(arr, rnd) {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  }
  const round4 = (x) => Math.round(x * 1e4) / 1e4;

  // ---------- softmax regression on sparse vectors ----------
  // a sparse vector is {idx: Int32Array|Array, val: Float64Array|Array}
  class SoftmaxRegression {
    constructor(K, D) {
      this.K = K; this.D = D;
      this.W = new Float64Array(K * D);
      this.b = new Float64Array(K);
    }
    logits(x) {
      const { K, D, W, b } = this;
      const z = new Float64Array(K);
      for (let k = 0; k < K; k++) {
        let s = b[k];
        const off = k * D;
        for (let j = 0; j < x.idx.length; j++) s += W[off + x.idx[j]] * x.val[j];
        z[k] = s;
      }
      return z;
    }
    proba(x) {
      const z = this.logits(x);
      let m = -Infinity; for (const v of z) if (v > m) m = v;
      let sum = 0; const p = new Float64Array(z.length);
      for (let k = 0; k < z.length; k++) { p[k] = Math.exp(z[k] - m); sum += p[k]; }
      for (let k = 0; k < p.length; k++) p[k] /= sum;
      return p;
    }
    fit(X, y, { epochs = 300, lr = 0.15, l2 = 1e-3 } = {}) {
      const { K, D, W, b } = this;
      const N = X.length;
      const counts = new Array(K).fill(0); y.forEach((c) => counts[c]++);
      const cw = counts.map((c) => (c ? N / (K * c) : 0)); // balanced class weights
      const mW = new Float64Array(K * D), vW = new Float64Array(K * D);
      const mb = new Float64Array(K), vb = new Float64Array(K);
      const b1 = 0.9, b2 = 0.999, eps = 1e-8;
      const gW = new Float64Array(K * D), gb = new Float64Array(K);
      for (let ep = 1; ep <= epochs; ep++) {
        gW.fill(0); gb.fill(0);
        for (let n = 0; n < N; n++) {
          const x = X[n], p = this.proba(x), w = cw[y[n]] / N;
          for (let k = 0; k < K; k++) {
            const e = (p[k] - (k === y[n] ? 1 : 0)) * w;
            gb[k] += e;
            const off = k * D;
            for (let j = 0; j < x.idx.length; j++) gW[off + x.idx[j]] += e * x.val[j];
          }
        }
        const c1 = 1 - Math.pow(b1, ep), c2 = 1 - Math.pow(b2, ep);
        for (let i = 0; i < W.length; i++) {
          const g = gW[i] + l2 * W[i];
          mW[i] = b1 * mW[i] + (1 - b1) * g; vW[i] = b2 * vW[i] + (1 - b2) * g * g;
          W[i] -= (lr * (mW[i] / c1)) / (Math.sqrt(vW[i] / c2) + eps);
        }
        for (let k = 0; k < K; k++) {
          const g = gb[k];
          mb[k] = b1 * mb[k] + (1 - b1) * g; vb[k] = b2 * vb[k] + (1 - b2) * g * g;
          b[k] -= (lr * (mb[k] / c1)) / (Math.sqrt(vb[k] / c2) + eps);
        }
      }
      return this;
    }
  }

  // ---------- text vectoriser ----------
  function normalizeText(s) {
    return String(s).toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "")
      .replace(/[^a-z0-9'\s]+/g, " ").replace(/\s+/g, " ").trim();
  }
  function textFeatures(text) {
    const words = normalizeText(text).split(" ").filter(Boolean);
    const f = new Map();
    const add = (k) => f.set(k, (f.get(k) || 0) + 1);
    words.forEach((w, i) => {
      add("w:" + w);
      if (i > 0) add("b:" + words[i - 1] + "_" + w);
      const pw = " " + w + " ";
      for (let n = 3; n <= 5; n++)
        for (let s = 0; s + n <= pw.length; s++) add("c:" + pw.slice(s, s + n));
    });
    return f;
  }

  class TextVectorizer {
    constructor() { this.vocab = new Map(); this.idf = []; }
    fit(texts, maxFeatures = 12000) {
      const df = new Map();
      texts.forEach((t) => { for (const k of textFeatures(t).keys()) df.set(k, (df.get(k) || 0) + 1); });
      const keys = [...df.keys()].sort((a, b) => df.get(b) - df.get(a) || (a < b ? -1 : 1)).slice(0, maxFeatures);
      const N = texts.length;
      this.vocab = new Map(keys.map((k, i) => [k, i]));
      this.idf = keys.map((k) => Math.log((1 + N) / (1 + df.get(k))) + 1);
      return this;
    }
    transform(text) {
      const f = textFeatures(text), idx = [], val = [];
      let norm = 0;
      for (const [k, c] of f) {
        const i = this.vocab.get(k);
        if (i === undefined) continue;
        const v = (1 + Math.log(c)) * this.idf[i];
        idx.push(i); val.push(v); norm += v * v;
      }
      norm = Math.sqrt(norm) || 1;
      return { idx, val: val.map((v) => v / norm) };
    }
  }

  // ---------- metrics ----------
  function metricsFrom(trueIdx, predIdx, labels) {
    const K = labels.length;
    const cm = Array.from({ length: K }, () => new Array(K).fill(0));
    trueIdx.forEach((t, i) => cm[t][predIdx[i]]++);
    const perClass = labels.map((name, k) => {
      const tp = cm[k][k];
      let fp = 0, fn = 0;
      for (let j = 0; j < K; j++) { if (j !== k) { fp += cm[j][k]; fn += cm[k][j]; } }
      const precision = tp + fp ? tp / (tp + fp) : 0;
      const recall = tp + fn ? tp / (tp + fn) : 0;
      const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
      return { label: name, precision, recall, f1, support: tp + fn };
    });
    const correct = trueIdx.filter((t, i) => t === predIdx[i]).length;
    return {
      n: trueIdx.length,
      accuracy: trueIdx.length ? correct / trueIdx.length : 0,
      macroF1: perClass.reduce((s, c) => s + c.f1, 0) / K,
      perClass, confusion: cm, labels,
    };
  }

  // generic: build(trainItems, trainLabels) -> model with .predictIndex(item)
  function evaluate(items, labelIdx, labels, build, seed = 42) {
    const N = items.length, rnd = mulberry32(seed);
    if (N >= 30) {
      // stratified 80/20 hold-out
      const test = new Set();
      labels.forEach((_, k) => {
        const ids = shuffle(items.map((_, i) => i).filter((i) => labelIdx[i] === k), rnd);
        ids.slice(0, Math.max(1, Math.round(ids.length * 0.2))).forEach((i) => test.add(i));
      });
      const tr = [], te = [];
      for (let i = 0; i < N; i++) (test.has(i) ? te : tr).push(i);
      const m = build(tr.map((i) => items[i]), tr.map((i) => labelIdx[i]));
      const res = metricsFrom(te.map((i) => labelIdx[i]), te.map((i) => m.predictIndex(items[i])), labels);
      res.method = `hold-out (${tr.length} train / ${te.length} test)`;
      return res;
    }
    // leave-one-out: every item is predicted by a model that never saw it
    const preds = [];
    for (let i = 0; i < N; i++) {
      const tr = [...Array(N).keys()].filter((j) => j !== i);
      const m = build(tr.map((j) => items[j]), tr.map((j) => labelIdx[j]));
      preds.push(m.predictIndex(items[i]));
    }
    const res = metricsFrom(labelIdx, preds, labels);
    res.method = `leave-one-out over ${N} examples (dataset is small — treat as a rough estimate)`;
    return res;
  }

  function orderLabels(rawLabels, benign = "neutral") {
    const set = [...new Set(rawLabels)];
    return [...set.filter((l) => l === benign), ...set.filter((l) => l !== benign).sort()];
  }

  // ---------- TextClassifier ----------
  class TextClassifier {
    constructor() { this.labels = []; this.vec = null; this.lr = null; this.meta = {}; }
    static _fitCore(texts, labelIdx, K) {
      const vec = new TextVectorizer().fit(texts);
      const X = texts.map((t) => vec.transform(t));
      const lr = new SoftmaxRegression(K, vec.vocab.size).fit(X, labelIdx);
      return { vec, lr, predictIndex(t) { const p = lr.proba(vec.transform(t)); return p.indexOf(Math.max(...p)); } };
    }
    static train(texts, labels, benign = "neutral") {
      const names = orderLabels(labels, benign);
      if (names.length < 2) throw new Error("Need at least two different labels (e.g. neutral + derogatory).");
      const idx = labels.map((l) => names.indexOf(l));
      const metrics = evaluate(texts, idx, names, (t, y) => TextClassifier._fitCore(t, y, names.length));
      const core = TextClassifier._fitCore(texts, idx, names.length);
      const m = new TextClassifier();
      Object.assign(m, { labels: names, vec: core.vec, lr: core.lr });
      m.meta = { trainedAt: new Date().toISOString(), n: texts.length, metrics, benign };
      return m;
    }
    predict(text) {
      const p = this.lr.proba(this.vec.transform(text));
      const probs = {}; this.labels.forEach((l, i) => (probs[l] = p[i]));
      let best = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
      return { label: this.labels[best], confidence: p[best], probs, flagged: this.labels[best] !== this.meta.benign };
    }
    toJSON() {
      const keys = new Array(this.vec.vocab.size);
      for (const [k, i] of this.vec.vocab) keys[i] = k;
      return {
        type: "text", labels: this.labels, vocab: keys, idf: this.vec.idf.map(round4),
        D: this.lr.D, K: this.lr.K, W: Array.from(this.lr.W, round4), b: Array.from(this.lr.b, round4), meta: this.meta,
      };
    }
    static fromJSON(o) {
      const m = new TextClassifier();
      m.labels = o.labels; m.meta = o.meta || {};
      m.vec = new TextVectorizer(); m.vec.vocab = new Map(o.vocab.map((k, i) => [k, i])); m.vec.idf = o.idf;
      m.lr = new SoftmaxRegression(o.K, o.D); m.lr.W = Float64Array.from(o.W); m.lr.b = Float64Array.from(o.b);
      return m;
    }
  }

  // ---------- VectorClassifier (dense features, e.g. video motion) ----------
  class VectorClassifier {
    constructor() { this.labels = []; this.mean = []; this.std = []; this.lr = null; this.meta = {}; }
    static _prep(vecs, mean, std) {
      return vecs.map((v) => { const idx = [], val = []; v.forEach((x, i) => { idx.push(i); val.push((x - mean[i]) / std[i]); }); return { idx, val }; });
    }
    static _fitCore(vecs, labelIdx, K) {
      const D = vecs[0].length, N = vecs.length;
      const mean = new Array(D).fill(0), std = new Array(D).fill(0);
      vecs.forEach((v) => v.forEach((x, i) => (mean[i] += x / N)));
      vecs.forEach((v) => v.forEach((x, i) => (std[i] += (x - mean[i]) ** 2 / N)));
      for (let i = 0; i < D; i++) std[i] = Math.sqrt(std[i]) || 1;
      const lr = new SoftmaxRegression(K, D).fit(VectorClassifier._prep(vecs, mean, std), labelIdx, { epochs: 400, l2: 1e-2 });
      return { mean, std, lr, predictIndex(v) { const p = lr.proba(VectorClassifier._prep([v], mean, std)[0]); return p.indexOf(Math.max(...p)); } };
    }
    static train(vecs, labels, benign = "neutral") {
      const names = orderLabels(labels, benign);
      if (names.length < 2) throw new Error("Need clips from at least two different labels.");
      const idx = labels.map((l) => names.indexOf(l));
      const metrics = evaluate(vecs, idx, names, (v, y) => VectorClassifier._fitCore(v, y, names.length));
      const core = VectorClassifier._fitCore(vecs, idx, names.length);
      const m = new VectorClassifier();
      Object.assign(m, { labels: names, mean: core.mean, std: core.std, lr: core.lr });
      m.meta = { trainedAt: new Date().toISOString(), n: vecs.length, metrics, benign };
      return m;
    }
    predict(v) {
      const p = this.lr.proba(VectorClassifier._prep([v], this.mean, this.std)[0]);
      const probs = {}; this.labels.forEach((l, i) => (probs[l] = p[i]));
      let best = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
      return { label: this.labels[best], confidence: p[best], probs, flagged: this.labels[best] !== this.meta.benign };
    }
    toJSON() {
      return { type: "vector", labels: this.labels, mean: this.mean.map(round4), std: this.std.map(round4), D: this.lr.D, K: this.lr.K,
        W: Array.from(this.lr.W, round4), b: Array.from(this.lr.b, round4), meta: this.meta };
    }
    static fromJSON(o) {
      const m = new VectorClassifier();
      m.labels = o.labels; m.mean = o.mean; m.std = o.std; m.meta = o.meta || {};
      m.lr = new SoftmaxRegression(o.K, o.D); m.lr.W = Float64Array.from(o.W); m.lr.b = Float64Array.from(o.b);
      return m;
    }
  }

  DDA.ml = { SoftmaxRegression, TextClassifier, VectorClassifier, evaluate, mulberry32, normalizeText };
})(typeof window !== "undefined" ? window : globalThis);
