/* app.js — UI + glue. All state lives in the browser (localStorage); nothing is uploaded. */
(function () {
  const DDA = window.DDA, ml = DDA.ml;
  const $ = (s, r = document) => r.querySelector(s);
  const BENIGN = "neutral";

  function h(tag, props, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (k === "class") e.className = v;
      else if (k === "text") e.textContent = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
    }
    for (const c of kids.flat()) if (c != null) e.append(c.nodeType ? c : document.createTextNode(c));
    return e;
  }
  const pct = (x) => Math.round(x * 100) + "%";
  const fmtTime = (s) => (s == null ? "" : Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0"));
  function download(name, text, type = "text/plain") {
    const a = h("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name });
    document.body.append(a); a.click(); a.remove();
  }

  // ---------------- storage (localStorage, with an in-memory fallback) ----------------
  const mem = {};
  const store = {
    get(k, f) { try { const v = localStorage.getItem("dda." + k); return v == null ? f : JSON.parse(v); } catch (e) { return k in mem ? mem[k] : f; } },
    set(k, v) { mem[k] = v; try { localStorage.setItem("dda." + k, JSON.stringify(v)); return true; } catch (e) { return false; } },
  };

  // ---------------- state ----------------
  const masker = new DDA.Masker(store.get("lexicon", DDA.DEFAULT_LEXICON));
  const settings = Object.assign({ fraction: 0.5, keep: false }, store.get("settings", {}));
  masker.fraction = settings.fraction;
  const toRows = (a) => a.map(([text, label]) => ({ text, label }));
  const datasets = {
    text: store.get("ds.text", null) || toRows(DDA.SEED.text),
    speech: store.get("ds.speech", null) || toRows(DDA.SEED.speech),
    action: store.get("ds.action", []),
  };
  const models = { text: null, speech: null, action: null };
  const trainListeners = [];

  function loadModel(kind) {
    const o = store.get("model." + kind, null);
    if (!o) return null;
    try { return kind === "action" ? ml.VectorClassifier.fromJSON(o) : ml.TextClassifier.fromJSON(o); } catch (e) { return null; }
  }
  function trainKind(kind) {
    const ds = datasets[kind];
    if (ds.length < 6) throw new Error("Add at least 6 examples first (3 neutral + 3 derogatory is the bare minimum).");
    const labels = ds.map((r) => r.label);
    const m = kind === "action"
      ? ml.VectorClassifier.train(ds.map((r) => r.features), labels, BENIGN)
      : ml.TextClassifier.train(ds.map((r) => r.text), labels, BENIGN);
    models[kind] = m;
    const saved = store.set("model." + kind, m.toJSON());
    return { model: m, saved };
  }
  for (const k of ["text", "speech", "action"]) models[k] = loadModel(k);
  for (const k of ["text", "speech"]) if (!models[k]) { try { trainKind(k); } catch (e) { /* ignore */ } } // starter models on first run

  // ---------------- tabs ----------------
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + b.dataset.tab));
  }));

  // =====================================================================================
  // 1. TYPE & MASK  — a hidden "raw" copy of the text is kept in sync with the visible
  //    (masked) text box. The mask is the same length as the text it hides, so an edit at
  //    position i in the visible box is an edit at position i in the raw text.
  // =====================================================================================
  const box = $("#typebox"), verdict = $("#typeVerdict");
  let raw = "", shown = "";

  function renderType() {
    const focused = document.activeElement === box;
    const { text, hits } = masker.mask(raw, { caret: focused ? box.selectionStart : null, keepPartial: settings.keep });
    if (box.value !== text) {
      const s = box.selectionStart, e = box.selectionEnd;
      box.value = text; if (focused) box.setSelectionRange(s, e);
    }
    shown = text;
    // sentence-level check by the trained text model
    verdict.className = "verdict neutral";
    if (!raw.trim()) verdict.textContent = "Type something to see the check.";
    else if (!models.text) verdict.textContent = "Text model not trained yet — open tab 3.";
    else {
      const p = models.text.predict(raw);
      const w = hits.length ? ` · ${hits.length} word${hits.length > 1 ? "s" : ""} masked` : "";
      verdict.className = "verdict " + (p.flagged ? "bad" : "ok");
      verdict.textContent = (p.flagged ? `Sentence looks derogatory (${pct(p.confidence)})` : `Sentence looks neutral (${pct(p.confidence)})`) + w;
    }
  }
  box.addEventListener("input", () => {
    const now = box.value;
    let p = 0; const max = Math.min(shown.length, now.length);
    while (p < max && shown[p] === now[p]) p++;
    let s = 0;
    while (s < max - p && shown[shown.length - 1 - s] === now[now.length - 1 - s]) s++;
    raw = raw.slice(0, p) + now.slice(p, now.length - s) + raw.slice(raw.length - s);
    renderType();
  });
  document.addEventListener("selectionchange", () => { if (document.activeElement === box) renderType(); });
  box.addEventListener("blur", renderType);
  $("#typeClear").addEventListener("click", () => { raw = ""; box.value = ""; renderType(); box.focus(); });
  $("#typeCopy").addEventListener("click", async () => {
    const t = masker.mask(raw, { caret: null, keepPartial: settings.keep }).text;
    try { await navigator.clipboard.writeText(t); } catch (e) { box.select(); document.execCommand("copy"); }
    const b = $("#typeCopy"); b.textContent = "Copied"; setTimeout(() => (b.textContent = "Copy masked text"), 1200);
  });
  $("#optFraction").value = settings.fraction; $("#optFractionVal").textContent = pct(settings.fraction);
  $("#optKeep").checked = settings.keep;
  $("#optFraction").addEventListener("input", (e) => {
    settings.fraction = masker.fraction = +e.target.value; $("#optFractionVal").textContent = pct(settings.fraction);
    store.set("settings", settings); renderType();
  });
  $("#optKeep").addEventListener("change", (e) => { settings.keep = e.target.checked; store.set("settings", settings); renderType(); });

  // =====================================================================================
  // 2. VIDEO -> TEXT -> MASK
  // =====================================================================================
  function renderMasked(el, text) {
    el.textContent = "";
    const { hits } = masker.mask(text);
    let pos = 0;
    for (const hit of hits) {
      el.append(text.slice(pos, hit.start), h("span", { class: "mk", text: "*".repeat(hit.end - hit.start) }));
      pos = hit.end;
    }
    el.append(text.slice(pos));
    return hits.length;
  }
  function probBars(res) {
    return Object.entries(res.probs).sort((a, b) => b[1] - a[1]).map(([l, p]) =>
      h("div", { class: "prob" }, h("span", { text: l }), h("div", { class: "b" }, h("i", { style: `width:${pct(p)}` })), h("span", { text: pct(p) })));
  }

  const vidFile = $("#vidFile"), vidGo = $("#vidGo"), vidStatus = $("#vidStatus"), vidBar = $("#vidBar");
  DDA.asr.MODELS.forEach((m) => $("#asrModel").append(h("option", { value: m.id, text: m.name })));
  let playerUrl = null;
  vidFile.addEventListener("change", () => {
    vidGo.disabled = !vidFile.files[0];
    if (vidFile.files[0]) { if (playerUrl) URL.revokeObjectURL(playerUrl); playerUrl = URL.createObjectURL(vidFile.files[0]); }
  });
  function status(msg, err) { vidStatus.hidden = !msg; vidStatus.textContent = msg || ""; vidStatus.classList.toggle("err", !!err); }
  function progress(f) { $("#vidBarWrap").hidden = f == null; vidBar.style.width = f == null ? "0" : pct(f); }

  // ---- action mask: check the video in 3 s windows, hide only the flagged time ranges
  let maskRanges = [];
  function mergeRanges(r) {
    const out = [];
    r.sort((a, b) => a[0] - b[0]).forEach(([a, b]) => { const l = out[out.length - 1]; if (l && a <= l[1] + 0.01) l[1] = Math.max(l[1], b); else out.push([a, b]); });
    return out;
  }
  async function actionRanges(file, dur) {
    const WIN = 3, STEP = 1, wins = [];
    if (!(dur > WIN)) wins.push([0, dur || WIN]);
    else for (let t = 0; t < dur - 0.5; t += STEP) wins.push([t, Math.min(t + WIN, dur)]);
    const preds = [];
    for (let i = 0; i < wins.length; i++) {
      status(`Locating the action in time… ${i + 1}/${wins.length}`);
      const { features } = await DDA.video.extractFeatures(file, { from: wins[i][0], to: wins[i][1] });
      preds.push(models.action.predict(features));
    }
    // each 1-second slot takes the label of the window centred on it
    const total = dur > 0 ? dur : WIN, slots = [];
    for (let k = 0; k < Math.ceil(total); k++) {
      const p = preds[Math.min(Math.max(k - 1, 0), preds.length - 1)];
      slots.push({ from: k, to: Math.min(k + 1, total), label: p.label, flagged: p.flagged, conf: p.confidence });
    }
    const timeline = [];
    slots.forEach((sl) => { const l = timeline[timeline.length - 1];
      if (l && l.label === sl.label) { l.to = sl.to; l.conf = Math.max(l.conf, sl.conf); } else timeline.push({ ...sl }); });
    return { ranges: mergeRanges(timeline.filter((x) => x.flagged).map((x) => [x.from, x.to])), timeline, total };
  }
  function renderTimeline(tl, total) {
    const box = h("div", {});
    box.append(h("div", { class: "tl" }, tl.map((x) => h("i", { class: x.flagged ? "bad" : "ok", style: `width:${((x.to - x.from) / total) * 100}%`, title: x.label }))));
    tl.forEach((x) => box.append(h("div", { class: "tlrow" },
      h("button", { class: "btn small", onclick: () => { const v = $("#vidPlayer"); v.currentTime = x.from; v.play(); } }, `${fmtTime(x.from)}–${fmtTime(x.to)}`),
      h("span", { class: "pill " + (x.flagged ? "bad" : "ok"), text: x.flagged ? x.label.replace(/_/g, " ") : "good action" }),
      h("span", { class: "muted", text: x.flagged ? "masked" : "shown" }))));
    return box;
  }
  function showMask(file) {
    const info = $("#maskInfo"); info.textContent = "";
    if (!maskRanges.length) { info.textContent = "No derogatory action found — nothing to mask."; return; }
    const f = (x) => x.toFixed(1);
    const filt = maskRanges.map(([a, b]) => `between(t,${f(a)},${f(b)})`).join("+");
    const cmd = `ffmpeg -i "${file.name}" -vf "boxblur=40:5:enable='${filt}'" -c:a copy "masked_${file.name.replace(/\.[^.]+$/, "")}.mp4"`;
    info.append(h("p", { text: "Masked time ranges: " + maskRanges.map(([a, b]) => `${fmtTime(a)}–${fmtTime(b)}`).join(", ") }),
      h("p", { text: "To save a video file with these parts blurred, run this with ffmpeg (in the folder of the video):" }), h("pre", { class: "cmd", text: cmd }));
  }
  function syncMask() {
    const v = $("#vidPlayer"), t = v.currentTime, inR = (r) => r.some(([a, b]) => t >= a && t <= b);
    const word = $("#wordMaskOn").checked && inR(wordRanges), act = $("#maskOn").checked && inR(maskRanges);
    $("#actMask").textContent = word ? "Derogatory word masked" : "Derogatory action masked";
    $("#actMask").hidden = !(word || act);
    // mute the sound while a derogatory word is spoken (restore afterwards, unless the user muted)
    const mute = $("#wordMaskOn").checked && inR(muteRanges);
    if (mute && !v.muted) { v.muted = true; mutedByUs = true; } else if (!mute && mutedByUs) { v.muted = false; mutedByUs = false; }
    // live text along with the video (derogatory words already shown as ***)
    const cue = lastCues.find((c) => t >= c.start && t <= c.end);
    $("#liveCap").textContent = cue ? cue.text : "";
  }
  let mutedByUs = false, rafOn = false;
  $("#vidPlayer").addEventListener("play", () => {
    if (rafOn) return; rafOn = true; const v = $("#vidPlayer");
    (function loop() { syncMask(); if (!v.paused && !v.ended) requestAnimationFrame(loop); else rafOn = false; })();
  });

  // ---- word mask: blur 2 s of video at every masked word (independent of the action model)
  let wordRanges = [], muteRanges = [], lastFile = null;
  const BLUR_LEAD = 0.5, BLUR_LEN = 2.0;
  const plain = (x) => x.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
  function computeWordRanges(segments, dur) {
    const r = [], mu = []; let exact = 0, est = 0, untimed = 0;
    segments.forEach((seg) => {
      const hits = masker.mask(seg.text).hits;
      if (!hits.length) return;
      if (seg.start == null) { untimed += hits.length; return; }
      const used = new Set();
      hits.forEach((hit) => {
        const tok = plain(seg.text.slice(hit.start, hit.end));
        let t0 = null, t1 = null;
        (seg.words || []).forEach((w, i) => { if (t0 === null && !used.has(i) && plain(w.word) === tok) { used.add(i); t0 = w.start; t1 = w.end; exact++; } });
        if (t0 === null) { // no word timing: estimate from the position inside the segment
          const end = seg.end == null ? seg.start + 5 : seg.end;
          t0 = seg.start + (hit.start / Math.max(1, seg.text.length)) * (end - seg.start); est++;
        }
        const a = Math.max(0, t0 - BLUR_LEAD), b = a + BLUR_LEN;
        const cl = (x) => (isFinite(dur) ? Math.min(x, dur) : x);
        r.push([a, cl(b)]);
        // sound: mute just the spoken word when its exact time is known, else the whole blur window
        mu.push(t1 !== null ? [Math.max(0, t0 - 0.05), cl(t1 + 0.1)] : [a, cl(b)]);
      });
    });
    return { ranges: mergeRanges(r), mutes: mergeRanges(mu), exact, est, untimed };
  }
  function showWordMask(res) {
    const el = $("#wordMaskInfo"); el.textContent = "";
    if (!res.ranges.length) { el.textContent = res.untimed ? "Masked words found, but this transcript has no timing, so the video cannot be blurred." : "No masked words — nothing to blur."; return; }
    el.append(h("p", { text: "Blurred + muted: " + res.ranges.map(([a, b]) => `${fmtTime(a)}–${fmtTime(b)}`).join(", ") }),
      res.est ? h("p", { text: `${res.est} word time(s) are estimated from the sentence timing (±1 s). The "Local helper" speech option gives exact word times.` }) : "");
  }

  // ---- captions (masked transcript) + ffmpeg command
  let lastCues = [];
  const srtTime = (t) => { const ms = Math.round(t * 1000), z = (n, w) => String(n).padStart(w, "0");
    return `${z(Math.floor(ms / 3600000), 2)}:${z(Math.floor(ms / 60000) % 60, 2)}:${z(Math.floor(ms / 1000) % 60, 2)},${z(ms % 1000, 3)}`; };
  const buildSrt = () => lastCues.map((c, i) => `${i + 1}\n${srtTime(c.start)} --> ${srtTime(c.end)}\n${c.text}\n`).join("\n");
  function currentRanges() { const r = [...wordRanges]; if ($("#alsoAction").checked) r.push(...maskRanges); return mergeRanges(r); }
  function refreshCmd() {
    const el = $("#genCmd"); el.textContent = ""; if (!lastFile) return;
    const rs = currentRanges(), f = (x) => x.toFixed(2), expr = rs.map(([a, b]) => `between(t,${f(a)},${f(b)})`).join("+");
    const vf = [rs.length ? `boxblur=40:5:enable='${expr}'` : "", lastCues.length && $("#capOn").checked ? "subtitles=masked_transcript.srt" : ""].filter(Boolean).join(",");
    const mexpr = muteRanges.map(([a, b]) => `between(t,${f(a)},${f(b)})`).join("+");
    const af = muteRanges.length ? ` -af "volume=0:enable='${mexpr}'"` : "";
    const out = `masked_${lastFile.name.replace(/\.[^.]+$/, "")}.mp4`;
    el.append(h("p", { text: "1) Download the captions (.srt) button above and save it as masked_transcript.srt next to the video. 2) Run:" }),
      h("pre", { class: "cmd", text: `ffmpeg -i "${lastFile.name}"${vf ? ` -vf "${vf}"` : ""}${af} "${out}"` }));
  }
  $("#alsoAction").addEventListener("change", refreshCmd); $("#capOn").addEventListener("change", refreshCmd);
  $("#dlSrt").addEventListener("click", () => download("masked_transcript.srt", buildSrt()));

  // ---- generate a NEW masked video file in the browser (plays it once in real time while recording)
  function drawCaption(ctx, text, W, H) {
    const size = Math.max(14, Math.round(H / 20)); ctx.font = `600 ${size}px system-ui, sans-serif`; ctx.textAlign = "center";
    const words = text.split(" "), lines = []; let cur = "";
    words.forEach((w) => { const t = cur ? cur + " " + w : w; if (ctx.measureText(t).width > W * 0.9 && cur) { lines.push(cur); cur = w; } else cur = t; });
    if (cur) lines.push(cur);
    const lh = size * 1.3, top = H - 12 - lines.length * lh;
    ctx.fillStyle = "rgba(0,0,0,.65)"; ctx.fillRect(0, top - 6, W, lines.length * lh + 12);
    ctx.fillStyle = "#fff"; lines.forEach((l, i) => ctx.fillText(l, W / 2, top + (i + 1) * lh - size * 0.25));
  }
  async function generateMaskedVideo(file, ranges, mutes, cues, onProg) {
    // NOTE: playback and the AudioContext are started synchronously, inside the button click,
    // because browsers only allow them while the click is still "fresh".
    const url = URL.createObjectURL(file), v = document.createElement("video");
    const AC0 = window.AudioContext || window.webkitAudioContext, ac = new AC0();
    v.src = url; v.playsInline = true; v.preload = "auto";
    const firstPlay = v.play().catch(() => null);
    await new Promise((res, rej) => { v.onloadedmetadata = res; v.onerror = () => rej(new Error("The browser cannot play this video.")); });
    const sc = Math.min(1, 960 / v.videoWidth), W = Math.round(v.videoWidth * sc) || 640, H = Math.round(v.videoHeight * sc) || 360;
    const cv = h("canvas", { width: W, height: H }), ctx = cv.getContext("2d");
    const small = h("canvas", { width: 16, height: Math.max(2, Math.round((16 * H) / W)) }), sctx = small.getContext("2d");
    const hasFilter = "filter" in ctx;
    const src = ac.createMediaElementSource(v), gain = ac.createGain(), dest = ac.createMediaStreamDestination();
    src.connect(gain); gain.connect(dest);
    const stream = new MediaStream([...cv.captureStream(30).getVideoTracks(), ...dest.stream.getAudioTracks()]);
    const mime = ["video/webm;codecs=vp8,opus", "video/webm"].find((m) => MediaRecorder.isTypeSupported(m));
    const rec = new MediaRecorder(stream, { mimeType: mime }), chunks = [];
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    const done = new Promise((res) => (rec.onstop = res));
    let stop = false;
    const draw = () => {
      if (stop) return;
      const t = v.currentTime, inR = ranges.some(([a, b]) => t >= a && t <= b);
      if (inR && hasFilter) { ctx.filter = "blur(26px)"; ctx.drawImage(v, 0, 0, W, H); ctx.filter = "none"; }
      else if (inR) { sctx.drawImage(v, 0, 0, small.width, small.height); ctx.imageSmoothingEnabled = false; ctx.drawImage(small, 0, 0, W, H); }
      else ctx.drawImage(v, 0, 0, W, H);
      const cue = cues.find((c) => t >= c.start && t <= c.end);
      if (cue) drawCaption(ctx, cue.text, W, H);
      gain.gain.value = mutes.some(([a, b]) => t >= a && t <= b) ? 0 : 1;
      onProg(v.duration ? t / v.duration : 0);
      requestAnimationFrame(draw);
    };
    v.onended = () => { stop = true; setTimeout(() => rec.stop(), 150); };
    await ac.resume(); await firstPlay; v.currentTime = 0; rec.start(250);
    try { await v.play(); } catch (e) { throw new Error("The browser blocked playback — click the button again."); }
    draw();
    await done; ac.close(); URL.revokeObjectURL(url);
    return new Blob(chunks, { type: "video/webm" });
  }
  $("#genMasked").addEventListener("click", async () => {
    const rs = currentRanges(), btn = $("#genMasked"), cues = $("#capOn").checked ? lastCues : [];
    if (!rs.length && !cues.length) { $("#genStatus").textContent = "Nothing to add: no masked words and no timed transcript."; return; }
    btn.disabled = true; $("#genOut").textContent = ""; $("#genBarWrap").hidden = false;
    $("#genStatus").textContent = "Recording the masked copy — it plays once in real time, please wait…";
    try {
      const blob = await generateMaskedVideo(lastFile, rs, muteRanges, cues, (f) => ($("#genBar").style.width = pct(f)));
      const name = "masked_" + lastFile.name.replace(/\.[^.]+$/, "") + ".webm", u = URL.createObjectURL(blob);
      $("#genStatus").textContent = "Done.";
      $("#genOut").append(h("video", { src: u, controls: true, playsinline: true, style: "margin-top:8px" }),
        h("a", { class: "btn small", href: u, download: name, text: "Download " + name }));
    } catch (e) { $("#genStatus").textContent = "Could not generate: " + e.message; }
    $("#genBarWrap").hidden = true; btn.disabled = false;
  });
  $("#wordMaskOn").addEventListener("change", syncMask);
  $("#vidPlayer").addEventListener("timeupdate", syncMask);
  $("#vidPlayer").addEventListener("seeked", syncMask);
  $("#maskOn").addEventListener("change", syncMask);

  let lastMasked = "";
  async function analyse() {
    const file = vidFile.files[0]; if (!file) return;
    vidGo.disabled = true; $("#vidResult").hidden = true;
    const out = { hits: 0, flaggedSegs: 0, segs: 0, action: null, problems: [] };
    $("#vidPlayer").src = playerUrl; lastFile = file; wordRanges = []; muteRanges = []; lastCues = [];
    $("#wordMaskInfo").textContent = ""; $("#genOut").textContent = ""; $("#genStatus").textContent = ""; $("#genMasked").disabled = true; $("#dlSrt").disabled = true; $("#genCmd").textContent = "";

    // --- action model on the video frames
    $("#actionOut").textContent = ""; $("#timeline").textContent = ""; maskRanges = []; $("#maskInfo").textContent = "Action model not trained or no frames — nothing to mask."; $("#actMask").hidden = true;
    if (!models.action) $("#actionOut").textContent = "Action model not trained yet — train it in tab 3 (clips or demo data).";
    else if (!file.type.startsWith("video/")) $("#actionOut").textContent = "Audio file — no frames to analyse.";
    else {
      try {
        status("Looking at the video frames…"); progress(0);
        const { features, duration } = await DDA.video.extractFeatures(file, { onProgress: progress });
        out.action = models.action.predict(features);
        const ar = await actionRanges(file, duration);
        maskRanges = ar.ranges; showMask(file); syncMask();
        $("#timeline").textContent = ""; $("#timeline").append(renderTimeline(ar.timeline, ar.total));
        $("#actionOut").append(
          h("div", { class: "verdict " + (out.action.flagged ? "bad" : "ok"), text: `${out.action.label} (${pct(out.action.confidence)})` }),
          h("div", {}, probBars(out.action)));
      } catch (e) { out.problems.push("Action: " + e.message); $("#actionOut").textContent = "Could not analyse frames: " + e.message; }
      progress(null);
    }

    // --- speech -> text -> mask
    let tr = null;
    try {
      tr = await DDA.asr.transcribe(file, { model: $("#asrModel").value, onStatus: (m) => status(m) });
    } catch (e) { out.problems.push("Speech: " + e.message); }

    $("#vidResult").hidden = false;
    const segBox = $("#segOut"); segBox.textContent = "";
    if (!tr) {
      $("#maskedTranscript").textContent = "(no transcript)"; $("#rawTranscript").textContent = "";
      segBox.textContent = "Speech could not be converted to text. You can paste a transcript in the box below instead.";
    } else if (!tr.text) {
      $("#maskedTranscript").textContent = "(no speech detected)"; $("#rawTranscript").textContent = "";
    } else {
      out.hits = renderMasked($("#maskedTranscript"), tr.text);
      $("#rawTranscript").textContent = tr.text;
      lastMasked = masker.mask(tr.text).text;
      const wr = computeWordRanges(tr.segments, $("#vidPlayer").duration);
      wordRanges = wr.ranges; muteRanges = wr.mutes; showWordMask(wr);
      lastCues = tr.segments.filter((x) => x.start != null).map((x) => ({ start: x.start, end: x.end == null ? x.start + 3 : x.end, text: masker.mask(x.text).text }));
      $("#genMasked").disabled = !wordRanges.length && !maskRanges.length && !lastCues.length;
      $("#dlSrt").disabled = !lastCues.length; refreshCmd();
      const rows = tr.segments.map((s) => {
        const m = masker.mask(s.text);
        const p = models.speech ? models.speech.predict(s.text) : null;
        const flag = m.hits.length > 0 || (p && p.flagged);
        out.segs++; if (flag) out.flaggedSegs++;
        const cell = h("td"); renderMasked(cell, s.text);
        return h("tr", { class: flag ? "flag" : "" }, h("td", { text: fmtTime(s.start) }), cell,
          h("td", {}, p ? h("span", { class: "pill " + (p.flagged ? "bad" : "ok"), text: p.label }) : "—"),
          h("td", { text: p ? pct(p.confidence) : "" }), h("td", { text: m.hits.length || "" }));
      });
      segBox.append(models.speech ? "" : h("p", { class: "muted", text: "Speech model not trained yet — only the word list was applied." }),
        h("table", {}, h("thead", {}, h("tr", {}, ["Time", "Text (masked)", "Model", "Conf.", "Masked"].map((t) => h("th", { text: t })))), h("tbody", {}, rows)));
    }
    const parts = [];
    if (tr && tr.text) parts.push(`${out.hits} word${out.hits === 1 ? "" : "s"} masked`);
    if (tr && models.speech) parts.push(`${out.flaggedSegs} of ${out.segs} speech segments flagged`);
    if (out.action) parts.push(`action: ${out.action.label} (${pct(out.action.confidence)})`);
    const bad = out.hits > 0 || out.flaggedSegs > 0 || (out.action && out.action.flagged);
    const sum = $("#vidSummary");
    sum.className = "verdict " + (out.problems.length ? "warn" : bad ? "bad" : "ok");
    sum.textContent = (parts.join(" · ") || "Nothing analysed") + (!bad && !out.problems.length ? " — nothing flagged." : "") +
      (out.problems.length ? "  ⚠ " + out.problems.join(" | ") : "");
    status(""); progress(null); vidGo.disabled = false;
    DDA.lastAnalysis = out;
  }
  vidGo.addEventListener("click", analyse);
  $("#dlTranscript").addEventListener("click", () => download("transcript_masked.txt", lastMasked));
  $("#pasteGo").addEventListener("click", () => renderMasked($("#pasteOut"), $("#pasteBox").value));

  // =====================================================================================
  // 3. TRAINING
  // =====================================================================================
  function parseCSV(text) {
    const rows = []; let row = [], cur = "", q = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (q) { if (c === '"') { if (text[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; }
      else if (c === '"') q = true;
      else if (c === ",") { row.push(cur); cur = ""; }
      else if (c === "\n" || c === "\r") { if (c === "\r" && text[i + 1] === "\n") i++; row.push(cur); rows.push(row); row = []; cur = ""; }
      else cur += c;
    }
    if (cur !== "" || row.length) { row.push(cur); rows.push(row); }
    return rows.filter((r) => r.some((x) => x.trim() !== ""));
  }
  const csvCell = (s) => '"' + String(s).replace(/"/g, '""') + '"';

  function renderMetrics(el, m) {
    el.textContent = "";
    if (!m) return;
    el.append(
      h("div", {}, h("span", { class: "stat" }, "Accuracy ", h("b", { text: pct(m.accuracy) })),
        h("span", { class: "stat" }, "Macro F1 ", h("b", { text: m.macroF1.toFixed(2) }))),
      h("p", { class: "muted", text: "Measured by: " + m.method + ". The saved model is then re-trained on all your examples." }),
      h("table", {}, h("thead", {}, h("tr", {}, ["Class", "Precision", "Recall", "F1", "Examples"].map((t) => h("th", { text: t })))),
        h("tbody", {}, m.perClass.map((c) => h("tr", {}, h("td", { text: c.label }), h("td", { text: c.precision.toFixed(2) }),
          h("td", { text: c.recall.toFixed(2) }), h("td", { text: c.f1.toFixed(2) }), h("td", { text: c.support }))))),
      h("p", { class: "muted", text: "Confusion matrix (rows = true class, columns = predicted):" }),
      h("table", { class: "cm" }, h("thead", {}, h("tr", {}, h("th"), m.labels.map((l) => h("th", { text: l })))),
        h("tbody", {}, m.confusion.map((r, i) => h("tr", {}, h("th", { text: m.labels[i] }), r.map((v) => h("td", { text: v })))))));
  }

  const INFO = {
    text: ["Text model", "Classifies typed / on-screen text (comments, captions). CSV columns: text,label."],
    speech: ["Speech model", "Classifies the sentences Whisper hears in a video. CSV columns: text,label (use real transcript sentences)."],
    action: ["Action model", "Classifies how things move in a clip. Add clips with a label — or whole folders named after the label (e.g. neutral/, derogatory_action/)."],
  };

  function trainCard(kind) {
    const ds = datasets[kind], isAction = kind === "action";
    const stat = h("p", { class: "muted" }), msg = h("div", { class: "status" }), metricsEl = h("div");
    const tableWrap = h("div", { class: "scroll" }), listId = "labels-" + kind;
    const labelList = h("datalist", { id: listId });
    const labelIn = h("input", { type: "text", list: listId, placeholder: "label (e.g. neutral)", "aria-label": "label" });
    const textIn = h("input", { type: "text", placeholder: "Type an example sentence…", "aria-label": "example text" });
    const say = (t, err) => { msg.textContent = t; msg.classList.toggle("err", !!err); };

    function save() { if (!store.set("ds." + kind, ds)) say("Could not save the dataset in this browser (storage full) — export a CSV.", true); }
    function refresh() {
      const counts = {}; ds.forEach((r) => (counts[r.label] = (counts[r.label] || 0) + 1));
      const labels = [...new Set([BENIGN, isAction ? "derogatory_action" : "derogatory", ...Object.keys(counts)])];
      labelList.textContent = ""; labels.forEach((l) => labelList.append(h("option", { value: l })));
      const m = models[kind];
      stat.textContent = `${ds.length} examples (${Object.entries(counts).map(([l, c]) => `${l}: ${c}`).join(", ") || "none"}) · ` +
        (m ? `model trained ${new Date(m.meta.trainedAt).toLocaleString()} on ${m.meta.n} examples, accuracy ${pct(m.meta.metrics.accuracy)}` : "model not trained yet");
      tableWrap.textContent = "";
      const rows = ds.slice(-300).map((r) => {
        const i = ds.indexOf(r);
        return h("tr", {}, h("td", { text: isAction ? r.name : r.text }), h("td", {}, h("span", { class: "pill", text: r.label })),
          h("td", {}, h("button", { class: "btn small ghost", title: "Remove", "aria-label": "Remove row", onclick: () => { ds.splice(i, 1); save(); refresh(); } }, "✕")));
      });
      tableWrap.append(ds.length ? h("table", {}, h("tbody", {}, rows)) : h("p", { class: "muted", style: "padding:8px", text: "No data yet." }));
      renderMetrics(metricsEl, m && m.meta.metrics);
      trainListeners.forEach((f) => f());
    }

    // --- add data
    const adders = [];
    if (!isAction) {
      const add = () => {
        const t = textIn.value.trim(), l = labelIn.value.trim().toLowerCase();
        if (!t || !l) return say("Enter both the example text and its label.", true);
        ds.push({ text: t, label: l }); textIn.value = ""; save(); refresh(); say("");
      };
      textIn.addEventListener("keydown", (e) => { if (e.key === "Enter") add(); });
      adders.push(h("div", { class: "mrow" }, textIn, labelIn, h("button", { class: "btn", onclick: add }, "Add")));
    } else {
      const addFiles = async (files, labelOf) => {
        const vids = [...files].filter((f) => f.type.startsWith("video/") || /\.(mp4|webm|mov|m4v|ogv)$/i.test(f.name));
        if (!vids.length) return say("No video files found.", true);
        let ok = 0;
        for (let i = 0; i < vids.length; i++) {
          const label = (labelOf(vids[i]) || "").trim().toLowerCase();
          if (!label) { say("Enter a label first.", true); return; }
          say(`Reading clip ${i + 1}/${vids.length}: ${vids[i].name}…`);
          try { const { features } = await DDA.video.extractFeatures(vids[i]); ds.push({ name: vids[i].name, label, features }); ok++; save(); refresh(); }
          catch (e) { say(`${vids[i].name}: ${e.message}`, true); }
        }
        say(`Added ${ok} of ${vids.length} clips.`);
      };
      const f1 = h("input", { type: "file", accept: "video/*", multiple: true, hidden: true, onchange: (e) => { addFiles(e.target.files, () => labelIn.value); e.target.value = ""; } });
      const f2 = h("input", { type: "file", webkitdirectory: true, hidden: true, onchange: (e) => {
        addFiles(e.target.files, (f) => { const p = (f.webkitRelativePath || "").split("/"); return p.length >= 2 ? p[p.length - 2] : labelIn.value; }); e.target.value = ""; } });
      const pf = h("input", { type: "file", accept: "video/*" }), ps = h("input", { type: "text", placeholder: "from (sec)" }),
        pe = h("input", { type: "text", placeholder: "to (sec)" }), pl = h("input", { type: "text", list: listId, placeholder: "label" });
      const addPart = async () => {
        const f = pf.files[0], a = parseFloat(ps.value), b = parseFloat(pe.value), label = pl.value.trim().toLowerCase();
        if (!f || !(a >= 0) || !(b > a) || !label) return say("Choose a video, then from/to seconds (to > from) and a label.", true);
        if (b - a < 3) return say("A labelled part must be at least 3 seconds long.", true);
        const wins = []; for (let t = a; t + 3 <= b + 0.01; t += 0.5) wins.push([t, t + 3]);
        let n = 0;
        for (let i = 0; i < wins.length; i++) {
          say(`Reading ${label} part ${i + 1}/${wins.length}…`);
          try { const { features } = await DDA.video.extractFeatures(f, { from: wins[i][0], to: wins[i][1] }); ds.push({ name: `${f.name} ${wins[i][0].toFixed(1)}–${wins[i][1].toFixed(1)}s`, label, features }); n++; }
          catch (e) { say(e.message, true); break; }
        }
        save(); refresh(); say(`Added ${n} ${label} examples from ${f.name} (${a}–${b}s).`);
      };
      adders.push(h("div", { class: "mrow" }, h("b", { text: "Label part of one video:" }), pf, ps, pe, pl, h("button", { class: "btn", onclick: addPart }, "Add labelled part")),
        h("p", { class: "hint", text: "Example: your video shows the derogatory action from 6 to 9 s → from 6, to 9, label derogatory_action. Then add its calm parts as neutral. Each part must be ≥ 3 s." }));
      adders.push(h("div", { class: "mrow" }, labelIn,
        h("button", { class: "btn", onclick: () => f1.click() }, "Add clips with this label"), f1,
        h("button", { class: "btn", onclick: () => f2.click() }, "Add folder (folder name = label)"), f2));
    }

    // --- actions
    const trainBtn = h("button", { class: "btn primary", onclick: () => {
      trainBtn.disabled = true; say("Training…");
      setTimeout(() => {
        try { const r = trainKind(kind); say(r.saved ? "Trained and saved in this browser." : "Trained, but it is too big to save in this browser — use “Download model”.", !r.saved); refresh(); }
        catch (e) { say(e.message, true); }
        trainBtn.disabled = false;
      }, 30);
    } }, "Train " + INFO[kind][0].toLowerCase());

    const starter = h("button", { class: "btn", onclick: () => {
      if (isAction) {
        if (ds.some((r) => r.name.startsWith("demo-"))) return say("Demo data is already loaded.");
        const rnd = ml.mulberry32(7);
        for (const lab of [BENIGN, "derogatory_action"]) for (let i = 1; i <= 20; i++)
          ds.push({ name: `demo-${lab}-${String(i).padStart(2, "0")} (synthetic)`, label: lab, features: DDA.video.demoFeatures(lab, rnd) });
        say("Loaded 40 SYNTHETIC clips (slow drift vs. fast jumping). They only prove the pipeline works — replace them with real clips.");
      } else { toRows(DDA.SEED[kind]).forEach((r) => ds.push(r)); say("Starter examples added."); }
      save(); refresh();
    } }, isAction ? "Load demo data (synthetic)" : "Add starter examples");

    const csvIn = h("input", { type: "file", accept: ".csv,text/csv", hidden: true, onchange: async (e) => {
      const f = e.target.files[0]; e.target.value = ""; if (!f) return;
      let rows = parseCSV(await f.text()); if (!rows.length) return say("Empty file.", true);
      const head = rows[0].map((x) => x.trim().toLowerCase());
      let ti = 0, li = 1;
      if (head.includes("text") && head.includes("label")) { ti = head.indexOf("text"); li = head.indexOf("label"); rows = rows.slice(1); }
      let n = 0;
      rows.forEach((r) => { const t = (r[ti] || "").trim(), l = (r[li] || "").trim().toLowerCase(); if (t && l) { ds.push({ text: t, label: l }); n++; } });
      save(); refresh(); say(`Imported ${n} rows.`);
    } });
    const modelIn = h("input", { type: "file", accept: ".json,application/json", hidden: true, onchange: async (e) => {
      const f = e.target.files[0]; e.target.value = ""; if (!f) return;
      try {
        const o = JSON.parse(await f.text());
        if ((o.type === "vector") !== isAction) throw new Error("This model file is for a different model type.");
        models[kind] = isAction ? ml.VectorClassifier.fromJSON(o) : ml.TextClassifier.fromJSON(o);
        store.set("model." + kind, o); refresh(); say("Model loaded.");
      } catch (err) { say("Could not load model: " + err.message, true); }
    } });

    const more = [];
    if (!isAction) more.push(h("button", { class: "btn small", onclick: () => csvIn.click() }, "Import CSV"), csvIn,
      h("button", { class: "btn small", onclick: () => download(kind + "_labels.csv", "text,label\n" + ds.map((r) => csvCell(r.text) + "," + csvCell(r.label)).join("\n") + "\n", "text/csv") }, "Export CSV"));
    more.push(
      h("button", { class: "btn small", onclick: () => { if (models[kind]) download(kind + "_model.json", JSON.stringify(models[kind].toJSON()), "application/json"); else say("Train first.", true); } }, "Download model"),
      h("button", { class: "btn small", onclick: () => modelIn.click() }, "Load model file"), modelIn,
      h("button", { class: "btn small ghost", onclick: () => { if (confirm("Remove all " + kind + " examples?")) { ds.length = 0; save(); refresh(); } } }, "Clear data"));

    const root = h("div", { class: "card" }, h("h3", { text: INFO[kind][0] }), h("p", { class: "muted", text: INFO[kind][1] }), stat, labelList,
      adders, tableWrap, h("div", { class: "row wrapx" }, trainBtn, starter, h("div", { class: "spacer" }), more), msg, metricsEl);
    refresh();
    return root;
  }
  const cards = $("#trainCards");
  for (const k of ["text", "speech", "action"]) cards.append(trainCard(k));

  // =====================================================================================
  // 4. WORD LIST
  // =====================================================================================
  const wordBox = $("#wordBox");
  wordBox.value = masker.words.join("\n");
  $("#wordSave").addEventListener("click", () => {
    masker.setWords(wordBox.value.split(/\r?\n/));
    store.set("lexicon", masker.words); wordBox.value = masker.words.join("\n");
    $("#wordMsg").textContent = `Saved ${masker.words.length} words.`; renderType();
  });
  $("#wordReset").addEventListener("click", () => {
    masker.setWords(DDA.DEFAULT_LEXICON); store.set("lexicon", masker.words); wordBox.value = masker.words.join("\n");
    $("#wordMsg").textContent = "Reset to the starter list."; renderType();
  });

  DDA.app = { getWordRanges: () => wordRanges, getRanges: () => maskRanges, models, datasets, masker, trainKind, store, analyse, renderType, getRaw: () => raw };
  renderType();
})();
