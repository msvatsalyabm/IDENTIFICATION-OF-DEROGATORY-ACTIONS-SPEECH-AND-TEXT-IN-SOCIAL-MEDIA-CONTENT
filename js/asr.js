/* asr.js — speech-to-text fully in the browser (Whisper via transformers.js).
 *
 * The first use downloads the Whisper model (tiny.en ~40 MB, base.en ~80 MB) from the
 * Hugging Face hub and the library from jsDelivr; the browser caches both, so later runs
 * work quickly. The video itself NEVER leaves your computer.
 */
(function (G) {
  const DDA = (G.DDA = G.DDA || {});
  const LIB_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.2";

  const MODELS = [
    { id: "Xenova/whisper-tiny.en", name: "Whisper tiny — English (fastest, ~40 MB)" },
    { id: "Xenova/whisper-base.en", name: "Whisper base — English (more accurate, ~80 MB)" },
    { id: "Xenova/whisper-tiny", name: "Whisper tiny — multilingual" },
    { id: "Xenova/whisper-base", name: "Whisper base — multilingual" },
    { id: "local", name: "Local helper — ffmpeg + faster-whisper (offline, start it first)" },
  ];
  const LOCAL_URL = "http://127.0.0.1:8765/transcribe";

  // Send the file to the helper in /server, which uses ffmpeg + faster-whisper on this computer.
  async function transcribeLocal(file, onStatus) {
    onStatus("Sending the video to the local helper (ffmpeg + Whisper)… this can take a while.");
    let res;
    try { res = await fetch(LOCAL_URL, { method: "POST", body: file }); }
    catch (e) { throw new Error("Local helper not running. Start it with start_local_helper.bat (or .sh), then try again."); }
    const j = await res.json();
    if (!res.ok) throw new Error(j.error || "Local helper failed.");
    return j;
  }

  let pipe = null, loadedId = null;

  async function decodeAudio(file) {
    const AC = G.AudioContext || G.webkitAudioContext;
    const ctx = new AC({ sampleRate: 16000 });
    try {
      const ab = await ctx.decodeAudioData(await file.arrayBuffer());
      const n = ab.length, out = new Float32Array(n);
      for (let c = 0; c < ab.numberOfChannels; c++) {
        const ch = ab.getChannelData(c);
        for (let i = 0; i < n; i++) out[i] += ch[i] / ab.numberOfChannels;
      }
      return out;
    } catch (e) {
      throw new Error("Could not read audio from this file (no audio track, or an unsupported codec).");
    } finally { ctx.close && ctx.close(); }
  }

  function splitSentences(text) {
    return text.split(/(?<=[.!?])\s+/).map((t) => t.trim()).filter(Boolean).map((t) => ({ start: null, end: null, text: t }));
  }

  async function transcribe(file, { model = MODELS[0].id, onStatus = () => {} } = {}) {
    if (model === "local") return transcribeLocal(file, onStatus);
    onStatus("Reading audio from the video…");
    const audio = await decodeAudio(file);
    if (!audio.some((v) => Math.abs(v) > 1e-4)) return { text: "", segments: [] };

    if (!pipe || loadedId !== model) {
      onStatus("Loading speech model (first time downloads it)…");
      let lib;
      try { lib = await import(LIB_URL); }
      catch (e) { throw new Error("Could not load the speech library from the internet (" + LIB_URL + "). Check your connection."); }
      const files = {};
      pipe = await lib.pipeline("automatic-speech-recognition", model, {
        dtype: "q8",
        progress_callback: (p) => {
          if (p.status === "progress" && p.file) {
            files[p.file] = p.progress || 0;
            const vals = Object.values(files);
            onStatus("Downloading speech model… " + Math.round(vals.reduce((a, b) => a + b, 0) / vals.length) + "%");
          }
        },
      });
      loadedId = model;
    }
    onStatus("Converting speech to text… (this can take a while on long videos)");
    const res = await pipe(audio, { return_timestamps: true, chunk_length_s: 30, stride_length_s: 5 });
    const text = (res.text || "").trim();
    let segments = (res.chunks || []).map((c) => ({
      start: c.timestamp ? c.timestamp[0] : null,
      end: c.timestamp ? c.timestamp[1] : null,
      text: (c.text || "").trim(),
    })).filter((s) => s.text);
    if (!segments.length && text) segments = splitSentences(text);
    return { text, segments };
  }

  // DDA.asr.transcribe can be swapped out (the automated tests do this).
  DDA.asr = { MODELS, transcribe, decodeAudio };
})(typeof window !== "undefined" ? window : globalThis);
