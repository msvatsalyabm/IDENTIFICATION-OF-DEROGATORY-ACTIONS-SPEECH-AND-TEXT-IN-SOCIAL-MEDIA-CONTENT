/* lexicon.js — word masking.
 *
 *  1. Whole-word match  : "idiot", "idiots", "1d10t", "stuuupid"  -> ******
 *  2. Half-typed match  : while you are still typing a word, once you have typed
 *                         at least HALF of a lexicon word (and >= 3 letters) the word under the
 *                         cursor is masked:  "idi" -> ***,  "stup" -> ****
 *
 *  The mask has the SAME LENGTH as the text it hides, so the text box can keep a
 *  hidden "raw" copy in sync character-by-character (see app.js).
 */
(function (G) {
  const DDA = (G.DDA = G.DDA || {});

  // Small starter list of unambiguous insults. Edit it in the "Word list" tab — add your own.
  const DEFAULT_LEXICON = [
    "idiot", "moron", "stupid", "dumb", "dumbass", "loser", "pathetic", "worthless",
    "scum", "scumbag", "creep", "jerk", "imbecile", "bastard", "bitch", "asshole",
    "jackass", "shithead",
  ];

  const LEET = { "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s" };
  const SUFFIXES = new Set(["s", "es", "ed", "ing", "er", "ers", "ly", "y", "ish"]);
  const TOKEN_RE = /[\p{L}\p{N}@$']+/gu;

  // lower-case, undo simple leetspeak, drop stray symbols, collapse repeated letters
  function canon(tok) {
    let s = tok.toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "");
    s = s.replace(/[013457@$]/g, (c) => LEET[c] || c).replace(/[^a-z]/g, "");
    return s.replace(/(.)\1+/g, "$1");
  }

  class Masker {
    constructor(words = DEFAULT_LEXICON, opts = {}) {
      this.minChars = opts.minChars ?? 3;
      this.fraction = opts.fraction ?? 0.5;
      this.maskChar = opts.maskChar ?? "*";
      this.setWords(words);
    }
    setWords(words) {
      this.words = [...new Set(words.map((w) => w.trim().toLowerCase()).filter(Boolean))];
      this.canonWords = this.words.map((w) => ({ w, c: canon(w) })).filter((x) => x.c.length >= 2);
    }
    _full(tok) {
      const ct = canon(tok);
      if (!ct) return null;
      for (const { w, c } of this.canonWords) {
        if (ct === c) return w;
        if (ct.startsWith(c) && SUFFIXES.has(ct.slice(c.length))) return w;
      }
      return null;
    }
    _partial(tok) {
      const ct = canon(tok);
      if (ct.length < this.minChars) return null;
      for (const { w, c } of this.canonWords) {
        const need = Math.max(this.minChars, Math.ceil(c.length * this.fraction));
        if (ct.length >= need && ct.length < c.length && c.startsWith(ct)) return w;
      }
      return null;
    }
    /**
     * @param {string} text
     * @param {{caret?:number|null, keepPartial?:boolean}} o
     *   caret       : cursor position; the word touching it may be masked while half-typed
     *   keepPartial : also keep masking half-typed words after the cursor has left them
     * @returns {{text:string, hits:{start:number,end:number,word:string,kind:string}[]}}
     */
    mask(text, { caret = null, keepPartial = false } = {}) {
      const hits = [];
      let out = text;
      for (const m of text.matchAll(TOKEN_RE)) {
        const start = m.index, end = start + m[0].length;
        let word = this._full(m[0]), kind = "full";
        if (!word) {
          const underCaret = caret !== null && caret >= start && caret <= end;
          if (underCaret || keepPartial) { word = this._partial(m[0]); kind = "partial"; }
        }
        if (word) {
          hits.push({ start, end, word, kind });
          out = out.slice(0, start) + this.maskChar.repeat(end - start) + out.slice(end);
        }
      }
      return { text: out, hits };
    }
  }

  DDA.DEFAULT_LEXICON = DEFAULT_LEXICON;
  DDA.Masker = Masker;
})(typeof window !== "undefined" ? window : globalThis);
