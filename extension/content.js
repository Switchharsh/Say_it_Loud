// Say it Loud: content script.
// Injected only when the user turns the extension on for a tab (or on sites they chose to remember),
// so nothing runs on pages where it isn't used.
//
// Audio path (Firefox has no tab-capture API, so we hook the page's <video>/<audio> elements):
//
//   media element ─► input (forced stereo) ─► split L/R ─► mid = (L+R)/2 ─┬─► speech estimator ─► D
//                                                         side = (L−R)/2  │
//                                                                         └─► (mid itself)
//   out_mid = gb·mid + (gd − gb)·D      (= gd·D + gb·(mid − D), i.e. dialogue·gd + background·gb)
//   out_L = out_mid + gb·side,  out_R = out_mid − gb·side   ─► limiter ─► speakers
//
// With gd = gb = 1 the output equals the input exactly, whatever the estimator does.
// The estimator is a placeholder band-pass filter for now; the AI model will replace it
// (see makeSpeechEstimator). If the model adds latency, the mid/side paths must be delayed by the same amount.

(() => {
  if (window.__sayItLoud) return;
  window.__sayItLoud = true;

  const api = globalThis.browser ?? globalThis.chrome;
  const DEFAULTS = { dialogueDb: 0, backgroundDb: 0 };
  const MIN_DB = -40; // slider bottom = off

  const S = {
    enabled: false,
    compare: false, // A/B: true = hear the original
    settings: { ...DEFAULTS },
    els: [],
    seen: new WeakSet(),
    skipped: 0,
  };
  let ctx = null;
  let g = null;
  let observer = null;
  let sleepTimer = null;

  const dbToGain = (db) => (db <= MIN_DB ? 0 : Math.pow(10, db / 20));

  // ---- speech estimator (placeholder until the model) ---------------------------------------
  function makeSpeechEstimator(ctx) {
    const hp = ctx.createBiquadFilter();
    hp.type = "highpass";
    hp.frequency.value = 150;
    hp.Q.value = 0.707;
    const lp = ctx.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.value = 5000;
    lp.Q.value = 0.707;
    hp.connect(lp);
    return { input: hp, output: lp, latencySamples: 0, name: "speech band filter (placeholder)" };
  }

  // ---- audio graph ---------------------------------------------------------------------------
  function buildGraph() {
    ctx = new AudioContext();
    const gain = (v = 1) => {
      const n = ctx.createGain();
      n.gain.value = v;
      return n;
    };

    const input = gain(1);
    input.channelCount = 2;
    input.channelCountMode = "explicit";
    input.channelInterpretation = "speakers"; // mono sources are copied to both channels

    const split = ctx.createChannelSplitter(2);
    input.connect(split);

    const mid = gain(0.5);
    split.connect(mid, 0);
    split.connect(mid, 1);

    const sideL = gain(0.5);
    const sideR = gain(-0.5);
    const side = gain(1);
    split.connect(sideL, 0);
    split.connect(sideR, 1);
    sideL.connect(side);
    sideR.connect(side);

    const est = makeSpeechEstimator(ctx);
    mid.connect(est.input);
    const dDiff = gain(0);
    est.output.connect(dDiff);

    const midB = gain(1);
    mid.connect(midB);

    const outMid = gain(1);
    dDiff.connect(outMid);
    midB.connect(outMid);

    const sideB = gain(1);
    side.connect(sideB);
    const sideInv = gain(-1);
    sideB.connect(sideInv);

    const merge = ctx.createChannelMerger(2);
    outMid.connect(merge, 0, 0);
    outMid.connect(merge, 0, 1);
    sideB.connect(merge, 0, 0);
    sideInv.connect(merge, 0, 1);

    // Safety limiter so a dialogue boost can't clip.
    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -1;
    limiter.knee.value = 0;
    limiter.ratio.value = 20;
    limiter.attack.value = 0.003;
    limiter.release.value = 0.1;

    const proc = gain(0);
    const bypass = gain(1);
    merge.connect(limiter);
    limiter.connect(proc);
    proc.connect(ctx.destination);
    input.connect(bypass);
    bypass.connect(ctx.destination);

    g = { input, dDiff, midB, sideB, proc, bypass, estimator: est.name };
    applyGains();
    applyRouting();
  }

  function ramp(param, value) {
    param.setTargetAtTime(value, ctx.currentTime, 0.03);
  }

  function applyGains() {
    if (!g) return;
    const gd = dbToGain(S.settings.dialogueDb);
    const gb = dbToGain(S.settings.backgroundDb);
    ramp(g.dDiff.gain, gd - gb);
    ramp(g.midB.gain, gb);
    ramp(g.sideB.gain, gb);
  }

  function applyRouting() {
    if (!g) return;
    const processed = S.enabled && !S.compare;
    ramp(g.proc.gain, processed ? 1 : 0);
    ramp(g.bypass.gain, processed ? 0 : 1);
  }

  // ---- media elements ------------------------------------------------------------------------
  // Cross-origin media without CORS would play as silence through Web Audio, so skip it.
  function canAttach(el) {
    if (el.srcObject) return true;
    const src = el.currentSrc || el.src;
    if (!src) return null; // not loaded yet
    if (src.startsWith("blob:") || src.startsWith("data:")) return true; // MSE streams (YouTube, Twitch, ...)
    try {
      if (new URL(src, location.href).origin === location.origin) return true;
    } catch {
      return false;
    }
    return !!el.crossOrigin;
  }

  function attach(el) {
    if (S.seen.has(el)) return;
    const ok = canAttach(el);
    if (ok === null) {
      el.addEventListener("loadedmetadata", () => S.enabled && attach(el), { once: true });
      return;
    }
    S.seen.add(el);
    if (!ok) {
      S.skipped++;
      return;
    }
    if (!ctx) buildGraph();
    try {
      ctx.createMediaElementSource(el).connect(g.input);
    } catch (e) {
      S.skipped++;
      return;
    }
    S.els.push(el);
    el.addEventListener("play", wake);
    el.addEventListener("playing", wake);
    el.addEventListener("pause", maybeSleep);
    el.addEventListener("ended", maybeSleep);
    if (!el.paused) wake();
  }

  function scan(root = document) {
    root.querySelectorAll("video, audio").forEach(attach);
  }

  // Keep CPU near zero when nothing plays: suspend the audio context while all media is paused.
  function wake() {
    clearTimeout(sleepTimer);
    if (ctx && ctx.state !== "running") ctx.resume();
  }
  function maybeSleep() {
    clearTimeout(sleepTimer);
    sleepTimer = setTimeout(() => {
      if (ctx && S.els.every((e) => e.paused || e.ended)) ctx.suspend();
    }, 1000);
  }

  // ---- on / off ------------------------------------------------------------------------------
  function enable() {
    S.enabled = true;
    scan();
    if (!observer) {
      observer = new MutationObserver((muts) => {
        for (const m of muts)
          for (const n of m.addedNodes) {
            if (n.nodeType !== 1) continue;
            if (n.matches?.("video, audio")) attach(n);
            else if (n.querySelector?.("video, audio")) scan(n);
          }
      });
    }
    observer.observe(document.documentElement, { childList: true, subtree: true });
    applyRouting();
  }

  function disable() {
    S.enabled = false;
    observer?.disconnect();
    applyRouting(); // hooked elements can't be un-hooked, so they go through the bypass path
  }

  function status() {
    return {
      enabled: S.enabled,
      compare: S.compare,
      attached: S.els.length,
      skipped: S.skipped,
      audioState: ctx ? ctx.state : "not started",
      engine: g ? g.estimator : "speech band filter (placeholder)",
    };
  }

  api.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || !msg.cmd) return;
    if (msg.cmd === "enable") enable();
    else if (msg.cmd === "disable") disable();
    else if (msg.cmd === "compare") {
      S.compare = !!msg.on;
      applyRouting();
    } else if (msg.cmd !== "status") return;
    sendResponse(status());
  });

  api.storage.onChanged.addListener((changes, area) => {
    if (area === "local" && changes.settings) {
      S.settings = { ...DEFAULTS, ...changes.settings.newValue };
      applyGains();
    }
  });

  api.storage.local.get("settings").then(({ settings }) => {
    S.settings = { ...DEFAULTS, ...settings };
    applyGains();
  });

  enable();
})();
