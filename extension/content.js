// Say it Loud: content script (runs after engine/dsp.js, which defines SilCore).
// Injected only when the user turns the extension on for a tab (or on sites they chose to remember),
// so nothing runs on pages where it isn't used.
//
// Audio path (Firefox has no tab-capture API, so we hook the page's <video>/<audio> elements):
//
//   media ─► input (stereo) ─► mid = (L+R)/2, side = (L−R)/2 ─► engine ─► out_mid, out_side
//                                                                 │
//                         engine = AudioWorklet (engine/worklet.js), or a ScriptProcessor fallback when the
//                         page's security policy blocks worklets; both run SilCore (engine/dsp.js):
//                         out_mid = mid + (gd−1)·dialogue + (gm−1)·music + (ge−1)·effects
//                         the stems come from the AI model, which runs in a worker inside a hidden extension frame
//
//   out_L = out_mid + out_side,  out_R = out_mid − out_side  ─► limiter ─► speakers
//
// All gains at 0 dB give back the original exactly. The side channel (stereo width, mostly music and effects)
// follows the average of the music and effects gains.

(() => {
  if (window.__sayItLoud) return;
  window.__sayItLoud = true;

  const api = globalThis.browser ?? globalThis.chrome;
  const DEFAULTS = { dialogueDb: 0, musicDb: 0, effectsDb: 0, model: "default" };
  const MIN_DB = -40; // slider bottom = off (music, effects)

  const S = {
    enabled: false,
    compare: false, // A/B: true = hear the original
    settings: { ...DEFAULTS },
    els: [],
    seen: new WeakSet(),
    skipped: 0,
    engine: "starting…",
    engineKind: null, // "worklet" | "main thread"
    model: null, // {ok, name, error}
    late: 0,
  };
  let ctx = null;
  let g = null;
  let node = null; // engine node (AudioWorkletNode or ScriptProcessorNode)
  let core = null; // SilCore when the ScriptProcessor fallback is used
  let observer = null;
  let sleepTimer = null;
  let frame = null;
  let control = null; // control port to the model worker

  const dbToGain = (db) => (db <= MIN_DB ? 0 : Math.pow(10, db / 20));

  // ---- model frame ---------------------------------------------------------------------------
  // Resolves to {audio, control}: MessagePorts connected to the model worker.
  function modelPorts() {
    return new Promise((resolve) => {
      const send = () => {
        const a = new MessageChannel();
        const c = new MessageChannel();
        frame.contentWindow.postMessage({ type: "say-it-loud-ports" }, "*", [a.port2, c.port2]);
        resolve({ audio: a.port1, control: c.port1 });
      };
      if (!frame) {
        frame = document.createElement("iframe");
        frame.src = api.runtime.getURL("engine/engine.html");
        frame.setAttribute("aria-hidden", "true");
        frame.style.cssText = "display:none!important";
        frame.addEventListener("load", send, { once: true });
        (document.body || document.documentElement).appendChild(frame);
      } else send();
    });
  }

  function onModelStatus(m) {
    if (m.type !== "model") return;
    S.model = m;
    S.engine = m.ok ? `AI model ${m.name} (${S.engineKind})` : `model failed to load: ${m.error}`;
  }

  function selectModel() {
    if (control) control.postMessage({ type: "select", id: S.settings.model || "default" });
  }

  // ---- engine --------------------------------------------------------------------------------
  async function makeEngine() {
    const ports = await modelPorts();
    control = ports.control;
    control.onmessage = (e) => onModelStatus(e.data);
    try {
      await ctx.audioWorklet.addModule(api.runtime.getURL("engine/dsp.js"));
      await ctx.audioWorklet.addModule(api.runtime.getURL("engine/worklet.js"));
      node = new AudioWorkletNode(ctx, "say-it-loud", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2],
        channelCount: 2,
        channelCountMode: "explicit",
        channelInterpretation: "discrete",
      });
      S.engineKind = "worklet";
      node.port.onmessage = (e) => {
        if (e.data.type === "stats") S.late = e.data.late;
      };
      node.port.postMessage({ type: "model-port" }, [ports.audio]);
    } catch (err) {
      // The page blocks worklets: run the same core on the main thread.
      S.engineKind = "main thread";
      const audio = ports.audio;
      core = new SilCore((k, x) => audio.postMessage({ k, x }, [x.buffer]));
      audio.onmessage = (e) => e.data.y && core.onResult(e.data.k, e.data.y);
      node = ctx.createScriptProcessor(1024, 2, 2);
      node.channelCountMode = "explicit";
      node.channelInterpretation = "discrete";
      node.onaudioprocess = (e) => {
        const i = e.inputBuffer, o = e.outputBuffer;
        core.process(i.getChannelData(0), i.getChannelData(1), o.getChannelData(0), o.getChannelData(1));
      };
    }
    if (!S.model) S.engine = `loading AI model (${S.engineKind})…`;
    selectModel();
    return node;
  }

  // ---- audio graph ---------------------------------------------------------------------------
  function buildGraph() {
    try {
      ctx = new AudioContext({ sampleRate: 48000 }); // the engine expects 48 kHz (2 × the model's 24 kHz)
    } catch {
      ctx = new AudioContext();
    }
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
    const ms = ctx.createChannelMerger(2); // ch0 = mid, ch1 = side
    mid.connect(ms, 0, 0);
    side.connect(ms, 0, 1);

    // Safety limiter so a dialogue boost can't clip.
    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -1;
    limiter.knee.value = 0;
    limiter.ratio.value = 20;
    limiter.attack.value = 0.003;
    limiter.release.value = 0.1;

    const proc = gain(0);
    const bypass = gain(1);
    limiter.connect(proc);
    proc.connect(ctx.destination);
    input.connect(bypass);
    bypass.connect(ctx.destination);
    g = { input, ms, limiter, proc, bypass, ready: false };

    if (ctx.sampleRate !== 48000) {
      S.engine = `unsupported audio rate ${ctx.sampleRate} Hz (passing audio through)`;
      return;
    }
    makeEngine().then((eng) => {
      const sp = ctx.createChannelSplitter(2);
      ms.connect(eng);
      eng.connect(sp);
      const outMid = gain(1);
      const outSide = gain(1);
      const sideInv = gain(-1);
      sp.connect(outMid, 0);
      sp.connect(outSide, 1);
      outSide.connect(sideInv);
      const merge = ctx.createChannelMerger(2);
      outMid.connect(merge, 0, 0);
      outMid.connect(merge, 0, 1);
      outSide.connect(merge, 0, 0);
      sideInv.connect(merge, 0, 1);
      merge.connect(limiter);
      g.ready = true;
      applyGains();
      applyRouting();
    });
  }

  function ramp(param, value) {
    param.setTargetAtTime(value, ctx.currentTime, 0.03);
  }

  function applyGains() {
    if (!g || !g.ready) return;
    const d = dbToGain(S.settings.dialogueDb);
    const m = dbToGain(S.settings.musicDb);
    const e = dbToGain(S.settings.effectsDb);
    const gains = { d, m, e, s: (m + e) / 2 };
    if (core) core.setGains(gains);
    else node.port.postMessage({ type: "gains", gains });
  }

  function applyRouting() {
    if (!g) return;
    const processed = S.enabled && !S.compare && g.ready;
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

  // Keep CPU near zero when nothing plays: suspend the audio context (and so the model) while all media is paused.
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
    if (node && !core) node.port.postMessage({ type: "stats" });
    else if (core) S.late = core.late;
    return {
      enabled: S.enabled,
      compare: S.compare,
      attached: S.els.length,
      skipped: S.skipped,
      audioState: ctx ? ctx.state : "not started",
      engine: ctx ? S.engine : "AI model (starts with the first video)",
      latencyMs: Math.round((SilCore.LATENCY48 / 48) * 10) / 10,
      late: S.late,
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
      const before = S.settings.model;
      S.settings = { ...DEFAULTS, ...changes.settings.newValue };
      applyGains();
      if (S.settings.model !== before) selectModel();
    }
  });

  api.storage.local.get("settings").then(({ settings }) => {
    S.settings = { ...DEFAULTS, ...settings };
    applyGains();
    selectModel();
  });

  // Test hook for the automated browser test (localhost only, so ordinary sites can't query the extension).
  if (location.hostname === "localhost") {
    document.documentElement.addEventListener("say-it-loud-status", () => {
      document.documentElement.dataset.sayItLoud = JSON.stringify(status());
    });
  }

  enable();
})();
