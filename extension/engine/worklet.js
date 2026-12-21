// Say it Loud: AudioWorklet processor. Loaded after dsp.js (same worklet scope).
// Input: 2 channels (mid, side). Output: 2 channels (processed mid, delayed side).
// Hops go to the model worker over a MessagePort handed over by content.js; results come back the same way.

class SilProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.model = null; // MessagePort to the model worker
    this.core = new SilCore((k, x) => {
      if (this.model) this.model.postMessage({ k, x }, [x.buffer]);
    });
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === "model-port") {
        this.model = e.ports[0];
        this.model.onmessage = (ev) => {
          const r = ev.data;
          if (r.y) this.core.onResult(r.k, r.y);
          else this.port.postMessage(r); // status messages from the worker -> content.js
        };
      } else if (m.type === "gains") this.core.setGains(m.gains);
      else if (m.type === "stats") this.port.postMessage({ type: "stats", late: this.core.late, ready: this.core.ready });
    };
  }

  process(inputs, outputs) {
    const inp = inputs[0], out = outputs[0];
    const n = out[0].length;
    const mid = inp[0] || new Float32Array(n);
    const side = inp[1] || new Float32Array(n);
    this.core.process(mid, side, out[0], out[1] || new Float32Array(n));
    return true;
  }
}

registerProcessor("say-it-loud", SilProcessor);
