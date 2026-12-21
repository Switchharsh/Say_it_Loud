// Say it Loud: model worker. Runs the streaming separator with ONNX Runtime Web (WebAssembly, one thread).
// Each message {k, x} is one 16 ms hop of 24 kHz audio; the reply {k, y} holds dialogue, music and effects
// (3 × 384 samples) for the previous hop. The network's memory (state tensors) is kept between hops.
import * as ort from "../lib/ort/ort.wasm.min.mjs";

ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;
ort.env.wasm.wasmPaths = new URL("../lib/ort/", import.meta.url).href;

const ports = [];
let sess = null, meta = null, failed = null;
const states = new Map(); // port -> state tensors (one stream per page)

async function load() {
  meta = await (await fetch(new URL("../models/model.json", import.meta.url))).json();
  const bytes = await (await fetch(new URL("../models/" + meta.file, import.meta.url))).arrayBuffer();
  sess = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
}
const ready = load().catch((e) => { failed = String(e); });

function freshState() {
  return meta.state_shapes.map((s) => new ort.Tensor("float32", new Float32Array(s.reduce((a, b) => a * b, 1)), s));
}

function attach(port) {
  let queue = Promise.resolve();
  port.onmessage = (e) => {
    const { k, x } = e.data;
    queue = queue.then(async () => {
      await ready;
      if (failed) return;
      if (!states.has(port) || x === undefined) states.set(port, freshState());
      if (x === undefined) return; // reset request
      const st = states.get(port);
      const feeds = { x: new ort.Tensor("float32", x, [1, x.length]) };
      sess.inputNames.slice(1).forEach((n, i) => (feeds[n] = st[i]));
      const r = await sess.run(feeds);
      states.set(port, sess.outputNames.slice(1).map((n) => r[n]));
      const y = r[sess.outputNames[0]].data;
      port.postMessage({ k, y }, [y.buffer]);
    });
  };
  ready.then(() => port.postMessage({ type: "model", ok: !failed, error: failed, name: meta && meta.name }));
}

self.onmessage = (e) => {
  if (e.data && e.data.type === "port" && e.ports[0]) attach(e.ports[0]);
};
