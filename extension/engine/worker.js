// Say it Loud: model worker. Runs the streaming separator with ONNX Runtime Web (WebAssembly, one thread).
// Each page connects with two ports:
//   audio:   {k, x} = one 16 ms hop of 24 kHz audio  ->  {k, y} = dialogue, music, effects (3 × 384) for the previous hop
//   control: {type: "select", id} chooses the model variant; status replies {type: "model", ok, name, error}
// The network's memory (state tensors) is kept between hops and reset when the model changes.
import * as ort from "../lib/ort/ort.wasm.min.mjs";

ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;
ort.env.wasm.wasmPaths = new URL("../lib/ort/", import.meta.url).href;

const url = (f) => new URL("../models/" + f, import.meta.url);
const catalog = fetch(url("models.json")).then((r) => r.json());
const sessions = new Map(); // id -> Promise<{sess, meta}>

function load(id) {
  if (!sessions.has(id)) {
    sessions.set(id, (async () => {
      const cat = await catalog;
      const meta = cat.models[id] || cat.models[cat.default];
      const bytes = await (await fetch(url(meta.file))).arrayBuffer();
      const sess = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      return { sess, meta };
    })());
  }
  return sessions.get(id);
}

function freshState(meta) {
  return meta.state_shapes.map((s) => new ort.Tensor("float32", new Float32Array(s.reduce((a, b) => a * b, 1)), s));
}

function attach(audio, control) {
  let current = null; // {sess, meta}
  let state = null;
  let queue = Promise.resolve();

  async function select(id) {
    try {
      const cat = await catalog;
      id = cat.models[id] ? id : cat.default;
      current = await load(id);
      state = freshState(current.meta);
      control.postMessage({ type: "model", ok: true, id, name: current.meta.name });
    } catch (e) {
      current = null;
      control.postMessage({ type: "model", ok: false, error: String(e) });
    }
  }

  control.onmessage = (e) => {
    if (e.data && e.data.type === "select") queue = queue.then(() => select(e.data.id));
  };

  audio.onmessage = (e) => {
    const { k, x } = e.data;
    queue = queue.then(async () => {
      if (!current) return;
      const { sess } = current;
      const feeds = { x: new ort.Tensor("float32", x, [1, x.length]) };
      sess.inputNames.slice(1).forEach((n, i) => (feeds[n] = state[i]));
      const r = await sess.run(feeds);
      state = sess.outputNames.slice(1).map((n) => r[n]);
      const y = r[sess.outputNames[0]].data;
      audio.postMessage({ k, y }, [y.buffer]);
    });
  };
}

self.onmessage = (e) => {
  if (e.data && e.data.type === "ports" && e.ports.length === 2) attach(e.ports[0], e.ports[1]);
};
