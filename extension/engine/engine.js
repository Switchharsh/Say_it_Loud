// Say it Loud: hidden extension frame that owns the model worker.
// Pages cannot start workers from extension files, so content.js adds this frame and passes it two MessagePorts
// (audio, control); they go straight to the worker, so audio hops travel worklet <-> worker without touching the page.
const worker = new Worker("worker.js", { type: "module" });
window.addEventListener("message", (e) => {
  if (e.data && e.data.type === "say-it-loud-ports" && e.ports.length === 2) {
    worker.postMessage({ type: "ports" }, [e.ports[0], e.ports[1]]);
  }
});
