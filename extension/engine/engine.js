// Say it Loud: hidden extension frame that owns the model worker.
// Pages cannot start workers from extension files, so content.js adds this frame and passes it a MessagePort;
// the port goes straight to the worker, so audio hops travel worklet <-> worker without touching the page.
const worker = new Worker("worker.js", { type: "module" });
window.addEventListener("message", (e) => {
  if (e.data && e.data.type === "say-it-loud-port" && e.ports[0]) {
    worker.postMessage({ type: "port" }, [e.ports[0]]);
  }
});
