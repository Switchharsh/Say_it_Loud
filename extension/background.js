// Say it Loud: background script.
// Only wakes up on permission changes, so it costs nothing while you browse.
//
// "Remember on this site" needs a site permission. In Firefox the popup closes when the permission
// prompt appears, so the popup stores the origin as "pending" and this script finishes the job.

const api = globalThis.browser ?? globalThis.chrome;

const scriptId = (origin) => "site-" + origin.replace(/[^a-z0-9]/gi, "_");

async function remember(origin) {
  const id = scriptId(origin);
  const existing = await api.scripting.getRegisteredContentScripts({ ids: [id] });
  if (!existing.length) {
    await api.scripting.registerContentScripts([
      { id, matches: [origin + "/*"], js: ["engine/dsp.js", "content.js"], runAt: "document_idle", persistAcrossSessions: true },
    ]);
  }
  const { sites = {} } = await api.storage.local.get("sites");
  sites[origin] = true;
  await api.storage.local.set({ sites });
}

async function forget(origin) {
  const id = scriptId(origin);
  const existing = await api.scripting.getRegisteredContentScripts({ ids: [id] });
  if (existing.length) await api.scripting.unregisterContentScripts({ ids: [id] });
  const { sites = {} } = await api.storage.local.get("sites");
  delete sites[origin];
  await api.storage.local.set({ sites });
}

api.permissions.onAdded.addListener(async ({ origins = [] }) => {
  const { pendingRemember } = await api.storage.local.get("pendingRemember");
  if (!pendingRemember) return;
  if (origins.some((o) => o.startsWith(pendingRemember))) {
    await remember(pendingRemember);
    await api.storage.local.remove("pendingRemember");
  }
});

api.permissions.onRemoved.addListener(async ({ origins = [] }) => {
  for (const o of origins) await forget(o.replace(/\/\*$/, ""));
});

api.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.cmd === "remember") remember(msg.origin).then(() => sendResponse(true));
  else if (msg?.cmd === "forget") forget(msg.origin).then(() => sendResponse(true));
  else return;
  return true; // async response
});
