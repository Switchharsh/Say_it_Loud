const api = globalThis.browser ?? globalThis.chrome;
const $ = (id) => document.getElementById(id);
const DEFAULTS = { dialogueDb: 0, musicDb: 0, effectsDb: 0, model: "default" };

let tab = null;
let origin = null;
let settings = { ...DEFAULTS };

const fmt = (db, min) => (db <= min ? "off" : (db > 0 ? "+" : "") + db + " dB");

async function tabStatus() {
  try {
    return await api.tabs.sendMessage(tab.id, { cmd: "status" });
  } catch {
    return null; // not injected on this tab
  }
}

function render(st) {
  const on = !!st?.enabled;
  $("power").textContent = on ? "Turn off for this tab" : "Turn on for this tab";
  $("power").classList.toggle("on", on);
  $("controls").classList.toggle("off", !on);
  $("compare").setAttribute("aria-pressed", String(!!st?.compare));
  if (!st) $("status").textContent = "Off on this tab.";
  else if (!on) $("status").textContent = "Paused on this tab.";
  else if (st.attached === 0)
    $("status").textContent = st.skipped
      ? "On, but this site's player can't be processed (it's served from another domain)."
      : "On. Waiting for a video or audio to play…";
  else $("status").textContent = `On: processing ${st.attached} player${st.attached > 1 ? "s" : ""}.`;
  if (st?.engine) $("engine").textContent = st.engine;
  $("info").textContent = st ? `Audio: ${st.audioState}` + (st.latencyMs ? ` · delay ${st.latencyMs} ms` : "") : "";
}

const SLIDERS = [
  ["dialogue", "dialogueDb", "dOut", -99],
  ["music", "musicDb", "mOut", -40],
  ["effects", "effectsDb", "eOut", -40],
];

function renderSliders() {
  $("model").value = settings.model;
  for (const [id, key, out, min] of SLIDERS) {
    $(id).value = settings[key];
    $(out).textContent = fmt(settings[key], min);
  }
  document.querySelectorAll("#presets button").forEach((b) => {
    b.classList.toggle(
      "active",
      +b.dataset.d === settings.dialogueDb && +b.dataset.m === settings.musicDb && +b.dataset.e === settings.effectsDb
    );
  });
}

async function saveSettings() {
  renderSliders();
  await api.storage.local.set({ settings });
}

async function init() {
  [tab] = await api.tabs.query({ active: true, currentWindow: true });
  try {
    const u = new URL(tab.url);
    if (u.protocol.startsWith("http")) origin = u.origin;
  } catch {}

  const stored = await api.storage.local.get(["settings", "sites"]);
  settings = { ...DEFAULTS, ...stored.settings };
  renderSliders();

  if (origin) {
    $("site").textContent = new URL(origin).hostname;
    $("remember").checked = !!(stored.sites || {})[origin];
  } else {
    $("rememberWrap").hidden = true;
    $("power").disabled = true;
    $("status").textContent = "Not available on this page.";
    return;
  }
  render(await tabStatus());
}

$("power").addEventListener("click", async () => {
  const st = await tabStatus();
  if (!st) {
    await api.scripting.executeScript({ target: { tabId: tab.id }, files: ["engine/dsp.js", "content.js"] });
  } else {
    await api.tabs.sendMessage(tab.id, { cmd: st.enabled ? "disable" : "enable" });
  }
  setTimeout(async () => render(await tabStatus()), 150);
});

for (const [id, key] of SLIDERS) {
  $(id).addEventListener("input", (e) => {
    settings[key] = +e.target.value;
    saveSettings();
  });
}
$("model").addEventListener("change", (e) => {
  settings.model = e.target.value;
  saveSettings();
  setTimeout(async () => render(await tabStatus()), 800);
});
$("presets").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  settings.dialogueDb = +b.dataset.d;
  settings.musicDb = +b.dataset.m;
  settings.effectsDb = +b.dataset.e;
  saveSettings();
});

$("compare").addEventListener("click", async () => {
  const on = $("compare").getAttribute("aria-pressed") !== "true";
  render(await api.tabs.sendMessage(tab.id, { cmd: "compare", on }));
});

$("remember").addEventListener("change", async (e) => {
  const pattern = origin + "/*";
  if (e.target.checked) {
    if (await api.permissions.contains({ origins: [pattern] })) {
      await api.runtime.sendMessage({ cmd: "remember", origin });
    } else {
      // The popup may close when the prompt opens; the background script completes it.
      await api.storage.local.set({ pendingRemember: origin });
      const granted = await api.permissions.request({ origins: [pattern] });
      if (!granted) e.target.checked = false;
    }
  } else {
    await api.runtime.sendMessage({ cmd: "forget", origin });
  }
});

init();
