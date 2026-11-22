import { configureOrt, NetworkRuntime } from "./snake/runtime.js";
import { TickScheduler } from "./snake/scheduler.js";

const state = {
  networks: [],
  runtimes: new Map(),
  seed: 1337,
  speed: 10,
  workingOnly: false,
  scheduler: null,
};

const elements = {
  grid: document.getElementById("networks"),
  empty: document.getElementById("empty-state"),
  seed: document.getElementById("seed"),
  speed: document.getElementById("speed"),
  speedValue: document.getElementById("speed-value"),
  workingOnly: document.getElementById("working-only"),
  runAll: document.getElementById("run-all"),
  stopAll: document.getElementById("stop-all"),
  status: document.getElementById("run-status"),
};

function fact(label, role) {
  const wrapper = document.createElement("div");
  const term = document.createElement("dt");
  term.textContent = label;
  const value = document.createElement("dd");
  value.dataset.role = role;
  value.textContent = role === "length" ? "3" : role === "steps" ? "0" : "0.0s";
  wrapper.append(term, value);
  return { wrapper, value };
}

function makeCard(network) {
  const card = document.createElement("article");
  card.className = "network-card ui-card";
  card.dataset.networkId = network.id;
  card.dataset.working = network.stats?.working ? "true" : "false";

  const header = document.createElement("header");
  header.className = "network-card__head";
  const title = document.createElement("h2");
  title.className = "network-card__name";
  title.textContent = network.name;
  const badge = document.createElement("span");
  badge.className = `ui-badge ${network.stats?.working ? "ui-badge--success" : "ui-badge--warn"}`;
  badge.textContent = network.stats?.working ? "working" : "in progress";
  header.append(title, badge);

  const board = document.createElement("div");
  board.className = "board-wrap";
  const canvas = document.createElement("canvas");
  canvas.className = "board-canvas";
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", `${network.name} board`);
  const waiting = document.createElement("span");
  waiting.className = "board-waiting";
  waiting.textContent = "waiting…";
  waiting.hidden = true;
  const status = document.createElement("span");
  status.className = "board-state";
  status.dataset.role = "status";
  status.textContent = "idle";
  board.append(canvas, waiting, status);

  const facts = document.createElement("dl");
  facts.className = "network-facts";
  const length = fact("length", "length");
  const steps = fact("steps", "steps");
  const elapsed = fact("inference", "elapsed");
  facts.append(length.wrapper, steps.wrapper, elapsed.wrapper);

  const meta = document.createElement("p");
  meta.className = "network-meta";
  const algorithm = network.training?.algorithm ?? "unknown";
  meta.textContent = `${network.board.width}×${network.board.height} · ${algorithm}`;

  const actions = document.createElement("div");
  actions.className = "network-card__actions";
  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "ui-btn ui-btn--primary";
  toggle.textContent = "Run";
  toggle.dataset.action = "toggle";
  const details = document.createElement("a");
  details.className = "ui-btn ui-btn--ghost";
  details.href = `/info/${encodeURIComponent(network.id)}`;
  details.textContent = "Details";
  actions.append(toggle, details);

  card.append(header, board, facts, meta, actions);

  const runtime = new NetworkRuntime(
    network,
    {
      card,
      canvas,
      waiting,
      status,
      length: length.value,
      steps: steps.value,
      elapsed: elapsed.value,
    },
    { ort: window.ort, seed: state.seed },
  );

  toggle.addEventListener("click", () => toggleRuntime(runtime));

  return { card, runtime, toggle };
}

function setButton(runtime, toggle) {
  const active = state.scheduler.active.has(runtime);
  toggle.textContent = active ? "Stop" : "Run";
  toggle.classList.toggle("ui-btn--primary", !active);
  toggle.classList.toggle("ui-btn--ghost", active);
}

async function toggleRuntime(runtime) {
  const entry = [...state.runtimes.values()].find((item) => item.runtime === runtime);
  if (!entry) return;

  if (state.scheduler.active.has(runtime)) {
    state.scheduler.remove(runtime);
    runtime.status("ready");
    setButton(runtime, entry.toggle);
    if (state.scheduler.active.size === 0) state.scheduler.stop();
    updateRunStatus();
    return;
  }

  if (runtime.game.done || runtime.error) runtime.reset(state.seed);
  runtime.status("loading");
  setButton(runtime, entry.toggle);
  try {
    await runtime.ensureLoaded();
  } catch {
    setButton(runtime, entry.toggle);
    updateRunStatus();
    return;
  }
  state.scheduler.add(runtime);
  state.scheduler.start();
  setButton(runtime, entry.toggle);
  updateRunStatus();
}

async function runAll() {
  stopAll();
  const visible = state.networks.filter(
    (network) => !state.workingOnly || network.stats?.working,
  );
  if (!visible.length) {
    elements.status.textContent = "nothing to run";
    return;
  }

  elements.status.textContent = "loading";
  const loaded = await Promise.all(
    visible.map(async (network) => {
      const entry = state.runtimes.get(network.id);
      entry.runtime.reset(state.seed);
      entry.runtime.status("loading");
      setButton(entry.runtime, entry.toggle);
      try {
        await entry.runtime.ensureLoaded();
        return entry;
      } catch {
        return null;
      }
    }),
  );

  for (const entry of loaded.filter(Boolean)) {
    state.scheduler.add(entry.runtime);
    setButton(entry.runtime, entry.toggle);
  }
  if (state.scheduler.active.size === 0) {
    elements.status.textContent = "nothing could be loaded";
    return;
  }
  state.scheduler.start();
  updateRunStatus();
}

function stopAll() {
  state.scheduler.clear();
  for (const entry of state.runtimes.values()) {
    entry.runtime.setWaiting(false);
    if (!entry.runtime.game.done) entry.runtime.status("ready");
    setButton(entry.runtime, entry.toggle);
  }
  elements.status.textContent = "idle";
}

function applyFilter() {
  for (const network of state.networks) {
    const entry = state.runtimes.get(network.id);
    const hidden = state.workingOnly && !network.stats?.working;
    entry.card.hidden = hidden;
    if (hidden && state.scheduler.active.has(entry.runtime)) {
      state.scheduler.remove(entry.runtime);
      setButton(entry.runtime, entry.toggle);
    }
  }
  if (state.scheduler.active.size === 0) state.scheduler.stop();
  updateRunStatus();
}

function updateRunStatus() {
  if (!elements.status) return;
  if (state.scheduler.active.size === 0) {
    elements.status.textContent = "idle";
    return;
  }
  elements.status.textContent = `running ${state.scheduler.active.size}`;
}

function onTick(payload) {
  if (!elements.status) return;
  if (payload.phase === "deciding") {
    elements.status.textContent = `tick ${payload.tick} · waiting for ${payload.waiting}`;
  } else if (payload.phase === "settled") {
    elements.status.textContent = `tick ${payload.tick}`;
    for (const entry of state.runtimes.values()) {
      setButton(entry.runtime, entry.toggle);
    }
  } else {
    elements.status.textContent = "idle";
    for (const entry of state.runtimes.values()) {
      setButton(entry.runtime, entry.toggle);
    }
  }
}

function bindControls() {
  elements.seed.value = String(state.seed);
  elements.seed.addEventListener("change", () => {
    const value = Number.parseInt(elements.seed.value, 10);
    state.seed = Number.isFinite(value) ? value >>> 0 : 0;
    elements.seed.value = String(state.seed);
    stopAll();
    for (const entry of state.runtimes.values()) entry.runtime.reset(state.seed);
  });

  elements.speed.addEventListener("input", () => {
    state.speed = Number(elements.speed.value) || 1;
    elements.speedValue.textContent = String(state.speed);
    state.scheduler.setInterval(1000 / state.speed);
  });

  elements.workingOnly.addEventListener("change", () => {
    state.workingOnly = elements.workingOnly.checked;
    applyFilter();
  });

  elements.runAll.addEventListener("click", runAll);
  elements.stopAll.addEventListener("click", stopAll);
}

async function boot() {
  if (!configureOrt(window.ort)) {
    elements.status.textContent = "ONNX Runtime failed to load";
    return;
  }

  state.scheduler = new TickScheduler({
    intervalMs: 1000 / state.speed,
    onTick,
  });
  bindControls();

  try {
    const response = await fetch("/api/networks", {
      headers: { Accept: "application/json" },
      cache: "no-store",
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = await response.json();
    state.networks = payload.networks ?? [];
  } catch (error) {
    elements.status.textContent = "could not load networks";
    elements.empty.hidden = false;
    elements.empty.querySelector("h2").textContent = "The network list could not be loaded.";
    return;
  }

  if (!state.networks.length) {
    elements.empty.hidden = false;
    elements.runAll.disabled = true;
    return;
  }

  elements.empty.hidden = true;
  for (const network of state.networks) {
    const entry = makeCard(network);
    state.runtimes.set(network.id, entry);
    elements.grid.append(entry.card);
  }
}

boot();
