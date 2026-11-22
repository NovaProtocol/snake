import { configureOrt, NetworkRuntime } from "./snake/runtime.js";
import { TickScheduler } from "./snake/scheduler.js";

configureOrt(window.ort);

const network = JSON.parse(document.getElementById("network-data").textContent);

const elements = {
  card: document.getElementById("network-run"),
  canvas: document.getElementById("board"),
  waiting: document.getElementById("board-waiting"),
  status: document.getElementById("board-status"),
  length: document.getElementById("run-length"),
  steps: document.getElementById("run-steps"),
  elapsed: document.getElementById("run-elapsed"),
  seed: document.getElementById("run-seed"),
  run: document.getElementById("run-toggle"),
  reset: document.getElementById("run-reset"),
  tick: document.getElementById("run-tick"),
};

let seed = 1337;
const runtime = new NetworkRuntime(network, elements, {
  ort: window.ort,
  seed,
});

const scheduler = new TickScheduler({
  intervalMs: 100,
  onTick(payload) {
    if (!elements.tick) return;
    if (payload.phase === "deciding") {
      elements.tick.textContent = `tick ${payload.tick} · waiting`;
    } else if (payload.phase === "settled") {
      elements.tick.textContent = `tick ${payload.tick}`;
    } else {
      elements.tick.textContent = "idle";
      elements.run.textContent = "Run";
    }
  },
});

function syncButton() {
  const active = scheduler.active.has(runtime);
  elements.run.textContent = active ? "Stop" : "Run";
  elements.run.classList.toggle("ui-btn--primary", !active);
  elements.run.classList.toggle("ui-btn--ghost", active);
}

function start() {
  if (runtime.game.done || runtime.error) runtime.reset(seed);
  scheduler.add(runtime);
  scheduler.start();
  runtime.status("loading");
  syncButton();
}

function stop() {
  scheduler.clear();
  runtime.setWaiting(false);
  if (!runtime.game.done) runtime.status("ready");
  syncButton();
}

elements.run.addEventListener("click", () => {
  if (scheduler.active.has(runtime)) stop();
  else start();
});

elements.reset.addEventListener("click", () => {
  stop();
  runtime.reset(seed);
});

elements.seed.addEventListener("change", () => {
  const value = Number.parseInt(elements.seed.value, 10);
  seed = Number.isFinite(value) ? value >>> 0 : 0;
  elements.seed.value = String(seed);
  stop();
  runtime.reset(seed);
});
