import { drawBoard } from "./board.js";
import { extractFeatures, FEATURE_DIM } from "./features.js";
import { SnakeGame } from "./game.js";

export function configureOrt(ort) {
  if (!ort) return false;
  ort.env.wasm.wasmPaths = "/static/vendor/onnxruntime/";
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  return true;
}

// ONNX Runtime Web keeps one session handler in a WASM instance, so create and
// run calls from different boards must not overlap.
let inferenceLock = Promise.resolve();

function exclusive(task) {
  const result = inferenceLock.then(task, task);
  inferenceLock = result.then(
    () => undefined,
    () => undefined,
  );
  return result;
}

export class NetworkRuntime {
  constructor(network, elements, { ort, seed = 1337 } = {}) {
    this.network = network;
    this.elements = elements;
    this.ort = ort;
    this.seed = seed;
    this.session = null;
    this.inputName = null;
    this.outputName = null;
    this.game = null;
    this.steps = 0;
    this.startedAt = null;
    this.elapsedMs = 0;
    this.waiting = false;
    this.error = null;
    this.loading = null;
    this.reset(seed);
  }

  reset(seed = this.seed) {
    this.seed = seed >>> 0;
    this.game = new SnakeGame(
      this.network.board.width,
      this.network.board.height,
      this.seed,
    );
    this.steps = 0;
    this.startedAt = null;
    this.elapsedMs = 0;
    this.error = null;
    this.waiting = false;
    this.render();
  }

  async ensureLoaded() {
    if (this.session) return;
    if (this.loading) {
      await this.loading;
      return;
    }
    this.loading = exclusive(() =>
      this.ort.InferenceSession.create(this.network.model_url, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      }),
    )
      .then((session) => {
        this.session = session;
        this.inputName = session.inputNames[0];
        this.outputName = session.outputNames[0];
        this.status("ready");
      })
      .catch((error) => {
        this.error = error instanceof Error ? error.message : String(error);
        this.status("error");
        throw error;
      })
      .finally(() => {
        this.loading = null;
      });
    await this.loading;
  }

  canStep() {
    return this.game !== null && !this.game.done && this.error === null;
  }

  setWaiting(value) {
    this.waiting = value;
    if (this.elements.waiting) this.elements.waiting.hidden = !value;
    if (this.elements.card) {
      this.elements.card.dataset.waiting = value ? "true" : "false";
    }
    if (value) this.status("waiting");
    else if (this.error === null && this.session && this.game && !this.game.done) {
      this.status("running");
    }
  }

  async decide() {
    await this.ensureLoaded();
    const choices = this.game.legalDirections();
    if (choices.length === 0) {
      return { trapped: true, ms: 0 };
    }

    const started = performance.now();
    let bestChoice = choices[0];
    let bestScore = -Infinity;
    for (const direction of choices) {
      const features = extractFeatures(this.game, direction);
      const tensor = new this.ort.Tensor("float32", features, [1, FEATURE_DIM]);
      const output = await exclusive(() =>
        this.session.run({ [this.inputName]: tensor }),
      );
      const score = Number(output[this.outputName].data[0]);
      if (score > bestScore) {
        bestScore = score;
        bestChoice = direction;
      }
    }
    return { direction: bestChoice, ms: performance.now() - started };
  }

  commit(result) {
    if (result.error) {
      this.error =
        result.error instanceof Error ? result.error.message : String(result.error);
      this.status("error");
      this.render();
      return;
    }
    if (result.trapped) {
      this.game.dead = true;
      this.game.done = true;
      this.status("trapped");
      this.render();
      return;
    }

    this.startedAt ??= performance.now();
    this.elapsedMs += result.ms;
    this.game.step(result.direction);
    this.steps += 1;
    this.status(this.game.won ? "won" : this.game.stalled ? "stalled" : this.game.dead ? "dead" : "running");
    this.render();
  }

  status(state) {
    if (!this.elements.status) return;
    if (state === "ready") this.elements.status.textContent = "ready";
    else if (state === "waiting") this.elements.status.textContent = "waiting";
    else if (state === "running") this.elements.status.textContent = "running";
    else if (state === "won") this.elements.status.textContent = "full board";
    else if (state === "stalled") this.elements.status.textContent = "step cap";
    else if (state === "dead") this.elements.status.textContent = "hit";
    else if (state === "trapped") this.elements.status.textContent = "trapped";
    else if (state === "error") this.elements.status.textContent = "error";
    else this.elements.status.textContent = state;
  }

  render() {
    if (this.elements.canvas) drawBoard(this.elements.canvas, this.game);
    if (this.elements.length) {
      this.elements.length.textContent = String(this.game.snake.length);
    }
    if (this.elements.steps) {
      this.elements.steps.textContent = String(this.steps);
    }
    if (this.elements.elapsed) {
      this.elements.elapsed.textContent = `${(this.elapsedMs / 1000).toFixed(1)}s`;
    }
    if (this.elements.card) {
      this.elements.card.dataset.length = String(this.game.snake.length);
      this.elements.card.dataset.steps = String(this.steps);
      this.elements.card.dataset.done = this.game.done ? "true" : "false";
      this.elements.card.dataset.waiting = this.waiting ? "true" : "false";
      if (this.error) this.elements.card.dataset.error = this.error;
      else delete this.elements.card.dataset.error;
    }
    if (this.elements.status) {
      this.elements.status.title = this.error ?? "";
    }
  }
}
