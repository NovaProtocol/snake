/* REINFORCE training in the browser, matching trainer/runner.py.

   Same reward terms, same free-space episode budget, same masked-softmax sampling and
   gradient. The only difference is the runtime: jax-js instead of torch.

   jax-js has no optimizer and no parameter-state container, so the weights live in plain
   `Float32Array`s outside the library and Adam is applied by hand. The gradient is taken
   from a `jit`-compiled function - compiling inside the loop re-traces every tick and is
   what makes the heap grow without bound. */

import * as jax from "@jax-js/jax";
import {
  type GraphDef,
  type WeightTensor,
  forward,
  makeParams,
  npFromPlane,
  parameterSpecs,
  shapeGraph,
  toTree,
  topoOrder,
} from "./jaxGraph.ts";
import {
  type ArenaState,
  type Direction,
  resolveTick,
  OUTPUT_ORDER,
  cells,
} from "../game/engine.ts";
import { buildInputs } from "../game/observe.ts";
import { createSolo } from "../game/spawn.ts";
import { type Recording, Recorder } from "./recorder.ts";
import { type RewardProgram, validateProgram } from "../reward/blocks.ts";
import { evaluate as evaluateProgram } from "../reward/evaluate.ts";

const { numpy: np, nn, grad, jit } = jax;

export interface EpisodeStats {
  ticks: number;
  food: number;
  length: number;
  reward: number;
  result: string;
}

export interface TrainerState {
  tensors: WeightTensor[];
  /** Total episodes including earlier sessions, so the count never restarts. */
  episodes: number;
  step: number;
  baseline: number;
  adamM: Record<string, number[]>;
  adamV: Record<string, number[]>;
}

export interface TrainOptions {
  graph: GraphDef;
  width: number;
  height: number;
  learningRate?: number;
  seed?: number;
  /** EMA rate for the reward baseline. Higher tracks recent play more closely. */
  baselineRate?: number;
  /** Called after every resolved tick, so a watcher sees each move as it happens. */
  onFrame?: (arena: ArenaState, episode: number, ticks: number) => void;
  onEpisode?: (stats: EpisodeStats, episode: number) => void;
  shouldStop?: () => boolean;
  /** Starting weights, e.g. from a downloaded checkpoint. */
  initial?: WeightTensor[];
  /** Episodes already completed before this session, so numbering continues instead of
   *  showing "episode 1" on every reload. */
  episodeOffset?: number;
  /** Optimiser state from a saved run, so continuing does not restart Adam from zero. */
  resume?: {
    step?: number;
    baseline?: number;
    adamM?: Record<string, number[]>;
    adamV?: Record<string, number[]>;
  };
  /**
   * A reward program. When present it replaces the built-in reward terms, so the owner can
   * shape behaviour without editing the trainer.
   */
  program?: RewardProgram;
  /**
   * A schedule of programs by episode. `{program, episodes}` where episodes 0 means "the
   * rest of the run", and a null program means the built-in terms. This is what lets a run
   * train on an approach program for fifty episodes and then switch to survival.
   */
  schedule?: Array<{ program: RewardProgram | null; episodes: number }>;
}

function flattenNested(value: any, out: Float32Array): Float32Array {
  let index = 0;
  const walk = (node: any) => {
    if (typeof node === "number") {
      out[index] = node;
      index += 1;
      return;
    }
    for (const child of node) walk(child);
  };
  walk(value);
  return out;
}

/** Head-to-tail reachability, mirroring `arena.tail_reachable`. */
export class BrowserTrainer {
  private graph: GraphDef;
  private shapes: Map<string, number[]>;
  private specs: ReturnType<typeof parameterSpecs>;
  private order: string[];
  private params: Map<string, Float32Array>;
  private adamM: Map<string, Float32Array>;
  private adamV: Map<string, Float32Array>;
  private step = 0;
  private width: number;
  private height: number;
  private lr: number;
  private seed: number;
  /** Continues from the saved run, so the number a student sees never resets. */
  private episode = 0;
  private episodeOffset = 0;
  // A running average of recent rewards. Without a baseline the raw reward has huge
  // variance: every tick is scaled by an absolute number, so a good policy still takes
  // large steps on ticks that happened to be ordinary.
  private baseline = 0;
  private baselineRate: number;
  /** The arena the last episode was played on, so a watcher can draw real moves. */
  lastArena: ArenaState | null = null;
  /** Called with every tick's reward, so a watcher can plot it live. */
  onReward(listener: (reward: number, tick: number, episode: number) => void): void {
    this.rewardListener = listener;
  }

  /** Called whenever the program logs, so a watcher can show it live. */
  onLog(listener: (tick: number, message: string) => void): void {
    this.logListener = listener;
  }

  /** Moves recorded for the last episode, replayable in the timeline. */
  lastRecording: Recording | null = null;
  /** Ticks simulated since the last reset, and when that was, for the training page's
   *  ticks-per-second readout. Purely informational: it is never stored or compared. */
  ticksRun = 0;
  /** The reward for each tick of the episode in progress, for the live graph. */
  recentRewards: number[] = [];
  /** Lines the program asked for, newest last. Only the current episode is kept. */
  logs: Array<{ tick: number; message: string }> = [];
  private rewardListener?: (reward: number, tick: number, episode: number) => void;
  private logListener?: (tick: number, message: string) => void;
  private rateStartedAt = performance.now();
  private onFrame?: (arena: ArenaState, episode: number, ticks: number) => void;
  private program?: RewardProgram;
  private schedule?: Array<{ program: RewardProgram | null; episodes: number }>;
  private episodeInSchedule = 0;
  private gradient: (
    tree: any,
    feeds: Record<string, any>,
    target: any,
    available: any,
  ) => any;

  constructor(options: TrainOptions) {
    this.graph = options.graph;
    this.width = options.width;
    this.height = options.height;
    this.lr = options.learningRate ?? 1e-3;
    this.seed = options.seed ?? 42;
    this.baselineRate = options.baselineRate ?? 0.2;
    this.onFrame = options.onFrame;
    if (options.program) {
      const fatal = validateProgram(options.program).filter((issue) => issue.fatal);
      if (fatal.length) {
        throw new Error(`reward program: ${fatal[0].message}`);
      }
      this.program = options.program;
    }
    if (options.schedule?.length) {
      for (const segment of options.schedule) {
        if (!segment.program) continue;
        const fatal = validateProgram(segment.program).filter((issue) => issue.fatal);
        if (fatal.length) {
          throw new Error(`reward schedule: ${fatal[0].message}`);
        }
      }
      this.schedule = options.schedule;
    }

    this.shapes = shapeGraph(this.graph, this.width, this.height);
    this.specs = parameterSpecs(this.graph, this.shapes);
    this.order = topoOrder(this.graph);

    this.params = makeParams(this.specs);
    if (options.initial?.length) this.loadWeights(options.initial);

    this.adamM = new Map();
    this.adamV = new Map();
    for (const spec of this.specs) {
      const size = spec.shape.reduce((a, b) => a * b, 1);
      this.adamM.set(spec.name, new Float32Array(size));
      this.adamV.set(spec.name, new Float32Array(size));
    }

    this.episodeOffset = options.episodeOffset ?? 0;
    this.episode = this.episodeOffset;
    if (options.resume) this.loadState(options.resume as Partial<TrainerState>);
    this.gradient = this.compile();
  }

  /** Policy gradient of the masked log-likelihood, compiled once. */
  private compile() {
    // The one-hot target must arrive as an argument. Constructing it inside the traced
    // function yields a zero gradient: the constant has no dependency path back to the
    // parameters, so the whole derivative collapses.
    const loss = (
      tree: any,
      feeds: Record<string, any>,
      target: any,
      available: any,
    ) => {
      const values = new Map<string, any>();
      for (const [id, tensor] of Object.entries(feeds)) values.set(id, tensor);
      const scores = forward(this.graph, this.shapes, tree, values, this.order);
      /* Mask the directions the snake may not take before the softmax, exactly as sampling
         does. Without this the model is trained on a distribution it is never allowed to act
         on: it can learn to prefer the reverse, and then every real move is chosen from the
         leftovers. Measured on a trained model, the forbidden reverse scored highest in 56%
         of ticks, by about 283 points, which is what drove it into the bottom wall.

         The mask is an argument, not a constant: a constant has no gradient path and jax-js
         would trace the whole term away. -1e9 rather than -inf so the subtraction stays
         finite through the backward pass. */
      const masked = np.add(scores, np.multiply(np.subtract(available, 1), 1e9));
      const logProbs = nn.logSoftmax(masked);
      return np.negative(np.sum(np.multiply(logProbs, target)));
    };
    return jit(grad(loss));
  }

  /** Fresh jax tensors for the current weights. */
  private tree() {
    return toTree(this.params, this.specs);
  }

  loadWeights(tensors: WeightTensor[]): void {
    for (const tensor of tensors) {
      const current = this.params.get(tensor.name);
      if (!current) continue;
      if (current.length === tensor.data.length) {
        current.set(tensor.data);
        continue;
      }
      // Resized layer: keep the overlapping block, exactly like `load_state` on the server.
      for (let i = 0; i < Math.min(current.length, tensor.data.length); i += 1) {
        current[i] = tensor.data[i];
      }
    }
  }

  /** The program in force for the episode about to run. */
  private programForEpisode(): RewardProgram | null {
    if (!this.schedule?.length) return this.program ?? null;
    let remaining = this.episodeInSchedule;
    for (const segment of this.schedule) {
      // Episodes 0 means "everything left", so it always covers the tail of the run.
      if (segment.episodes === 0 || remaining < segment.episodes) {
        return segment.program ?? null;
      }
      remaining -= segment.episodes;
    }
    // Past the end of the schedule: the last segment keeps applying rather than dropping
    // back to the built-in terms, which would silently change the objective mid-run.
    return this.schedule[this.schedule.length - 1].program ?? null;
  }

  /** Throw the trained weights away and start from a fresh initialisation. */
  resetWeights(): void {
    this.params = makeParams(this.specs);
    for (const spec of this.specs) {
      const size = spec.shape.reduce((a, b) => a * b, 1);
      this.adamM.set(spec.name, new Float32Array(size));
      this.adamV.set(spec.name, new Float32Array(size));
    }
    this.step = 0;
    this.baseline = 0;
    this.episode = 0;
    this.ticksRun = 0;
    this.recentRewards = [];
    this.logs = [];
    this.episodeInSchedule = 0;
    this.rateStartedAt = performance.now();
  }

  /** Episodes completed including earlier sessions, for numbering in a worker. */
  get episodeCount(): number {
    return this.episode;
  }

  /** Ticks per second since the rate was last reset. */
  get ticksPerSecond(): number {
    const elapsed = (performance.now() - this.rateStartedAt) / 1000;
    return elapsed > 0 ? this.ticksRun / elapsed : 0;
  }

  exportWeights(): WeightTensor[] {
    return this.specs.map((spec) => ({
      name: spec.name,
      shape: spec.shape,
      data: this.params.get(spec.name)!.slice(),
    }));
  }

  /**
   * The whole resumable state: weights plus what Adam and the advantage baseline had
   * learned. Weights alone are not enough to continue a run.
   */
  exportState(): TrainerState {
    return {
      tensors: this.exportWeights(),
      episodes: this.episode,
      step: this.step,
      baseline: this.baseline,
      adamM: Object.fromEntries(
        [...this.adamM].map(([name, values]) => [name, Array.from(values)]),
      ),
      adamV: Object.fromEntries(
        [...this.adamV].map(([name, values]) => [name, Array.from(values)]),
      ),
    };
  }

  /** Restore a state written by `exportState`. Missing pieces fall back to a fresh start. */
  loadState(state: Partial<TrainerState>): void {
    if (state.tensors?.length) this.loadWeights(state.tensors);
    // The episode counter has to travel with the weights. A pool merge hands every worker
    // the same merged state, so dropping this reset each one to zero and the saved total
    // never rose above the first batch.
    if (typeof state.episodes === "number") this.episode = state.episodes;
    this.step = state.step ?? 0;
    this.baseline = state.baseline ?? 0;
    for (const [name, values] of Object.entries(state.adamM ?? {})) {
      const target = this.adamM.get(name);
      if (target && values.length === target.length) target.set(values);
    }
    for (const [name, values] of Object.entries(state.adamV ?? {})) {
      const target = this.adamV.get(name);
      if (target && values.length === target.length) target.set(values);
    }
  }

  /** The raw observation for this tick, as plain arrays that survive the arena moving on. */
  private observe(arena: ArenaState, index: number): Record<string, Float32Array> {
    const built = buildInputs(arena, index, { width: this.width, height: this.height });
    return {
      "board.self": built.self,
      "board.enemy": built.enemy,
      "board.food": built.food,
      "board.head": built.head,
      "board.walls": built.walls,
      extras: built.extras,
    };
  }

  /** Turn an observation into the jax tensors the graph expects.

   A fresh set every call: `forward` and the gradient each consume the arrays they are
   given, so sharing one set between them would fail on the second use. */
  private buildFeeds(observed: Record<string, Float32Array>): Record<string, any> {
    const wired = new Map<string, string>();
    for (const node of this.graph.nodes) {
      if (node.kind === "input" && node.input) wired.set(node.input, node.id);
    }

    const feeds: Record<string, any> = {};
    for (const [name, id] of wired) {
      const data = observed[name];
      if (!data) continue;
      const shape = name === "extras" ? [10] : [1, this.height, this.width];
      feeds[id] = npFromPlane(data, shape);
    }
    return feeds;
  }

  /* Hand the thread back so the page can paint and process clicks.

     Neither alternative works:
       - a microtask does not yield to the renderer at all, so the page stays frozen;
       - `setTimeout(0)` is clamped to ~4 ms in Chromium after a few nested calls, which
         cost about 1.2 s of pure waiting per episode.

     A MessageChannel message is a macrotask, so the browser can paint, and it is not
     clamped: measured at 0.06 ms per yield against 4.03 ms for the timer. */
  private static channel: MessageChannel | null = null;

  private static release(): Promise<void> {
    if (typeof MessageChannel === "undefined") {
      return new Promise((resolve) => setTimeout(resolve, 0));
    }
    if (!BrowserTrainer.channel) {
      BrowserTrainer.channel = new MessageChannel();
    }
    const channel = BrowserTrainer.channel;
    return new Promise((resolve) => {
      channel.port1.onmessage = () => resolve();
      channel.port2.postMessage(null);
    });
  }

  async runEpisode(): Promise<EpisodeStats> {
    // No step cap. The engine's cap exists so a match cannot hang; a training episode is
    // ended by death, which the engine enforces, or by the program's kill block. Passing
    // Infinity here is deliberate and visible rather than a hidden default.
    const arena = createSolo(
      this.width,
      this.height,
      (this.seed + this.episode * 104729) >>> 0,
      Number.POSITIVE_INFINITY,
    );
    this.lastArena = arena;
    this.episode += 1;
    const activeProgram = this.programForEpisode();
    this.episodeInSchedule += 1;

    // Start recording before the first tick. Seeding from the arena afterwards would
    // capture the final position and lose every move that produced it.
    const recorder = new Recorder(arena);

    const rewards: number[] = [];
    this.recentRewards = [];
    // The tick the snake last ate, starting at 0. The program subtracts this from the
    // current tick to get "ticks since food" itself, rather than being handed the answer.
    let lastAteTick = 0;
    let killReason: string | null = null;

    // A single tick is a few milliseconds, so yielding on a time budget keeps every
    // uninterrupted block inside one frame without paying a timer per tick.
    let lastYield = performance.now();
    let lastPaint = 0;
    const FRAME_BUDGET_MS = 8;
    const PAINT_INTERVAL_MS = 50;

    while (!arena.done) {
      if (performance.now() - lastYield >= FRAME_BUDGET_MS) {
        await BrowserTrainer.release();
        lastYield = performance.now();
      }

      // Snapshot the observation this move is chosen from. The arena moves on before the
      // gradient is applied, and jax-js consumes the arrays it is handed, so the snapshot
      // has to be a plain copy that both the forward and the gradient can rebuild from.
      const observed = this.observe(arena, 0);
      const tree = this.tree();
      const scoresTensor = forward(
        this.graph,
        this.shapes,
        tree,
        new Map(Object.entries(this.buildFeeds(observed))),
        this.order,
      );
      const scores = flattenNested(scoresTensor.js(), new Float32Array(4));

      /* All four directions are candidates. The only one excluded is the reversal, which is
         a rule of the game rather than a helper: no snake game lets you turn back into your
         own neck. A wall or a body is a legal, fatal choice, so the model can make it, the
         engine kills it, and the program sees a real death it can learn from.

         Sampling and the gradient use the same masked distribution. */
      const reverse = arena.snakes[0].direction;
      const choices: Array<{ index: number; direction: Direction }> = [];
      OUTPUT_ORDER.forEach((direction, index) => {
        if (direction[0] === -reverse[0] && direction[1] === -reverse[1]) return;
        choices.push({ index, direction });
      });

      const choiceScores = choices.map((choice) => scores[choice.index]);
      const peak = Math.max(...choiceScores);
      const exps = choiceScores.map((v) => Math.exp(Math.min(50, v - peak)));
      const total = exps.reduce((a, b) => a + b, 0) || 1;
      const probs = exps.map((v) => v / total);

      let pick = 0;
      let cursor = Math.random();
      for (let i = 0; i < probs.length; i += 1) {
        cursor -= probs[i];
        if (cursor <= 0) {
          pick = i;
          break;
        }
      }

      const beforeFood = arena.snakes[0].foodEaten;
      const beforeAlive = arena.snakes[0].alive;
      resolveTick(arena, [choices[pick].direction]);
      this.ticksRun += 1;
      recorder.push(arena, [choices[pick].direction]);
      // Throttled: the canvas is redrawn about 20 times a second regardless, and a React
      // state update per tick was most of the cost of a run.
      if (performance.now() - lastPaint >= PAINT_INTERVAL_MS) {
        lastPaint = performance.now();
        this.onFrame?.(arena, this.episode, arena.ticks);
      }

      const snake = arena.snakes[0];
      const ate = snake.foodEaten > beforeFood;
      const died = beforeAlive && !snake.alive;
      const won = snake.cells.length >= cells(arena);

      // Every reward comes from a program. The per-tick events are passed in so a program
      // can express "pay for eating" and "punish dying" without the trainer special-casing
      // them.
      if (!activeProgram) {
        throw new Error(
          "no reward program selected: choose one from the program library before training",
        );
      }
      const evaluated = evaluateProgram(activeProgram, {
        arena,
        index: 0,
        lastAteTick,
        ate,
        died,
        won,
      });
      const reward = evaluated.reward;
      rewards.push(reward);
      this.recentRewards.push(reward);
      this.rewardListener?.(reward, arena.ticks, this.episode);

      // Log lines are per tick, so only this episode's are kept; a run can last thousands.
      for (const message of evaluated.logs) {
        this.logs.push({ tick: arena.ticks, message });
        this.logListener?.(arena.ticks, message);
      }
      if (evaluated.kill) killReason = evaluated.kill;

      // One gradient step per tick: the log-probability of the move actually taken, scaled
      // by that tick's reward. Holding the whole episode's graph is what costs gigabytes.
      //
      // `gradFeeds` is rebuilt from the state the move was chosen in, not from the arena
      // after resolveTick. Using the new observation would pair this action with a board it
      // never saw, which quietly trains the wrong function.
      const mask = new Float32Array(4);
      mask[choices[pick].index] = 1;
      // Advantage = reward minus a running expectation. This is the online form of the
      // episode-normalised advantage the server computes, and it is what makes the
      // update signal a good move rather than "everything is fine".
      const rate = this.baselineRate;
      this.baseline = this.baseline * (1 - rate) + reward * rate;
      const advantage = reward - this.baseline;

      // Which directions were available this tick: 1 for a candidate, 0 for the reverse.
      const available = new Float32Array(4);
      for (const choice of choices) available[choice.index] = 1;

      const grads = this.gradient(
        this.tree(),
        this.buildFeeds(observed),
        npFromPlane(mask, [4]),
        npFromPlane(available, [4]),
      );
      this.applyGradients(grads, advantage);

      if (ate) lastAteTick = arena.ticks;

      // Nothing in the trainer ends a run. Death is enforced by the engine and reported by
      // it; everything else is the reward program's decision through its kill block.
      if (killReason) {
        arena.done = true;
        arena.result = killReason;
        break;
      }
    }

    this.lastRecording = recorder.data;
    return {
      ticks: arena.ticks,
      food: arena.snakes[0].foodEaten,
      length: arena.snakes[0].cells.length,
      reward: rewards.reduce((a, b) => a + b, 0),
      result: arena.result ?? "ended",
    };
  }

  /** Adam, written by hand because jax-js ships no optimizer. */
  private applyGradients(grads: any, advantage: number): void {
    this.step += 1;
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-8;

    for (const spec of this.specs) {
      const [nodeId] = spec.name.split(".").slice(1);
      const field = spec.name.endsWith(".bias") ? "bias" : "weight";
      const size = spec.shape.reduce((a, b) => a * b, 1);
      const flat = flattenNested(grads[nodeId][field].js(), new Float32Array(size));

      const weight = this.params.get(spec.name)!;
      const m = this.adamM.get(spec.name)!;
      const v = this.adamV.get(spec.name)!;

      for (let i = 0; i < size; i += 1) {
        // Policy-gradient ascent on advantage * logprob, so the update is scaled here.
        const g = flat[i] * advantage;
        m[i] = b1 * m[i] + (1 - b1) * g;
        v[i] = b2 * v[i] + (1 - b2) * g * g;
        const mh = m[i] / (1 - Math.pow(b1, this.step));
        const vh = v[i] / (1 - Math.pow(b2, this.step));
        weight[i] -= this.lr * mh / (Math.sqrt(vh) + eps);
      }
    }
  }
}
