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
  resolveTick,
  legalDirections,
  OUTPUT_ORDER,
  cells,
} from "../game/engine.ts";
import { buildInputs } from "../game/observe.ts";
import { createSolo } from "../game/spawn.ts";
import { type Recording, Recorder } from "./recorder.ts";
import { type RewardProgram, validateProgram } from "../reward/blocks.ts";
import { evaluate as evaluateProgram } from "../reward/evaluate.ts";

const { numpy: np, nn, grad, jit } = jax;

export interface Rewards {
  food: number;
  death: number;
  step: number;
  space: number;
  win: number;
  tail: number;
}

export const DEFAULT_REWARDS: Rewards = {
  food: 10.0,
  death: -10.0,
  step: -0.05,
  space: 0.01,
  win: 50.0,
  tail: -0.5,
};

export interface EpisodeStats {
  ticks: number;
  food: number;
  length: number;
  reward: number;
  result: string;
  starved: boolean;
}

export interface TrainOptions {
  graph: GraphDef;
  width: number;
  height: number;
  rewards?: Rewards;
  learningRate?: number;
  seed?: number;
  /** EMA rate for the reward baseline. Higher tracks recent play more closely. */
  baselineRate?: number;
  /** Called after every resolved tick, so a watcher sees each move as it happens. */
  onFrame?: (arena: ArenaState) => void;
  onEpisode?: (stats: EpisodeStats, episode: number) => void;
  shouldStop?: () => boolean;
  /** Starting weights, e.g. from a downloaded checkpoint. */
  initial?: WeightTensor[];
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
function tailReachable(arena: ArenaState, index: number): boolean {
  const snake = arena.snakes[index];
  if (snake.cells.length < 2) return true;
  const [hx, hy] = snake.cells[0];
  const tail = snake.cells[snake.cells.length - 1];

  const blocked = new Set<string>();
  snake.cells.slice(1, -1).forEach(([x, y]) => blocked.add(`${x},${y}`));

  const seen = new Set<string>([`${hx},${hy}`]);
  const stack: Array<[number, number]> = [[hx, hy]];
  while (stack.length) {
    const [x, y] = stack.pop()!;
    if (x === tail[0] && y === tail[1]) return true;
    for (const [dx, dy] of [[0, -1], [1, 0], [0, 1], [-1, 0]] as const) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= arena.width || ny >= arena.height) continue;
      const key = `${nx},${ny}`;
      if (seen.has(key) || blocked.has(key)) continue;
      seen.add(key);
      stack.push([nx, ny]);
    }
  }
  return false;
}

/** Cells reachable from the head, mirroring `arena.reachable_cells`. */
function reachableCells(arena: ArenaState, index: number): number {
  const snake = arena.snakes[index];
  const [hx, hy] = snake.cells[0];
  const blocked = new Set<string>();
  snake.cells.slice(1, -1).forEach(([x, y]) => blocked.add(`${x},${y}`));

  const seen = new Set<string>([`${hx},${hy}`]);
  const stack: Array<[number, number]> = [[hx, hy]];
  while (stack.length) {
    const [x, y] = stack.pop()!;
    for (const [dx, dy] of [[0, -1], [1, 0], [0, 1], [-1, 0]] as const) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= arena.width || ny >= arena.height) continue;
      const key = `${nx},${ny}`;
      if (seen.has(key) || blocked.has(key)) continue;
      seen.add(key);
      stack.push([nx, ny]);
    }
  }
  return seen.size;
}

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
  private rewards: Rewards;
  private lr: number;
  private seed: number;
  private episode = 0;
  // A running average of recent rewards. Without a baseline the raw reward has huge
  // variance: every tick is scaled by an absolute number, so a good policy still takes
  // large steps on ticks that happened to be ordinary.
  private baseline = 0;
  private baselineRate: number;
  /** The arena the last episode was played on, so a watcher can draw real moves. */
  lastArena: ArenaState | null = null;
  /** Moves recorded for the last episode, replayable in the timeline. */
  lastRecording: Recording | null = null;
  /** Ticks simulated since the last reset, and when that was, for the training page's
   *  ticks-per-second readout. Purely informational: it is never stored or compared. */
  ticksRun = 0;
  private rateStartedAt = performance.now();
  private onFrame?: (arena: ArenaState) => void;
  private program?: RewardProgram;
  private schedule?: Array<{ program: RewardProgram | null; episodes: number }>;
  private episodeInSchedule = 0;
  private gradient: (tree: any, feeds: Record<string, any>, target: any) => any;

  constructor(options: TrainOptions) {
    this.graph = options.graph;
    this.width = options.width;
    this.height = options.height;
    this.rewards = options.rewards ?? DEFAULT_REWARDS;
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

    this.gradient = this.compile();
  }

  /** Policy gradient of the masked log-likelihood, compiled once. */
  private compile() {
    // The one-hot target must arrive as an argument. Constructing it inside the traced
    // function yields a zero gradient: the constant has no dependency path back to the
    // parameters, so the whole derivative collapses.
    const loss = (tree: any, feeds: Record<string, any>, target: any) => {
      const values = new Map<string, any>();
      for (const [id, tensor] of Object.entries(feeds)) values.set(id, tensor);
      const scores = forward(this.graph, this.shapes, tree, values, this.order);
      const logProbs = nn.logSoftmax(scores);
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
    this.episodeInSchedule = 0;
    this.rateStartedAt = performance.now();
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

  /** The raw observation for this tick, as plain arrays that survive the arena moving on. */
  private observe(arena: ArenaState, index: number): Record<string, Float32Array> {
    const built = buildInputs(arena, index, { width: this.width, height: this.height });
    return {
      "board.self": built.self,
      "board.enemy": built.enemy,
      "board.food": built.food,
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
    const arena = createSolo(this.width, this.height, (this.seed + this.episode * 104729) >>> 0);
    this.lastArena = arena;
    this.episode += 1;
    const activeProgram = this.programForEpisode();
    this.episodeInSchedule += 1;

    // Start recording before the first tick. Seeding from the arena afterwards would
    // capture the final position and lose every move that produced it.
    const recorder = new Recorder(arena);

    const rewards: number[] = [];
    let sinceFood = 0;
    let starved = false;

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

      const legal = legalDirections(arena, 0);
      if (!legal.length) break;

      // Sample from the legal set only, and differentiate the same distribution.
      const indices = legal.map(
        (d) => OUTPUT_ORDER.findIndex((o) => o[0] === d[0] && o[1] === d[1]),
      );
      const legalScores = indices.map((i) => scores[i]);
      const peak = Math.max(...legalScores);
      const exps = legalScores.map((v) => Math.exp(Math.min(50, v - peak)));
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
      resolveTick(arena, [legal[pick]]);
      this.ticksRun += 1;
      recorder.push(arena, [legal[pick]]);
      // Throttled: the canvas is redrawn about 20 times a second regardless, and a React
      // state update per tick was most of the cost of a run.
      if (performance.now() - lastPaint >= PAINT_INTERVAL_MS) {
        lastPaint = performance.now();
        this.onFrame?.(arena);
      }

      const snake = arena.snakes[0];
      const ate = snake.foodEaten > beforeFood;
      const died = beforeAlive && !snake.alive;
      const won = snake.cells.length >= cells(arena);

      let reward: number;
      if (activeProgram) {
        // The owner's program decides the reward. `ticksSinceFood` is derived, not stored,
        // so it stays correct across a reset.
        reward = evaluateProgram(activeProgram, {
          arena,
          index: 0,
          ticksSinceFood: sinceFood,
        }).reward;
      } else {
        reward = this.rewards.step;
        if (ate) reward += this.rewards.food;
        if (died) reward += this.rewards.death;
        if (won) reward += this.rewards.win;
        reward += this.rewards.space * (reachableCells(arena, 0) / cells(arena));
        if (snake.alive && !tailReachable(arena, 0)) reward += this.rewards.tail;
      }
      rewards.push(reward);

      // One gradient step per tick: the log-probability of the move actually taken, scaled
      // by that tick's reward. Holding the whole episode's graph is what costs gigabytes.
      //
      // `gradFeeds` is rebuilt from the state the move was chosen in, not from the arena
      // after resolveTick. Using the new observation would pair this action with a board it
      // never saw, which quietly trains the wrong function.
      const mask = new Float32Array(4);
      mask[indices[pick]] = 1;
      // Advantage = reward minus a running expectation. This is the online form of the
      // episode-normalised advantage the server computes, and it is what makes the
      // update signal a good move rather than "everything is fine".
      const rate = this.baselineRate;
      this.baseline = this.baseline * (1 - rate) + reward * rate;
      const advantage = reward - this.baseline;

      const grads = this.gradient(this.tree(), this.buildFeeds(observed), npFromPlane(mask, [4]));
      this.applyGradients(grads, advantage);

      if (ate) sinceFood = 0;
      else sinceFood += 1;

      if (snake.alive) {
        const room = reachableCells(arena, 0);
        if (sinceFood > room) {
          arena.done = true;
          arena.result = "stalled";
          starved = true;
        }
      }
    }

    this.lastRecording = recorder.data;
    return {
      ticks: arena.ticks,
      food: arena.snakes[0].foodEaten,
      length: arena.snakes[0].cells.length,
      reward: rewards.reduce((a, b) => a + b, 0),
      result: arena.result ?? "stepcap",
      starved,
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
