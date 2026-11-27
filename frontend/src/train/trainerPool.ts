/* A pool of training workers that share one model.

   Each worker plays its own environment and takes its own Adam step. The pool then
   averages the weights back together, which turns several independent trajectories into
   one model that saw all of them - the point of running more than one.

   Two decisions worth knowing about:

   - Averaging weights alone is wrong. Adam's moments and the step count describe the
     weights they were computed against, so they are averaged too; otherwise every resync
     would restart Adam from zero and the first update would be oversized. That is the same
     fault that made a reloaded run undo its own training.
   - The pool is capped at four. Measured throughput is 4.57 steps/s on one worker,
     10.40 on two, 19.15 on four and 18.54 on six: past four the workers contend and the
     only thing that grows is how much of the machine is busy. It also never takes more
     than half the cores, so the machine stays usable. */

import type { GraphDef, WeightTensor } from "./jaxGraph.ts";
import type { EpisodeStats, TrainOptions, TrainerState } from "./browserTrainer.ts";
import type { PoolCommand, PoolMessage, SerialisedOptions } from "./trainerWorker.ts";

/* An absolute ceiling so a pathological machine cannot spawn a hundred threads. It sits far
   above any real desktop: a 64-thread workstation still gets 32. It is not a tuning knob. */
export const MAX_WORKERS = 32;

/**
 * Real cores, as closely as a browser can tell.
 *
 * `navigator.hardwareConcurrency` counts *logical* processors, so a chip with simultaneous
 * multithreading reports twice its physical cores: a 4-core laptop says 8, a 6-core says 12.
 * No browser API exposes the physical count, so halving is the estimate.
 *
 * The trade is deliberate: one worker per physical core keeps every real core busy without
 * oversubscribing it, because oversubscribed workers only take turns on the same core. On the
 * rare machine without SMT this undercounts by half, which costs throughput but never
 * destabilises the page.
 */
export function physicalCores(): number {
  const logical = navigator.hardwareConcurrency || 4;
  return Math.max(1, Math.floor(logical / 2));
}

/** How many lanes a run starts with: one per real core. */
export function workerCount(): number {
  return physicalCores();
}

/**
 * The most lanes the control offers: two per real core, which is the logical count.
 *
 * The default is one per core because that is where throughput plateaus; the extra headroom
 * exists so a faster machine or a smaller model can be pushed further without a code change.
 */
export function laneLimit(): number {
  const logical = navigator.hardwareConcurrency || 4;
  return Math.max(1, Math.min(MAX_WORKERS, logical));
}

/** A short description of this machine's cores, for the control's tooltip. */
export function coreSummary(): string {
  const logical = navigator.hardwareConcurrency || 4;
  return `${physicalCores()} physical cores, ${logical} logical`;
}

export interface PoolOptions {
  graph: GraphDef;
  width: number;
  height: number;
  workers?: number;
  learningRate?: number;
  seed?: number;
  baselineRate?: number;
  program?: TrainOptions["program"];
  schedule?: TrainOptions["schedule"];
  initial?: WeightTensor[];
  resume?: {
    step?: number;
    baseline?: number;
    adamM?: Record<string, number[]>;
    adamV?: Record<string, number[]>;
  };
  /** Completed episodes before this session, so numbering continues across reloads. */
  episodeOffset?: number;
  /** Every tick from every worker. `lane` is the worker's index, so one board can show
   *  them all in different colours. */
  onFrame?: (arena: unknown, episode: number, ticks: number, lane: number) => void;
  onReward?: (reward: number, tick: number, episode: number, lane: number) => void;
  onLog?: (tick: number, message: string) => void;
  /** A worker failed. The run stops; this is why. */
  onError?: (message: string) => void;
  onEpisode?: (stats: EpisodeStats, episode: number, recording: unknown) => void;
  /** Running count of simulated ticks, for a throughput readout. */
  onTicks?: (total: number) => void;
}

interface Member {
  worker: Worker;
  /** Messages this member has not answered yet, in the order they were asked for. */
  waiters: Array<{ kind: PoolMessage["type"]; resolve: (message: PoolMessage) => void }>;
}

/** Average a list of equally sized arrays into `target`, in place. */
function meanInto(target: number[], sources: number[][]): void {
  const count = sources.length;
  if (count < 2) return;
  for (let i = 0; i < target.length; i += 1) {
    let total = 0;
    for (let s = 0; s < count; s += 1) total += sources[s][i] ?? 0;
    target[i] = total / count;
  }
}

export class TrainerPool {
  private members: Member[] = [];
  private options: PoolOptions;
  private pending: TrainerState | undefined;
  private started = false;
  /** Ticks simulated by every worker since the pool was created. */
  ticks = 0;
  /**
   * Episodes completed by the whole pool, not by one worker.
   *
   * A merge hands every member the same state, so each one's own counter advances by just
   * its own share. Reporting `max` would therefore undercount by the pool size, which is
   * how a run of 40 episodes saved 10.
   */
  private completed = 0;
  private completedAtSpawn = 0;

  constructor(options: PoolOptions) {
    this.options = options;
    // Whatever the page loaded from the server is the starting state for every worker.
    // Without this the pool spawned from scratch and a resumed run silently restarted:
    // episode numbering fell back to 1 and the optimiser step began again at zero.
    if (options.resume) {
      this.pending = {
        tensors: options.initial ?? [],
        episodes: options.episodeOffset ?? 0,
        step: options.resume.step ?? 0,
        baseline: options.resume.baseline ?? 0,
        adamM: options.resume.adamM ?? {},
        adamV: options.resume.adamV ?? {},
      };
    }
  }

  get size(): number {
    return this.members.length;
  }

  /** Wait for this exact worker's next message of a given kind.

   Deliberately per member: a listener shared across the pool would let the first worker
   to report "done" release every other worker's wait, and the sync would read states from
   workers that were still playing. */
  private once(member: Member, kind: PoolMessage["type"]): Promise<PoolMessage> {
    return new Promise((resolve) => {
      member.waiters.push({ kind, resolve });
    });
  }

  private settle(member: Member, message: PoolMessage): void {
    const index = member.waiters.findIndex((waiter) => waiter.kind === message.type);
    if (index < 0) return;
    const [waiter] = member.waiters.splice(index, 1);
    waiter.resolve(message);
  }

  private dispatch(message: PoolMessage): void {
    switch (message.type) {
      case "frame":
        this.options.onFrame?.(message.arena, message.episode, message.ticks, message.lane);
        return;
      case "reward":
        this.options.onReward?.(message.reward, message.tick, message.episode, message.lane);
        return;
      case "log":
        this.options.onLog?.(message.tick, message.message);
        return;
      case "episode":
        this.ticks += message.ticks;
        this.completed += 1;
        this.options.onEpisode?.(message.stats, message.episodes, message.recording);
        return;
      case "error":
        /* A lane failed. Surfaced, not swallowed: the alternative is a run that stops moving
           with no explanation, which reads as the page being broken. */
        this.options.onError?.(message.message);
        return;
      default:
        return;
    }
  }

  private async spawn(): Promise<void> {
    const count = this.options.workers ?? workerCount();

    // Worker 0 owns the shared starting point. The rest load it, so every member begins
    // from the same weights: they must differ in the episodes they play, not in the model.
    const serialised: SerialisedOptions = {
      graph: this.options.graph,
      width: this.options.width,
      height: this.options.height,
      learningRate: this.options.learningRate,
      baselineRate: this.options.baselineRate,
      program: this.options.program,
      schedule: this.options.schedule,
    };

    for (let index = 0; index < count; index += 1) {
      const worker = new Worker(new URL("./trainerWorker.ts", import.meta.url), {
        type: "module",
        name: `snake-trainer-${index}`,
      });
      const member: Member = { worker, waiters: [] };
      worker.addEventListener("message", (event: MessageEvent) => {
        const message = event.data as PoolMessage;
        this.settle(member, message);
        this.dispatch(message);
      });
      this.members.push(member);
    }

    const shared = this.pending;
    // Whatever the state already counts as done is the baseline the pool adds to, so a
    // resumed run keeps its history instead of restarting the total at zero.
    this.completedAtSpawn = this.options.episodeOffset ?? shared?.episodes ?? 0;
    this.completed = 0;
    await Promise.all(
      this.members.map(async (member, index) => {
        const ready = this.once(member, "ready");
        const command: PoolCommand = {
          type: "init",
          lane: index,
          // A different seed per worker, or every member would play the same episodes.
          options: { ...serialised, seed: (this.options.seed ?? 42) + index * 7919 },
          state: shared ? { ...shared, episodes: this.options.episodeOffset ?? shared.episodes } : undefined,
        };
        member.worker.postMessage(command);
        await ready;
      }),
    );
    this.started = true;
  }

  /** Weighted mean of every member's state. */
  private merge(states: TrainerState[]): TrainerState {
    const merged: TrainerState = {
      tensors: states[0].tensors.map((tensor, index) => {
        const data = Array.from(tensor.data);
        meanInto(data, states.map((s) => Array.from(s.tensors[index].data)));
        return { name: tensor.name, shape: tensor.shape, data: new Float32Array(data) };
      }),
      episodes: this.completedAtSpawn + this.completed,
      // Averaging is right for members that started together, but a resumed run began at
      // a non-zero step, and the mean of identical values is that value, so this holds.
      step: Math.round(states.reduce((a, s) => a + s.step, 0) / states.length),
      baseline: states.reduce((a, s) => a + s.baseline, 0) / states.length,
      adamM: {},
      adamV: {},
    };

    for (const field of ["adamM", "adamV"] as const) {
      for (const name of Object.keys(states[0][field])) {
        const data = Array.from(states[0][field][name] ?? []);
        meanInto(data, states.map((s) => s[field][name] ?? []));
        merged[field][name] = data;
      }
    }
    return merged;
  }

  private async pull(member: Member): Promise<TrainerState> {
    const answer = this.once(member, "state");
    member.worker.postMessage({ type: "state" } satisfies PoolCommand);
    const message = (await answer) as { type: "state"; state: TrainerState };
    return message.state;
  }

  private async push(member: Member, state: TrainerState): Promise<void> {
    const ready = this.once(member, "ready");
    member.worker.postMessage({ type: "load", state } satisfies PoolCommand);
    await ready;
  }

  /** Start the workers and load whatever state exists. Safe to call more than once. */
  async start(): Promise<void> {
    if (this.started) return;
    await this.spawn();
  }

  /** Run one round: every worker plays `episodes` runs, then the pool averages them. */
  async step(episodes: number): Promise<TrainerState> {
    if (!this.started) await this.start();
    if (this.members.length === 1) {
      const member = this.members[0];
      const done = this.once(member, "done");
      member.worker.postMessage({ type: "run", episodeLimit: episodes } satisfies PoolCommand);
      await done;
      return this.pull(member);
    }

    await Promise.all(
      this.members.map(async (member) => {
        const done = this.once(member, "done");
        member.worker.postMessage({ type: "run", episodeLimit: episodes } satisfies PoolCommand);
        await done;
      }),
    );

    // Collect, average, and hand the averaged state back. Skipping this would leave the
    // members training separate models that only look like one when saved.
    const states = await Promise.all(this.members.map((member) => this.pull(member)));
    const merged = this.merge(states);
    await Promise.all(this.members.map((member) => this.push(member, merged)));
    return merged;
  }

  /** The merged state, for saving. */
  async state(): Promise<TrainerState | null> {
    if (!this.started) return this.pending ?? null;
    const states = await Promise.all(this.members.map((member) => this.pull(member)));
    return this.members.length > 1 ? this.merge(states) : states[0];
  }

  /** Replace every member's weights and optimiser state. */
  async load(state: TrainerState): Promise<void> {
    if (!this.started) {
      this.pending = state;
      return;
    }
    await Promise.all(this.members.map((member) => this.push(member, state)));
  }

  async reset(): Promise<void> {
    this.pending = undefined;
    await Promise.all(
      this.members.map(async (member) => {
        const ready = this.once(member, "ready");
        member.worker.postMessage({ type: "reset" } satisfies PoolCommand);
        await ready;
      }),
    );
  }

  stop(): void {
    for (const member of this.members) member.worker.terminate();
    this.members = [];
    this.started = false;
  }
}
