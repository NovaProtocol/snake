/* A training worker: one environment, one copy of the weights, one Adam state.

   jax-js was running on the main thread, so a single run competed with painting and
   clicks. Moving it here gives the run a thread of its own, and a pool of these gives the
   run several cores. Measured throughput is 4.57 steps/s on one worker, 10.40 on two and
   19.15 on four, which is why the pool is capped at four.

   The worker owns its optimiser state as well as its weights. Averaging weights alone
   would leave Adam's moments describing a model that no longer exists, and the first step
   after the average would be oversized - the same fault that made a reloaded run undo
   itself. Weight, moments and step count therefore travel together. */

import {
  BrowserTrainer,
  type EpisodeStats,
  type TrainOptions,
  type TrainerState,
} from "./browserTrainer.ts";

export type PoolCommand =
  | { type: "init"; lane: number; options: SerialisedOptions; state?: TrainerState }
  | { type: "run"; episodeLimit: number }
  | { type: "state" }
  | { type: "load"; state: TrainerState }
  | { type: "reset" };

export interface SerialisedOptions {
  graph: TrainOptions["graph"];
  width: number;
  height: number;
  learningRate?: number;
  seed?: number;
  baselineRate?: number;
  program?: TrainOptions["program"];
  schedule?: TrainOptions["schedule"];
}

export type PoolMessage =
  | { type: "ready"; episodes: number }
  | { type: "frame"; arena: unknown; episode: number; ticks: number; lane: number }
  | { type: "reward"; reward: number; tick: number; episode: number; lane: number }
  | { type: "log"; tick: number; message: string }
  | { type: "episode"; stats: EpisodeStats; episodes: number; recording: unknown; ticks: number }
  | { type: "state"; state: TrainerState }
  | { type: "done" }
  | { type: "error"; message: string };

interface Scope {
  onmessage: ((event: MessageEvent) => void) | null;
  postMessage: (message: PoolMessage) => void;
}

const scope = globalThis as unknown as Scope;

let trainer: BrowserTrainer | null = null;

function build(lane: number, options: SerialisedOptions, state?: TrainerState): BrowserTrainer {
  const instance = new BrowserTrainer({
    graph: options.graph,
    width: options.width,
    height: options.height,
    learningRate: options.learningRate,
    baselineRate: options.baselineRate,
    seed: options.seed,
    program: options.program,
    schedule: options.schedule,
    episodeOffset: state?.episodes ?? 0,
    onFrame: (arena, episode, ticks) => {
      scope.postMessage({ type: "frame", arena, episode, ticks, lane });
    },
  });
  instance.onReward((reward, tick, episode) => {
    scope.postMessage({ type: "reward", reward, tick, episode, lane });
  });
  instance.onLog((tick, message) => {
    scope.postMessage({ type: "log", tick, message });
  });
  if (state) instance.loadState(state);
  return instance;
}

scope.onmessage = (event: MessageEvent) => {
  const command = event.data as PoolCommand;

  switch (command.type) {
    case "init":
      trainer = build(command.lane, command.options, command.state);
      scope.postMessage({ type: "ready", episodes: command.state?.episodes ?? 0 });
      return;

    case "load": {
      if (!trainer) return;
      trainer.loadState(command.state);
      scope.postMessage({ type: "ready", episodes: command.state.episodes });
      return;
    }

    case "reset": {
      if (!trainer) return;
      trainer.resetWeights();
      scope.postMessage({ type: "ready", episodes: 0 });
      return;
    }

    case "state": {
      if (!trainer) return;
      scope.postMessage({ type: "state", state: trainer.exportState() });
      return;
    }

    case "run": {
      if (!trainer) return;
      void (async () => {
        try {
          for (let i = 0; i < command.episodeLimit; i += 1) {
            const stats = await trainer!.runEpisode();
            scope.postMessage({
              type: "episode",
              stats,
              episodes: trainer!.episodeCount,
              recording: trainer!.lastRecording,
              ticks: stats.ticks,
            });
          }
        } catch (caught) {
          /* Report before finishing. The pool waits for `done` to release its barrier, so a
             throw that skipped it left every lane waiting forever and the whole training run
             froze with no message on screen. The error goes to the page, and `done` still
             posts so the other lanes are released. */
          scope.postMessage({
            type: "error",
            message: caught instanceof Error ? caught.message : String(caught),
          });
        }
        scope.postMessage({ type: "done" });
      })();
      return;
    }

    default:
      return;
  }
};
