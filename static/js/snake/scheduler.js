export class TickScheduler {
  constructor({ intervalMs = 100, onTick = null } = {}) {
    this.intervalMs = intervalMs;
    this.onTick = onTick;
    this.active = new Set();
    this.running = false;
    this.timer = null;
    this.tickNumber = 0;
    this.generation = 0;
  }

  setInterval(ms) {
    this.intervalMs = Math.max(1, ms);
  }

  add(runtime) {
    this.active.add(runtime);
  }

  remove(runtime) {
    this.active.delete(runtime);
    runtime.setWaiting(false);
  }

  clear() {
    for (const runtime of this.active) runtime.setWaiting(false);
    this.active.clear();
    this.stop();
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.generation += 1;
    this.schedule(0, this.generation);
  }

  stop() {
    this.running = false;
    this.generation += 1;
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
  }

  schedule(delay, generation) {
    if (!this.running || generation !== this.generation) return;
    this.timer = setTimeout(() => this.tick(generation), delay);
  }

  async tick(generation) {
    this.timer = null;
    if (!this.running || generation !== this.generation) return;

    for (const runtime of [...this.active]) {
      if (!runtime.canStep()) this.active.delete(runtime);
    }
    const list = [...this.active];
    if (list.length === 0) {
      this.stop();
      this.onTick?.({ tick: this.tickNumber, waiting: 0, phase: "idle" });
      return;
    }

    this.tickNumber += 1;
    const started = performance.now();
    for (const runtime of list) runtime.setWaiting(true);
    this.onTick?.({
      tick: this.tickNumber,
      waiting: list.length,
      phase: "deciding",
    });

    const results = await Promise.all(
      list.map(async (runtime) => {
        try {
          return { runtime, result: await runtime.decide() };
        } catch (error) {
          return { runtime, result: { error } };
        }
      }),
    );

    if (!this.running || generation !== this.generation) return;

    for (const { runtime, result } of results) {
      if (!this.active.has(runtime)) {
        runtime.setWaiting(false);
        continue;
      }
      runtime.commit(result);
      runtime.setWaiting(false);
      if (result.error || !runtime.canStep()) this.active.delete(runtime);
    }

    this.onTick?.({
      tick: this.tickNumber,
      waiting: 0,
      phase: this.active.size ? "settled" : "idle",
    });

    if (this.running) {
      const remaining = Math.max(0, this.intervalMs - (performance.now() - started));
      this.schedule(remaining, generation);
    }
  }
}
