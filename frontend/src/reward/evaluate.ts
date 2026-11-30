/* Evaluate a reward program against the arena.

   Blocks are evaluated in dependency order, once per tick. Values are plain numbers,
   positions, booleans or area lists, so the cost is trivial next to the network.

   Two details matter for a beginner's program to behave sensibly:

   - `neck` and `lastMove` are the cell behind the head. It is derived from the body, never
     stored, so it stays correct across a reset. On a length-1 snake there is no second cell,
     and it falls back to the head rather than reading out of bounds.
   - a position for something that does not exist (food on an empty board) reads as
     (-1, -1), which every distance and path block handles as "far away". */

import { type ArenaState, type Cell, cells, occupied } from "../game/engine.ts";
import {
  type BlockInstance,
  type ProgramEdge,
  type RewardProgram,
  BLOCK_BY_KIND,
  inputsOf,
} from "./blocks.ts";

export type Value = number | boolean | string | Position | Position[] | number[];
export interface Position {
  x: number;
  y: number;
}

export interface EvalContext {
  arena: ArenaState;
  /** Which snake the program is evaluated for. */
  index: number;
  /** The tick the snake last ate on. Subtract it from `tick` for ticks since food. */
  lastAteTick: number;
  /** True on the tick the snake took food. Lets a program pay for eating. */
  ate?: boolean;
  /** True on the tick the snake died. */
  died?: boolean;
  /** True when the snake fills the board. */
  won?: boolean;
}

/** The cell behind the head, which is where the head was one tick ago. */
export function neckOf(arena: ArenaState, index: number): Position {
  const snake = arena.snakes[index];
  const cell = snake.cells[1] ?? snake.cells[0];
  return { x: cell[0], y: cell[1] };
}

/** Flood fill from the head through empty cells, treating the body as walls. */
export function reachableFrom(arena: ArenaState, index: number): number {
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

/** Can the head still reach its own tail? Losing that is the enclosure signal. */
export function tailReachable(arena: ArenaState, index: number): boolean {
  const snake = arena.snakes[index];
  if (snake.cells.length < 3) return true;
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

/** Every separate region of empty space, as sizes. */
export function openAreas(arena: ArenaState, index: number): number[] {
  const snake = arena.snakes[index];
  const blocked = new Set<string>();
  snake.cells.forEach(([x, y]) => blocked.add(`${x},${y}`));

  const seen = new Set<string>();
  const areas: number[] = [];
  for (let y = 0; y < arena.height; y += 1) {
    for (let x = 0; x < arena.width; x += 1) {
      const key = `${x},${y}`;
      if (seen.has(key) || blocked.has(key)) continue;
      let size = 0;
      const stack: Array<[number, number]> = [[x, y]];
      seen.add(key);
      while (stack.length) {
        const [cx, cy] = stack.pop()!;
        size += 1;
        for (const [dx, dy] of [[0, -1], [1, 0], [0, 1], [-1, 0]] as const) {
          const nx = cx + dx;
          const ny = cy + dy;
          if (nx < 0 || ny < 0 || nx >= arena.width || ny >= arena.height) continue;
          const nk = `${nx},${ny}`;
          if (seen.has(nk) || blocked.has(nk)) continue;
          seen.add(nk);
          stack.push([nx, ny]);
        }
      }
      areas.push(size);
    }
  }
  return areas;
}

/** The cells from `from` to `to` around every body, both ends included, or null. */
export function pathRoute(
  arena: ArenaState,
  index: number,
  from: Position,
  to: Position,
  boardCells?: Cell[][],
): Position[] | null {
  if (from.x < 0 || from.y < 0 || to.x < 0 || to.y < 0) return null;
  if (from.x >= arena.width || from.y >= arena.height) return null;
  if (to.x >= arena.width || to.y >= arena.height) return null;
  if (from.x === to.x && from.y === to.y) return [from];

  const blocked = new Set<string>();
  if (boardCells) {
    // A recorded board: every snake blocks except every tail, which had already moved on.
    for (const cells of boardCells) {
      const keep = cells.length > 1 ? cells.slice(0, -1) : cells;
      keep.forEach(([x, y]) => blocked.add(`${x},${y}`));
    }
  } else {
    for (const [key] of occupied(arena)) blocked.add(key);
    const tail = arena.snakes[index].cells[arena.snakes[index].cells.length - 1];
    blocked.delete(`${tail[0]},${tail[1]}`);
  }
  blocked.delete(`${from.x},${from.y}`);

  const start = `${from.x},${from.y}`;
  const target = `${to.x},${to.y}`;
  const came = new Map<string, string>();
  const seen = new Set<string>([start]);
  const queue: Array<[number, number]> = [[from.x, from.y]];
  let head = 0;
  while (head < queue.length) {
    const [x, y] = queue[head];
    head += 1;
    for (const [dx, dy] of [[0, -1], [1, 0], [0, 1], [-1, 0]] as const) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= arena.width || ny >= arena.height) continue;
      const key = `${nx},${ny}`;
      if (seen.has(key)) continue;
      if (blocked.has(key) && key !== target) continue;
      came.set(key, `${x},${y}`);
      seen.add(key);
      if (key === target) {
        const route: Position[] = [];
        let cursor = key;
        while (cursor !== start) {
          const [cx, cy] = cursor.split(",").map(Number);
          route.push({ x: cx, y: cy });
          cursor = came.get(cursor)!;
        }
        route.push({ x: from.x, y: from.y });
        return route.reverse();
      }
      queue.push([nx, ny]);
    }
  }
  return null;
}

/** The board a `path` block should walk: the live one, or the frame N ticks back. */
function pathBoard(
  arena: ArenaState,
  ticksAgo: number,
): Cell[][] | undefined {
  const history = arena.history;
  if (!history || history.length === 0) return undefined;
  const frame = history[Math.max(0, history.length - ticksAgo)];
  return frame.cells;
}

/** Shortest number of steps between two cells avoiding bodies, or null if unreachable. */
export function pathDistance(
  arena: ArenaState,
  index: number,
  from: Position,
  to: Position,
): number | null {
  if (from.x < 0 || from.y < 0 || to.x < 0 || to.y < 0) return null;
  if (from.x >= arena.width || from.y >= arena.height) return null;
  if (to.x >= arena.width || to.y >= arena.height) return null;

  // The destination is allowed to be the tail, which moves away this tick.
  const taken = occupied(arena);
  const blocked = new Set<string>();
  for (const [key, holders] of taken) {
    if (holders.includes(index)) blocked.add(key);
    else blocked.add(key);
  }
  const tail = arena.snakes[index].cells[arena.snakes[index].cells.length - 1];
  blocked.delete(`${tail[0]},${tail[1]}`);

  const start = `${from.x},${from.y}`;
  const target = `${to.x},${to.y}`;
  if (blocked.has(target)) return null;

  const distance = new Map<string, number>([[start, 0]]);
  const queue: Array<[number, number]> = [[from.x, from.y]];
  let head = 0;
  while (head < queue.length) {
    const [x, y] = queue[head];
    head += 1;
    const here = distance.get(`${x},${y}`)!;
    if (x === to.x && y === to.y) return here;
    for (const [dx, dy] of [[0, -1], [1, 0], [0, 1], [-1, 0]] as const) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= arena.width || ny >= arena.height) continue;
      const key = `${nx},${ny}`;
      if (distance.has(key) || blocked.has(key)) continue;
      distance.set(key, here + 1);
      queue.push([nx, ny]);
    }
  }
  return null;
}

function readField(
  context: EvalContext,
  subject: string,
  field: string,
  ticksAgo = 1,
): Value {
  const { arena, index } = context;
  const snake = arena.snakes[index];

  if (subject === "history") {
    /* The recorded board, or the live one when nothing has been recorded yet - a preview
       evaluates one snapshot, so there is no past to read. */
    const history = arena.history ?? [];
    const frame = history[Math.max(0, history.length - ticksAgo)];
    const cells = frame?.cells[index] ?? snake.cells;
    const score = frame?.scores[index] ?? snake.score;
    switch (field) {
      case "head": return { x: cells[0][0], y: cells[0][1] };
      case "neck": {
        const cell = cells.length > 1 ? cells[1] : cells[0];
        return { x: cell[0], y: cell[1] };
      }
      case "tail": {
        const cell = cells[cells.length - 1];
        return { x: cell[0], y: cell[1] };
      }
      case "length": return cells.length;
      case "score": return score;
      case "food": {
        const food = frame ? frame.food : arena.food;
        return food ? { x: food[0], y: food[1] } : { x: -1, y: -1 };
      }
      case "ticksAgo": return ticksAgo;
      default: return 0;
    }
  }
  const enemy = arena.snakes.length > 1 ? arena.snakes[1 - index] : null;
  const chosen = subject === "enemy" ? enemy : snake;

  if (subject === "board") {
    switch (field) {
      case "food": {
        const food = arena.food;
        return food ? { x: food[0], y: food[1] } : { x: -1, y: -1 };
      }
      case "width": return arena.width;
      case "height": return arena.height;
      case "cells": return cells(arena);
      case "ticks": return arena.ticks;
      case "areas": return openAreas(arena, index);
      default: return 0;
    }
  }

  if (subject === "game") {
    switch (field) {
      case "ate": return context.ate ?? false;
      case "died": return context.died ?? false;
      case "won": return context.won ?? false;
      case "lastAteTick": return context.lastAteTick;
      case "tick": return arena.ticks;
      case "reachable": return reachableFrom(arena, index);
      case "reachableRatio": return reachableFrom(arena, index) / cells(arena);
      case "tailReachable": return tailReachable(arena, index);
      default: return 0;
    }
  }

  // A snake subject. An absent enemy yields neutral values rather than throwing, so a
  // solo program that reads the enemy still runs.
  if (!chosen) {
    if (field === "head" || field === "tail" || field === "neck" || field === "lastMove") {
      return { x: -1, y: -1 };
    }
    return 0;
  }

  switch (field) {
    case "length": return chosen.cells.length;
    case "head": {
      const head = chosen.cells[0];
      return { x: head[0], y: head[1] };
    }
    case "tail": {
      const last = chosen.cells[chosen.cells.length - 1];
      return { x: last[0], y: last[1] };
    }
    case "neck":
    case "lastMove":
      return subject === "enemy" ? neckOf(arena, 1 - index) : neckOf(arena, index);
    case "foodEaten": return chosen.foodEaten;
    case "score": return chosen.score;
    case "alive": return chosen.alive;
    default: return 0;
  }
}

const asNumber = (value: Value | undefined): number =>
  typeof value === "number" ? value : typeof value === "boolean" ? (value ? 1 : 0) : 0;

const asBool = (value: Value | undefined): boolean =>
  typeof value === "boolean" ? value : typeof value === "number" ? value !== 0 : false;

/**
 * What a Path block returns when no route exists.
 *
 * Zero is the wrong default in most programs: unreachable then looks like "already there",
 * so a snake will happily walk into the pocket it just sealed. A large number is usually
 * what you want, which is why the setting exists rather than being fixed.
 */
function missingDistance(
  block: BlockInstance,
  input: (blockId: string, port: string) => Value | undefined,
): number {
  switch (block.config.missing) {
    case "fixed":
      return Number(block.config.missingValue ?? 0);
    case "node":
      return asNumber(input(block.id, "missingValue"));
    default:
      return 0;
  }
}


const asPosition = (value: Value | undefined): Position =>
  value && typeof value === "object" && !Array.isArray(value) && "x" in value
    ? (value as Position)
    : { x: -1, y: -1 };

/** Topological order over the block graph, so inputs are always ready. */
function order(program: RewardProgram): BlockInstance[] {
  const blocks = new Map(program.blocks.map((block) => [block.id, block]));
  const remaining = new Map<string, Set<string>>();
  for (const block of program.blocks) remaining.set(block.id, new Set());
  for (const edge of program.edges) {
    if (remaining.has(edge.to) && blocks.has(edge.from)) {
      remaining.get(edge.to)!.add(edge.from);
    }
  }

  const out: BlockInstance[] = [];
  while (remaining.size) {
    const ready = [...remaining.entries()]
      .filter(([, deps]) => deps.size === 0)
      .map(([id]) => id)
      .sort();
    if (!ready.length) break; // a cycle: evaluate what we can and stop
    for (const id of ready) {
      out.push(blocks.get(id)!);
      remaining.delete(id);
    }
    for (const deps of remaining.values()) for (const id of ready) deps.delete(id);
  }
  return out;
}

/** Every output of every block for one tick, keyed `blockId:port`. */
export function evaluate(
  program: RewardProgram,
  context: EvalContext,
): {
  values: Map<string, Value>;
  reward: number;
  kill: string | null;
  /** Lines the program asked the training log to show this tick. */
  logs: string[];
} {
  const values = new Map<string, Value>();
  const incoming = new Map<string, ProgramEdge[]>();
  for (const edge of program.edges) {
    if (!incoming.has(edge.to)) incoming.set(edge.to, []);
    incoming.get(edge.to)!.push(edge);
  }

  const input = (blockId: string, port: string): Value | undefined => {
    const edge = (incoming.get(blockId) ?? []).find((item) => item.toPort === port);
    if (!edge) return undefined;
    return values.get(`${edge.from}:${edge.fromPort}`);
  };

  /** Variadic blocks read every wire into them, in port order. */
  const variadicInputs = (block: BlockInstance): Value[] =>
    inputsOf(block, program.edges)
      .map((port) => input(block.id, port.name))
      .filter((value) => value !== undefined) as Value[];

  /* Reads are memoised for the tick.

     A program reads the same board state from several places: the Early-game graph asks for
     `reachable` twice and `tailReachable` twice, and each is a full flood fill over 400
     cells. Measured at 14 reachable-plus-7-tail calls per tick, recomputing made the reward
     cost 6.6 ms - more than twenty times the whole rest of the step. The arena does not
     change during one evaluation, so one result per field is correct and free after the
     first. */
  const fieldCache = new Map<string, Value>();
  const readCached = (subject: string, field: string, ticksAgo = 1): Value => {
    const key = `${subject}:${ticksAgo}:${field}`;
    const hit = fieldCache.get(key);
    if (hit !== undefined) return hit;
    const value = readField(context, subject, field, ticksAgo);
    fieldCache.set(key, value);
    return value;
  };

  for (const block of order(program)) {
    const spec = BLOCK_BY_KIND.get(block.kind);
    if (!spec) continue;
    const config = block.config ?? {};
    const set = (port: string, value: Value) => { values.set(`${block.id}:${port}`, value); };

    switch (block.kind) {
      case "read": {
        const subject = String(config.subject ?? "mine");
        const ticksAgo = Math.max(1, Number(config.ticksAgo ?? 1));
        for (const field of block.fields ?? []) {
          set(field, readCached(subject, field, ticksAgo));
        }
        break;
      }
      case "constant":
        set("value", Number(config.value ?? 0));
        break;
      case "position":
        set("value", { x: Number(config.x ?? 0), y: Number(config.y ?? 0) });
        break;

      case "add":
        set(
          "value",
          variadicInputs(block).reduce<number>((total, v) => total + asNumber(v), 0),
        );
        break;
      case "multiply":
        set(
          "value",
          variadicInputs(block).reduce<number>((total, v) => total * asNumber(v), 1),
        );
        break;
      case "subtract":
        set("value", asNumber(input(block.id, "a")) - asNumber(input(block.id, "b")));
        break;
      case "divide": {
        const divisor = asNumber(input(block.id, "b"));
        // Zero rather than Infinity: an infinite reward destroys a run.
        set("value", divisor === 0 ? 0 : asNumber(input(block.id, "a")) / divisor);
        break;
      }
      case "abs":
        set("value", Math.abs(asNumber(input(block.id, "a"))));
        break;
      case "min":
        set(
          "value",
          variadicInputs(block).reduce<number>(
            (lowest, v) => Math.min(lowest, asNumber(v)),
            Number.POSITIVE_INFINITY,
          ),
        );
        break;
      case "max":
        set(
          "value",
          variadicInputs(block).reduce<number>(
            (highest, v) => Math.max(highest, asNumber(v)),
            Number.NEGATIVE_INFINITY,
          ),
        );
        break;
      case "mod": {
        const divisor = asNumber(input(block.id, "b"));
        // Zero would produce NaN, which poisons every later term.
        set("value", divisor === 0 ? 0 : asNumber(input(block.id, "a")) % divisor);
        break;
      }
      case "floor":
        set("value", Math.floor(asNumber(input(block.id, "a"))));
        break;
      case "round":
        set("value", Math.round(asNumber(input(block.id, "a"))));
        break;
      case "negate":
        set("value", -asNumber(input(block.id, "a")));
        break;
      case "power":
        set(
          "value",
          Math.pow(asNumber(input(block.id, "a")), asNumber(input(block.id, "b"))),
        );
        break;
      case "clamp": {
        const min = Number(config.min ?? -1);
        const max = Number(config.max ?? 1);
        set("value", Math.min(Math.max(asNumber(input(block.id, "a")), min), max));
        break;
      }

      case "compare": {
        const a = asNumber(input(block.id, "a"));
        const b = asNumber(input(block.id, "b"));
        const op = String(config.op ?? "gt");
        set(
          "value",
          op === "lt" ? a < b
            : op === "lte" ? a <= b
            : op === "gt" ? a > b
            : op === "gte" ? a >= b
            : op === "eq" ? a === b
            : a !== b,
        );
        break;
      }

      case "and":
        set("value", variadicInputs(block).every((v) => asBool(v)));
        break;
      case "or":
        set("value", variadicInputs(block).some((v) => asBool(v)));
        break;
      case "not":
        set("value", !asBool(input(block.id, "a")));
        break;
      case "if": {
        const condition = asBool(input(block.id, "condition"));
        const thenValue = input(block.id, "then");
        const elseValue = input(block.id, "else");
        // An unwired else means "no reward", not "keep the then value".
        set("value", condition ? asNumber(thenValue) : asNumber(elseValue ?? 0));
        break;
      }

      case "distance": {
        const a = asPosition(input(block.id, "a"));
        const b = asPosition(input(block.id, "b"));
        const metric = String(config.metric ?? "manhattan");
        if (a.x < 0 || b.x < 0) {
          set("value", 0);
          break;
        }
        // Only the chosen metric is computed.
        const dx = Math.abs(a.x - b.x);
        const dy = Math.abs(a.y - b.y);
        set("value", metric === "euclidean" ? Math.sqrt(dx * dx + dy * dy) : dx + dy);
        break;
      }
      case "path": {
        const from = asPosition(input(block.id, "from"));
        const to = asPosition(input(block.id, "to"));
        const board =
          String(config.frame ?? "now") === "history"
            ? pathBoard(context.arena, Math.max(1, Number(config.ticksAgo ?? 1)))
            : undefined;
        const route = pathRoute(context.arena, context.index, from, to, board);
        const distance = route === null ? null : route.length - 1;
        set("distance", distance ?? missingDistance(block, input));
        set("reachable", route !== null);
        set("next", route && route.length > 1 ? route[1] : route ? to : from);
        break;
      }

      case "positionX":
        set("value", asPosition(input(block.id, "a")).x);
        break;
      case "positionY":
        set("value", asPosition(input(block.id, "a")).y);
        break;
      case "makePosition":
        set("value", {
          x: Math.round(asNumber(input(block.id, "x"))),
          y: Math.round(asNumber(input(block.id, "y"))),
        });
        break;
      case "samePosition": {
        const a = asPosition(input(block.id, "a"));
        const b = asPosition(input(block.id, "b"));
        set("value", a.x === b.x && a.y === b.y);
        break;
      }

      case "format": {
        const template = String(config.template ?? "");
        // A placeholder with nothing wired prints NULL rather than crashing or printing NaN,
        // so a half-built message still shows up and the gap is obvious.
        set(
          "value",
          template.replace(/\{([A-Za-z_][A-Za-z0-9_]*)\}/g, (_match, name: string) => {
            const value = input(block.id, name);
            if (value === undefined) return "NULL";
            if (typeof value === "number") {
              return Number.isInteger(value) ? String(value) : value.toFixed(3);
            }
            if (typeof value === "boolean") return value ? "true" : "false";
            if (value && typeof value === "object" && "x" in value) {
              return `(${(value as Position).x},${(value as Position).y})`;
            }
            return String(value);
          }),
        );
        break;
      }

      case "countAreas": {
        const areas = input(block.id, "areas");
        const count = Array.isArray(areas) ? (areas as number[]).length : 0;
        set("count", count);
        break;
      }

      case "kill":
      case "log": {
        // Neither has outputs; both act after the fact, below.
        break;
      }

      case "reward":
        // Handled below; it has no outputs.
        break;

      default:
        break;
    }
  }

  const terminal = program.blocks.find((block) => block.kind === "reward");
  const reward = terminal ? asNumber(input(terminal.id, "value")) : 0;

  // The first kill block whose condition is true ends the episode, and its reason is what
  // the run reports. A program with no kill block simply runs to the engine's own end.
  let kill: string | null = null;
  for (const block of program.blocks) {
    if (block.kind !== "kill") continue;
    if (!asBool(input(block.id, "condition"))) continue;
    kill = String(block.config.reason ?? "ended by the program");
    break;
  }

  // Log blocks fire when their condition is true, in program order, so a program can say
  // what it is deciding on a tick rather than only at the end.
  const logs: string[] = [];
  for (const block of program.blocks) {
    if (block.kind !== "log") continue;
    if (!asBool(input(block.id, "condition"))) continue;
    const wired = input(block.id, "message");
    const message =
      typeof wired === "string" && wired.length
        ? wired
        : String(block.config.message ?? "logged");
    logs.push(message);
  }

  return { values, reward, kill, logs };
}

/** Suggested range, used by the editor to warn about a runaway program. */
export const NORMAL_RANGE = { low: -1, high: 1 };

export type { BlockInstance, ProgramEdge, RewardProgram };
