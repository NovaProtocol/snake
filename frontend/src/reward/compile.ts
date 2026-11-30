/* Compile a reward program into a flat instruction list the server can interpret.

   Two implementations of the same reward semantics would drift, and a reward that differs
   between the browser preview and the server run makes the preview worthless. So the graph is
   not re-implemented in Python: it is compiled here, once, into a small ordered list of
   operations, and the server executes that list.

   The output is deliberately plain data - no classes, no closures - so it survives JSON and
   is readable in a database column.

   Shape of the result:

     ops:    [{ out: "node:port", kind: "add", args: ["a:value", ...], config: {...} }]
     reward: "node:value"      the wire that produces the reward, or null
     kills:  [{ when: "...", reason: "..." }]
     logs:   [{ when: "...", message: "..." }]

   Every `out` is evaluated once and stored, so a port wired into several consumers costs
   nothing extra. */

import {
  type BlockInstance,
  type RewardProgram,
  BLOCK_BY_KIND,
  inputsOf,
} from "./blocks.ts";

export interface CompiledOp {
  /** Where this result is stored, as `blockId:port`. */
  out: string;
  kind: string;
  /** Input references, as `blockId:port`. Missing entries are null. */
  args: Array<string | null>;
  /** Block settings the interpreter needs, already coerced to plain JSON. */
  config?: Record<string, unknown>;
  /** Fields to read, for `read` blocks. */
  fields?: string[];
}

export interface CompiledProgram {
  version: 1;
  ops: CompiledOp[];
  /** Reference to the reward value, or null when nothing produces one. */
  reward: string | null;
  kills: Array<{ when: string | null; reason: string }>;
  logs: Array<{ when: string | null; message: string }>;
  /** Program name, for the console log on the server. */
  name: string;
}

/** Order blocks so every consumer comes after what it reads. */
function topoOrder(program: RewardProgram): BlockInstance[] {
  const byId = new Map(program.blocks.map((block) => [block.id, block]));
  const remaining = new Set(byId.keys());
  const ordered: BlockInstance[] = [];

  while (remaining.size) {
    let progressed = false;
    for (const id of [...remaining]) {
      const block = byId.get(id)!;
      const needs = program.edges
        .filter((edge) => edge.to === id)
        .map((edge) => edge.from)
        .filter((from) => remaining.has(from));
      if (needs.length) continue;
      ordered.push(block);
      remaining.delete(id);
      progressed = true;
    }
    // A cycle cannot be evaluated. The editor already rejects one; emitting the rest in
    // insertion order beats hanging.
    if (!progressed) {
      for (const id of remaining) ordered.push(byId.get(id)!);
      break;
    }
  }
  return ordered;
}

/** The wire feeding `port` on `blockId`, if any. */
function argOf(program: RewardProgram, blockId: string, port: string): string | null {
  const edge = program.edges.find((item) => item.to === blockId && item.toPort === port);
  return edge ? `${edge.from}:${edge.fromPort}` : null;
}

/**
 * Every input a block declares, in port order.
 *
 * Variadic blocks take as many wires as they have, so the list comes from the actual edges
 * rather than from the declared ports.
 */
function argsFor(program: RewardProgram, block: BlockInstance): Array<string | null> {
  const spec = BLOCK_BY_KIND.get(block.kind);
  if (!spec) return [];

  if (spec.variadic) {
    return program.edges
      .filter((edge) => edge.to === block.id)
      .sort((a, b) => a.toPort.localeCompare(b.toPort))
      .map((edge) => `${edge.from}:${edge.fromPort}`);
  }

  return inputsOf(block, program.edges).map((port) => argOf(program, block.id, port.name));
}

/** The settings each block kind needs at runtime, and nothing else. */
function configFor(block: BlockInstance): Record<string, unknown> | undefined {
  const config = block.config ?? {};
  switch (block.kind) {
    case "constant":
      return { value: Number(config.value ?? 0) };
    case "position":
      return { x: Number(config.x ?? 0), y: Number(config.y ?? 0) };
    case "read":
      return {
        subject: String(config.subject ?? "mine"),
        // Only meaningful for the history subject; harmless elsewhere.
        ...(config.subject === "history"
          ? { ticksAgo: Math.max(1, Number(config.ticksAgo ?? 1)) }
          : {}),
      };
    case "compare":
      return { op: String(config.op ?? "gt") };
    case "clamp":
      return { min: Number(config.min ?? -1), max: Number(config.max ?? 1) };
    case "distance":
      return { metric: String(config.metric ?? "manhattan") };
    case "path":
      return {
        missing: String(config.missing ?? "zero"),
        missingValue: Number(config.missingValue ?? 0),
        frame: String(config.frame ?? "now"),
        ticksAgo: Math.max(1, Number(config.ticksAgo ?? 1)),
      };
    case "format":
      return { template: String(config.template ?? "") };
    case "kill":
      return { reason: String(config.reason ?? "ended by the program") };
    case "log":
      return { message: String(config.message ?? "logged") };
    default:
      return undefined;
  }
}

/**
 * Which output port each block kind produces.
 *
 * A block stores one value under the name the editor shows, so the compiler has to know that
 * name: `add` writes `value`, `countAreas` writes `count`, and so on.
 */
function outPort(block: BlockInstance, spec: { outputs?: Array<{ name: string }> }): string {
  if (block.kind === "read") {
    // A read block produces one output per ticked field, so callers handle it separately.
    return "";
  }
  return spec.outputs?.[0]?.name ?? "value";
}

export function compileProgram(program: RewardProgram): CompiledProgram {
  const ops: CompiledOp[] = [];

  for (const block of topoOrder(program)) {
    const spec = BLOCK_BY_KIND.get(block.kind);
    if (!spec) continue;

    /* A read block writes one value per field it exposes. Each becomes its own op so the
       interpreter needs no special case for it. */
    if (block.kind === "read") {
      for (const field of block.fields ?? []) {
        ops.push({
          out: `${block.id}:${field}`,
          kind: "read",
          args: [],
          config: {
            subject: String(block.config?.subject ?? "mine"),
            field,
            ...(block.config?.subject === "history"
              ? { ticksAgo: Math.max(1, Number(block.config?.ticksAgo ?? 1)) }
              : {}),
          },
        });
      }
      continue;
    }

    /* These act on the side rather than producing a value. */
    if (block.kind === "kill" || block.kind === "log" || block.kind === "reward") continue;

    /* Most blocks write one value. `path` answers three questions about the same route, and
       a port that is never asked for would still cost a flood fill, so each port becomes its
       own op with the port named in its config. */
    if (block.kind === "path") {
      // Only the ports something reads: each one walks the board, so an unused `next`
      // would cost a flood fill per tick for nothing.
      const wanted = new Set(
        program.edges.filter((edge) => edge.from === block.id).map((edge) => edge.fromPort),
      );
      for (const port of spec.outputs ?? []) {
        if (!wanted.has(port.name)) continue;
        ops.push({
          out: `${block.id}:${port.name}`,
          kind: "path",
          args: argsFor(program, block),
          config: { ...configFor(block), port: port.name },
        });
      }
      continue;
    }

    ops.push({
      out: `${block.id}:${outPort(block, spec)}`,
      kind: block.kind,
      args: argsFor(program, block),
      config: configFor(block),
    });
  }

  const terminal = program.blocks.find((block) => block.kind === "reward");
  const kills = program.blocks
    .filter((block) => block.kind === "kill")
    .map((block) => ({
      when: argOf(program, block.id, "condition"),
      reason: String(block.config?.reason ?? "ended by the program"),
    }));
  const logs = program.blocks
    .filter((block) => block.kind === "log")
    .map((block) => ({
      when: argOf(program, block.id, "condition"),
      message: String(block.config?.message ?? "logged"),
    }));

  return {
    version: 1,
    ops,
    reward: terminal ? argOf(program, terminal.id, "value") : null,
    kills,
    logs,
    name: program.name ?? "program",
  };
}
