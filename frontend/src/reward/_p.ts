import { createSolo } from "../game/spawn.ts";
import { evaluate } from "./evaluate.ts";
import { validateProgram } from "./blocks.ts";

const arena = createSolo(10, 10, 3);
arena.ticks = 42;

const prog: any = {
  version: 1, name: "prims", visibility: "private", description: "",
  blocks: [
    { id: "tick", kind: "read", config: { subject: "game" }, fields: ["tick"] },
    { id: "mod", kind: "mod", config: {} },
    { id: "three", kind: "constant", config: { value: 3 } },
    { id: "cmp", kind: "compare", config: { op: "eq" } },
    { id: "zero", kind: "constant", config: { value: 0 } },
    { id: "fmt", kind: "format", config: { template: "tick {tick} mod3 {mod} missing {nope}" } },
    { id: "log", kind: "log", config: {} },
    { id: "out", kind: "reward", config: {} },
  ],
  edges: [
    { from: "tick", fromPort: "tick", to: "mod", toPort: "a" },
    { from: "three", fromPort: "value", to: "mod", toPort: "b" },
    { from: "mod", fromPort: "value", to: "cmp", toPort: "a" },
    { from: "zero", fromPort: "value", to: "cmp", toPort: "b" },
    { from: "cmp", fromPort: "value", to: "log", toPort: "condition" },
    { from: "fmt", fromPort: "value", to: "log", toPort: "message" },
    { from: "tick", fromPort: "tick", to: "fmt", toPort: "tick" },
    { from: "mod", fromPort: "value", to: "fmt", toPort: "mod" },
    { from: "zero", fromPort: "value", to: "out", toPort: "value" },
  ],
};
const issues = validateProgram(prog).filter(i => i.fatal);
console.log("fatal:", issues.length, issues.map(i => i.message).join("; "));
const r = evaluate(prog, { arena, index: 0, lastAteTick: 0 });
console.log("tick 42, mod 3 =", 42 % 3, "-> condition true:", r.values.get("cmp:value"));
console.log("formatted:", r.values.get("fmt:value"));
console.log("logs:", JSON.stringify(r.logs));

// Type enforcement: a bool into a number input must be refused.
const bad: any = { ...prog, edges: [...prog.edges, { from: "cmp", fromPort: "value", to: "mod", toPort: "a" }] };
const badIssues = validateProgram(bad).filter(i => i.fatal);
console.log("bool into number refused:", badIssues.some(i => /Cannot connect bool into number/.test(i.message)), "|", badIssues.map(i=>i.message).slice(0,1));
