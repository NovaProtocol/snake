/* The block catalogue for reward programs.

   A reward program is a small typed dataflow graph: blocks read the game, compute values,
   and one terminal block produces the reward. The types exist so a beginner cannot wire a
   position into a multiplier and get a silent zero.

   Everything here is shared by the editor (to build the palette and validate wiring), the
   evaluator (to compute), and the server (to check a saved program before training on it). */

export type ValueType = "number" | "position" | "bool" | "areaList" | "string" | "board";

export interface PortSpec {
  name: string;
  type: ValueType;
  /** Optional ports may be left unconnected. */
  optional?: boolean;
  /** How the port reads in the inspector. */
  label?: string;
  /** How many wires may arrive. Default 1. Use Infinity for "as many as you like". */
  maxConnections?: number;
}

export type BlockCategory = "source" | "math" | "logic" | "geometry" | "board" | "output";

export interface BlockSpec {
  kind: string;
  label: string;
  category: BlockCategory;
  description: string;
  inputs: PortSpec[];
  outputs: PortSpec[];
  /** Setting the user can change, surfaced in the inspector. */
  settings?: Array<{
    key: string;
    label: string;
    type: "select" | "number" | "text";
    options?: Array<{ value: string; label: string }>;
    default: string | number;
    help?: string;
    /** Smallest allowed value, for a number setting. The input uses it and validation says so. */
    min?: number;
    /** Largest allowed value. */
    max?: number;
    /** Only show this setting when another setting holds a given value. */
    showWhen?: { key: string; equals: string };
  }>;
  /** Extra lines shown under the ports in the inspector, for behaviour a port name cannot
   *  carry: default values, what happens when an input is unusable. */
  notes?: string[];
  /** True when the user can add more inputs by wiring more edges (AND, OR, ...). */
  variadic?: boolean;
  /** Only one of these may exist in a program. */
  terminal?: boolean;
}

/* Values a source can expose. Split by subject so the inspector can group them. */
export const SNAKE_FIELDS = [
  { key: "length", label: "Length", type: "number" as ValueType, help: "How many cells the snake occupies." },
  { key: "head", label: "Head", type: "position" as ValueType, help: "Its current head cell." },
  { key: "tail", label: "Tail", type: "position" as ValueType, help: "Its last cell. On a length-1 snake the tail is the head." },
  { key: "neck", label: "Neck", type: "position" as ValueType, help: "The cell behind the head, which is where it was last tick. On a length-1 snake this falls back to the head." },
  { key: "lastMove", label: "Last move", type: "position" as ValueType, help: "Same cell as Neck: the position the head occupied on the previous tick." },
  { key: "foodEaten", label: "Food eaten", type: "number" as ValueType },
  { key: "score", label: "Score", type: "number" as ValueType },
  { key: "alive", label: "Alive", type: "bool" as ValueType },
];

export const BOARD_FIELDS = [
  { key: "food", label: "Food position", type: "position" as ValueType, help: "Where the food is. A position with no food on the board reads as (-1, -1)." },
  { key: "width", label: "Width", type: "number" as ValueType },
  { key: "height", label: "Height", type: "number" as ValueType },
  { key: "cells", label: "Total cells", type: "number" as ValueType },
  { key: "ticks", label: "Tick", type: "number" as ValueType, help: "Ticks elapsed this episode." },
  { key: "areas", label: "Open areas", type: "areaList" as ValueType, help: "Regions of empty space, found by flood fill from the head. One region is normal; two or more means the snake has cut the board in half." },
  { key: "state", label: "Board state", type: "board" as ValueType, help: "Every snake's cells and the food, as one value. Feed it to a Path block to find a route on that board instead of the one right now." },
];

export const GAME_FIELDS = [
  { key: "ate", label: "Ate this tick", type: "bool" as ValueType, help: "True on the tick the snake took food. Use it to pay for eating." },
  { key: "died", label: "Died this tick", type: "bool" as ValueType, help: "True on the tick the snake died." },
  { key: "won", label: "Filled the board", type: "bool" as ValueType, help: "True when the snake occupies every cell." },
  { key: "tick", label: "Current tick", type: "number" as ValueType, help: "How many ticks have elapsed this episode." },
  {
    key: "lastAteTick",
    label: "Last ate on tick",
    type: "number" as ValueType,
    help: "The tick the snake last ate on, starting at 0. Subtract it from the current tick to get ticks since food, and compare that against whatever cap you think is fair. The subtraction is yours to build.",
  },
  { key: "reachable", label: "Reachable cells", type: "number" as ValueType, help: "Cells the head can still flood-fill to." },
  { key: "reachableRatio", label: "Reachable fraction", type: "number" as ValueType, help: "Reachable cells divided by the board size, between 0 and 1." },
  { key: "tailReachable", label: "Can reach tail", type: "bool" as ValueType, help: "False once the snake has sealed itself into a pocket it cannot escape." },
];

/**
 * The "how far back" setting, once per subject it applies to.
 *
 * Counted in ticks *ago*, not as a signed offset: 0 is now and 1 is the state before the last
 * move. A negative number has no meaning here and used to be clamped to 0 without a word, which
 * turned a two-path comparison into a path against itself - every term read zero and nothing
 * said why. The floor plus the validation below make that impossible to save quietly.
 */
function TICKS_AGO(subject: string) {
  return [
    {
      key: "nthTick",
      label: "Ticks ago (0 is now)",
      type: "number" as const,
      default: 0,
      min: 0,
      help: "0 is the board as it is now, 1 is the board before the last move, 2 the one before that.",
      showWhen: { key: "subject", equals: subject },
    },
  ];
}

export const SUBJECTS = [
  { key: "mine", label: "My snake", fields: SNAKE_FIELDS },
  { key: "enemy", label: "Enemy snake", fields: SNAKE_FIELDS },
  { key: "board", label: "Board", fields: BOARD_FIELDS },
  { key: "game", label: "Game", fields: GAME_FIELDS },
] as const;

export type Subject = (typeof SUBJECTS)[number]["key"];

export const BLOCKS: BlockSpec[] = [
  /* ---- sources ---- */
  {
    kind: "read",
    label: "Read",
    category: "source",
    description:
      "Read a value from the game. Pick the subject and how far back, then tick the fields you want; each one becomes an output.",
    inputs: [],
    outputs: [],
    settings: [
      {
        key: "subject",
        label: "Subject",
        type: "select",
        options: SUBJECTS.map((s) => ({ value: s.key, label: s.label })),
        default: "mine",
      },
      ...TICKS_AGO("mine"),
      ...TICKS_AGO("enemy"),
      ...TICKS_AGO("board"),
    ],
  },
  {
    kind: "constant",
    label: "Constant",
    category: "source",
    description: "A fixed number you supply.",
    inputs: [],
    outputs: [{ name: "value", type: "number" }],
    settings: [
      { key: "value", label: "Value", type: "number", default: 0 },
    ],
  },
  {
    kind: "position",
    label: "Position",
    category: "source",
    description: "A fixed board cell, as x and y.",
    inputs: [],
    outputs: [{ name: "value", type: "position" }],
    settings: [
      { key: "x", label: "x", type: "number", default: 0 },
      { key: "y", label: "y", type: "number", default: 0 },
    ],
  },

  /* ---- math ---- */
  {
    kind: "add",
    label: "Add",
    category: "math",
    description: "Sum of every number wired in. With one input it passes the value through.",
    inputs: [{ name: "a", type: "number" }],
    outputs: [{ name: "value", type: "number" }],
    variadic: true,
  },
  {
    kind: "subtract",
    label: "Subtract",
    category: "math",
    description: "First number minus the second.",
    inputs: [
      { name: "a", type: "number" },
      { name: "b", type: "number" },
    ],
    outputs: [{ name: "value", type: "number" }],
  },
  {
    kind: "multiply",
    label: "Multiply",
    category: "math",
    description: "Product of every number wired in. Useful for scaling a signal by a weight.",
    inputs: [{ name: "a", type: "number" }],
    outputs: [{ name: "value", type: "number" }],
    variadic: true,
  },
  {
    kind: "divide",
    label: "Divide",
    category: "math",
    description: "First number divided by the second. Division by zero yields zero rather than infinity.",
    inputs: [
      { name: "a", type: "number" },
      { name: "b", type: "number" },
    ],
    outputs: [{ name: "value", type: "number" }],
  },
  {
    kind: "abs",
    label: "Absolute",
    category: "math",
    description: "Drops the sign.",
    inputs: [{ name: "a", type: "number" }],
    outputs: [{ name: "value", type: "number" }],
  },
  {
    kind: "clamp",
    label: "Clamp",
    category: "math",
    description: "Keeps a number inside a range. Handy for stopping one term from dominating.",
    inputs: [{ name: "a", type: "number" }],
    outputs: [{ name: "value", type: "number" }],
    settings: [
      { key: "min", label: "Minimum", type: "number", default: -1 },
      { key: "max", label: "Maximum", type: "number", default: 1 },
    ],
  },

  /* ---- comparison ---- */
  {
    kind: "min",
    label: "Min",
    category: "math",
    description: "The smaller of the numbers wired in.",
    inputs: [{ name: "a", type: "number" }],
    outputs: [{ name: "value", type: "number" }],
    variadic: true,
  },
  {
    kind: "max",
    label: "Max",
    category: "math",
    description: "The larger of the numbers wired in.",
    inputs: [{ name: "a", type: "number" }],
    outputs: [{ name: "value", type: "number" }],
    variadic: true,
  },
  {
    kind: "mod",
    label: "Remainder",
    category: "math",
    description:
      "The remainder of the first number divided by the second. Useful for acting every N ticks without a counter.",
    inputs: [
      { name: "a", type: "number" },
      { name: "b", type: "number" },
    ],
    outputs: [{ name: "value", type: "number" }],
  },
  {
    kind: "floor",
    label: "Round down",
    category: "math",
    description: "The nearest whole number at or below the value.",
    inputs: [{ name: "a", type: "number" }],
    outputs: [{ name: "value", type: "number" }],
  },
  {
    kind: "round",
    label: "Round",
    category: "math",
    description: "The nearest whole number.",
    inputs: [{ name: "a", type: "number" }],
    outputs: [{ name: "value", type: "number" }],
  },
  {
    kind: "negate",
    label: "Negate",
    category: "math",
    description: "Flips the sign.",
    inputs: [{ name: "a", type: "number" }],
    outputs: [{ name: "value", type: "number" }],
  },
  {
    kind: "power",
    label: "Power",
    category: "math",
    description: "The first number raised to the second.",
    inputs: [
      { name: "a", type: "number" },
      { name: "b", type: "number" },
    ],
    outputs: [{ name: "value", type: "number" }],
  },

  {
    kind: "compare",
    label: "Compare",
    category: "logic",
    description: "Compare two numbers. Choose the comparison in the settings.",
    inputs: [
      { name: "a", type: "number" },
      { name: "b", type: "number" },
    ],
    outputs: [{ name: "value", type: "bool" }],
    settings: [
      {
        key: "op",
        label: "Comparison",
        type: "select",
        options: [
          { value: "lt", label: "less than" },
          { value: "lte", label: "less than or equal" },
          { value: "gt", label: "greater than" },
          { value: "gte", label: "greater than or equal" },
          { value: "eq", label: "equal" },
          { value: "neq", label: "not equal" },
        ],
        default: "gt",
      },
    ],
  },

  /* ---- logic ---- */
  {
    kind: "and",
    label: "AND",
    category: "logic",
    description: "True only when every input is true. Wire more inputs to add more conditions.",
    inputs: [{ name: "a", type: "bool" }],
    outputs: [{ name: "value", type: "bool" }],
    variadic: true,
  },
  {
    kind: "or",
    label: "OR",
    category: "logic",
    description: "True when any input is true. Wire more inputs to add more conditions.",
    inputs: [{ name: "a", type: "bool" }],
    outputs: [{ name: "value", type: "bool" }],
    variadic: true,
  },
  {
    kind: "not",
    label: "NOT",
    category: "logic",
    description: "Inverts a true or false.",
    inputs: [{ name: "a", type: "bool" }],
    outputs: [{ name: "value", type: "bool" }],
  },
  {
    kind: "if",
    label: "If / Then / Else",
    category: "logic",
    description:
      "When the condition is true the result is the `then` value, otherwise the `else` value.",
    inputs: [
      { name: "condition", type: "bool" },
      { name: "then", type: "number" },
      { name: "else", type: "number", optional: true },
    ],
    outputs: [{ name: "value", type: "number" }],
  },

  /* ---- geometry ---- */
  {
    kind: "distance",
    label: "Distance",
    category: "geometry",
    description:
      "How far apart two cells are. Choose Euclidean (straight line) or Manhattan (grid steps); only the one you choose is computed.",
    inputs: [
      { name: "a", type: "position", label: "A: first cell" },
      { name: "b", type: "position", label: "B: second cell" },
    ],
    outputs: [{ name: "value", type: "number", label: "distance A to B" }],
    notes: [
      "Straight-line or grid distance. It ignores bodies and walls entirely, so a short " +
        "distance can still be unreachable.",
      "Use Path instead when the route has to be legal.",
    ],
    settings: [
      {
        key: "metric",
        label: "Metric",
        type: "select",
        options: [
          { value: "manhattan", label: "Manhattan (grid steps)" },
          { value: "euclidean", label: "Euclidean (straight line)" },
        ],
        default: "manhattan",
      },
    ],
  },
  {
    kind: "path",
    label: "Path",
    category: "geometry",
    description:
      "Shortest route between two cells, walking around every body on the board.",
    inputs: [
      { name: "from", type: "position", label: "A: start" },
      { name: "to", type: "position", label: "B: target" },
      {
        name: "board",
        type: "board",
        label: "board to walk",
        // Unwired means the board as it is now, so the port is genuinely optional: the
        // inspector prints "(required)" for every port without this flag, and printing
        // "optional" in the label while the flag said otherwise showed both at once.
        optional: true,
      },
    ],
    outputs: [
      { name: "distance", type: "number", label: "steps A -> B" },
      { name: "next", type: "position", label: "next cell on the route" },
      { name: "reachable", type: "bool", label: "a route exists" },
    ],
    settings: [
      {
        key: "missing",
        label: "If there is no route",
        type: "select",
        options: [
          { value: "zero", label: "return 0" },
          { value: "fixed", label: "return a fixed value" },
          { value: "node", label: "return a value from a block" },
        ],
        default: "zero",
      },
      // Only shown for `fixed`; a `node` fallback gets its own input instead.
      {
        key: "missingValue",
        label: "Fixed value",
        type: "number",
        default: 0,
        showWhen: { key: "missing", equals: "fixed" },
      },
    ],
    /** Shown under the ports in the inspector. */
    notes: [
      "Steps from A to B, moving up, down, left or right around every occupied cell.",
      "`reachable` is false when no route exists, and `distance` then returns whatever " +
        "the setting above says. A large penalty is usually the right answer: an " +
        "unreachable target should look worse than a distant one, not better.",
      "Choosing `a value from a block` adds an input, so the fallback can be board area, " +
        "a multiple of height and width, or anything else the graph can compute.",
      "Measuring from the neck gives a route that may be longer than from the head, " +
        "because the head itself sits in the way.",
    ],
  },

  {
    kind: "positionX",
    label: "Position x",
    category: "geometry",
    description: "The x part of a position.",
    inputs: [{ name: "a", type: "position" }],
    outputs: [{ name: "value", type: "number" }],
  },
  {
    kind: "positionY",
    label: "Position y",
    category: "geometry",
    description: "The y part of a position.",
    inputs: [{ name: "a", type: "position" }],
    outputs: [{ name: "value", type: "number" }],
  },
  {
    kind: "makePosition",
    label: "Make position",
    category: "geometry",
    description: "Builds a position from an x and a y.",
    inputs: [
      { name: "x", type: "number" },
      { name: "y", type: "number" },
    ],
    outputs: [{ name: "value", type: "position" }],
  },
  {
    kind: "samePosition",
    label: "Same position",
    category: "geometry",
    description: "True when two positions are the same cell.",
    inputs: [
      { name: "a", type: "position" },
      { name: "b", type: "position" },
    ],
    outputs: [{ name: "value", type: "bool" }],
  },

  /* ---- board ---- */
  {
    kind: "countAreas",
    label: "Count open areas",
    category: "board",
    description:
      "Counts the separate regions of empty space. The snake's head is always inside one of them, so more than one means the board has been cut off.",
    inputs: [{ name: "areas", type: "areaList" }],
    outputs: [{ name: "count", type: "number" }],
  },

  {
    kind: "kill",
    label: "End the episode",
    category: "output",
    description:
      "Stops the episode when the condition is true. This is where a training program ends a run early: a cap on ticks without food, a sealed board, anything you can express as a true or false. The reason you type is what the episode reports.",
    inputs: [{ name: "condition", type: "bool" }],
    outputs: [],
    settings: [
      {
        key: "reason",
        label: "Reason",
        type: "text",
        default: "ended by the program",
        help: "Shown in the episode list and the timeline, so a run says why it stopped.",
      },
    ],
  },

  {
    kind: "format",
    label: "Format text",
    category: "output",
    description:
      "Builds a line of text. Put {name} in the template and an input called name appears; wire anything into it and its value is substituted. A placeholder left unconnected prints NULL.",
    inputs: [],
    outputs: [{ name: "value", type: "string" }],
    settings: [
      {
        key: "template",
        label: "Template",
        type: "text",
        default: "tick {tick}",
        help: "Text with {name} placeholders. Each placeholder becomes its own input.",
      },
    ],
  },

  {
    kind: "log",
    label: "Log",
    category: "output",
    description:
      "Writes a line to the training log when the condition is true. Use it to see what your program is deciding while the run happens: log when it is enclosed, when it has gone a long time without food, when it is close.",
    inputs: [
      { name: "condition", type: "bool" },
      {
        name: "message",
        type: "string",
        optional: true,
        label: "message",
      },
    ],
    outputs: [],
    settings: [
      {
        key: "message",
        label: "Message",
        type: "text",
        default: "logged",
        help: "Used when nothing is wired into message. Wire a Format text block to build the line from values.",
      },
    ],
  },

  /* ---- output ---- */
  {
    kind: "reward",
    label: "Reward",
    category: "output",
    description:
      "The number the model is trained against. Positive rewards the move, negative punishes it. Exactly one is allowed.",
    inputs: [{ name: "value", type: "number" }],
    outputs: [],
    terminal: true,
  },
];

export const BLOCK_BY_KIND = new Map(BLOCKS.map((block) => [block.kind, block]));

/** Blocks that produce no value and only act when their condition is true. */
export const SIDE_EFFECT_KINDS = new Set(["kill", "log"]);

/**
 * Whether a port must be wired.
 *
 * Shown for every port, not only the required ones. Printing a marker only for "required"
 * left an optional port looking like one the inspector had forgotten to describe, which is
 * exactly how "board to walk" read next to two "(required)" lines.
 */
export function portRequirement(port: PortSpec): "required" | "optional" {
  return port.optional ? "optional" : "required";
}

/** Fields available for the subject a `read` block is set to. */
export function fieldsFor(subject: string) {
  return SUBJECTS.find((item) => item.key === subject)?.fields ?? [];
}

export interface BlockInstance {
  id: string;
  kind: string;
  config: Record<string, unknown>;
  /** Which fields a `read` block exposes: field key -> output name. */
  fields?: string[];
  /** Position on the canvas. */
  x?: number;
  y?: number;
}

export interface ProgramEdge {
  from: string;
  /** Output port name on the source block. */
  fromPort: string;
  to: string;
  /** Input port name on the target block. */
  toPort: string;
}

export interface RewardProgram {
  version: number;
  name: string;
  visibility: "private" | "public";
  description?: string;
  /** Free-form labels the owner chooses, for filtering in the library. */
  tags?: string[];
  blocks: BlockInstance[];
  edges: ProgramEdge[];
}

/* ---------------- typing ---------------- */

/** The output ports a block exposes, which depends on its settings. */
export function outputsOf(block: BlockInstance): PortSpec[] {
  const spec = BLOCK_BY_KIND.get(block.kind);
  if (!spec) return [];
  if (block.kind === "read") {
    const fields = block.fields ?? [];
    return fields.map((key) => {
      const field = fieldsFor(String(block.config.subject ?? "mine")).find(
        (item) => item.key === key,
      );
      return {
        name: key,
        type: (field?.type ?? "number") as ValueType,
        label: field?.label ?? key,
      };
    });
  }
  return spec.outputs;
}

/** The input ports a block exposes. Variadic blocks grow with their edges. */
/** Placeholder names in a format template, in order and unique. */
export function formatNames(template: string): string[] {
  const names: string[] = [];
  for (const match of template.matchAll(/\{([A-Za-z_][A-Za-z0-9_]*)\}/g)) {
    if (!names.includes(match[1])) names.push(match[1]);
  }
  return names;
}

export function inputsOf(block: BlockInstance, edges: ProgramEdge[]): PortSpec[] {
  const spec = BLOCK_BY_KIND.get(block.kind);
  if (!spec) return [];

  // A format block's inputs are whatever its template asks for.
  if (block.kind === "format") {
    return formatNames(String(block.config.template ?? "")).map((name) => ({
      name,
      type: "number" as ValueType,
      label: name,
      optional: true,
    }));
  }

  /* A Path block in "value from a block" mode grows one extra input for that value. This
     is how the fallback gets to be something computed - board area, a multiple of the
     height and width - rather than only a number typed into the inspector. */
  if (block.kind === "path" && block.config.missing === "node") {
    return [
      ...spec.inputs,
      { name: "missingValue", type: "number", label: "if no route", optional: true },
    ];
  }

  if (!spec.variadic) return spec.inputs;

  const wired = edges.filter((edge) => edge.to === block.id).length;
  // One spare port so there is always somewhere to connect.
  const count = Math.max(spec.inputs.length, wired + 1);
  return Array.from({ length: count }, (_, index) => ({
    name: `in${index}`,
    type: spec.inputs[0].type,
    label: `${index + 1}`,
  }));
}

export interface ProgramIssue {
  blockId: string | null;
  message: string;
  /** Stops the program running. Reported on the block, but never blocks saving. */
  fatal: boolean;
  /** Which side of the block the problem is on, so only that side goes red. */
  port?: string;
  side?: "in" | "out" | "block";
}

/**
 * Check the wiring.
 *
 * Nothing here prevents saving. A graph under construction is always half-broken, and being
 * unable to save until every port is wired makes the editor hostile - you lose the layout
 * you were building. A broken block is marked instead: red outline, a note saying what is
 * wrong, and training refuses to start until it is fixed.
 */
export function validateProgram(program: RewardProgram): ProgramIssue[] {
  const issues: ProgramIssue[] = [];
  const blocks = new Map(program.blocks.map((block) => [block.id, block]));

  const terminals = program.blocks.filter(
    (block) => BLOCK_BY_KIND.get(block.kind)?.terminal,
  );
  if (terminals.length === 0) {
    issues.push({ blockId: null, message: "Add a Reward block: nothing is being produced.", fatal: true });
  }
  if (terminals.length > 1) {
    issues.push({
      blockId: terminals[1].id,
      message: "Only one Reward block is allowed. Remove the extra one.",
      fatal: true,
    });
  }

  for (const edge of program.edges) {
    const from = blocks.get(edge.from);
    const to = blocks.get(edge.to);
    if (!from || !to) {
      issues.push({ blockId: edge.from, message: "An edge points at a block that no longer exists.", fatal: true });
      continue;
    }
    const out = outputsOf(from).find((port) => port.name === edge.fromPort);
    const inp = inputsOf(to, program.edges).find((port) => port.name === edge.toPort);
    if (!out) {
      issues.push({ blockId: from.id, message: `Output "${edge.fromPort}" is not available on that block.`, fatal: true });
      continue;
    }
    if (!inp) {
      issues.push({ blockId: to.id, message: `Input "${edge.toPort}" is not available on that block.`, fatal: true });
      continue;
    }
    if (out.type !== inp.type) {
      issues.push({
        blockId: to.id,
        message: `Cannot connect ${out.type} into ${inp.type}.`,
        fatal: true,
      });
    }
  }

  /* A read asking for a board that cannot exist. Clamping this at run time was invisible:
     "-1" became 0, the block still produced a value, and a program comparing two ticks quietly
     compared one tick with itself. */
  for (const block of program.blocks) {
    if (block.kind !== "read") continue;
    const raw = block.config?.nthTick;
    if (raw === undefined || raw === null || raw === "") continue;
    const value = Number(raw);
    if (!Number.isInteger(value) || value < 0) {
      issues.push({
        blockId: block.id,
        message:
          `Ticks ago must be a whole number of ticks, 0 or more: 0 is now and 1 is the state ` +
          `before the last move. "${String(raw)}" is not.`,
        fatal: true,
      });
    }
  }

  /* More wires into a port than it can take. One input means one value, so a second wire is
     silently ignored by the evaluator - better to say so than to let it look connected. */
  for (const block of program.blocks) {
    const spec = BLOCK_BY_KIND.get(block.kind);
    if (!spec) continue;
    for (const port of inputsOf(block, program.edges)) {
      const limit = port.maxConnections ?? 1;
      const arriving = program.edges.filter(
        (edge) => edge.to === block.id && edge.toPort === port.name,
      );
      if (arriving.length > limit) {
        issues.push({
          blockId: block.id,
          message: `${spec.label}: ${port.label ?? port.name} takes ${limit === 1 ? "one connection" : `${limit} connections`}, but ${arriving.length} are wired to it.`,
          fatal: true,
          port: port.name,
          side: "in",
        });
      }
    }
  }

  for (const block of program.blocks) {
    const spec = BLOCK_BY_KIND.get(block.kind);
    if (!spec) {
      issues.push({ blockId: block.id, message: `Unknown block type "${block.kind}".`, fatal: true });
      continue;
    }
    for (const port of inputsOf(block, program.edges)) {
      if (port.optional) continue;
      const connected = program.edges.some(
        (edge) => edge.to === block.id && edge.toPort === port.name,
      );
      // A variadic block always shows one spare port so there is somewhere to connect.
      // That spare is not an error, only the ports actually wired into it matter.
      if (!connected && spec.variadic && port.name.startsWith("in")) continue;
      if (!connected) {
        issues.push({
          blockId: block.id,
          message: `${spec.label}: ${port.label ?? port.name} is not connected.`,
          fatal: true,
          port: port.name,
          side: "in",
        });
      }
    }
    if (block.kind === "read" && !(block.fields ?? []).length) {
      issues.push({
        blockId: block.id,
        message: "Read: tick at least one field to give it an output.",
        fatal: true,
        side: "block",
      });
    }
  }

  return issues;
}

/* ---------------- presets ---------------- */

/** A general-purpose program: eat, survive, and do not trap yourself. */
export function defaultProgram(): RewardProgram {
  return {
    version: 1,
    name: "Default",
    visibility: "public",
    description:
      "Pays for eating, charges a small amount per tick so circling costs something, punishes death, " +
      "and pays a little for keeping reachable space and an open tail path.",
    blocks: [
      // Ate this tick -> +1
      { id: "ate", kind: "read", config: { subject: "game" }, fields: ["ate"], x: 40, y: 70 },
      { id: "ateVal", kind: "constant", config: { value: 1.0 }, x: 40, y: 170 },
      { id: "atePay", kind: "if", config: {}, x: 300, y: 110 },
      { id: "ateElse", kind: "constant", config: { value: 0.0 }, x: 40, y: 260 },

      // Died this tick -> -1
      { id: "died", kind: "read", config: { subject: "game" }, fields: ["died"], x: 40, y: 350 },
      { id: "deathVal", kind: "constant", config: { value: -1.0 }, x: 40, y: 450 },
      { id: "deathPay", kind: "if", config: {}, x: 300, y: 390 },
      { id: "deathElse", kind: "constant", config: { value: 0.0 }, x: 40, y: 540 },

      // Clamped to keep the term from dominating the sum.
      { id: "ateTerm", kind: "clamp", config: { min: -1, max: 1 }, x: 560, y: 110 },
      { id: "deathTerm", kind: "clamp", config: { min: -1, max: 1 }, x: 560, y: 390 },

      // Keeping the board open is worth a little.
      { id: "space", kind: "read", config: { subject: "game" }, fields: ["reachableRatio"], x: 40, y: 630 },
      { id: "spaceWeight", kind: "constant", config: { value: 0.01 }, x: 40, y: 730 },
      { id: "spacePay", kind: "multiply", config: {}, x: 300, y: 660 },

      // Losing the tail path means the snake has started sealing itself in.
      { id: "tail", kind: "read", config: { subject: "game" }, fields: ["tailReachable"], x: 40, y: 810 },
      { id: "tailNot", kind: "not", config: {}, x: 300, y: 820 },
      { id: "tailVal", kind: "constant", config: { value: -0.2 }, x: 300, y: 920 },
      { id: "tailElse", kind: "constant", config: { value: 0.0 }, x: 300, y: 1010 },
      { id: "tailPay", kind: "if", config: {}, x: 560, y: 860 },

      // Per-tick cost so coasting is never free.
      { id: "tick", kind: "constant", config: { value: -0.05 }, x: 300, y: 1120 },

      /* ---- when the episode ends ----
         Nothing in the trainer stops a run. This is the only cap, and it is built here:
         ticks since food is the current tick minus the tick it last ate on, compared with how
         many cells it can still reach. A flat number would work too; this one shrinks as the
         board fills, so a trapped snake ends sooner than an open one. */
      { id: "capNow", kind: "read", config: { subject: "game" }, fields: ["tick"], x: 40, y: 1200 },
      { id: "capAte", kind: "read", config: { subject: "game" }, fields: ["lastAteTick"], x: 40, y: 1300 },
      { id: "capWait", kind: "subtract", config: {}, x: 300, y: 1240 },
      { id: "capRoom", kind: "read", config: { subject: "game" }, fields: ["reachable"], x: 40, y: 1400 },
      { id: "capOver", kind: "compare", config: { op: "gt" }, x: 560, y: 1300 },
      { id: "capKill", kind: "kill", config: { reason: "stalled: no food within the space left" }, x: 820, y: 1300 },

      // Sum everything, then keep the total inside the usual range.
      { id: "sum", kind: "add", config: {}, x: 820, y: 560 },
      { id: "final", kind: "clamp", config: { min: -1, max: 1 }, x: 1040, y: 560 },
      { id: "out", kind: "reward", config: {}, x: 1260, y: 560 },
    ],
    edges: [
      { from: "ate", fromPort: "ate", to: "atePay", toPort: "condition" },
      { from: "ateVal", fromPort: "value", to: "atePay", toPort: "then" },
      { from: "ateElse", fromPort: "value", to: "atePay", toPort: "else" },
      { from: "atePay", fromPort: "value", to: "ateTerm", toPort: "a" },

      { from: "died", fromPort: "died", to: "deathPay", toPort: "condition" },
      { from: "deathVal", fromPort: "value", to: "deathPay", toPort: "then" },
      { from: "deathElse", fromPort: "value", to: "deathPay", toPort: "else" },
      { from: "deathPay", fromPort: "value", to: "deathTerm", toPort: "a" },

      { from: "space", fromPort: "reachableRatio", to: "spacePay", toPort: "in0" },
      { from: "spaceWeight", fromPort: "value", to: "spacePay", toPort: "in1" },

      { from: "tail", fromPort: "tailReachable", to: "tailNot", toPort: "a" },
      { from: "tailNot", fromPort: "value", to: "tailPay", toPort: "condition" },
      { from: "tailVal", fromPort: "value", to: "tailPay", toPort: "then" },
      { from: "tailElse", fromPort: "value", to: "tailPay", toPort: "else" },

      { from: "ateTerm", fromPort: "value", to: "sum", toPort: "in0" },
      { from: "deathTerm", fromPort: "value", to: "sum", toPort: "in1" },
      { from: "spacePay", fromPort: "value", to: "sum", toPort: "in2" },
      { from: "tailPay", fromPort: "value", to: "sum", toPort: "in3" },
      { from: "tick", fromPort: "value", to: "sum", toPort: "in4" },

      { from: "sum", fromPort: "value", to: "final", toPort: "a" },
      { from: "final", fromPort: "value", to: "out", toPort: "value" },

      { from: "capNow", fromPort: "tick", to: "capWait", toPort: "a" },
      { from: "capAte", fromPort: "lastAteTick", to: "capWait", toPort: "b" },
      { from: "capWait", fromPort: "value", to: "capOver", toPort: "a" },
      { from: "capRoom", fromPort: "reachable", to: "capOver", toPort: "b" },
      { from: "capOver", fromPort: "value", to: "capKill", toPort: "condition" },
    ],
  };
}

/**
 * Early game: follow the optimal path to the food, and pay for the detour when it does not.
 *
 * The previous version measured Manhattan distance from the neck to the food, which is a
 * straight-line guess: it cannot tell a corridor from a wall, so it happily rewards walking
 * into a body that happens to shorten the straight-line distance. This version asks the
 * board instead. Two `path` blocks run a breadth-first search around the snake's own body,
 * one from the head and one from the neck, so the difference is the number of steps this
 * move actually gained along a legal route.
 *
 * A move straight along the optimal path gains a full step. A right-angle turn usually gains
 * nothing or loses one, because the detour costs what the turn bought. Going the wrong way
 * loses two. That is the shape of the penalty, and it comes out of the distance, not from a
 * rule about which direction was chosen.
 *
 * The penalties are deliberately larger than the space bonus, and the enclosure penalty is
 * larger again: cutting the board in two is a worse mistake than taking a scenic route.
 */
export function earlyGameProgram(): RewardProgram {
  return {
    version: 1,
    name: "Early game",
    visibility: "public",
    description:
      "The default reward terms plus a path-following signal: each move is scored by how " +
      "many steps of the shortest legal route to the food it gained or lost. Turns and " +
      "wrong-way moves are punished by the detour they cost, cut-off space is punished more, " +
      "and eating still pays the most.",
    blocks: [
      /* ---- guidance: how many steps of the optimal route this move gained ---- */
      { id: "me", kind: "read", config: { subject: "mine" }, fields: ["head", "neck"], x: 40, y: 60 },
      { id: "food", kind: "read", config: { subject: "board" }, fields: ["food"], x: 40, y: 260 },

      // Shortest legal route from where the head is now, and from where it was.
      { id: "pathNow", kind: "path", config: {}, x: 320, y: 40 },
      { id: "pathBefore", kind: "path", config: {}, x: 320, y: 220 },
      // before - now: positive when this move shortened the real route.
      { id: "gained", kind: "subtract", config: {}, x: 580, y: 130 },

      /* A move that follows the route gains about one step. Anything less is a detour, and
         the size of the loss is the size of the punishment, so a right angle costs less than
         doubling back. Scaled by 0.5 so a single bad turn cannot outbid eating. */
      { id: "guideWeight", kind: "constant", config: { value: 0.5 }, x: 580, y: 300 },
      { id: "guide", kind: "multiply", config: {}, x: 820, y: 180 },

      /* ---- enclosure: cutting the board in two costs more than any detour ----
         Count the separate open regions. One is normal. More than one means the snake has
         sealed some space away, which is a worse mistake than a scenic route, so the penalty
         here is larger than the whole guidance term can be. */
      { id: "areas", kind: "read", config: { subject: "board" }, fields: ["areas"], x: 40, y: 380 },
      { id: "areaCount", kind: "countAreas", config: {}, x: 320, y: 380 },
      { id: "cut", kind: "subtract", config: {}, x: 580, y: 400 },
      { id: "one", kind: "constant", config: { value: 1 }, x: 580, y: 520 },
      { id: "cutWeight", kind: "constant", config: { value: -1.5 }, x: 580, y: 620 },
      { id: "cutPay", kind: "multiply", config: {}, x: 820, y: 460 },

      /* ---- the default terms ---- */
      { id: "ate", kind: "read", config: { subject: "game" }, fields: ["ate"], x: 40, y: 700 },
      { id: "ateVal", kind: "constant", config: { value: 1.0 }, x: 320, y: 700 },
      { id: "ateElse", kind: "constant", config: { value: 0.0 }, x: 320, y: 800 },
      { id: "atePay", kind: "if", config: {}, x: 580, y: 720 },

      { id: "died", kind: "read", config: { subject: "game" }, fields: ["died"], x: 40, y: 900 },
      { id: "deathVal", kind: "constant", config: { value: -1.0 }, x: 320, y: 900 },
      { id: "deathElse", kind: "constant", config: { value: 0.0 }, x: 320, y: 1000 },
      { id: "deathPay", kind: "if", config: {}, x: 580, y: 920 },

      { id: "space", kind: "read", config: { subject: "game" }, fields: ["reachableRatio"], x: 40, y: 1100 },
      { id: "spaceWeight", kind: "constant", config: { value: 0.01 }, x: 320, y: 1100 },
      { id: "spacePay", kind: "multiply", config: {}, x: 580, y: 1120 },

      { id: "tail", kind: "read", config: { subject: "game" }, fields: ["tailReachable"], x: 40, y: 1260 },
      { id: "tailNot", kind: "not", config: {}, x: 320, y: 1260 },
      { id: "tailVal", kind: "constant", config: { value: -0.2 }, x: 320, y: 1340 },
      { id: "tailElse", kind: "constant", config: { value: 0.0 }, x: 320, y: 1420 },
      { id: "tailPay", kind: "if", config: {}, x: 580, y: 1300 },

      { id: "tick", kind: "constant", config: { value: -0.05 }, x: 580, y: 1460 },

      /* ---- when the episode ends ---- */
      { id: "capNow", kind: "read", config: { subject: "game" }, fields: ["tick"], x: 40, y: 1520 },
      { id: "capAte", kind: "read", config: { subject: "game" }, fields: ["lastAteTick"], x: 40, y: 1620 },
      { id: "capWait", kind: "subtract", config: {}, x: 300, y: 1560 },
      { id: "capRoom", kind: "read", config: { subject: "game" }, fields: ["reachable"], x: 40, y: 1720 },
      { id: "capOver", kind: "compare", config: { op: "gt" }, x: 560, y: 1620 },
      { id: "capKill", kind: "kill", config: { reason: "stalled: no food within the space left" }, x: 820, y: 1620 },

      /* ---- sum ---- */
      { id: "sum", kind: "add", config: {}, x: 1060, y: 700 },
      { id: "final", kind: "clamp", config: { min: -3, max: 3 }, x: 1280, y: 700 },
      { id: "out", kind: "reward", config: {}, x: 1500, y: 700 },
    ],
    edges: [
      // Guidance: path distance from the head, and from the neck.
      { from: "me", fromPort: "head", to: "pathNow", toPort: "from" },
      { from: "food", fromPort: "food", to: "pathNow", toPort: "to" },
      { from: "me", fromPort: "neck", to: "pathBefore", toPort: "from" },
      { from: "food", fromPort: "food", to: "pathBefore", toPort: "to" },
      { from: "pathBefore", fromPort: "distance", to: "gained", toPort: "a" },
      { from: "pathNow", fromPort: "distance", to: "gained", toPort: "b" },
      { from: "gained", fromPort: "value", to: "guide", toPort: "in0" },
      { from: "guideWeight", fromPort: "value", to: "guide", toPort: "in1" },

      // Enclosure: (regions - 1) * -1.5, so one region costs nothing.
      { from: "areas", fromPort: "areas", to: "areaCount", toPort: "areas" },
      { from: "areaCount", fromPort: "count", to: "cut", toPort: "a" },
      { from: "one", fromPort: "value", to: "cut", toPort: "b" },
      { from: "cut", fromPort: "value", to: "cutPay", toPort: "in0" },
      { from: "cutWeight", fromPort: "value", to: "cutPay", toPort: "in1" },

      // Default terms.
      { from: "ate", fromPort: "ate", to: "atePay", toPort: "condition" },
      { from: "ateVal", fromPort: "value", to: "atePay", toPort: "then" },
      { from: "ateElse", fromPort: "value", to: "atePay", toPort: "else" },

      { from: "died", fromPort: "died", to: "deathPay", toPort: "condition" },
      { from: "deathVal", fromPort: "value", to: "deathPay", toPort: "then" },
      { from: "deathElse", fromPort: "value", to: "deathPay", toPort: "else" },

      { from: "space", fromPort: "reachableRatio", to: "spacePay", toPort: "in0" },
      { from: "spaceWeight", fromPort: "value", to: "spacePay", toPort: "in1" },

      { from: "tail", fromPort: "tailReachable", to: "tailNot", toPort: "a" },
      { from: "tailNot", fromPort: "value", to: "tailPay", toPort: "condition" },
      { from: "tailVal", fromPort: "value", to: "tailPay", toPort: "then" },
      { from: "tailElse", fromPort: "value", to: "tailPay", toPort: "else" },

      { from: "guide", fromPort: "value", to: "sum", toPort: "in0" },
      { from: "cutPay", fromPort: "value", to: "sum", toPort: "in1" },
      { from: "atePay", fromPort: "value", to: "sum", toPort: "in2" },
      { from: "deathPay", fromPort: "value", to: "sum", toPort: "in3" },
      { from: "spacePay", fromPort: "value", to: "sum", toPort: "in4" },
      { from: "tailPay", fromPort: "value", to: "sum", toPort: "in5" },
      { from: "tick", fromPort: "value", to: "sum", toPort: "in6" },

      { from: "sum", fromPort: "value", to: "final", toPort: "a" },
      { from: "final", fromPort: "value", to: "out", toPort: "value" },

      { from: "capNow", fromPort: "tick", to: "capWait", toPort: "a" },
      { from: "capAte", fromPort: "lastAteTick", to: "capWait", toPort: "b" },
      { from: "capWait", fromPort: "value", to: "capOver", toPort: "a" },
      { from: "capRoom", fromPort: "reachable", to: "capOver", toPort: "b" },
      { from: "capOver", fromPort: "value", to: "capKill", toPort: "condition" },
    ],
  };
}

export const PRESETS: Record<string, { label: string; build: () => RewardProgram }> = {
  default: { label: "Default", build: defaultProgram },
  early: { label: "Early game", build: earlyGameProgram },
};

/** The range a reward is expected to sit in. Shown to the user, not enforced. */
export const EXPECTED_REWARD_RANGE = { low: -1, high: 1 };
