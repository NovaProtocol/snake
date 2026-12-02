/* Plain-language descriptions for the inspector.

   The audience is someone who has never built a network, so each entry says what the node
   wants, what it produces, and what the numbers mean — no jargon without a translation. */

export interface NodeHelp {
  title: string;
  wants: string;
  produces: string;
  notes?: string[];
}

const BOARD_3D =
  "a 2-D grid of numbers (1 layer of height × width). Each cell is 0 for empty, a positive number for a snake segment (head is the biggest), or 1.5 for a padded wall.";

export const INPUT_HELP: Record<string, NodeHelp> = {
  "board.self": {
    title: "Your snake",
    wants: "nothing — this is an input",
    produces: `1 layer of ${"{h}"} × ${"{w}"} numbers: ${BOARD_3D}`,
    notes: [
      "Head cell holds the largest value, tail the smallest, so the network can tell direction from the numbers.",
      "Values are divided by your length, so they always sit between 0 and 1.",
    ],
  },
  "board.enemy": {
    title: "Opponent",
    wants: "nothing — this is an input",
    produces: `1 layer of ${"{h}"} × ${"{w}"} numbers, same numbering as yours. All zeros in solo mode.`,
    notes: ["Useful for versus: it shows where the other snake is and which way its body trails."],
  },
  "board.food": {
    title: "Food",
    wants: "nothing — this is an input",
    produces: `1 layer of ${"{h}"} × ${"{w}"} numbers: 1 where the food is, 0 everywhere else.`,
    notes: ["Exactly one cell is 1 — or none, after the board is full."],
  },
  extras: {
    title: "Extras",
    wants: "nothing — this is an input",
    produces: "a flat list of numbers, one per ticked field, in the order shown in the inspector.",
    notes: [
      "Tick the fields you want. The order is the catalogue's, not the order you clicked, so the same set always builds the same input.",
      "Danger fields say which moves would end the episode this tick. A reverse always reads fatal; your own tail never does, because it moves away.",
      "Navigation fields say where the food, your tail and the enemy are, from −1 to 1.",
      "Status fields are summaries: length, facing, ticks, score.",
      "This is a summary, not a grid — it cannot show where anything is on the board.",
    ],
  },
};

export const KIND_HELP: Record<string, NodeHelp> = {
  input: {
    title: "Input",
    wants: "nothing",
    produces: "a board layer or the extras list, as described by its name.",
  },
  linear: {
    title: "Dense",
    wants: "a flat list of numbers (1-D). A grid must be flattened first.",
    produces: "a new flat list with the number of units you choose.",
    notes: ["Each unit is a weighted sum of every input, so it sees the whole list at once."],
  },
  conv2d: {
    title: "Conv2D",
    wants: "a grid: channels × height × width (3-D).",
    produces: "a grid with as many channels as you ask for, one per filter.",
    notes: [
      "Each filter slides across the grid looking for a small pattern (3×3 by default).",
      "This is the layer that can see shapes — walls, corners, gaps.",
      "Use Concatenate on axis 0 to stack the board layers into one 3-channel grid first.",
    ],
  },
  relu: {
    title: "ReLU",
    wants: "anything — grid or list.",
    produces: "the same shape, with negatives turned into zero.",
    notes: ["Cheap and effective; it lets the network learn bends instead of straight lines."],
  },
  leaky_relu: {
    title: "LeakyReLU",
    wants: "anything — grid or list.",
    produces: "the same shape, with negatives shrunk instead of zeroed.",
    notes: ["Like ReLU but keeps a little of every negative, which helps when learning stalls."],
  },
  gelu: {
    title: "GELU",
    wants: "anything — grid or list.",
    produces: "the same shape, smoothed at zero.",
    notes: ["Softer than ReLU. Common in modern networks, slightly slower."],
  },
  tanh: {
    title: "Tanh",
    wants: "anything — grid or list.",
    produces: "the same shape, squashed into −1 to 1.",
    notes: ["Useful when a value should stay bounded."],
  },
  sigmoid: {
    title: "Sigmoid",
    wants: "anything — grid or list.",
    produces: "the same shape, squashed into 0 to 1.",
    notes: ["Turns numbers into something readable as a probability."],
  },
  concat: {
    title: "Concatenate",
    wants: "two or more inputs of the same rank (all grids, or all lists).",
    produces: "one tensor with those inputs joined along the chosen axis.",
    notes: [
      "axis 0 (default for board layers) stacks grids as extra channels — correct for Conv2D.",
      "axis −1 joins lists end to end — correct for Dense.",
      "axis 1 or 2 on grids lays them side by side or top to bottom, which glues boards together at the seam. It builds, but usually not what you mean.",
    ],
  },
  flatten: {
    title: "Flatten",
    wants: "a grid (3-D), or anything else.",
    produces: "one flat list holding every value.",
    notes: ["The bridge from Conv2D to Dense. Board size is baked in, so changing the board means recompiling."],
  },
  global_avg_pool: {
    title: "Global Avg Pool",
    wants: "a grid (3-D).",
    produces: "one number per channel, averaged over the whole grid.",
    notes: [
      "Throwaway the position, keep 'how much of this pattern was found'.",
      "Unlike Flatten, its size does not depend on the board — handy for mixed board sizes.",
    ],
  },
  max_pool2d: {
    title: "MaxPool2D",
    wants: "a grid (3-D).",
    produces: "a smaller grid, keeping the strongest value in each window.",
    notes: ["Halves the size by default, which saves work and keeps the strongest signals."],
  },
  output: {
    title: "Direction scores",
    wants: "one flat list of exactly 4 numbers.",
    produces: "[up, down, left, right] — the highest score wins.",
    notes: [
      "Connect your last Dense here with 4 units.",
      "Illegal moves are ignored before the pick, so the network never has to learn 'do not reverse'.",
    ],
  },
};

export function helpFor(kind: string, input?: string): NodeHelp | null {
  if (kind === "input") {
    const key = input ?? "";
    return key in INPUT_HELP ? INPUT_HELP[key] : null;
  }
  return KIND_HELP[kind] ?? null;
}

export function fillBoard(text: string, width: number, height: number): string {
  return text.replaceAll("{h}", String(height)).replaceAll("{w}", String(width));
}
