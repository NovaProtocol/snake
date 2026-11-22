/* Layered graph layout, built backwards from the output.

   The output is found first and the graph is laid out as layers of ancestors, so every
   edge points left to right and a node always sits strictly left of everything it feeds.
   Within each layer, nodes are ordered by the mean row of their children (measured from
   the output side, since that is the direction the layout grows), then the whole diagram
   is re-ordered a few times and the arrangement with the fewest edge crossings is kept.

   `countCrossings` is exported so the result can be asserted rather than eyeballed. */

export interface LayoutNode {
  id: string;
  kind: string;
}

export interface LayoutEdge {
  from: string;
  to: string;
}

export interface Point {
  x: number;
  y: number;
}

const COLUMN_WIDTH = 240;
const ROW_HEIGHT = 92;
const MARGIN_X = 40;
const MARGIN_Y = 40;
const SWEEPS = 6;

/** Longest distance from each node to the output, following edges forward. */
export function distanceToOutput(
  nodes: LayoutNode[],
  edges: LayoutEdge[],
): Map<string, number> {
  const children = new Map<string, string[]>();
  for (const node of nodes) children.set(node.id, []);
  for (const edge of edges) {
    if (children.has(edge.from) && children.has(edge.to)) {
      children.get(edge.from)!.push(edge.to);
    }
  }

  const sinks = nodes.filter((node) => node.kind === "output").map((node) => node.id);
  // With no explicit output node, fall back to anything with no children.
  const roots = sinks.length
    ? sinks
    : nodes.filter((node) => (children.get(node.id) ?? []).length === 0).map((n) => n.id);

  const dist = new Map<string, number>(roots.map((id) => [id, 0]));

  // Longest path to a sink, computed by relaxation in reverse topological order.
  const order = topological(nodes, edges);
  for (let index = order.length - 1; index >= 0; index -= 1) {
    const id = order[index];
    const kids = children.get(id) ?? [];
    if (kids.length === 0) {
      if (!dist.has(id)) dist.set(id, 0);
      continue;
    }
    let best = 0;
    for (const child of kids) {
      const value = dist.get(child);
      if (value !== undefined) best = Math.max(best, value + 1);
    }
    dist.set(id, best);
  }
  return dist;
}

function topological(nodes: LayoutNode[], edges: LayoutEdge[]): string[] {
  const indegree = new Map<string, number>(nodes.map((node) => [node.id, 0]));
  const children = new Map<string, string[]>(nodes.map((node) => [node.id, []]));
  for (const edge of edges) {
    if (!indegree.has(edge.from) || !indegree.has(edge.to)) continue;
    children.get(edge.from)!.push(edge.to);
    indegree.set(edge.to, (indegree.get(edge.to) ?? 0) + 1);
  }
  const ready = nodes.filter((node) => indegree.get(node.id) === 0).map((n) => n.id);
  const order: string[] = [];
  while (ready.length) {
    const id = ready.shift()!;
    order.push(id);
    for (const child of children.get(id) ?? []) {
      const next = (indegree.get(child) ?? 0) - 1;
      indegree.set(child, next);
      if (next === 0) ready.push(child);
    }
  }
  // A cycle would leave nodes out; append them so layout still produces something.
  for (const node of nodes) if (!order.includes(node.id)) order.push(node.id);
  return order;
}

/** Layer per node: output rightmost, every parent strictly left of its children. */
export function layerNodes(
  nodes: LayoutNode[],
  edges: LayoutEdge[],
): Map<string, number> {
  const dist = distanceToOutput(nodes, edges);
  const maxDist = Math.max(0, ...[...dist.values()]);

  // Every edge must point rightwards, so a parent is always at least one layer left of
  // its deepest child. `relax` enforces that after pinning inputs to column zero.
  const layer = new Map<string, number>();
  for (const node of nodes) {
    const d = dist.get(node.id) ?? 0;
    layer.set(node.id, maxDist - d);
  }

  const inputs = nodes.filter((node) => node.kind === "input").map((node) => node.id);
  for (const id of inputs) layer.set(id, 0);

  const children = new Map<string, string[]>(nodes.map((node) => [node.id, []]));
  for (const edge of edges) {
    if (children.has(edge.from) && children.has(edge.to)) {
      children.get(edge.from)!.push(edge.to);
    }
  }

  // Push any child that ended up level with its parent one column right, repeatedly.
  for (let pass = 0; pass < nodes.length; pass += 1) {
    let moved = false;
    for (const edge of edges) {
      const from = layer.get(edge.from);
      const to = layer.get(edge.to);
      if (from === undefined || to === undefined) continue;
      if (to <= from) {
        layer.set(edge.to, from + 1);
        moved = true;
      }
    }
    if (!moved) break;
  }

  const outputs = nodes.filter((node) => node.kind === "output").map((node) => node.id);
  if (outputs.length) {
    const deepest = Math.max(...outputs.map((id) => layer.get(id) ?? 0));
    for (const id of outputs) layer.set(id, deepest);
  }

  return layer;
}

/** Number of edge pairs that cross between consecutive layers. */
export function countCrossings(
  edges: LayoutEdge[],
  layer: Map<string, number>,
  row: Map<string, number>,
): number {
  let crossings = 0;
  const byPair = new Map<string, Array<{ a: number; b: number }>>();

  for (const edge of edges) {
    const fromLayer = layer.get(edge.from);
    const toLayer = layer.get(edge.to);
    const fromRow = row.get(edge.from);
    const toRow = row.get(edge.to);
    if (fromLayer === undefined || toLayer === undefined) continue;
    if (fromRow === undefined || toRow === undefined) continue;
    const key = `${fromLayer}>${toLayer}`;
    const bucket = byPair.get(key);
    const segment = { a: fromRow, b: toRow };
    if (bucket) bucket.push(segment);
    else byPair.set(key, [segment]);
  }

  for (const segments of byPair.values()) {
    for (let i = 0; i < segments.length; i += 1) {
      for (let j = i + 1; j < segments.length; j += 1) {
        const left = segments[i];
        const right = segments[j];
        if ((left.a - right.a) * (left.b - right.b) < 0) crossings += 1;
      }
    }
  }
  return crossings;
}

export function layoutGraph(
  nodes: LayoutNode[],
  edges: LayoutEdge[],
): Map<string, Point> {
  const positions = new Map<string, Point>();
  if (nodes.length === 0) return positions;

  const layer = layerNodes(nodes, edges);
  const layers = [...new Set(layer.values())].sort((a, b) => a - b);

  const columns = new Map<number, string[]>();
  for (const index of layers) columns.set(index, []);
  for (const node of nodes) columns.get(layer.get(node.id) ?? 0)!.push(node.id);

  // Seed order: inputs in declaration order, everything else alphabetical for stability.
  for (const [index, ids] of columns) {
    ids.sort((a, b) => {
      const aInput = nodes.find((n) => n.id === a)?.kind === "input";
      const bInput = nodes.find((n) => n.id === b)?.kind === "input";
      if (aInput !== bInput) return aInput ? -1 : 1;
      return a.localeCompare(b);
    });
    columns.set(index, ids);
  }

  const parents = new Map<string, string[]>(nodes.map((n) => [n.id, []]));
  const children = new Map<string, string[]>(nodes.map((n) => [n.id, []]));
  for (const edge of edges) {
    if (!parents.has(edge.to) || !parents.has(edge.from)) continue;
    parents.get(edge.to)!.push(edge.from);
    children.get(edge.from)!.push(edge.to);
  }

  function rowsOf(order: Map<number, string[]>): Map<string, number> {
    const row = new Map<string, number>();
    for (const ids of order.values()) ids.forEach((id, index) => row.set(id, index));
    return row;
  }

  function barycentre(
    order: Map<number, string[]>,
    neighbours: Map<string, string[]>,
    sweep: number[],
  ): void {
    const row = rowsOf(order);
    for (const index of sweep) {
      const ids = order.get(index) ?? [];
      if (!ids.length) continue;
      const scored = ids.map((id) => {
        const rows = (neighbours.get(id) ?? [])
          .map((other) => row.get(other))
          .filter((value): value is number => value !== undefined);
        const score = rows.length ? rows.reduce((s, v) => s + v, 0) / rows.length : row.get(id) ?? 0;
        return { id, score };
      });
      scored.sort((a, b) => a.score - b.score || a.id.localeCompare(b.id));
      order.set(index, scored.map((item) => item.id));
      scored.forEach((item, i) => row.set(item.id, i));
    }
  }

  // Alternating sweeps: right to left pulls nodes toward their children (the direction
  // the graph was built), left to right pulls them toward their parents. Keep the best.
  let best: Map<number, string[]> | null = null;
  let bestCrossings = Number.POSITIVE_INFINITY;

  const evaluate = (order: Map<number, string[]>) => {
    const crossings = countCrossings(edges, layer, rowsOf(order));
    if (crossings < bestCrossings) {
      bestCrossings = crossings;
      best = new Map([...order].map(([index, ids]) => [index, [...ids]]));
    }
  };

  // Score the seed order first, then each sweep's result. Scoring before reordering
  // would only ever test the original arrangement, which is why it changed nothing.
  evaluate(columns);

  for (let pass = 0; pass < SWEEPS; pass += 1) {
    const order = new Map([...columns].map(([index, ids]) => [index, [...ids]]));
    if (pass % 2 === 0) {
      barycentre(order, children, [...layers].reverse());
    } else {
      barycentre(order, parents, [...layers]);
    }
    evaluate(order);
  }

  const chosen = best ?? columns;
  const finalRow = rowsOf(chosen);
  const finalCrossings = countCrossings(edges, layer, finalRow);
  if (finalCrossings < bestCrossings) bestCrossings = finalCrossings;

  const tallest = Math.max(...[...chosen.values()].map((ids) => ids.length), 1);
  const centre = MARGIN_Y + ((tallest - 1) * ROW_HEIGHT) / 2;

  layers.forEach((index, columnIndex) => {
    const ids = chosen.get(index) ?? [];
    ids.forEach((id) => {
      const offset = finalRow.get(id) ?? 0;
      const spread = offset - (ids.length - 1) / 2;
      positions.set(id, {
        x: MARGIN_X + columnIndex * COLUMN_WIDTH,
        y: centre + spread * ROW_HEIGHT,
      });
    });
  });

  return positions;
}
