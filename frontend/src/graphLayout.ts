/* Layered graph layout.

   Nodes are placed by connectivity, not by their order in the array: every node sits one
   column to the right of its deepest parent, inputs are forced to the left edge, and the
   output is forced to the right edge. Within a column, nodes are ordered by the average
   vertical position of their parents (a barycentre pass), then spread evenly, which keeps
   connected nodes near each other and avoids long crossing edges. */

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

/** Column index per node: the longest path from any input. */
export function layerNodes(
  nodes: LayoutNode[],
  edges: LayoutEdge[],
): Map<string, number> {
  const parents = new Map<string, string[]>();
  for (const node of nodes) parents.set(node.id, []);
  for (const edge of edges) {
    if (parents.has(edge.to) && parents.has(edge.from)) {
      parents.get(edge.to)!.push(edge.from);
    }
  }

  const depth = new Map<string, number>();
  const visiting = new Set<string>();

  function resolve(id: string): number {
    const known = depth.get(id);
    if (known !== undefined) return known;
    // A cycle is rejected by the server; treat it as depth 0 here so layout still works.
    if (visiting.has(id)) return 0;
    visiting.add(id);

    const incoming = parents.get(id) ?? [];
    let value = 0;
    for (const parent of incoming) value = Math.max(value, resolve(parent) + 1);

    visiting.delete(id);
    depth.set(id, value);
    return value;
  }

  for (const node of nodes) resolve(node.id);
  return depth;
}

export function layoutGraph(
  nodes: LayoutNode[],
  edges: LayoutEdge[],
): Map<string, Point> {
  const depth = layerNodes(nodes, edges);
  const positions = new Map<string, Point>();
  if (nodes.length === 0) return positions;

  // Group into columns.
  const columns = new Map<number, string[]>();
  for (const node of nodes) {
    const column = depth.get(node.id) ?? 0;
    const bucket = columns.get(column);
    if (bucket) bucket.push(node.id);
    else columns.set(column, [node.id]);
  }

  // Inputs must be leftmost and the output rightmost, whatever the depths said.
  const inputs = nodes.filter((node) => node.kind === "input").map((node) => node.id);
  const outputs = nodes.filter((node) => node.kind === "output").map((node) => node.id);
  const maxDepth = Math.max(...columns.keys());

  for (const [column, ids] of columns) {
    columns.set(
      column,
      ids.filter((id) => !inputs.includes(id) && !outputs.includes(id)),
    );
  }
  if (inputs.length) columns.set(0, [...(columns.get(0) ?? []).concat(inputs)]);
  if (outputs.length) columns.set(maxDepth + 1, outputs);

  const orderedColumns = [...columns.keys()].sort((a, b) => a - b);

  // Barycentre ordering: place each column by the mean row of its parents.
  const row = new Map<string, number>();
  for (const column of orderedColumns) {
    const ids = columns.get(column) ?? [];
    if (!ids.length) continue;
    const scored = ids.map((id) => {
      const parentRows = edges
        .filter((edge) => edge.to === id && row.has(edge.from))
        .map((edge) => row.get(edge.from)!);
      const score = parentRows.length
        ? parentRows.reduce((sum, value) => sum + value, 0) / parentRows.length
        : 0;
      return { id, score };
    });
    scored.sort((a, b) => a.score - b.score || a.id.localeCompare(b.id));
    scored.forEach((item, index) => row.set(item.id, index));
  }

  // Centre every column vertically around a shared midpoint.
  const tallest = Math.max(...orderedColumns.map((c) => (columns.get(c) ?? []).length));
  const centre = MARGIN_Y + ((tallest - 1) * ROW_HEIGHT) / 2;

  orderedColumns.forEach((column, index) => {
    const ids = columns.get(column) ?? [];
    ids.forEach((id) => {
      const offset = row.get(id) ?? 0;
      const spread = offset - (ids.length - 1) / 2;
      positions.set(id, {
        x: MARGIN_X + index * COLUMN_WIDTH,
        y: centre + spread * ROW_HEIGHT,
      });
    });
  });

  return positions;
}
