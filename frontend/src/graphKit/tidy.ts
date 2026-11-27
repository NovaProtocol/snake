/* Re-format, applied to the part of the graph that is actually wired up.

   Laying out every node including orphans is wrong for two reasons. An orphan has no place
   in the flow - it is not between an input and the output - so any position it is given is
   arbitrary and moving it just loses the place the user put it. And on a large graph the
   orphans are often the majority, which makes the tidy-up look like it scrambled everything.

   So: a node that reaches the output is laid out; a node that does not is left exactly where
   it is. That matches what the graph means - only the connected part is the model. */

import type { Edge, Node } from "@xyflow/react";
import { layoutGraph } from "../graphLayout";

/** Ids of the nodes that reach the output, walking backwards from it. */
export function connectedToOutput(nodes: Node[], edges: Edge[]): Set<string> {
  const output = nodes.find((node) => (node.data as { kind?: string })?.kind === "output");
  if (!output) return new Set();

  const parents = new Map<string, string[]>();
  for (const edge of edges) {
    parents.set(edge.target, [...(parents.get(edge.target) ?? []), edge.source]);
  }
  const live = new Set<string>([output.id]);
  const stack = [output.id];
  while (stack.length) {
    const id = stack.pop()!;
    for (const from of parents.get(id) ?? []) {
      if (live.has(from)) continue;
      live.add(from);
      stack.push(from);
    }
  }
  return live;
}

/**
 * New positions for the connected part of a graph.
 *
 * Returns only the nodes it moved. The caller applies the positions it is given and leaves
 * every other node alone, which is what keeps an orphan where the user dropped it.
 */
export function tidyPositions(
  nodes: Node[],
  edges: Edge[],
  kindOf: (node: Node) => string,
): Map<string, { x: number; y: number }> {
  const live = connectedToOutput(nodes, edges);
  const movable = nodes.filter((node) => live.has(node.id));
  if (!movable.length) return new Map();

  return layoutGraph(
    movable.map((node) => ({ id: node.id, kind: kindOf(node) })),
    edges
      .filter((edge) => live.has(edge.source) && live.has(edge.target))
      .map((edge) => ({ from: edge.source, to: edge.target })),
  );
}
