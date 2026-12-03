/* What is wrong with a network graph, node by node.

   The reward editor has had this from the start: a block that cannot run is outlined, the
   offending side is marked, the specific port is marked, and the inspector says why. The
   network editor only ever marked one node at a time from whatever the server's shape pass
   happened to reject first, with no notion of which side or which port was at fault.

   So this builds the same model locally. It costs a pass over the edges, runs while typing,
   and produces issues that carry a side and a port - which is what lets only the broken end
   of a node go red.

   Nothing here refuses a save. A graph mid-edit is always incomplete, and being unable to
   save until every socket is filled loses the layout. A broken node is marked; running it is
   what fails. */

import type { GraphDef } from "../train/jaxGraph";

export interface NodeIssue {
  nodeId: string;
  message: string;
  /** Which end of the node is wrong, so only that side is painted. */
  side: "in" | "out" | "block";
  /** The specific port, when the problem is one socket. */
  port?: string;
}

/** How many wires a node's ports accept. The graph is a DAG, so every port takes one. */
const DEFAULT_INPUT_LIMIT = 1;

/**
 * Every problem visible in the wiring alone.
 *
 * Deliberately not a shape check: the server already owns that and reports the first failure
 * with a proper message. This covers the things the server cannot say per-node - an unwired
 * input, a port with two wires, a node that reaches nothing - so the canvas can show them
 * all at once instead of one at a time on save.
 */
export function graphIssues(
  graph: GraphDef,
  shapes: Record<string, string> = {},
): NodeIssue[] {
  const issues: NodeIssue[] = [];
  const nodes = new Map(graph.nodes.map((node) => [node.id, node]));
  const output = graph.nodes.find((node) => node.kind === "output");

  /* Incoming and outgoing counts per port, so a second wire into one socket is caught. */
  const incoming = new Map<string, string[]>();
  for (const edge of graph.edges) {
    const to = nodes.get(edge.to);
    if (!to) continue;
    /* A network edge carries a slot rather than a named port: the graph is typed by shape,
       so the socket is identified by its index in the target's input list. */
    const key = `${edge.to}:${edge.slot ?? 0}`;
    incoming.set(key, [...(incoming.get(key) ?? []), edge.from]);
  }

  /* Which nodes actually reach the output. A node wired to nothing is dead, and on a
     half-built canvas that is normal - so it is marked, not an error that blocks anything. */
  const parents = new Map<string, string[]>();
  for (const edge of graph.edges) {
    parents.set(edge.to, [...(parents.get(edge.to) ?? []), edge.from]);
  }
  const live = new Set<string>();
  if (output) {
    live.add(output.id);
    const stack = [output.id];
    while (stack.length) {
      const id = stack.pop()!;
      for (const from of parents.get(id) ?? []) {
        if (live.has(from)) continue;
        live.add(from);
        stack.push(from);
      }
    }
  }

  const outDegree = new Map<string, number>();
  for (const edge of graph.edges) {
    outDegree.set(edge.from, (outDegree.get(edge.from) ?? 0) + 1);
  }

  /* Rank mismatches the shape pass will refuse on save, said before the save. The editor does
     not refuse the wire - wiring is how anyone explores a graph - so the node explains what the
     wire needs. Dense and Concatenate are the two that read a vector, and a grid arriving at
     either is the most common first mistake. */
  const rankOf = (nodeId: string): number => {
    const shape = shapes[nodeId];
    if (!shape || shape.includes("?")) return 0;
    return shape.split("×").length;
  };
  for (const node of graph.nodes) {
    if (node.kind !== "linear" && node.kind !== "concat") continue;
    for (const edge of graph.edges) {
      if (edge.to !== node.id) continue;
      const rank = rankOf(edge.from);
      if (rank < 3) continue;
      const axis = Number((node.config as { axis?: number } | undefined)?.axis ?? -1);
      if (node.kind === "concat" && axis === 0) continue;
      issues.push({
        nodeId: node.id,
        message:
          node.kind === "linear"
            ? "a 2D grid is wired into a Dense block. Add a Flatten block first: Dense reads a flat vector, not a board."
            : "a 2D grid is being joined as a flat list. Switch the mode to Stack board layers (axis 0), or Flatten the boards first.",
        side: "in",
      });
      break;
    }
  }

  for (const node of graph.nodes) {
    if (node.kind === "input") continue;

    /* An output node with nothing wired in produces nothing. */
    if (node.kind === "output") {
      if (!parents.get(node.id)?.length) {
        issues.push({
          nodeId: node.id,
          message: "the output has nothing connected, so the graph produces no scores",
          side: "in",
        });
      }
      continue;
    }

    /* A node with no input at all cannot compute. One message, not one per port, because
       the reason is the same and a list of five identical lines helps nobody. */
    const wiresIn = graph.edges.filter((edge) => edge.to === node.id).length;
    if (!wiresIn) {
      issues.push({
        nodeId: node.id,
        message: "nothing is connected to its input",
        side: "in",
      });
    }

    /* More wires into one input than it takes. */
    for (const [key, sources] of incoming) {
      const [nodeId, port] = key.split(":");
      if (nodeId !== node.id || !port) continue;
      if (sources.length > DEFAULT_INPUT_LIMIT) {
        issues.push({
          nodeId: node.id,
          message:
            `"${port}" takes ${DEFAULT_INPUT_LIMIT} connection` +
            `${DEFAULT_INPUT_LIMIT === 1 ? "" : "s"}, but ${sources.length} are wired to it`,
          side: "in",
          port,
        });
      }
    }

    /* A node that produces nothing downstream is not part of the model. */
    if (output && !live.has(node.id)) {
      issues.push({
        nodeId: node.id,
        message: "not connected to the output, so it is not part of the model",
        side: "out",
      });
    } else if (!(outDegree.get(node.id) ?? 0) && node.kind !== "output") {
      issues.push({
        nodeId: node.id,
        message: "its output goes nowhere",
        side: "out",
      });
    }
  }

  return issues;
}

/** Issues grouped by node id, for the node renderer. */
export function issuesByNode(issues: NodeIssue[]): Map<string, NodeIssue[]> {
  const map = new Map<string, NodeIssue[]>();
  for (const issue of issues) {
    map.set(issue.nodeId, [...(map.get(issue.nodeId) ?? []), issue]);
  }
  return map;
}
