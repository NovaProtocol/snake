/* A shareable text form of a graph, in the spirit of a Factorio blueprint string.

   The format is deliberately boring: JSON, then base64url. JSON keeps it inspectable and
   versionable; base64 makes it one line you can paste into chat without it being mangled by
   line wrapping or quoting.

   A prefix and a version letter mean a pasted string is either obviously ours or obviously
   not, instead of failing deep inside a parser. */

import type { Edge, Node } from "@xyflow/react";

export const PREFIX = "SNAKE1:";

export interface ExportedGraph {
  version: 1;
  kind: "model-graph" | "reward-program";
  name?: string;
  nodes: Array<{
    id: string;
    kind: string;
    config: Record<string, unknown>;
    fields?: string[];
    x: number;
    y: number;
  }>;
  edges: Array<{
    from: string;
    fromPort: string;
    to: string;
    toPort: string;
  }>;
}

/** base64url, so the string survives URLs and chat without escaping. */
function toBase64(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64(text: string): string {
  const padded = text.replace(/-/g, "+").replace(/_/g, "/");
  const binary = atob(padded + "=".repeat((4 - (padded.length % 4)) % 4));
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return new TextDecoder().decode(bytes);
}

export function encodeGraph(graph: ExportedGraph): string {
  return PREFIX + toBase64(JSON.stringify(graph));
}

export class GraphStringError extends Error {}

/** Parse a pasted string, with a message that says what is actually wrong. */
export function decodeGraph(text: string): ExportedGraph {
  const trimmed = text.trim();
  if (!trimmed) throw new GraphStringError("Nothing was pasted.");

  let marker = trimmed.startsWith(PREFIX) ? PREFIX : null;
  // Accept a bare payload too: someone may copy only the part after the prefix.
  if (!marker && !/^[A-Za-z0-9_-]+$/.test(trimmed)) {
    throw new GraphStringError(
      `That does not look like a snake graph string. It should start with ${PREFIX}`,
    );
  }

  const payload = marker ? trimmed.slice(marker.length) : trimmed;
  let parsed: unknown;
  try {
    parsed = JSON.parse(fromBase64(payload));
  } catch {
    throw new GraphStringError(
      "The string could not be decoded. It may be truncated: copy the whole thing.",
    );
  }

  const graph = parsed as Partial<ExportedGraph>;
  if (!graph || typeof graph !== "object") {
    throw new GraphStringError("The string decoded, but it is not a graph.");
  }
  if (graph.version !== 1) {
    throw new GraphStringError(
      `This string is version ${String(graph.version)}; this build reads version 1.`,
    );
  }
  if (!Array.isArray(graph.nodes) || !Array.isArray(graph.edges)) {
    throw new GraphStringError("The string is missing its nodes or edges.");
  }
  if (graph.kind !== "model-graph" && graph.kind !== "reward-program") {
    throw new GraphStringError(
      `That is a ${String(graph.kind)} string, not a model graph or reward program.`,
    );
  }
  return graph as ExportedGraph;
}

/** Copy text to the clipboard, falling back to a prompt when the API is unavailable. */
export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (error) {
    // Clipboard permission can be refused; a selectable prompt is better than nothing.
    void error;
    window.prompt("Copy this string:", text);
  }
  return false;
}

/** Read the clipboard, falling back to a prompt. Returns null if the user cancels. */
export async function readText(): Promise<string | null> {
  try {
    const text = await navigator.clipboard.readText();
    if (text) return text;
  } catch (error) {
    /* fall through to the prompt */
    void error;
  }
  return window.prompt("Paste a graph string:");
}

/** Convert canvas state into the exported shape. */
export function nodesToExport(
  nodes: Node[],
  edges: Edge[],
  kind: ExportedGraph["kind"],
  name?: string,
  readConfig?: (node: Node) => { kind: string; config: Record<string, unknown>; fields?: string[] },
): ExportedGraph {
  return {
    version: 1,
    kind,
    name,
    nodes: nodes.map((node) => {
      const read = readConfig?.(node);
      return {
        id: node.id,
        kind: read?.kind ?? String(node.type ?? "unknown"),
        config: read?.config ?? {},
        fields: read?.fields,
        x: Math.round(node.position.x),
        y: Math.round(node.position.y),
      };
    }),
    edges: edges.map((edge) => ({
      from: edge.source,
      fromPort: String(edge.sourceHandle ?? ""),
      to: edge.target,
      toPort: String(edge.targetHandle ?? ""),
    })),
  };
}
