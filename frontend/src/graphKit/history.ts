/* Undo/redo and clipboard for the two graph editors.

   Both editors hold the same thing - a list of nodes and edges - so the history and
   clipboard logic lives here once. Each editor keeps its own `useHistory` instance; nothing
   is global, so undo in one page cannot touch the other.

   The history stores snapshots rather than diffs. A graph is small, and a snapshot cannot
   drift out of sync the way a patch can. */

import { useCallback, useRef, useState } from "react";
import type { Edge, Node } from "@xyflow/react";

export interface Snapshot {
  nodes: Node[];
  edges: Edge[];
}

const LIMIT = 60;

export interface History {
  /** Record a state to return to. Call with the state as it was before the edit. */
  commit: (nodes: Node[], edges: Edge[]) => void;
  /** Record the state as it is now, after the edit. */
  adopt: (nodes: Node[], edges: Edge[]) => void;
  undo: () => Snapshot | null;
  redo: () => Snapshot | null;
  canUndo: boolean;
  canRedo: boolean;
  reset: (nodes: Node[], edges: Edge[]) => void;
}

export function useHistory(initial?: Snapshot): History {
  const past = useRef<Snapshot[]>([]);
  const future = useRef<Snapshot[]>([]);
  const current = useRef<Snapshot | null>(initial ?? null);
  // A counter, because useRef changes do not re-render.
  const [, bump] = useState(0);
  const refresh = () => bump((value) => value + 1);

  /** Record the state to return to when the user undoes the edit they are making. */
  const commit = useCallback((nodes: Node[], edges: Edge[]) => {
    past.current.push({ nodes, edges });
    if (past.current.length > LIMIT) past.current.shift();
    // Any new edit invalidates the redo branch.
    future.current = [];
    // The edit itself becomes current once `adopt` is called; until then this snapshot is
    // what an undo would restore, so it is also the best guess at "current".
    current.current = { nodes, edges };
    refresh();
  }, []);

  /** Record the state after the edit has been applied. */
  const adopt = useCallback((nodes: Node[], edges: Edge[]) => {
    current.current = { nodes, edges };
    refresh();
  }, []);

  const reset = useCallback((nodes: Node[], edges: Edge[]) => {
    past.current = [];
    future.current = [];
    current.current = { nodes, edges };
    refresh();
  }, []);

  const undo = useCallback((): Snapshot | null => {
    const previous = past.current.pop();
    if (!previous) return null;
    if (current.current) future.current.push(current.current);
    current.current = previous;
    refresh();
    return previous;
  }, []);

  const redo = useCallback((): Snapshot | null => {
    const next = future.current.pop();
    if (!next) return null;
    if (current.current) past.current.push(current.current);
    current.current = next;
    refresh();
    return next;
  }, []);

  return {
    commit,
    adopt,
    undo,
    redo,
    canUndo: past.current.length > 0,
    canRedo: future.current.length > 0,
    reset,
  };
}

/* ---------------- clipboard ---------------- */

export interface Clipboard {
  nodes: Node[];
  edges: Edge[];
}

let clipboard: Clipboard | null = null;

/** Copy the selected nodes, plus any edges wholly inside the selection. */
export function copySelection(nodes: Node[], edges: Edge[], selected: string[]): number {
  const chosen = new Set(selected);
  const pickedNodes = nodes.filter((node) => chosen.has(node.id));
  if (!pickedNodes.length) return 0;
  clipboard = {
    nodes: pickedNodes.map((node) => structuredClone(node)),
    edges: edges
      .filter((edge) => chosen.has(edge.source) && chosen.has(edge.target))
      .map((edge) => structuredClone(edge)),
  };
  return pickedNodes.length;
}

export function clipboardSize(): number {
  return clipboard?.nodes.length ?? 0;
}

/** Paste the clipboard at an offset, with fresh ids so copies never collide. */
export function pasteClipboard(
  offset = 40,
): { nodes: Node[]; edges: Edge[] } | null {
  if (!clipboard?.nodes.length) return null;

  const map = new Map<string, string>();
  const nodes = clipboard.nodes.map((node, index) => {
    const id = `${node.id.split("-")[0]}-${Date.now().toString(36)}${index}`;
    map.set(node.id, id);
    return {
      ...structuredClone(node),
      id,
      position: { x: node.position.x + offset, y: node.position.y + offset },
      selected: true,
    } as Node;
  });

  const edges = clipboard.edges.map((edge, index) => ({
    ...structuredClone(edge),
    id: `e-${Date.now().toString(36)}-${index}`,
    source: map.get(edge.source) ?? edge.source,
    target: map.get(edge.target) ?? edge.target,
  }));

  return { nodes, edges };
}
