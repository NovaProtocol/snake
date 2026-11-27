/* Shared canvas behaviour for both graph editors.

   The model graph and the reward program are different data - one is layers, the other is
   reward blocks - but the *editing* is identical: drag from a palette, undo and redo, copy
   and paste a selection, cut or delete, select a wire to remove it, and hold a modifier to
   draw a selection box. That was implemented twice, and the two copies had already drifted:
   one had copy-on-drag semantics in a different order, the other committed history at a
   different point.

   This module owns the parts that do not depend on what a node means. It takes the node
   and edge arrays and the setters, and returns the operations. Callers keep their own
   notion of a node; nothing here inspects one. */

import { useCallback, useEffect, useState } from "react";
import type { Edge, Node } from "@xyflow/react";
import { copySelection, pasteClipboard, useHistory } from "./history";

export interface CanvasApi {
  nodes: Node[];
  edges: Edge[];
  setNodes: (next: Node[] | ((current: Node[]) => Node[])) => void;
  setEdges: (next: Edge[] | ((current: Edge[]) => Edge[])) => void;
}

export interface CanvasOptions extends CanvasApi {
  /** Called with a short human sentence for the status line. */
  onStatus?: (message: string) => void;
}

export function useCanvasEditing({ nodes, edges, setNodes, setEdges, onStatus }: CanvasOptions) {
  const history = useHistory();
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);

  /* Apply a change with one history entry. Every mutation goes through here so undo can
     never be half-applied: the snapshot is taken before the edit and adopted after it. */
  const apply = useCallback(
    (
      nextNodes: Node[],
      nextEdges: Edge[],
      message?: string,
    ) => {
      history.commit(nodes, edges);
      setNodes(nextNodes);
      setEdges(nextEdges);
      history.adopt(nextNodes, nextEdges);
      if (message) onStatus?.(message);
    },
    [nodes, edges, setNodes, setEdges, history, onStatus],
  );

  const copy = useCallback(() => {
    const count = copySelection(nodes, edges, selectedIds);
    if (count) onStatus?.(`copied ${count} node(s)`);
    return count;
  }, [nodes, edges, selectedIds, onStatus]);

  const cut = useCallback(() => {
    const count = copySelection(nodes, edges, selectedIds);
    if (!count) return;
    const doomed = new Set(selectedIds);
    apply(
      nodes.filter((node) => !doomed.has(node.id)),
      edges.filter((edge) => !doomed.has(edge.source) && !doomed.has(edge.target)),
      `cut ${count} node(s)`,
    );
    setSelectedIds([]);
  }, [nodes, edges, selectedIds, apply]);

  const remove = useCallback(() => {
    const doomed = new Set(selectedIds);
    if (!doomed.size) return;
    apply(
      nodes.filter((node) => !doomed.has(node.id)),
      edges.filter((edge) => !doomed.has(edge.source) && !doomed.has(edge.target)),
      `deleted ${doomed.size} node(s)`,
    );
    setSelectedIds([]);
  }, [nodes, edges, selectedIds, apply]);

  const paste = useCallback(() => {
    const pasted = pasteClipboard();
    if (!pasted) return;
    apply([...nodes, ...pasted.nodes], [...edges, ...pasted.edges], "pasted");
  }, [nodes, edges, apply]);

  const duplicate = useCallback(() => {
    if (!copy()) return;
    paste();
  }, [copy, paste]);

  /** Drop the wire that is selected, leaving its nodes alone. */
  const removeSelectedEdge = useCallback(() => {
    if (!selectedEdgeId) return;
    apply(
      nodes,
      edges.filter((edge) => edge.id !== selectedEdgeId),
      "disconnected",
    );
    setSelectedEdgeId(null);
  }, [nodes, edges, selectedEdgeId, apply]);

  const undo = useCallback(() => {
    const previous = history.undo();
    if (!previous) return;
    setNodes(previous.nodes);
    setEdges(previous.edges);
  }, [history, setNodes, setEdges]);

  const redo = useCallback(() => {
    const next = history.redo();
    if (!next) return;
    setNodes(next.nodes);
    setEdges(next.edges);
  }, [history, setNodes, setEdges]);

  /* Keyboard bindings, on the document because a canvas does not reliably hold focus.
     Skipped while the user is typing in a field, or Ctrl+A would select nodes instead of
     the text they are editing. */
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const tag = (event.target as HTMLElement)?.tagName ?? "";
      if (["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;
      if (!(event.ctrlKey || event.metaKey)) return;

      switch (event.key.toLowerCase()) {
        case "z":
          event.preventDefault();
          if (event.shiftKey) redo();
          else undo();
          return;
        case "y":
          event.preventDefault();
          redo();
          return;
        case "a":
          event.preventDefault();
          setSelectedIds(nodes.map((node) => node.id));
          setNodes((existing) => existing.map((node) => ({ ...node, selected: true })));
          return;
        case "x":
          if (!selectedIds.length) return;
          event.preventDefault();
          cut();
          return;
        case "c":
          if (selectedIds.length) copy();
          return;
        case "v":
          event.preventDefault();
          paste();
          return;
        default:
          return;
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [nodes, selectedIds, cut, copy, paste, undo, redo, setNodes, setSelectedIds]);

  return {
    history,
    selectedIds,
    setSelectedIds,
    selectedEdgeId,
    setSelectedEdgeId,
    apply,
    copy,
    cut,
    remove,
    paste,
    duplicate,
    removeSelectedEdge,
    undo,
    redo,
  };
}

/* React Flow props that make the canvas behave like a Factorio-style editor. Both editors
   want exactly this, and a single definition is the only way they cannot drift. */
export const CANVAS_PROPS = {
  selectionOnDrag: false,
  selectionMode: "partial" as never,
  panOnDrag: [0, 1, 2],
  multiSelectionKeyCode: ["Control", "Meta", "Shift"],
  selectionKeyCode: ["Control", "Meta"],
  deleteKeyCode: null,
  connectOnClick: false,
};
