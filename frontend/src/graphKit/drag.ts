/* Drag a palette item onto a canvas, with a ghost of the block it will become.

   The browser's default drag image is a bitmap of whatever element you grabbed - a palette
   button, so one line of text. What lands is a full block with a title and ports, which
   never matched the thing under the cursor. Instead, each palette entry renders its real
   node markup once, offscreen, and the drag is handed *that* element. The picture being
   carried is then the thing that arrives.

   Rendering the ghost up front matters: `setDragImage` must be given an element that is
   already in the document and laid out, and calling it during `dragstart` with a component
   that has not rendered yet silently does nothing. A pre-rendered, offscreen element has a
   real size at the moment the drag begins.

   Cancelling is the other half. Releasing outside the canvas fires `dragend` with no drop,
   which for a palette item correctly means nothing spawns. For a node that already exists,
   React Flow would leave it wherever the pointer gave up; `useNodeDragGuard` puts it back.
*/

import { useCallback, useRef, useState } from "react";
import type { Node, OnNodeDrag, ReactFlowInstance } from "@xyflow/react";

export const DRAG_TYPE = "application/x-snake-block";

/** Marks the offscreen element that renders a given kind's ghost. */
export const GHOST_ATTR = "data-ghost-kind";

export interface DragPayload {
  /** What the editor should add: a block kind, or a node kind plus its defaults. */
  kind: string;
  config?: Record<string, unknown>;
}

export function usePaletteDrag() {
  const [dragging, setDragging] = useState<DragPayload | null>(null);

  const start = useCallback((event: React.DragEvent, payload: DragPayload) => {
    event.dataTransfer.setData(DRAG_TYPE, JSON.stringify(payload));
    // Some browsers need a plain-text copy before they will start a drag at all.
    event.dataTransfer.setData("text/plain", payload.kind);
    event.dataTransfer.effectAllowed = "copy";

    /* The ghost is the node's own markup, already rendered offscreen by the palette. If it
       is missing, the browser's default image is used and nothing breaks. */
    const ghost = document.querySelector(`[${GHOST_ATTR}="${payload.kind}"]`);
    if (ghost instanceof HTMLElement) {
      const box = ghost.getBoundingClientRect();
      if (box.width > 0) {
        // Grab near the top-left, where the pointer actually took hold of the block, so the
        // ghost does not float a whole node away from the cursor.
        event.dataTransfer.setDragImage(ghost, 18, 14);
      }
    }

    setDragging(payload);
  }, []);

  const end = useCallback(() => setDragging(null), []);

  return { dragging, start, end };
}

/** Read a drop event into a payload, or null if it is not one of ours. */
export function readDrop(event: React.DragEvent): DragPayload | null {
  const raw = event.dataTransfer.getData(DRAG_TYPE);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as DragPayload;
  } catch {
    return null;
  }
}

/** Screen position of a drop, translated into canvas coordinates. */
export function dropPosition(
  event: React.DragEvent,
  instance: ReactFlowInstance | null,
): { x: number; y: number } {
  if (!instance) return { x: 0, y: 0 };
  const bounds = (event.currentTarget as HTMLElement).getBoundingClientRect();
  return instance.screenToFlowPosition({
    x: event.clientX - bounds.left,
    y: event.clientY - bounds.top,
  });
}

/**
 * Put a node back when it is dropped outside the canvas.
 *
 * React Flow leaves a dragged node wherever the pointer was released, including on the
 * inspector or off the window. Releasing outside is a cancel, so the node returns to where
 * the drag began. Only the pane counts as a target; releasing over the palette or the
 * inspector is outside.
 */
export function useNodeDragGuard(
  setNodes: (next: Node[] | ((current: Node[]) => Node[])) => void,
) {
  /** Where each node was when the current drag began. */
  const origins = useRef<Map<string, { x: number; y: number }>>(new Map());

  const onNodeDragStart = useCallback<OnNodeDrag<Node>>((_, node, dragged) => {
    origins.current = new Map();
    // React Flow passes every node moving in this gesture, which is all of them when a
    // multi-selection is dragged.
    for (const moved of dragged ?? [node]) {
      origins.current.set(moved.id, { ...moved.position });
    }
  }, []);

  const onNodeDragStop = useCallback<OnNodeDrag<Node>>(
    (event) => {
      /* A touch drag reports touches rather than client coords, and has no "outside" in
         the same sense, so it is treated as valid. Only a mouse release can stray. */
      const point =
        "clientX" in event
          ? { x: event.clientX, y: event.clientY }
          : event.changedTouches?.[0]
            ? { x: event.changedTouches[0].clientX, y: event.changedTouches[0].clientY }
            : null;

      const pane = (event.target as HTMLElement)?.closest?.(".react-flow");
      const box = pane?.getBoundingClientRect();
      const inside =
        !point ||
        (!!box &&
          point.x >= box.left &&
          point.x <= box.right &&
          point.y >= box.top &&
          point.y <= box.bottom);

      const before = origins.current;
      origins.current = new Map();
      if (inside || !before.size) return;

      setNodes((current) =>
        current.map((item) => {
          const origin = before.get(item.id);
          return origin ? { ...item, position: origin } : item;
        }),
      );
    },
    [setNodes],
  );

  return { onNodeDragStart, onNodeDragStop };
}
