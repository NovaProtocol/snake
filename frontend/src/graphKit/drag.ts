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

  /**
   * Begin a drag.
   *
   * `scale` is the canvas's current zoom. The drag image is a bitmap taken at screen pixels,
   * so a ghost rendered at 1:1 is wrong the moment the canvas is not: too large zoomed out,
   * too small zoomed in. Scaling the offscreen element to match means the block under the
   * pointer is the size it will be when it lands.
   */
  const start = useCallback((event: React.DragEvent, payload: DragPayload, scale = 1) => {
    event.dataTransfer.setData(DRAG_TYPE, JSON.stringify(payload));
    // Some browsers need a plain-text copy before they will start a drag at all.
    event.dataTransfer.setData("text/plain", payload.kind);
    event.dataTransfer.effectAllowed = "copy";

    /* The ghost is the node's own markup, already rendered offscreen by the palette. If it
       is missing, the browser's default image is used and nothing breaks.

       An input drag carries which input it is in `config.input`, because "input" alone names
       six different nodes and the ghost has to be the one under the pointer. */
    const ghostKey =
      payload.kind === "input"
        ? `input:${String((payload.config as { input?: string } | undefined)?.input ?? "")}`
        : payload.kind;
    const ghost = document.querySelector(`[${GHOST_ATTR}="${ghostKey}"]`);
    if (ghost instanceof HTMLElement) {
      const inner = (ghost.firstElementChild as HTMLElement | null) ?? ghost;
      /* Match the canvas zoom, and lay the element out at its scaled size before measuring:
         the drag image is captured from the element as rendered, so a transform alone would
         be ignored by some browsers. */
      inner.style.transform = `scale(${scale})`;
      inner.style.transformOrigin = "top left";
      const box = inner.getBoundingClientRect();
      if (box.width > 0) {
        // Grab near the top-left, where the pointer actually took hold of the block, so the
        // ghost does not float a whole node away from the pointer.
        event.dataTransfer.setDragImage(inner, 18 * scale, 14 * scale);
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
  let payload: DragPayload | null = null;
  try {
    payload = JSON.parse(raw) as DragPayload;
  } catch (error) {
    // Not one of our payloads.
    void error;
  }
  return payload;
}

/** The background grid, in flow units. Must match `Background`'s gap. */
export const GRID = 24;

/**
 * Move a position to the next grid cell.
 *
 * Rounds *up*, not to the nearest line, so a drop lands at or after the point it was
 * released rather than on top of the block already there.
 *
 * Negative positions round the same way relative to zero. This used to clamp anything at or
 * below zero to 0, which put an invisible wall at the origin: a block could not be placed up
 * or left of (0,0), and anything already there was dragged back onto that corner. The canvas
 * is unbounded in every direction, so the snapping has to be too.
 */
export function snapUp(value: number): number {
  return Math.ceil(value / GRID) * GRID;
}

export function snapPosition(point: { x: number; y: number }): { x: number; y: number } {
  return { x: snapUp(point.x), y: snapUp(point.y) };
}

/** Screen position of a drop, translated into canvas coordinates.

    `screenToFlowPosition` already subtracts the canvas's own offset and applies the pan and
    zoom transform. Subtracting the element's bounds first, as this used to, corrected for
    the offset twice and left the error growing with the zoom: the block landed somewhere
    other than where it was dropped, further off the more the canvas was scaled. */
export function dropPosition(
  event: React.DragEvent,
  instance: ReactFlowInstance | null,
): { x: number; y: number } {
  if (!instance) return { x: 0, y: 0 };
  return snapPosition(instance.screenToFlowPosition({ x: event.clientX, y: event.clientY }));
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
      /* Snapping is React Flow's, via snapToGrid. Doing it here as well meant two writers to
         the same node positions: the canvas set one value and this set another, each render
         fed the other, and the page died on a maximum update depth. Only the revert below
         touches the node array, and only when a drag was cancelled. */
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
