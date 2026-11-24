/* Drag a palette item onto a canvas.

   Click-to-spawn always drops the node wherever the code decides, which is why a graph
   fills up with blocks stacked in one column. Dragging means the node lands under the
   cursor, and a drag that ends outside the canvas spawns nothing at all.

   The hover highlight and the drop are separate concerns: this hook owns the drag payload
   and the "is something being dragged" state, the canvas owns its own bounds. */

import { useCallback, useState } from "react";
import type { ReactFlowInstance } from "@xyflow/react";

export const DRAG_TYPE = "application/x-snake-block";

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
