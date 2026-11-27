/* Offscreen previews of the nodes a palette can spawn.

   A native drag shows a bitmap of the thing you grabbed. Grabbing a palette button shows
   the button - one line of text - while what lands on the canvas is a full node with a
   title and ports. The mismatch is small on a "Linear" button and obvious on "Path".

   So each palette entry renders its real node markup once, offscreen, and the drag is handed
   that element as its image. The picture carried under the cursor is then exactly what
   arrives, at exactly the size it will be.

   The container is positioned far off to the left rather than hidden: `setDragImage` needs
   an element that is in the document and laid out, and `display: none` gives it no size. */

import type { ReactNode } from "react";
import { GHOST_ATTR } from "../graphKit/drag";

export function GhostNode({ kind, children }: { kind: string; children: ReactNode }) {
  return (
    <div
      {...{ [GHOST_ATTR]: kind }}
      aria-hidden
      style={{
        position: "fixed",
        left: -10000,
        top: -10000,
        pointerEvents: "none",
        // Never let an offscreen preview affect layout or be reached by Tab.
        zIndex: -1,
        contain: "layout paint",
      }}
    >
      {children}
    </div>
  );
}

/* Only useful when the previews match the editor's own node rendering, which is why each
   caller passes its own node component rather than a copy of it here. */
export function GhostLayer({ children }: { children: ReactNode }) {
  return <div aria-hidden>{children}</div>;
}
