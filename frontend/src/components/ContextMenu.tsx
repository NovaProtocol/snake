/* Right-click menu for the graph editors.

   Two behaviours, matching how a desktop editor feels:

   - Right-click empty canvas: an Insert menu, grouped by category. Hovering a category
     opens its blocks; moving the pointer away does not close the menu, only a click does.
     That is deliberate: a menu that closes when the pointer strays is impossible to use on
     a long list.
   - Right-click a selection: Copy, Cut, Delete, Duplicate.

   The submenu opens on hover rather than on click, because the list of blocks is long
   enough that a click on every category would be tedious. */

import { useEffect, useRef, useState } from "react";

export interface MenuBlock {
  kind: string;
  label: string;
  category: string;
}

export interface ContextMenuProps {
  /** Where the click happened, in client coordinates. */
  x: number;
  y: number;
  /** Blocks to offer, already grouped by their category field. */
  blocks: MenuBlock[];
  /** Null when there is no selection, so only Insert is shown. */
  selection: {
    count: number;
    onCopy: () => void;
    onCut: () => void;
    onDelete: () => void;
    onDuplicate: () => void;
  } | null;
  onInsert: (kind: string) => void;
  onClose: () => void;
}

const CATEGORY_LABEL: Record<string, string> = {
  source: "Sources",
  math: "Math",
  logic: "Logic",
  geometry: "Geometry",
  board: "Board",
  output: "Output",
};

export function ContextMenu({
  x,
  y,
  blocks,
  selection,
  onInsert,
  onClose,
}: ContextMenuProps) {
  const [openCategory, setOpenCategory] = useState<string | null>(null);
  const ref = useRef<HTMLDivElement>(null);

  /* A click anywhere else closes the menu. Moving the pointer does not - a menu that
     shut when the pointer strayed would be unusable on a long list.

     Capture phase, not bubble. React Flow's pane calls stopPropagation on its own pointer
     events, so a bubble-phase listener on window never saw a click on the canvas and the
     menu stayed open over it. Capture runs before the target ever gets the event. */
  useEffect(() => {
    const onDown = (event: MouseEvent) => {
      if (!ref.current?.contains(event.target as Node)) onClose();
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("mousedown", onDown, true);
    window.addEventListener("keydown", onKey, true);
    return () => {
      window.removeEventListener("mousedown", onDown, true);
      window.removeEventListener("keydown", onKey, true);
    };
  }, [onClose]);

  const categories = [...new Set(blocks.map((block) => block.category))];

  // Keep the menu on screen when it is opened near an edge.
  const left = Math.min(x, window.innerWidth - 320);
  const top = Math.min(y, window.innerHeight - 320);

  return (
    <div
      ref={ref}
      className="context-menu"
      style={{ left, top }}
      onContextMenu={(event) => event.preventDefault()}
    >
      <div className="context-menu__section">Insert</div>
      {categories.map((category) => (
        <div
          key={category}
          className="context-menu__item context-menu__item--parent"
          onMouseEnter={() => setOpenCategory(category)}
          // Clicking a category pins its submenu open, for anyone who prefers clicking.
          onClick={() => setOpenCategory(category)}
        >
          {CATEGORY_LABEL[category] ?? category}
          <span className="context-menu__arrow">›</span>
          {openCategory === category && (
            <div className="context-menu__submenu">
              {blocks
                .filter((block) => block.category === category)
                .map((block) => (
                  <button
                    key={block.kind}
                    className="context-menu__item"
                    onClick={() => {
                      onInsert(block.kind);
                      onClose();
                    }}
                  >
                    {block.label}
                  </button>
                ))}
            </div>
          )}
        </div>
      ))}

      {selection && selection.count > 0 && (
        <>
          <div className="context-menu__divider" />
          <div className="context-menu__section">
            {selection.count} selected
          </div>
          <button
            className="context-menu__item"
            onClick={() => {
              selection.onCopy();
              onClose();
            }}
          >
            Copy <span className="context-menu__hint">Ctrl+C</span>
          </button>
          <button
            className="context-menu__item"
            onClick={() => {
              selection.onCut();
              onClose();
            }}
          >
            Cut <span className="context-menu__hint">Ctrl+X</span>
          </button>
          <button
            className="context-menu__item"
            onClick={() => {
              selection.onDuplicate();
              onClose();
            }}
          >
            Duplicate <span className="context-menu__hint">Ctrl+D</span>
          </button>
          <button
            className="context-menu__item context-menu__item--danger"
            onClick={() => {
              selection.onDelete();
              onClose();
            }}
          >
            Delete <span className="context-menu__hint">Del</span>
          </button>
        </>
      )}
    </div>
  );
}
