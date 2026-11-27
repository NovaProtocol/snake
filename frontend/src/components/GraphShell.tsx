/* The frame both graph editors live in.

   The model graph and the reward program draw different things - layers versus reward
   blocks - but the page around them is the same page: a scrolling palette on the left, the
   canvas in the middle, a scrolling inspector on the right, and a toolbar above. That was
   built twice, and the second copy had already drifted: one canvas sized itself to its
   content and made the page scroll, which is what moved the view under the pointer on every
   drop.

   This owns the layout and the canvas wiring. What a node means, what the palette offers
   and what the inspector shows are the caller's, passed as children or props. It is a
   layout, not a graph abstraction: nothing here inspects a node. */

import { useCallback, useMemo, useRef } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  type Edge,
  MiniMap,
  type Node,
  type NodeTypes,
  type OnConnect,
  type OnEdgesChange,
  type OnNodeDrag,
  type OnNodesChange,
  type OnSelectionChangeParams,
  ReactFlow,
  useReactFlow,
} from "@xyflow/react";
import { CANVAS_PROPS } from "../graphKit/editing";
import { ScrollArea } from "./ScrollArea";
import { dropPosition, GRID, readDrop, usePaletteDrag } from "../graphKit/drag";

export interface GraphShellProps {
  /** Palette contents. Receives `start`, which begins a drag with the canvas's zoom. */
  palette: (api: {
    start: (event: React.DragEvent, payload: { kind: string; config?: Record<string, unknown> }) => void;
  }) => React.ReactNode;
  /** Inspector contents: the right column. */
  inspector: React.ReactNode;
  /** The toolbar row above the canvas. */
  toolbar: React.ReactNode;

  nodes: Node[];
  edges: Edge[];
  onNodesChange: OnNodesChange<Node>;
  onEdgesChange: OnEdgesChange<Edge>;
  onConnect: OnConnect;
  nodeTypes: NodeTypes;

  onNodeClick: (nodeId: string) => void;
  onSelectionChange: (nodeIds: string[], edgeIds: string[]) => void;
  onDropBlock: (kind: string, config: Record<string, unknown> | undefined, at: { x: number; y: number }) => void;
  onContextMenu: (at: { x: number; y: number }) => void;
  /** Node drag handlers, so a release outside the canvas can be a cancel. */
  onNodeDragStart?: OnNodeDrag<Node>;
  onNodeDragStop?: OnNodeDrag<Node>;

  /** Everything below the canvas, such as the status bar or an error. */
  footer?: React.ReactNode;
}

export function GraphShell(props: GraphShellProps) {
  /* No provider of its own: the page wraps the editor in one, calls useReactFlow() for
     fitView and the palette drop position, and that instance has to be the one driving
     this canvas. A nested provider here silently detached those calls - fitView ran
     against a store with no canvas attached and did nothing at all. */
  return <GraphShellInnerImpl {...props} />;
}

function GraphShellInnerImpl({
  palette,
  inspector,
  nodes,
  edges,
  onNodesChange,
  onEdgesChange,
  onConnect,
  nodeTypes,
  onNodeClick,
  onSelectionChange,
  onDropBlock,
  onContextMenu,
  onNodeDragStart,
  onNodeDragStop,
}: GraphShellProps) {
  const drag = usePaletteDrag();
  const flow = useReactFlow();

  /* The canvas keeps its own viewport. Nothing here fits or centres the view on a change:
     a graph that refits itself after an edit is unusable once it is bigger than the screen,
     because the block you just placed moves away from the pointer. Fitting is a button. */
  const handleDrop = useCallback(
    (event: React.DragEvent) => {
      event.preventDefault();
      drag.end();
      const payload = readDrop(event);
      if (!payload) return;
      const at = dropPosition(event, flow);
      onDropBlock(payload.kind, payload.config, at);
    },
    [drag, flow, onDropBlock],
  );

  const handleSelection = useCallback(
    (params: OnSelectionChangeParams) => {
      onSelectionChange(
        params.nodes.map((node) => node.id),
        params.edges.map((edge) => edge.id),
      );
    },
    [onSelectionChange],
  );

  const types = useMemo(() => nodeTypes, [nodeTypes]);

  return (
    <div className="graph-shell">
      <aside className="panel node-palette graph-column">
        <ScrollArea>
          {palette({
            /* The zoom is read when a drag starts, not while rendering. Reading it during
               render tied the shell's render to the viewport, so every pan and zoom
               re-rendered the whole editor. */
            start: (event, payload) => drag.start(event, payload, flow.getViewport().zoom),
          })}
        </ScrollArea>
      </aside>

      <div className="graph-canvas">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onConnect={onConnect}
          onNodeClick={(_, node) => onNodeClick(node.id)}
          onNodeDragStart={onNodeDragStart}
          onNodeDragStop={onNodeDragStop}
          onSelectionChange={handleSelection}
          onPaneContextMenu={(event) => {
            event.preventDefault();
            onContextMenu({ x: event.clientX, y: event.clientY });
          }}
          onNodeContextMenu={(event) => {
            event.preventDefault();
            onContextMenu({ x: event.clientX, y: event.clientY });
          }}
          onDragOver={(event) => {
            // Only claim the drop when a palette item is in flight, so a file dragged over
            // the canvas still behaves normally.
            if (event.dataTransfer.types.includes("application/x-snake-block")) {
              event.preventDefault();
              event.dataTransfer.dropEffect = "copy";
            }
          }}
          onDrop={handleDrop}
          nodeTypes={types}
          /* Live snapping: the node tracks the grid while it moves, so it lands where the
             preview shows. Release-snapping alone makes the block jump at the end. */
          snapToGrid
          snapGrid={[GRID, GRID]}
          minZoom={0.2}
          maxZoom={1.6}
          proOptions={{ hideAttribution: true }}
          {...CANVAS_PROPS}
        >
          <Background variant={BackgroundVariant.Lines} gap={24} color="#161616" />
          <Controls showInteractive={false} />
          <MiniMap pannable zoomable nodeColor="#2a2a2a" maskColor="#00000099" />
        </ReactFlow>
      </div>

      <aside className="panel graph-column">
        <ScrollArea>{inspector}</ScrollArea>
      </aside>
    </div>
  );
}

/* The toolbar is a row of buttons above the shell, and both editors want it identical:
   same positioning, same wrapping, same status text on the right. */
export function GraphToolbar({
  status,
  children,
}: {
  status?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <div className="row row--between" style={{ marginBottom: "0.5rem", flexWrap: "wrap", gap: "0.35rem" }}>
      <div className="row" style={{ flexWrap: "wrap", gap: "0.35rem" }}>
        {children}
      </div>
      {status ? <span className="muted" style={{ fontSize: "0.72rem" }}>{status}</span> : null}
    </div>
  );
}

/* Whether the view is fitted on first load, tracked per editor instance. Exposed rather
   than baked into the shell because "first load" is the caller's idea of loading. */
export function useOneShotFit(fit: (options?: Record<string, unknown>) => void) {
  const done = useRef(false);
  return useCallback(() => {
    if (done.current) return;
    done.current = true;
    fit({ padding: 0.12, minZoom: 0.25 });
  }, [fit]);
}
