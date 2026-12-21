import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import {
  addEdge,
  Handle,
  Position,
  ReactFlowProvider,
  useEdgesState,
  useReactFlow,
  useNodesState,
  type Connection,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import {
  api,
  type GraphDefinition,
  type ModelSummary,
} from "../api";
import { fillBoard, helpFor } from "../graphHelp";
import { copySelection, pasteClipboard, clipboardSize } from "../graphKit/history";
import { useCanvasEditing } from "../graphKit/editing";
import { GraphShell } from "../components/GraphShell";
import { tidyPositions } from "../graphKit/tidy";
import { graphIssues, issuesByNode, type NodeIssue } from "../graphKit/issues";
import { CostReadout } from "../components/CostReadout";
import { SaveGraphDialog } from "../components/SaveGraphDialog";

import { GhostNode } from "../components/GhostNode";
import { usePaletteDrag, useNodeDragGuard } from "../graphKit/drag";
import { encodeGraph, decodeGraph, copyText, readText, nodesToExport, GraphStringError } from "../graphKit/share";
import { ContextMenu } from "../components/ContextMenu";
import { layoutGraph } from "../graphLayout";

/** A config value: a number, a string, or the extras field ids the input reads. */
export type ConfigValue = number | string | string[];

interface NodeData extends Record<string, unknown> {
  kind: string;
  input?: string;
  config: Record<string, ConfigValue>;
  shape?: string;
  error?: string;
}

const CATALOGUE: Array<{
  kind: string;
  label: string;
  category: string;
  defaults?: Record<string, number | string>;
}> = [
  { kind: "linear", label: "Dense", category: "core", defaults: { units: 64 } },
  {
    kind: "conv2d",
    label: "Conv2D",
    category: "core",
    defaults: { filters: 16, kernel: 3, padding: 1, stride: 1 },
  },
  { kind: "relu", label: "ReLU", category: "activation" },
  { kind: "leaky_relu", label: "LeakyReLU", category: "activation", defaults: { negative_slope: 0.01 } },
  { kind: "gelu", label: "GELU", category: "activation" },
  { kind: "tanh", label: "Tanh", category: "activation" },
  { kind: "sigmoid", label: "Sigmoid", category: "activation" },
  { kind: "concat", label: "Concatenate", category: "merge", defaults: { axis: -1 } },
  { kind: "flatten", label: "Flatten", category: "reshape" },
  { kind: "global_avg_pool", label: "Global Avg Pool", category: "reshape" },
  { kind: "max_pool2d", label: "MaxPool2D", category: "reshape", defaults: { kernel: 2, stride: 2 } },
];

/* Per-node wiring problems, refreshed on every render. A node component cannot read the
   page's state, and the same module-level map is already how the reward editor does it. */
let liveIssues = new Map<string, NodeIssue[]>();

const INPUT_LABELS: Record<string, string> = {
  "board.self": "Your snake",
  "board.enemy": "Opponent",
  "board.food": "Food",
  "board.walls": "Walls",
  "board.trail": "Your trail",
  extras: "Extras",
};

/* The visible body of a layer node, with no React Flow in it.

   The canvas node and the drag ghost both render this, so a layer being dragged is the same
   shape as the layer that lands - including its title, which is what tells you whether you
   picked Dense 64 or Dense 128 before you commit to the drop. */
function GraphNodeBody({
  node,
  selected,
  handles,
  issues = [],
}: {
  node: NodeData;
  selected?: boolean;
  handles?: boolean;
  issues?: NodeIssue[];
}) {
  const isInput = node.kind === "input";
  const isOutput = node.kind === "output";

  /* A node is broken if anything is wrong with it, and only the offending end is painted:
     a layer missing its input should not look like its output is broken too. */
  const inError = issues.some((issue) => issue.side === "in" || issue.side === "block");
  const outError = issues.some((issue) => issue.side === "out" || issue.side === "block");
  const broken = issues.length > 0 || Boolean(node.error);

  return (
    <div
      className={`graph-node${broken ? " is-broken" : ""}${node.error ? " is-error" : ""}`}
      style={{ outline: selected ? "2px solid var(--accent)" : "none" }}
    >
      {inError ? <div className="graph-node__side graph-node__side--in" /> : null}
      {outError ? <div className="graph-node__side graph-node__side--out" /> : null}
      {handles && !isInput && <Handle type="target" position={Position.Left} />}
      <div className="graph-node__kind">
        {isInput ? "input" : isOutput ? "output" : node.kind}
      </div>
      <div className="graph-node__title">
        {isInput
          ? node.input === "extras"
            ? `Extras (${(node.config.fields as string[] | undefined)?.length ?? 10})`
            : INPUT_LABELS[node.input ?? ""] ?? node.input
          : isOutput
            ? "Direction scores"
            : describe(node)}
      </div>
      {node.shape && <div className="graph-node__shape">{node.shape}</div>}
      {/* The server's shape error keeps its own line; local wiring issues are shown as the
          first one here, since the canvas has room for a hint and not a list. */}
      {node.error ? (
        <div className="graph-node__error">{node.error}</div>
      ) : issues.length ? (
        <div className="graph-node__error">{issues[0].message}</div>
      ) : null}
      {handles && !isOutput && <Handle type="source" position={Position.Right} />}
    </div>
  );
}

function GraphNode({ id, data, selected }: NodeProps) {
  return (
    <GraphNodeBody
      node={data as unknown as NodeData}
      selected={selected}
      handles
      issues={liveIssues.get(id) ?? []}
    />
  );
}

function describe(node: NodeData): string {
  if (node.kind === "linear") return `Dense ${node.config.units ?? ""}`;
  if (node.kind === "conv2d")
    return `Conv ${node.config.filters ?? ""}×${node.config.kernel ?? ""}`;
  return node.kind;
}

const nodeTypes = { snake: GraphNode };

function asConfig(value: unknown): Record<string, ConfigValue> {
  if (!value || typeof value !== "object") return {};
  const out: Record<string, ConfigValue> = {};
  for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
    if (typeof item === "number" || typeof item === "string") out[key] = item;
    // The extras input stores its chosen field ids as a list. Losing it here would make every
    // save quietly reset the selection to the legacy ten.
    else if (Array.isArray(item) && item.every((entry) => typeof entry === "string")) {
      out[key] = item.map(String);
    }
  }
  return out;
}

function toFlow(definition: GraphDefinition): { nodes: Node[]; edges: Edge[] } {
  // Position by connectivity, not by array order: inputs left, output right, each node
  // one column right of its deepest parent.
  const positions = layoutGraph(
    definition.nodes.map((node) => ({ id: node.id, kind: node.kind })),
    definition.edges.map((edge) => ({ from: edge.from, to: edge.to })),
  );

  const nodes: Node[] = definition.nodes.map((node) => ({
    id: node.id,
    type: "snake",
    position: node.position ?? positions.get(node.id) ?? { x: 40, y: 40 },
    data: {
      kind: node.kind,
      input: node.input,
      config: asConfig(node.config),
    } satisfies NodeData,
  }));
  const edges: Edge[] = definition.edges.map((edge, index) => ({
    id: `e${index}-${edge.from}-${edge.to}`,
    source: edge.from,
    target: edge.to,
    animated: false,
  }));
  return { nodes, edges };
}

function toDefinition(nodes: Node[], edges: Edge[]): GraphDefinition {
  const kinds = new Map<string, NodeData>();
  nodes.forEach((node) => {
    kinds.set(node.id, node.data as unknown as NodeData);
  });

  // Multiple edges between the same pair carry an explicit slot, so a Concatenate
  // keeps a stable input order and a duplicated branch is not silently merged.
  const slots = new Map<string, number>();
  const definitionEdges = edges.map((edge) => {
    const key = `${edge.target}`;
    const slot = slots.get(key) ?? 0;
    slots.set(key, slot + 1);
    return { from: edge.source, to: edge.target, slot };
  });

  return {
    version: 1,
    nodes: nodes.map((node) => {
      const data = kinds.get(node.id)!;
      return {
        id: node.id,
        kind: data.kind,
        ...(data.input ? { input: data.input } : {}),
        config: data.config,
        // Saved so the canvas comes back exactly as it was left. Without this every
        // reload re-derived the layout and threw away every block the user positioned.
        position: { x: Math.round(node.position.x), y: Math.round(node.position.y) },
      };
    }),
    edges: definitionEdges,
  };
}

function Builder() {
  const { id } = useParams();
  const modelId = Number(id);
  const [model, setModel] = useState<ModelSummary | null>(null);
  const palette = usePaletteDrag();
  const [shareText, setShareText] = useState<string | null>(null);
  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [graphError, setGraphError] = useState<{
    node_id: string | null;
    message: string;
  } | null>(null);
  const [warnings, setWarnings] = useState<Array<{ node_id: string; message: string }>>([]);
  const [saved, setSaved] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const { fitView } = useReactFlow();

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [summary, graph] = await Promise.all([
          api.model(modelId),
          api.graph(modelId),
        ]);
        if (cancelled) return;
        setModel(summary);
        const flow = toFlow(graph.definition);
        setNodes(flow.nodes);
        setEdges(flow.edges);
        await validate(graph.definition);
      } catch (caught) {
        if (!cancelled)
          setError(caught instanceof Error ? caught.message : String(caught));
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelId]);

  const validate = useCallback(
    async (definition: GraphDefinition) => {
      try {
        const result = await api.validateGraph(modelId, definition);
        const shapes = result.shapes ?? {};
        setNodes((current) =>
          current.map((node) => ({
            ...node,
            data: {
              ...node.data,
              shape: shapes[node.id],
              error:
                result.error && result.error.node_id === node.id
                  ? result.error.message
                  : undefined,
            },
          })),
        );
        setGraphError(result.error);
        setWarnings(result.warnings ?? []);
      } catch (caught) {
        setGraphError({
          node_id: null,
          message: caught instanceof Error ? caught.message : String(caught),
        });
      }
    },
    [modelId, setNodes],
  );

  // Shapes follow every edit, not just a save: a beginner should never have to press a
  // button to find out a connection is wrong. The signature guard stops the shape results
  // (which also update nodes) from retriggering validation forever.


  /* Fit once when a graph first loads. Not on every edit: dropping a block used to refit
     the whole canvas, which on a large graph throws the view out and hides what was just
     placed. After the first fit the viewport belongs to the user. */
  const fitted = useRef(false);
  useEffect(() => {
    if (fitted.current || !nodes.length) return;
    /* Latch only once the fit has actually run. Marking it before the timer fires meant a
       second node update within the delay cancelled the timer and left the graph unfitted
       for the life of the page. */
    const timer = setTimeout(() => {
      fitted.current = true;
      void fitView({ padding: 0.12, minZoom: 0.25, maxZoom: 1 });
    }, 260);
    return () => clearTimeout(timer);
  }, [nodes.length, fitView]);

  const lastValidated = useRef<string>("");
  useEffect(() => {
    if (nodes.length === 0) return;
    const definition = toDefinition(nodes, edges);
    const signature = JSON.stringify({
      n: definition.nodes.map((n) => [n.id, n.kind, n.input ?? "", n.config]),
      e: definition.edges.map((e) => [e.from, e.to, e.slot]),
    });
    if (signature === lastValidated.current) return;
    const timer = setTimeout(() => {
      lastValidated.current = signature;
      void validate(definition);
    }, 300);
    return () => clearTimeout(timer);
  }, [nodes, edges, validate]);

  /* Undo, redo, copy, cut, paste, select-all and delete come from the shared canvas hook,
     so both editors support the same bindings by construction. */
  /* The definition drives two things that must agree: the cost readout and the per-node
     issue list. Building it once per render keeps them consistent and saves a pass. */
  const currentDefinition = useMemo(() => toDefinition(nodes, edges), [nodes, edges]);
  const nodeIssues = useMemo(
    () =>
      issuesByNode(
        graphIssues(
          currentDefinition,
          Object.fromEntries(
            nodes.map((node) => [node.id, (node.data as unknown as NodeData).shape ?? ""]),
          ),
        ),
      ),
    [currentDefinition, nodes],
  );
  liveIssues = nodeIssues;

  /* Releasing a dragged node outside the canvas puts it back where it started. */
  const dragGuard = useNodeDragGuard(setNodes);

  const canvas = useCanvasEditing({
    nodes,
    edges,
    setNodes,
    setEdges,
    onStatus: (message) => setSaved(message),
  });
  const { selectedIds, setSelectedIds, selectedEdgeId, setSelectedEdgeId } = canvas;
  const [extrasCatalogue, setExtrasCatalogue] = useState<
    Array<{ id: string; label: string; group: string; kind: string; help: string }>
  >([]);

  async function importString() {
    const text = await readText();
    if (text === null) return;
    try {
      const graph = decodeGraph(text);
      const imported: Node[] = graph.nodes.map((node) => ({
        id: node.id,
        type: "snake",
        position: { x: node.x, y: node.y },
        data: { kind: node.kind, config: node.config } as never,
      }));
      const importedEdges: Edge[] = graph.edges.map((edge, index) => ({
        id: `e${index}-${edge.from}-${edge.to}`,
        source: edge.from,
        sourceHandle: edge.fromPort,
        target: edge.to,
        targetHandle: edge.toPort,
      }));
      canvas.history.commit(nodes, edges);
      setNodes(imported);
      setEdges(importedEdges);
      canvas.history.adopt(imported, importedEdges);
      setSaved(`imported ${imported.length} nodes`);
      setTimeout(() => void fitView({ padding: 0.12, minZoom: 0.25 }), 120);
    } catch (caught) {
      setError(
        caught instanceof GraphStringError
          ? caught.message
          : `could not import: ${caught instanceof Error ? caught.message : String(caught)}`,
      );
    }
  }

  async function exportString() {
    const text = encodeGraph(
      nodesToExport(nodes, edges, "model-graph", undefined, (node) => {
        const data = node.data as unknown as NodeData;
        return { kind: data.kind, config: data.config as Record<string, unknown> };
      }),
    );
    setShareText(text);
    const copied = await copyText(text);
    setSaved(copied ? "graph string copied" : "graph string ready to copy");
  }

  const onConnect = useCallback(
    (connection: Connection) => {
      // No structural rules here: any output may feed any input. Shape problems are
      // reported as a badge on the node, never as a refused edit.
      setEdges((current) => addEdge({ ...connection, id: crypto.randomUUID() }, current));

      /* A Concatenate defaults to the axis its inputs imply. Stacking boards is axis 0 and
         joining vectors is -1, and picking the wrong one is the mistake that builds a valid
         graph that plays badly: boards glued at the seam look like an image and are not one.
         Only an untouched default is replaced, so a deliberate choice survives new wires. */
      const target = nodes.find((node) => node.id === connection.target);
      if (!target) return;
      const data = target.data as unknown as NodeData;
      if (data.kind !== "concat" || Number(data.config.axis ?? -1) !== -1) return;
      const sourceShape = (nodes.find((node) => node.id === connection.source)?.data as
        | unknown as NodeData
        | undefined)?.shape;
      const rank = sourceShape ? sourceShape.split("×").length : 0;
      if (rank < 3) return;
      setNodes((current) =>
        current.map((node) =>
          node.id === target.id
            ? {
                ...node,
                data: {
                  ...node.data,
                  config: { ...((node.data as unknown as NodeData).config ?? {}), axis: 0 },
                },
              }
            : node,
        ),
      );
    },
    [nodes, setEdges, setNodes],
  );

  function addNode(
    kind: string,
    defaults?: Record<string, number | string>,
    at?: { x: number; y: number },
  ) {
    /* An input arrives with the input it is in `config.input`: the palette drags them like any
       other block, and one kind has to cover six nodes. The id is derived from the input so a
       second drop of the same one replaces nothing and adds nothing. */
    const inputName = kind === "input" ? String(defaults?.input ?? "") : "";
    if (kind === "input" && !inputName) return;
    const id = inputName ? inputName.replace(/\./g, "-") : `${kind}-${Math.random().toString(36).slice(2, 7)}`;
    if (inputName && nodes.some((node) => node.id === id)) return;
    const config: Record<string, ConfigValue> = {};
    if (kind === "input" && inputName !== "extras") {
      // Board inputs carry no configuration; extras carries its field list in `data`.
    }
    const position = at ?? { x: 260, y: 80 + nodes.length * 30 };
    const next = [
      ...nodes,
      {
        id,
        type: "snake",
        position,
        data: inputName
          ? ({ kind: "input", input: inputName, config } satisfies NodeData)
          : ({ kind, config: (defaults ?? {}) as Record<string, ConfigValue> } satisfies NodeData),
      } as Node,
    ];
    canvas.history.commit(nodes, edges);
    setNodes(next);
    canvas.history.adopt(next, edges);
    setSelected(id);
  }

  function tidy() {
    /* Only the wired-up part is laid out. An orphan has no place in the flow, so moving it
       loses where the user put it and makes the tidy-up look like it scrambled the canvas. */
    const positions = tidyPositions(
      nodes,
      edges,
      (node) => (node.data as unknown as NodeData).kind,
    );
    canvas.history.commit(nodes, edges);
    setNodes((current) =>
      current.map((node) => ({
        ...node,
        position: positions.get(node.id) ?? node.position,
      })),
    );
    setTimeout(() => void fitView({ padding: 0.12, minZoom: 0.25 }), 120);
  }

  function removeSelected() {
    if (!selected) return;
    setNodes((current) => current.filter((node) => node.id !== selected));
    setEdges((current) =>
      current.filter((edge) => edge.source !== selected && edge.target !== selected),
    );
    setSelected(null);
  }

  function patchConfig(key: string, value: ConfigValue) {
    if (!selected) return;
    setNodes((current) =>
      current.map((node) =>
        node.id === selected
          ? {
              ...node,
              data: {
                ...node.data,
                config: {
                  ...((node.data as unknown as NodeData).config ?? {}),
                  [key]: value,
                },
              },
            }
          : node,
      ),
    );
  }

  const board = model?.training?.board ?? { width: 20, height: 20 };

  /* The extras catalogue, from the server. Fetched once: the ids are part of the tensor
     contract, and a copy in this file is how the old width of 10 ended up in six places. */
  useEffect(() => {
    let live = true;
    void (async () => {
      try {
        const response = await fetch("/api/public/spec", {
          headers: { accept: "application/json" },
        });
        if (!response.ok) return;
        const body = await response.json();
        if (live && Array.isArray(body.extras_catalogue)) setExtrasCatalogue(body.extras_catalogue);
      } catch (error) {
        // No catalogue means no checkboxes, and the graph keeps whatever fields it had. The
        // server refuses a graph naming a field it does not know, so nothing is lost silently.
        void error;
      }
    })();
    return () => {
      live = false;
    };
  }, []);

  /* Saving opens the dialog. The dialog measures the graph and only then lets it be stored -
     see `SaveGraphDialog` for why the measurement, not an arithmetic cap, is the gate. */
  const [saveOpen, setSaveOpen] = useState(false);

  async function save() {
    setBusy(true);
    setError(null);
    try {
      const definition = toDefinition(nodes, edges);
      await api.saveGraph(modelId, definition);
      await validate(definition);
      setSaved(new Date().toLocaleTimeString());
      setSaveOpen(false);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }


  const selectedNode = useMemo(
    () => nodes.find((node) => node.id === selected) ?? null,
    [nodes, selected],
  );
  const selectedData = selectedNode
    ? (selectedNode.data as unknown as NodeData)
    : null;
  const help = selectedData ? helpFor(selectedData.kind, selectedData.input) : null;

  return (
    <div className="graph-page">
      {/* Offscreen previews. The drag image is one of these, so the ghost under the cursor
          is a full layer node rather than the palette button's label. */}
      <div aria-hidden>
        {CATALOGUE.map((item) => (
          <GhostNode key={item.kind} kind={item.kind}>
            <GraphNodeBody
              node={{ kind: item.kind, config: asConfig(item.defaults) }}
            />
          </GhostNode>
        ))}
        {Object.keys(INPUT_LABELS).map((input) => (
          <GhostNode key={`input:${input}`} kind={`input:${input}`}>
            <GraphNodeBody node={{ kind: "input", input, config: {} }} />
          </GhostNode>
        ))}
      </div>

      {menu && (
        <ContextMenu
          x={menu.x}
          y={menu.y}
          blocks={CATALOGUE.map((item) => ({
            kind: item.kind,
            label: item.label,
            category: item.category,
          }))}
          selection={
            selectedIds.length
              ? {
                  count: selectedIds.length,
                  onCopy: () => {
                    const count = copySelection(nodes, edges, selectedIds);
                    setSaved(`copied ${count} node(s)`);
                  },
                  onCut: () => {
                    const count = copySelection(nodes, edges, selectedIds);
                    const doomed = new Set(selectedIds);
                    const nextNodes = nodes.filter((node) => !doomed.has(node.id));
                    const nextEdges = edges.filter(
                      (edge) => !doomed.has(edge.source) && !doomed.has(edge.target),
                    );
                    canvas.history.commit(nodes, edges);
                    setNodes(nextNodes);
                    setEdges(nextEdges);
                    canvas.history.adopt(nextNodes, nextEdges);
                    setSaved(`cut ${count} node(s)`);
                  },
                  onDelete: () => {
                    const doomed = new Set(selectedIds);
                    const nextNodes = nodes.filter((node) => !doomed.has(node.id));
                    const nextEdges = edges.filter(
                      (edge) => !doomed.has(edge.source) && !doomed.has(edge.target),
                    );
                    canvas.history.commit(nodes, edges);
                    setNodes(nextNodes);
                    setEdges(nextEdges);
                    canvas.history.adopt(nextNodes, nextEdges);
                  },
                  onDuplicate: () => {
                    const count = copySelection(nodes, edges, selectedIds);
                    if (!count) return;
                    const pasted = pasteClipboard();
                    if (!pasted) return;
                    const nextNodes = [...nodes, ...pasted.nodes];
                    const nextEdges = [...edges, ...pasted.edges];
                    canvas.history.commit(nodes, edges);
                    setNodes(nextNodes);
                    setEdges(nextEdges);
                    canvas.history.adopt(nextNodes, nextEdges);
                  },
                }
              : null
          }
          onInsert={(kind) => {
            const item = CATALOGUE.find((entry) => entry.kind === kind);
            addNode(kind, item?.defaults);
          }}
          onClose={() => setMenu(null)}
        />
      )}

      <div className="row row--between">
        <div>
          <h1>{model?.name ?? "Graph"}</h1>
          <p className="muted">
            Wire freely. Only tensor shapes are checked, and only when you save.
          </p>
        </div>
        <div className="row">
          <span className="muted">
            {saved ? `training graph saved ${saved}` : "unsaved"}
          </span>
          <CostReadout definition={currentDefinition} />
          <button onClick={tidy} title="Re-arrange the blocks from scratch">
            Re-format
          </button>
          <button
            onClick={() => void fitView({ padding: 0.12, minZoom: 0.25 })}
            title="Fit the whole graph in view"
          >
            Fit view
          </button>
          <button
            disabled={!canvas.history.canUndo}
            title="Undo (Ctrl+Z)"
            onClick={canvas.undo}
          >
            Undo
          </button>
          <button
            disabled={!canvas.history.canRedo}
            title="Redo (Ctrl+Shift+Z)"
            onClick={canvas.redo}
          >
            Redo
          </button>
          <button
            disabled={!selectedIds.length}
            title="Copy the selected nodes (Ctrl+C)"
            onClick={() => {
              const count = copySelection(nodes, edges, selectedIds);
              setSaved(`copied ${count}`);
            }}
          >
            Copy{selectedIds.length ? ` (${selectedIds.length})` : ""}
          </button>
          <button
            disabled={clipboardSize() === 0}
            title="Paste (Ctrl+V)"
            onClick={() => {
              const pasted = pasteClipboard();
              if (!pasted) return;
              const nextNodes = [...nodes, ...pasted.nodes];
              const nextEdges = [...edges, ...pasted.edges];
              canvas.history.commit(nodes, edges);
              setNodes(nextNodes);
              setEdges(nextEdges);
              canvas.history.adopt(nextNodes, nextEdges);
            }}
          >
            Paste
          </button>
          <button
            disabled={!selectedEdgeId}
            className="danger"
            title="Remove the selected wire"
            onClick={() => {
              if (!selectedEdgeId) return;
              canvas.history.commit(nodes, edges);
              const next = edges.filter((edge) => edge.id !== selectedEdgeId);
              setEdges(next);
              canvas.history.adopt(nodes, next);
              setSelectedEdgeId(null);
              setSaved("removed one wire");
            }}
          >
            Cut wire
          </button>
          <button
            disabled={!selectedIds.length}
            className="danger"
            title="Delete the selected blocks"
            onClick={() => {
              const doomed = new Set(selectedIds);
              const nextNodes = nodes.filter((node) => !doomed.has(node.id));
              const nextEdges = edges.filter(
                (edge) => !doomed.has(edge.source) && !doomed.has(edge.target),
              );
              canvas.history.commit(nodes, edges);
              setNodes(nextNodes);
              setEdges(nextEdges);
              canvas.history.adopt(nextNodes, nextEdges);
              setSelectedIds([]);
              setSaved(`deleted ${doomed.size} block(s)`);
            }}
          >
            Delete
          </button>
          <button onClick={() => void exportString()}>Share string</button>
          <button onClick={() => void importString()}>Import string</button>
          <button onClick={() => addNode("output", {})}>+ Output</button>
          <button
            className="primary"
            onClick={() => setSaveOpen(true)}
            disabled={busy}
            title="Saves the training graph. What the public plays changes only from the model page."
          >
            Save training graph
          </button>
        </div>
      </div>

      <SaveGraphDialog
        open={saveOpen}
        busy={busy}
        definition={currentDefinition}
        modelId={modelId}
        onClose={() => setSaveOpen(false)}
        onSave={() => void save()}
      />

      {error && <div className="error">{error}</div>}

      {shareText && (
        <div className="panel" style={{ marginBottom: "0.5rem" }}>
          <div className="row row--between" style={{ marginBottom: "0.25rem" }}>
            <strong style={{ fontSize: "0.72rem" }}>Graph string</strong>
            <button className="small" onClick={() => setShareText(null)}>Close</button>
          </div>
          <textarea
            readOnly
            value={shareText}
            onFocus={(event) => event.currentTarget.select()}
            style={{ width: "100%", height: 58, fontFamily: "monospace", fontSize: "0.68rem" }}
          />
        </div>
      )}
      {graphError && (
        <div className="error">
          {graphError.node_id ? `[${graphError.node_id}] ` : ""}
          {graphError.message}
        </div>
      )}
      {!graphError && warnings.length > 0 && (
        <div className="notice">
          {warnings.map((warning) => (
            <div key={warning.node_id}>
              <strong>[{warning.node_id}]</strong> {warning.message}
            </div>
          ))}
        </div>
      )}

      <GraphShell
        nodes={nodes}
        edges={edges}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        nodeTypes={nodeTypes}
        onNodeClick={setSelected}
        onSelectionChange={(nodeIds, edgeIds) => {
          /* See the note in RewardBuilder: a fresh array here re-renders on every store
             update and the editor dies on a maximum update depth. */
          setSelectedIds((previous) =>
            previous.length === nodeIds.length &&
            previous.every((id, index) => id === nodeIds[index])
              ? previous
              : nodeIds,
          );
          setSelectedEdgeId(edgeIds.length === 1 ? edgeIds[0] : null);
        }}
        onDropBlock={(kind, config, at) =>
          addNode(kind, (config ?? {}) as Record<string, number | string>, at)
        }
        onContextMenu={(at) => setMenu(at)}
        onNodeDragStart={dragGuard.onNodeDragStart}
        onNodeDragStop={dragGuard.onNodeDragStop}
        toolbar={null}
        palette={({ start }) => (
          <>
          <div className="muted" style={{ fontSize: "0.65rem" }}>
            Inputs
          </div>
          {Object.entries(INPUT_LABELS).map(([input, label]) => (
            /* Draggable as well as clickable. Inputs were the only palette entries that could
               not be dragged, which read as "this block is different" when it is not: it lands
               on the canvas the same way and can be placed where the wiring will go. */
            <button
              key={input}
              draggable
              onDragStart={(event) =>
                start(event, { kind: "input", config: { input } })
              }
              onDragEnd={palette.end}
              style={{ cursor: "grab" }}
              title="Drag onto the canvas, or click to add it"
              onClick={() => addNode("input", { input })}
            >
              {label}
            </button>
          ))}

          <div className="muted" style={{ fontSize: "0.65rem", marginTop: "0.5rem" }}>
            Layers
          </div>
          {CATALOGUE.map((item) => (
            <button
              key={item.kind}
              draggable
              onDragStart={(event) =>
                start(event, { kind: item.kind, config: item.defaults })
              }
              onDragEnd={palette.end}
              style={{ cursor: "grab" }}
              title="Drag onto the canvas to add it"
            >
              {item.label}
            </button>
          ))}

          <div className="muted" style={{ fontSize: "0.65rem", marginTop: "0.5rem" }}>
            Output
          </div>
          <button
            draggable
            onDragStart={(event) => palette.start(event, { kind: "output" })}
            onDragEnd={palette.end}
            style={{ cursor: "grab" }}
            title="Drag onto the canvas to add it"
          >
            Direction scores
          </button>
          </>
        )}
        inspector={
          <>
          <div className="row row--between" style={{ marginBottom: "0.5rem" }}>
            <strong style={{ fontSize: "0.7rem" }}>Inspector</strong>
            {selectedNode && (
              <button className="small danger" onClick={removeSelected}>
                Remove
              </button>
            )}
          </div>

          {!selectedData ? (
            <p className="muted" style={{ fontSize: "0.75rem" }}>
              Select a node to see what it expects and what it produces. Connect an output
              to any input - including an activation straight onto the board.
            </p>
          ) : (
            <div>
              <p className="muted" style={{ fontSize: "0.7rem" }}>
                {selectedData.kind}
                {selectedData.shape ? ` · ${selectedData.shape}` : ""}
              </p>

              {help && (
                <div className="node-help">
                  <p className="node-help__line">
                    <span>takes</span> {fillBoard(help.wants, board.width, board.height)}
                  </p>
                  <p className="node-help__line">
                    <span>makes</span> {fillBoard(help.produces, board.width, board.height)}
                  </p>
                  {help.notes?.map((note) => (
                    <p className="node-help__note" key={note}>
                      {fillBoard(note, board.width, board.height)}
                    </p>
                  ))}
                </div>
              )}

              {selectedData.error && (
                <div className="error" style={{ marginTop: "0.5rem", fontSize: "0.7rem" }}>
                  {selectedData.error}
                </div>
              )}

              {/* Concatenate is a choice between four pictures, not a tensor axis. The axis is
                  still what the graph stores; a dropdown is what a reader can pick. */}
              {selectedData.kind === "concat" && (
                <label className="field" style={{ marginBottom: "0.5rem" }}>
                  Mode
                  <select
                    value={String(selectedData.config.axis ?? -1)}
                    onChange={(event) => patchConfig("axis", Number(event.target.value))}
                  >
                    <option value="0">Stack board layers (axis 0)</option>
                    <option value="-1">Join flat lists (axis -1)</option>
                    <option value="2">Stitch side by side (axis 2, advanced)</option>
                    <option value="1">Stitch top to bottom (axis 1, advanced)</option>
                  </select>
                </label>
              )}

              {Object.entries(selectedData.config ?? {})
                .filter(([, value]) => !Array.isArray(value))
                .filter(([key]) => !(selectedData.kind === "concat" && key === "axis"))
                .map(([key, value]) => (
                  <label className="field" key={key} style={{ marginBottom: "0.5rem" }}>
                    {key}
                    <input
                      type={typeof value === "number" ? "number" : "text"}
                      value={String(value)}
                      onChange={(event) =>
                        patchConfig(
                          key,
                          typeof value === "number"
                            ? Number(event.target.value)
                            : event.target.value,
                        )
                      }
                    />
                  </label>
                ))}
              {/* The extras input: one checkbox per field, and the output order written out.

                  The list is stored in CATALOGUE order, never in the order boxes were ticked.
                  A graph is hashed over its config, so click order would otherwise produce two
                  different hashes - and two different networks - for the same set of ticks. */}
              {selectedData.kind === "input" && selectedData.input === "extras" && (
                <div style={{ marginTop: "0.35rem" }}>
                  {(() => {
                    const chosen = (selectedData.config.fields as string[] | undefined) ?? [];
                    const ordered = extrasCatalogue.filter((field) => chosen.includes(field.id));
                    const toggle = (id: string, on: boolean) => {
                      const next = new Set(chosen);
                      if (on) next.add(id);
                      else next.delete(id);
                      patchConfig(
                        "fields",
                        extrasCatalogue.filter((field) => next.has(field.id)).map((f) => f.id),
                      );
                    };
                    return (
                      <>
                        <div className="row row--between" style={{ marginBottom: "0.25rem" }}>
                          <strong style={{ fontSize: "0.7rem" }}>Fields</strong>
                          <span className="muted" style={{ fontSize: "0.65rem" }}>
                            {ordered.length} number{ordered.length === 1 ? "" : "s"}
                          </span>
                        </div>
                        {extrasCatalogue.length === 0 ? (
                          <p className="muted" style={{ fontSize: "0.7rem", margin: 0 }}>
                            The catalogue did not load, so this graph keeps the fields it
                            already names.
                          </p>
                        ) : null}
                        {/* Grouped in catalogue order, with the groups read from the catalogue
                            itself: a literal list here hides every group added later, and the
                            Loop fields were invisible for exactly that reason. */}
                        {[...new Set(extrasCatalogue.map((item) => item.group))].map((group) => {
                          const fields = extrasCatalogue.filter((item) => item.group === group);
                          if (!fields.length) return null;
                          return (
                            <div key={group} style={{ marginBottom: "0.35rem" }}>
                              <div className="muted" style={{ fontSize: "0.62rem" }}>
                                {group}
                              </div>
                              {fields.map((field) => (
                                <label
                                  key={field.id}
                                  className="row"
                                  style={{ gap: "0.4rem", fontSize: "0.72rem" }}
                                  title={field.help}
                                >
                                  <input
                                    type="checkbox"
                                    style={{ width: "auto" }}
                                    checked={chosen.includes(field.id)}
                                    onChange={(event) => toggle(field.id, event.target.checked)}
                                  />
                                  {field.label}
                                </label>
                              ))}
                            </div>
                          );
                        })}
                        {ordered.length ? (
                          <div
                            className="muted"
                            style={{ fontSize: "0.62rem", marginTop: "0.35rem", lineHeight: 1.4 }}
                            title="The order the numbers arrive in, whatever order you ticked them"
                          >
                            {ordered
                              .map((field, at) => `${at}: ${field.id}`)
                              .join(" · ")}
                          </div>
                        ) : (
                          <p className="error" style={{ fontSize: "0.7rem", margin: 0 }}>
                            Tick at least one field: an empty extras input has no shape.
                          </p>
                        )}
                      </>
                    );
                  })()}
                </div>
              )}

              {selectedData.kind === "linear" && !("units" in (selectedData.config ?? {})) && (
                <button className="small" onClick={() => patchConfig("units", 64)}>
                  Add units
                </button>
              )}
            </div>
          )}
          </>
        }
      />
    </div>
  );
}

export function GraphBuilder() {
  return (
    <ReactFlowProvider>
      <Builder />
    </ReactFlowProvider>
  );
}
