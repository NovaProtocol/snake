import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import {
  addEdge,
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MiniMap,
  Position,
  ReactFlow,
  ReactFlowProvider,
  SelectionMode,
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
import { useHistory, copySelection, pasteClipboard, clipboardSize } from "../graphKit/history";
import { usePaletteDrag, readDrop, dropPosition } from "../graphKit/drag";
import { encodeGraph, decodeGraph, copyText, readText, nodesToExport, GraphStringError } from "../graphKit/share";
import { ContextMenu } from "../components/ContextMenu";
import { layoutGraph } from "../graphLayout";

interface NodeData extends Record<string, unknown> {
  kind: string;
  input?: string;
  config: Record<string, number | string>;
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

const INPUT_LABELS: Record<string, string> = {
  "board.self": "Your snake",
  "board.enemy": "Opponent",
  "board.food": "Food",
  "board.head": "Your head",
  "board.walls": "Walls",
  extras: "Extras (10)",
};

function GraphNode({ data, selected }: NodeProps) {
  const node = data as unknown as NodeData;
  const isInput = node.kind === "input";
  const isOutput = node.kind === "output";

  return (
    <div
      className={`graph-node${node.error ? " is-error" : ""}`}
      style={{ outline: selected ? "2px solid var(--accent)" : "none" }}
    >
      {!isInput && <Handle type="target" position={Position.Left} />}
      <div className="graph-node__kind">
        {isInput ? "input" : isOutput ? "output" : node.kind}
      </div>
      <div className="graph-node__title">
        {isInput
          ? INPUT_LABELS[node.input ?? ""] ?? node.input
          : isOutput
            ? "Direction scores"
            : describe(node)}
      </div>
      {node.shape && <div className="graph-node__shape">{node.shape}</div>}
      {node.error && <div className="graph-node__error">{node.error}</div>}
      {!isOutput && <Handle type="source" position={Position.Right} />}
    </div>
  );
}

function describe(node: NodeData): string {
  if (node.kind === "linear") return `Dense ${node.config.units ?? ""}`;
  if (node.kind === "conv2d")
    return `Conv ${node.config.filters ?? ""}×${node.config.kernel ?? ""}`;
  return node.kind;
}

const nodeTypes = { snake: GraphNode };

function asConfig(value: unknown): Record<string, number | string> {
  if (!value || typeof value !== "object") return {};
  const out: Record<string, number | string> = {};
  for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
    if (typeof item === "number" || typeof item === "string") out[key] = item;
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
    position: positions.get(node.id) ?? { x: 40, y: 40 },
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
      };
    }),
    edges: definitionEdges,
  };
}

function Builder() {
  const { id } = useParams();
  const modelId = Number(id);
  const [model, setModel] = useState<ModelSummary | null>(null);
  const history = useHistory();
  const palette = usePaletteDrag();
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [shareText, setShareText] = useState<string | null>(null);
  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [graphError, setGraphError] = useState<{
    node_id: string | null;
    message: string;
  } | null>(null);
  const [warnings, setWarnings] = useState<Array<{ node_id: string; message: string }>>([]);
  const [saved, setSaved] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const { fitView, screenToFlowPosition, getViewport } = useReactFlow();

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
    fitted.current = true;
    const timer = setTimeout(() => {
      void fitView({ padding: 0.12, minZoom: 0.25, maxZoom: 1 });
    }, 120);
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

  /* Undo, redo, copy, paste and delete. Bound to the document: a canvas does not reliably
     hold focus, and the shortcuts should work wherever the pointer last was. */
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(
        (event.target as HTMLElement)?.tagName ?? "",
      );
      if (typing) return;
      const mod = event.ctrlKey || event.metaKey;
      if (!mod) return;

      if (event.key.toLowerCase() === "z" && !event.shiftKey) {
        event.preventDefault();
        const previous = history.undo();
        if (previous) { setNodes(previous.nodes); setEdges(previous.edges); }
      } else if ((event.key.toLowerCase() === "z" && event.shiftKey) || event.key.toLowerCase() === "y") {
        event.preventDefault();
        const next = history.redo();
        if (next) { setNodes(next.nodes); setEdges(next.edges); }
      } else if (event.key === "Delete" || event.key === "Backspace") {
        if (selectedEdgeId) {
          event.preventDefault();
          history.commit(nodes, edges);
          const next = edges.filter((edge) => edge.id !== selectedEdgeId);
          setEdges(next);
          history.adopt(nodes, next);
          setSelectedEdgeId(null);
        } else if (selectedIds.length) {
          event.preventDefault();
          const doomed = new Set(selectedIds);
          const nextNodes = nodes.filter((node) => !doomed.has(node.id));
          const nextEdges = edges.filter(
            (edge) => !doomed.has(edge.source) && !doomed.has(edge.target),
          );
          history.commit(nodes, edges);
          setNodes(nextNodes);
          setEdges(nextEdges);
          history.adopt(nextNodes, nextEdges);
        }
      } else if (event.key.toLowerCase() === "a") {
        event.preventDefault();
        setSelectedIds(nodes.map((node) => node.id));
        setNodes((existing) => existing.map((node) => ({ ...node, selected: true })));
      } else if (event.key.toLowerCase() === "x") {
        const count = copySelection(nodes, edges, selectedIds);
        if (!count) return;
        event.preventDefault();
        const doomed = new Set(selectedIds);
        const nextNodes = nodes.filter((node) => !doomed.has(node.id));
        const nextEdges = edges.filter(
          (edge) => !doomed.has(edge.source) && !doomed.has(edge.target),
        );
        history.commit(nodes, edges);
        setNodes(nextNodes);
        setEdges(nextEdges);
        history.adopt(nextNodes, nextEdges);
        setSaved(`cut ${count} node(s)`);
      } else if (event.key.toLowerCase() === "c") {
        const count = copySelection(nodes, edges, selectedIds);
        if (count) setSaved(`copied ${count} node${count === 1 ? "" : "s"}`);
      } else if (event.key.toLowerCase() === "v") {
        const pasted = pasteClipboard();
        if (!pasted) return;
        event.preventDefault();
        const nextNodes = [...nodes, ...pasted.nodes];
        const nextEdges = [...edges, ...pasted.edges];
        history.commit(nodes, edges);
        setNodes(nextNodes);
        setEdges(nextEdges);
        history.adopt(nextNodes, nextEdges);
        setSaved(`pasted ${pasted.nodes.length} node(s)`);
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [history, nodes, edges, selectedIds, selectedEdgeId, setNodes, setEdges]);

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
      history.commit(nodes, edges);
      setNodes(imported);
      setEdges(importedEdges);
      history.adopt(imported, importedEdges);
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
    },
    [setEdges],
  );

  function addNode(
    kind: string,
    defaults?: Record<string, number | string>,
    at?: { x: number; y: number },
  ) {
    const id = `${kind}-${Math.random().toString(36).slice(2, 7)}`;
    const position = at ?? { x: 260, y: 80 + nodes.length * 30 };
    const next = [
      ...nodes,
      {
        id,
        type: "snake",
        position,
        data: { kind, config: defaults ?? {} } satisfies NodeData,
      } as Node,
    ];
    history.commit(nodes, edges);
    setNodes(next);
    history.adopt(next, edges);
    setSelected(id);
  }

  function tidy() {
    const positions = layoutGraph(
      nodes.map((node) => ({
        id: node.id,
        kind: (node.data as unknown as NodeData).kind,
      })),
      edges.map((edge) => ({ from: edge.source, to: edge.target })),
    );
    history.commit(nodes, edges);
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

  function patchConfig(key: string, value: number | string) {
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

  async function save() {
    setBusy(true);
    setError(null);
    try {
      const definition = toDefinition(nodes, edges);
      await api.saveGraph(modelId, definition);
      await validate(definition);
      setSaved(new Date().toLocaleTimeString());
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }


  const board = model?.training?.board ?? { width: 20, height: 20 };

  const selectedNode = useMemo(
    () => nodes.find((node) => node.id === selected) ?? null,
    [nodes, selected],
  );
  const selectedData = selectedNode
    ? (selectedNode.data as unknown as NodeData)
    : null;
  const help = selectedData ? helpFor(selectedData.kind, selectedData.input) : null;

  return (
    <div>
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
                    history.commit(nodes, edges);
                    setNodes(nextNodes);
                    setEdges(nextEdges);
                    history.adopt(nextNodes, nextEdges);
                    setSaved(`cut ${count} node(s)`);
                  },
                  onDelete: () => {
                    const doomed = new Set(selectedIds);
                    const nextNodes = nodes.filter((node) => !doomed.has(node.id));
                    const nextEdges = edges.filter(
                      (edge) => !doomed.has(edge.source) && !doomed.has(edge.target),
                    );
                    history.commit(nodes, edges);
                    setNodes(nextNodes);
                    setEdges(nextEdges);
                    history.adopt(nextNodes, nextEdges);
                  },
                  onDuplicate: () => {
                    const count = copySelection(nodes, edges, selectedIds);
                    if (!count) return;
                    const pasted = pasteClipboard();
                    if (!pasted) return;
                    const nextNodes = [...nodes, ...pasted.nodes];
                    const nextEdges = [...edges, ...pasted.edges];
                    history.commit(nodes, edges);
                    setNodes(nextNodes);
                    setEdges(nextEdges);
                    history.adopt(nextNodes, nextEdges);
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
            disabled={!history.canUndo}
            title="Undo (Ctrl+Z)"
            onClick={() => {
              const previous = history.undo();
              if (previous) { setNodes(previous.nodes); setEdges(previous.edges); }
            }}
          >
            Undo
          </button>
          <button
            disabled={!history.canRedo}
            title="Redo (Ctrl+Shift+Z)"
            onClick={() => {
              const next = history.redo();
              if (next) { setNodes(next.nodes); setEdges(next.edges); }
            }}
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
              history.commit(nodes, edges);
              setNodes(nextNodes);
              setEdges(nextEdges);
              history.adopt(nextNodes, nextEdges);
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
              history.commit(nodes, edges);
              const next = edges.filter((edge) => edge.id !== selectedEdgeId);
              setEdges(next);
              history.adopt(nodes, next);
              setSelectedEdgeId(null);
              setSaved("removed one wire");
            }}
          >
            Cut wire
          </button>
          <button onClick={() => void exportString()}>Share string</button>
          <button onClick={() => void importString()}>Import string</button>
          <button onClick={() => addNode("output", {})}>+ Output</button>
          <button
            className="primary"
            onClick={() => void save()}
            disabled={busy}
            title="Saves the training graph. What the public plays changes only from the model page."
          >
            Save training graph
          </button>
        </div>
      </div>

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

      <div className="graph-shell">
        <aside className="panel node-palette">
          <div className="muted" style={{ fontSize: "0.65rem" }}>
            Inputs
          </div>
          {Object.entries(INPUT_LABELS).map(([input, label]) => (
            <button
              key={input}
              onClick={() => {
                const nodeId = input.replace(/\./g, "-");
                if (nodes.some((node) => node.id === nodeId)) return;
                setNodes((current) => [
                  ...current,
                  {
                    id: nodeId,
                    type: "snake",
                    position: { x: 20, y: 60 + current.length * 60 },
                    data: { kind: "input", input, config: {} } satisfies NodeData,
                  },
                ]);
              }}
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
                palette.start(event, { kind: item.kind, config: item.defaults })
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
        </aside>

        <div className="graph-canvas">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            onNodeClick={(_, node) => setSelected(node.id)}
            onSelectionChange={(params) => {
              setSelectedIds(params.nodes.map((n) => n.id));
              setSelectedEdgeId(params.edges.length === 1 ? params.edges[0].id : null);
            }}
            onPaneContextMenu={(event) => {
              event.preventDefault();
              setMenu({ x: event.clientX, y: event.clientY });
            }}
            onNodeContextMenu={(event) => {
              event.preventDefault();
              setMenu({ x: event.clientX, y: event.clientY });
            }}
            onDragOver={(event) => {
              if (event.dataTransfer.types.includes("application/x-snake-block")) {
                event.preventDefault();
                event.dataTransfer.dropEffect = "copy";
              }
            }}
            onDrop={(event) => {
              event.preventDefault();
              const payload = readDrop(event);
              palette.end();
              if (!payload) return;
              addNode(
                payload.kind,
                payload.config as Record<string, number | string> | undefined,
                dropPosition(event, { screenToFlowPosition, getViewport } as never),
              );
            }}
            /* Factorio-style: plain left drag always pans. A selection box only exists
               while Ctrl or Cmd is held, so the common action never fights the rare one.
               Shift-drag also selects, for the habit. */
            selectionOnDrag={false}
            selectionMode={SelectionMode.Partial}
            selectionKeyCode={["Control", "Meta"]}
            panOnDrag={[0, 1, 2]}
            multiSelectionKeyCode={["Control", "Meta", "Shift"]}
            deleteKeyCode={["Delete", "Backspace"]}
            onEdgeClick={(_, edge) => setSelectedEdgeId(edge.id)}
            onPaneClick={() => setSelectedEdgeId(null)}
            nodeTypes={nodeTypes}
            fitView
            fitViewOptions={{ padding: 0.12, minZoom: 0.25, maxZoom: 1 }}
            minZoom={0.4}
            maxZoom={1.6}
            proOptions={{ hideAttribution: true }}
          >
            <Background variant={BackgroundVariant.Lines} gap={24} color="#161616" />
            <Controls showInteractive={false} />
            <MiniMap pannable zoomable nodeColor="#2a2a2a" maskColor="#00000099" />
          </ReactFlow>
        </div>

        <aside className="panel">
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
              to any input — including an activation straight onto the board.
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

              {Object.entries(selectedData.config ?? {}).map(([key, value]) => (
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
              {selectedData.kind === "linear" && !("units" in (selectedData.config ?? {})) && (
                <button className="small" onClick={() => patchConfig("units", 64)}>
                  Add units
                </button>
              )}
            </div>
          )}
        </aside>
      </div>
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
