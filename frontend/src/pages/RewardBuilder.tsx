import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { useAuth } from "../auth";
import { SaveDialog } from "../components/SaveDialog";
import { GhostNode } from "../components/GhostNode";
import { tidyPositions } from "../graphKit/tidy";
import { sameProgramName } from "../reward/naming";
import { GraphShell } from "../components/GraphShell";
import {
  Handle,
  Position,
  ReactFlowProvider,
  addEdge,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Connection,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";

import { api } from "../api";
import {
  type BlockInstance,
  type ProgramEdge,
  type RewardProgram,
  type ValueType,
  BLOCK_BY_KIND,
  BLOCKS,
  EXPECTED_REWARD_RANGE,
  PRESETS,
  SUBJECTS,
  fieldsFor,
  portRequirement,
  inputsOf,
  outputsOf,
  validateProgram,
  type PortSpec,
  type ProgramIssue,
} from "../reward/blocks";
import { evaluate } from "../reward/evaluate";
import { createSolo } from "../game/spawn";
import { copySelection, pasteClipboard, clipboardSize } from "../graphKit/history";
import { useCanvasEditing } from "../graphKit/editing";
import { usePaletteDrag, useNodeDragGuard } from "../graphKit/drag";
import { encodeGraph, decodeGraph, copyText, readText, nodesToExport, GraphStringError } from "../graphKit/share";
import { ContextMenu } from "../components/ContextMenu";

/* Reward-program editor.

   Deliberately the same canvas as the model graph: same three-column layout, same grid
   background, same node card treatment, same fit-on-mount behaviour. The two pages are the
   only graph editors in the app, so they should not feel like different products.

   Ports are typed, so a position cannot be wired into a multiplier and read as zero. */

const TYPE_COLOR: Record<ValueType, string> = {
  number: "#6ea8fe",
  position: "#f0b429",
  bool: "#63d471",
  areaList: "#c084fc",
  string: "#e879f9",
  board: "#38bdf8",
};

const TYPE_LABEL: Record<ValueType, string> = {
  number: "num",
  position: "pos",
  bool: "bool",
  areaList: "areas",
  board: "board",
  string: "text",
};

interface BlockData extends Record<string, unknown> {
  block: BlockInstance;
}

/* Current wiring, read while rendering rather than copied into every node. Copying it into
   node data meant a state write on every connection change, which re-ran the effect that
   wrote it: an infinite render loop. */
let liveEdges: ProgramEdge[] = [];
/* React Flow renders nodes through a component, so per-node errors have to reach it without
   being part of the node data (which is what gets serialised on save). A module-level map
   is the same trick already used for edges above, and is refreshed on every validation. */
let liveIssues = new Map<string, ProgramIssue[]>();

/* The body of a block, with no React Flow in it.

   Both the node on the canvas and the ghost that follows the cursor render this, so the
   thing being dragged is provably the same shape as the thing that lands. The handles are
   passed in because a real node needs interactive ones and a ghost must not have any - a
   `Handle` outside a flow silently renders nothing, which would have made the ghost a
   different height from the node. */
function BlockBody({
  block,
  selected,
  left,
  right,
  issues = [],
}: {
  block: BlockInstance;
  selected?: boolean;
  left?: (port: PortSpec) => ReactNode;
  right?: (port: PortSpec) => ReactNode;
  /** Problems with this block. A broken one is outlined red rather than removed. */
  issues?: ProgramIssue[];
}) {
  const spec = BLOCK_BY_KIND.get(block.kind);
  const inputs = inputsOf(block, liveEdges);
  const outputs = outputsOf(block);
  const isReward = block.kind === "reward";

  /* An error on one side turns that side red and leaves the other alone: a block missing its
     second input should not look like its output is also broken. A whole-block error paints
     the outline. */
  const inError = issues.some((issue) => issue.side === "in" || issue.side === "block");
  const outError = issues.some((issue) => issue.side === "out" || issue.side === "block");
  const broken = issues.length > 0;

  return (
    <div
      className={`graph-node reward-node${isReward ? " is-reward" : ""}${broken ? " is-broken" : ""}`}
      style={{ borderColor: selected ? "var(--accent)" : undefined }}
      data-broken={broken || undefined}
    >
      {inError ? <div className="graph-node__side graph-node__side--in" /> : null}
      {outError ? <div className="graph-node__side graph-node__side--out" /> : null}
      <div className="graph-node__kind">
        {block.kind === "read"
          ? SUBJECTS.find((s) => s.key === block.config.subject)?.label ?? "read"
          : spec?.label ?? block.kind}
      </div>
      <div className="graph-node__title">{spec?.label ?? block.kind}</div>

      <div className="reward-node__ports">
        <div className="reward-node__col">
          {inputs.map((port) => {
            const bad = issues.some((issue) => issue.side === "in" && issue.port === port.name);
            return (
              <div
                className={`reward-port reward-port--in${bad ? " is-bad" : ""}`}
                key={port.name}
                title={bad ? issues.find((i) => i.port === port.name)?.message : undefined}
              >
                {left?.(port)}
                <span>{port.label ?? port.name}</span>
                <em style={{ color: TYPE_COLOR[port.type] }}>{TYPE_LABEL[port.type]}</em>
              </div>
            );
          })}
        </div>
        <div className="reward-node__col">
          {outputs.map((port) => (
            <div className="reward-port reward-port--out" key={port.name}>
              <em style={{ color: TYPE_COLOR[port.type] }}>{TYPE_LABEL[port.type]}</em>
              <span>{port.label ?? port.name}</span>
              {right?.(port)}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function BlockNode({ data, selected }: NodeProps) {
  const block = (data as BlockData).block;
  return (
    <BlockBody
      block={block}
      selected={selected}
      issues={liveIssues.get(block.id) ?? []}
      left={(port) => (
        <Handle
          type="target"
          position={Position.Left}
          id={port.name}
          style={{ background: TYPE_COLOR[port.type] }}
        />
      )}
      right={(port) => (
        <Handle
          type="source"
          position={Position.Right}
          id={port.name}
          style={{ background: TYPE_COLOR[port.type] }}
        />
      )}
    />
  );
}

const nodeTypes = { block: BlockNode };

let counter = 0;
const nextId = () => `b${Date.now().toString(36)}${(counter += 1)}`;

function toNodes(program: RewardProgram): Node[] {
  return program.blocks.map((block, index) => ({
    id: block.id,
    type: "block",
    position: {
      x: block.x ?? 60 + (index % 4) * 240,
      y: block.y ?? 60 + Math.floor(index / 4) * 150,
    },
    data: { block } as BlockData,
  }));
}

function toEdges(program: RewardProgram): Edge[] {
  return program.edges.map((edge, index) => ({
    id: `${edge.from}:${edge.fromPort}->${edge.to}:${edge.toPort}:${index}`,
    source: edge.from,
    sourceHandle: edge.fromPort,
    target: edge.to,
    targetHandle: edge.toPort,
  }));
}

function fromGraph(nodes: Node[], edges: Edge[], base: RewardProgram): RewardProgram {
  const blocks: BlockInstance[] = nodes.map((node) => {
    const data = node.data as BlockData;
    return { ...data.block, x: node.position.x, y: node.position.y };
  });
  const programEdges: ProgramEdge[] = edges.map((edge) => ({
    from: edge.source,
    fromPort: String(edge.sourceHandle ?? ""),
    to: edge.target,
    toPort: String(edge.targetHandle ?? ""),
  }));
  return { ...base, blocks, edges: programEdges };
}

export function RewardBuilder() {
  return (
    <ReactFlowProvider>
      <RewardBuilderInner />
    </ReactFlowProvider>
  );
}

function RewardBuilderInner() {
  const { id } = useParams();
  const { fitView } = useReactFlow();

  const [program, setProgram] = useState<RewardProgram>(() => PRESETS.default.build());
  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveOpen, setSaveOpen] = useState(false);
  const navigate = useNavigate();
  const { user } = useAuth();
  const owner = user?.username ?? "me";
  const [board, setBoard] = useState({ width: 20, height: 20 });
  const [range, setRange] = useState<{ low: number; high: number } | null>(null);
  /* One way in: /reward-program/{id}, a library program by its own id.

     There used to be a second, /models/{modelId}/reward, which implied a program belonged to
     a model. Programs and models are independent - they are combined when a run is started and
     never stored together - so that route is gone and this editor no longer knows what a model
     is. */
  const programId = id ? Number(id) : null;
  const [canEdit, setCanEdit] = useState(true);
  const [programName, setProgramName] = useState<string>("");
  const [shareText, setShareText] = useState<string | null>(null);
  const palette = usePaletteDrag();

  const load = useCallback(
    async (target: { programId: number }) => {
      try {
        const spec = await api.spec().catch(() => null);
        if (spec) setBoard(spec.board);

        let loaded: RewardProgram | null = null;
        if ("programId" in target) {
          const response = await fetch(`/api/reward-programs/${target.programId}`);
          if (!response.ok) {
            const detail = await response.json().catch(() => ({}));
            throw new Error(detail.error ?? `program ${target.programId} was not found`);
          }
          const body = await response.json();
          loaded = {
            version: 1,
            name: body.name,
            visibility: body.visibility === "public" ? "public" : "private",
            description: body.description ?? "",
            blocks: body.blocks ?? [],
            edges: body.edges ?? [],
          };
          setProgramName(body.name ?? "");
          setCanEdit(Boolean(body.can_edit ?? body.mine));
        }

        const next = loaded ?? PRESETS.default.build();
        setProgram(next);
        setNodes(toNodes(next));
        setEdges(toEdges(next));
        setError(null);
      } catch (caught) {
        setError(caught instanceof Error ? caught.message : String(caught));
      }
    },
    [setNodes, setEdges],
  );

  useEffect(() => {
    if (programId != null && Number.isFinite(programId)) void load({ programId });
  }, [programId, load]);

  /* Fit the view once, when a graph first loads - not on every edit.

     This used to depend on the node count, so dropping a block refitted the whole canvas
     and the view jumped out. On a large graph that is disorienting and makes the block you
     just placed hard to find. `fitted` latches after the first non-empty load; after that
     the viewport belongs to the user until they press the refit button. */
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

  const current = useMemo(() => fromGraph(nodes, edges, program), [nodes, edges, program]);
  liveEdges = current.edges;

  /* Undo, redo, copy, cut, paste, select-all and delete live in the shared canvas hook, so
     the two editors cannot drift apart on the bindings they claim to support. */
  /* Releasing a dragged node outside the canvas puts it back where it started. */
  const dragGuard = useNodeDragGuard(setNodes);

  const canvas = useCanvasEditing({
    nodes,
    edges,
    setNodes,
    setEdges,
    onStatus: setStatus,
  });
  const {
    selectedIds,
    setSelectedIds,
    selectedEdgeId,
    setSelectedEdgeId,
    undo: undoCanvas,
    redo: redoCanvas,
  } = canvas;

  const issues = useMemo(() => validateProgram(current), [current]);

  /* Publishes per-block errors to the node component. Done here, after validation, because
     a node cannot read the page's state and this is what its render depends on. */
  const issuesByBlock = useMemo(() => {
    const map = new Map<string, ProgramIssue[]>();
    for (const issue of issues) {
      if (!issue.blockId) continue;
      map.set(issue.blockId, [...(map.get(issue.blockId) ?? []), issue]);
    }
    // The node component reads this during its own render, which is downstream of here.
    liveIssues = map;
    return map;
  }, [issues]);
  const fatal = issues.filter((issue) => issue.fatal);

  /* Sample the program on a real arena so the user sees the number they are producing,
     and can tell when they are writing 1000 where -1..1 is expected. */
  useEffect(() => {
    try {
      const samples: number[] = [];
      for (let elapsed = 0; elapsed <= 40; elapsed += 8) {
        const arena = createSolo(board.width, board.height, 12345);
        // Advance the clock so the program's own "current tick minus last ate" arithmetic
        // shows an increasing value, exactly as it would mid-episode.
        arena.ticks = elapsed;
        samples.push(evaluate(current, { arena, index: 0, lastAteTick: 0 }).reward);
      }
      const finite = samples.filter((value) => Number.isFinite(value));
      setRange(finite.length ? { low: Math.min(...finite), high: Math.max(...finite) } : null);
    } catch {
      setRange(null);
    }
  }, [current, board.width, board.height]);

  const onConnect = useCallback(
    (connection: Connection) => {
      const source = nodes.find((node) => node.id === connection.source);
      const target = nodes.find((node) => node.id === connection.target);
      if (!source || !target) return;

      const out = outputsOf((source.data as BlockData).block).find(
        (port) => port.name === connection.sourceHandle,
      );
      const inp = inputsOf((target.data as BlockData).block, current.edges).find(
        (port) => port.name === connection.targetHandle,
      );
      if (!out || !inp) return;

      if (out.type !== inp.type) {
        setError(`That input expects ${inp.type} but the output gives ${out.type}.`);
        return;
      }
      setError(null);

      setEdges((existing) =>
        addEdge(
          {
            ...connection,
            id: `${connection.source}:${connection.sourceHandle}->${connection.target}:${connection.targetHandle}`,
          },
          existing.filter(
            (edge) =>
              !(
                edge.target === connection.target &&
                edge.targetHandle === connection.targetHandle
              ),
          ),
        ),
      );
    },
    [nodes, current.edges, setEdges],
  );

  /** Add a block at a drop position. A drag that ends outside the canvas never lands here. */
  function spawnBlock(kind: string, config: Record<string, unknown> | undefined, at: { x: number; y: number }) {
    const spec = BLOCK_BY_KIND.get(kind);
    if (!spec) return;
    if (spec.terminal && nodes.some((node) => (node.data as BlockData).block.kind === kind)) {
      setError("Only one Reward block is allowed.");
      return;
    }
    const blockId = nextId();
    const settings: Record<string, unknown> = {};
    for (const setting of spec.settings ?? []) settings[setting.key] = setting.default;

    const added: Node = {
      id: blockId,
      type: "block",
      position: at,
      selected: true,
      data: {
        block: {
          id: blockId,
          kind,
          config: { ...settings, ...(config ?? {}) },
          fields: kind === "read" ? ["head"] : undefined,
        },
      } as BlockData,
    };
    const next = [...nodes.map((node) => ({ ...node, selected: false })), added];
    canvas.history.commit(nodes, edges);
    setNodes(next);
    canvas.history.adopt(next, edges);
    setSelected(blockId);
  }

  function updateBlock(blockId: string, patch: Partial<BlockInstance>) {
    const next = nodes.map((node) =>
      node.id === blockId
        ? {
            ...node,
            data: { block: { ...(node.data as BlockData).block, ...patch } } as BlockData,
          }
        : node,
    );
    canvas.history.commit(nodes, edges);
    setNodes(next);
    canvas.history.adopt(next, edges);
  }

  function removeBlock(blockId: string) {
    const nextNodes = nodes.filter((node) => node.id !== blockId);
    const nextEdges = edges.filter(
      (edge) => edge.source !== blockId && edge.target !== blockId,
    );
    canvas.history.commit(nodes, edges);
    setNodes(nextNodes);
    setEdges(nextEdges);
    canvas.history.adopt(nextNodes, nextEdges);
    setSelected(null);
  }

  /* Save writes to the program named in the dialog. An existing name updates it in place;
     a new name creates a library program and switches the editor onto it, so a second save
     does not create a duplicate. */
  async function saveWith(dialog: {
    name: string;
    visibility: "public" | "private";
    tags: string[];
  }) {
    setSaving(true);
    setError(null);
    try {
      const body = { ...current, ...dialog };

      /* Compared through the shared rule, not raw strings. Stored names can predate the
         no-spaces rule ("Early game"), so a raw comparison made saving over your own
         program look like a new one and created a duplicate. */
      const sameName = program != null && sameProgramName(program.name, dialog.name);

      if (programId != null && sameName) {
        const response = await fetch(`/api/reward-programs/${programId}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ program: body }),
        });
        if (!response.ok) {
          const detail = await response.json().catch(() => ({}));
          throw new Error(detail.detail?.message ?? detail.error ?? "save failed");
        }
        setProgram(body);
        setStatus(`saved ${owner}/${dialog.name}`);
        setSaveOpen(false);
        return;
      }

      // A different name means a new program.
      const created = await fetch("/api/reward-programs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ program: body }),
      });
      const detailOut = await created.json().catch(() => ({}));
      if (!created.ok) {
        throw new Error(
          detailOut.detail?.message ?? detailOut.detail ?? "could not create the program",
        );
      }
      setProgram(body);
      setStatus(`created ${owner}/${detailOut.name ?? dialog.name}`);
      setSaveOpen(false);
      navigate(`/reward-program/${detailOut.id}`, { replace: true });
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setSaving(false);
    }
  }

  async function importString() {
    const text = await readText();
    if (text === null) return;
    try {
      const graph = decodeGraph(text);
      const imported: RewardProgram = {
        version: 1,
        name: graph.name ?? "Imported",
        visibility: "private",
        description: "",
        blocks: graph.nodes.map((node) => ({
          id: node.id,
          kind: node.kind,
          config: node.config ?? {},
          fields: node.fields,
          x: node.x,
          y: node.y,
        })),
        edges: graph.edges.map((edge) => ({
          from: edge.from,
          fromPort: edge.fromPort,
          to: edge.to,
          toPort: edge.toPort,
        })),
      };
      canvas.history.commit(nodes, edges);
      setProgram(imported);
      setNodes(toNodes(imported));
      setEdges(toEdges(imported));
      setStatus(`imported ${imported.blocks.length} blocks`);
      setError(null);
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
      nodesToExport(nodes, edges, "reward-program", current.name, (node) => {
        const block = (node.data as BlockData).block;
        return { kind: block.kind, config: block.config, fields: block.fields };
      }),
    );
    setShareText(text);
    const copied = await copyText(text);
    setStatus(copied ? "graph string copied to the clipboard" : "graph string ready to copy");
  }


  const selectedNode = nodes.find((node) => node.id === selected) ?? null;
  const selectedBlock = selectedNode ? (selectedNode.data as BlockData).block : null;
  const selectedIssues = selectedBlock ? (issuesByBlock.get(selectedBlock.id) ?? []) : [];
  const selectedSpec = selectedBlock ? BLOCK_BY_KIND.get(selectedBlock.kind) : null;

  return (
    <div className="graph-page">
      {menu && (
        <ContextMenu
          x={menu.x}
          y={menu.y}
          blocks={BLOCKS.map((block) => ({
            kind: block.kind,
            label: block.label,
            category: block.category,
          }))}
          selection={
            selectedIds.length
              ? {
                  count: selectedIds.length,
                  onCopy: () => {
                    const count = copySelection(nodes, edges, selectedIds);
                    setStatus(`copied ${count} block(s)`);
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
                    setStatus(`cut ${count} block(s)`);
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
                    const nextNodes = [
                      ...nodes.map((node) => ({ ...node, selected: false })),
                      ...pasted.nodes,
                    ];
                    const nextEdges = [...edges, ...pasted.edges];
                    canvas.history.commit(nodes, edges);
                    setNodes(nextNodes);
                    setEdges(nextEdges);
                    canvas.history.adopt(nextNodes, nextEdges);
                  },
                }
              : null
          }
          onInsert={(kind) => spawnBlock(kind, undefined, { x: 240, y: 200 })}
          onClose={() => setMenu(null)}
        />
      )}

      <div className="row row--between">
        <div>
          <h1>{programName || "Reward program"}</h1>
          <p className="muted" style={{ margin: 0 }}>
            Build the number the model is trained against. Positive rewards the move,
            negative punishes it. Ports are typed, so only matching values connect.
          </p>
        </div>
        <div className="row">
          <button onClick={undoCanvas} disabled={!canvas.history.canUndo} title="Undo (Ctrl+Z)">
            Undo
          </button>
          <button onClick={redoCanvas} disabled={!canvas.history.canRedo} title="Redo (Ctrl+Shift+Z)">
            Redo
          </button>
          <button
            disabled={!selectedIds.length}
            title="Copy the selected blocks (Ctrl+C)"
            onClick={() => {
              const count = copySelection(nodes, edges, selectedIds);
              setStatus(`copied ${count} block${count === 1 ? "" : "s"}`);
            }}
          >
            Copy {selectedIds.length ? `(${selectedIds.length})` : ""}
          </button>
          <button
            disabled={clipboardSize() === 0}
            title="Paste (Ctrl+V)"
            onClick={() => {
              const pasted = pasteClipboard();
              if (!pasted) return;
              const nextNodes = [
                ...nodes.map((node) => ({ ...node, selected: false })),
                ...pasted.nodes,
              ];
              const nextEdges = [...edges, ...pasted.edges];
              canvas.history.commit(nodes, edges);
              setNodes(nextNodes);
              setEdges(nextEdges);
              canvas.history.adopt(nextNodes, nextEdges);
              setStatus(`pasted ${pasted.nodes.length} block(s)`);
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
              setStatus("removed one wire");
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
              setStatus(`deleted ${doomed.size} block(s)`);
            }}
          >
            Delete
          </button>
          <button onClick={() => void exportString()}>Share string</button>
          <button onClick={() => void importString()}>Import string</button>
          <button
            onClick={() => {
              /* Only blocks that reach the Reward block are laid out. A block wired to
                 nothing has no place in the flow, and moving it loses where it was put. */
              const positions = tidyPositions(
                nodes,
                edges,
                (node) => (node.data as BlockData).block.kind,
              );
              canvas.history.commit(nodes, edges);
              setNodes((currentNodes) =>
                currentNodes.map((node) => ({
                  ...node,
                  position: positions.get(node.id) ?? node.position,
                })),
              );
              setTimeout(() => void fitView({ padding: 0.12, minZoom: 0.25 }), 120);
              setStatus("re-formatted the layout");
            }}
            title="Re-arrange the blocks from scratch"
          >
            Re-format
          </button>
          <button
            onClick={() => void fitView({ padding: 0.12, minZoom: 0.25 })}
            title="Fit the whole graph in view"
          >
            Fit view
          </button>
          {canEdit ? (
            <button className="primary" disabled={saving} onClick={() => setSaveOpen(true)}>
              Save
            </button>
          ) : (
            <span className="muted" style={{ fontSize: "0.72rem" }}>
              Read-only: someone else's program. Import a copy to edit it.
            </span>
          )}
        </div>
      </div>

      {error && <div className="error" style={{ marginTop: "0.5rem" }}>{error}</div>}

      {/* One offscreen preview per block kind. The drag hands the browser this element as
          its image, so what follows the cursor is the block itself and not its menu label. */}
      <div aria-hidden>
        {BLOCKS.map((spec) => (
          <GhostNode key={spec.kind} kind={spec.kind}>
            <BlockBody block={{ id: "ghost", kind: spec.kind, config: {} }} />
          </GhostNode>
        ))}
      </div>

      <SaveDialog
        open={saveOpen}
        kind="reward program"
        owner={owner}
        initialName={program?.name ?? "untitled"}
        initialVisibility={program?.visibility ?? "private"}
        initialTags={program?.tags ?? []}
        withTags
        busy={saving}
        error={error}
        onCancel={() => setSaveOpen(false)}
        onSave={(value) => void saveWith(value)}
      />

      {shareText && (
        <div className="panel" style={{ marginTop: "0.5rem", padding: "0.5rem" }}>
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
          <p className="muted" style={{ fontSize: "0.65rem", margin: "0.2rem 0 0" }}>
            Paste this anywhere to share the graph. {shareText.length} characters.
          </p>
        </div>
      )}
      {status && !error && (
        <div className="muted" style={{ fontSize: "0.75rem", marginTop: "0.4rem" }}>
          {status}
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
          /* React Flow calls this on every store update, not only when the selection really
             changed. Setting a *new array* each time defeats React's bail-out: render
             schedules a store update, the store update calls this again, and the page dies
             on a maximum update depth. Comparing first means the set only happens when the
             selection is actually different. `setSelectedEdgeId` takes a primitive, so it
             already bails out on its own. */
          setSelectedIds((previous) =>
            previous.length === nodeIds.length &&
            previous.every((id, index) => id === nodeIds[index])
              ? previous
              : nodeIds,
          );
          // A click on a connector selects it on its own, so one wire can be removed
          // without touching the blocks at either end.
          setSelectedEdgeId(edgeIds.length === 1 ? edgeIds[0] : null);
        }}
        onDropBlock={(kind, config, at) => spawnBlock(kind, config, at)}
        onContextMenu={(at) => setMenu(at)}
        onNodeDragStart={dragGuard.onNodeDragStart}
        onNodeDragStop={dragGuard.onNodeDragStop}
        toolbar={null}
        palette={({ start }) => (
          <>
          {["source", "math", "logic", "geometry", "board", "output"].map((category) => (
            <div key={category}>
              <div className="muted" style={{ fontSize: "0.65rem", marginTop: "0.5rem" }}>
                {category}
              </div>
              {BLOCKS.filter((block) => block.category === category).map((block) => (
                <button
                  key={block.kind}
                  draggable
                  onDragStart={(event) => start(event, { kind: block.kind })}
                  onDragEnd={palette.end}
                  style={{ display: "block", width: "100%", marginBottom: 2, cursor: "grab" }}
                  title={`${block.description}  Drag onto the canvas to add it.`}
                >
                  {block.label}
                </button>
              ))}
            </div>
          ))}
          </>
        )}
        inspector={
          <>
          <div className="row row--between" style={{ marginBottom: "0.5rem" }}>
            <strong style={{ fontSize: "0.7rem" }}>Inspector</strong>
            {selectedBlock && (
              <button className="small danger" onClick={() => removeBlock(selectedBlock.id)}>
                Remove
              </button>
            )}
          </div>

          {!selectedBlock || !selectedSpec ? (
            <p className="muted" style={{ fontSize: "0.75rem" }}>
              Select a block to configure it. Connect an output into any input of the same
              type.
            </p>
          ) : (
            <div>
              <p className="muted" style={{ fontSize: "0.7rem", margin: "0 0 0.25rem" }}>
                {selectedSpec.label}
              </p>
              <p style={{ fontSize: "0.72rem" }}>{selectedSpec.description}</p>

              {selectedSpec.inputs.length ? (
                <div style={{ marginBottom: "0.4rem" }}>
                  <div className="muted" style={{ fontSize: "0.65rem" }}>Expected input</div>
                  {selectedSpec.inputs.map((port) => (
                    <p key={port.name} style={{ margin: "0.1rem 0", fontSize: "0.7rem" }}>
                      <span style={{ color: TYPE_COLOR[port.type] }}>
                        {port.label ?? port.name}
                      </span>{" "}
                      <em className="muted" style={{ fontSize: "0.62rem" }}>
                        {TYPE_LABEL[port.type]}
                      </em>
                      {/* Both states are stated. Red for required, because that is the
                          reason a block is outlined and this is where you learn which port
                          is missing; muted for optional, so the absence of a marker is never
                          mistaken for a missing description. */}
                      <em
                        className={port.optional ? "muted" : undefined}
                        style={{
                          color: port.optional ? undefined : "var(--danger)",
                          fontSize: "0.62rem",
                        }}
                      >
                        {" "}({portRequirement(port)})
                      </em>
                      {(port.maxConnections ?? 1) > 1 ? (
                        <em className="muted" style={{ fontSize: "0.62rem" }}>
                          {" "}· up to {port.maxConnections}
                        </em>
                      ) : null}
                    </p>
                  ))}
                </div>
              ) : null}

              {selectedSpec.outputs.length ? (
                <div style={{ marginBottom: "0.4rem" }}>
                  <div className="muted" style={{ fontSize: "0.65rem" }}>Expected output</div>
                  {selectedSpec.outputs.map((port) => (
                    <p key={port.name} style={{ margin: "0.1rem 0", fontSize: "0.7rem" }}>
                      <span style={{ color: TYPE_COLOR[port.type] }}>
                        {port.label ?? port.name}
                      </span>{" "}
                      <em className="muted" style={{ fontSize: "0.62rem" }}>
                        {TYPE_LABEL[port.type]}
                      </em>
                    </p>
                  ))}
                </div>
              ) : null}

              {(selectedSpec.notes ?? []).map((note) => (
                <p key={note} className="muted" style={{ margin: "0.1rem 0", fontSize: "0.68rem" }}>
                  {note}
                </p>
              ))}

              {(selectedSpec.settings ?? [])
                .filter(
                  (setting) =>
                    !setting.showWhen ||
                    String(selectedBlock.config[setting.showWhen.key] ?? "") ===
                      setting.showWhen.equals,
                )
                .map((setting) => (
                <label className="field" key={setting.key} style={{ marginBottom: "0.5rem" }}>
                  {setting.label}
                  {setting.type === "select" ? (
                    <select
                      value={String(selectedBlock.config[setting.key] ?? setting.default)}
                      onChange={(event) => {
                        // Changing the subject changes which fields exist. Keeping the old
                        // ticks left a read reporting fields from the subject it used to be,
                        // which is how a snake came to output a value it no longer had.
                        const next = event.target.value;
                        const allowed = fieldsFor(next).map((field) => field.key);
                        updateBlock(selectedBlock.id, {
                          config: { ...selectedBlock.config, [setting.key]: next },
                          ...(setting.key === "subject"
                            ? { fields: (selectedBlock.fields ?? []).filter((key) => allowed.includes(key)) }
                            : {}),
                        });
                      }}
                    >
                      {setting.options?.map((option) => (
                        <option key={option.value} value={option.value}>
                          {option.label}
                        </option>
                      ))}
                    </select>
                  ) : setting.type === "text" ? (
                    <input
                      type="text"
                      value={String(selectedBlock.config[setting.key] ?? setting.default)}
                      onChange={(event) => {
                        // Changing the subject changes which fields exist. Keeping the old
                        // ticks left a read reporting fields from the subject it used to be,
                        // which is how a snake came to output a value it no longer had.
                        const next = event.target.value;
                        const allowed = fieldsFor(next).map((field) => field.key);
                        updateBlock(selectedBlock.id, {
                          config: { ...selectedBlock.config, [setting.key]: next },
                          ...(setting.key === "subject"
                            ? { fields: (selectedBlock.fields ?? []).filter((key) => allowed.includes(key)) }
                            : {}),
                        });
                      }}
                    />
                  ) : (
                    <input
                      type="number"
                      step="any"
                      min={setting.min}
                      max={setting.max}
                      value={Number(selectedBlock.config[setting.key] ?? setting.default)}
                      onChange={(event) =>
                        updateBlock(selectedBlock.id, {
                          config: {
                            ...selectedBlock.config,
                            [setting.key]: Number(event.target.value),
                          },
                        })
                      }
                    />
                  )}
                </label>
              ))}

              {selectedBlock.kind === "read" && (
                <div>
                  <div className="muted" style={{ fontSize: "0.65rem" }}>Fields</div>
                  {fieldsFor(String(selectedBlock.config.subject ?? "mine")).map((field) => (
                    <label
                      key={field.key}
                      className="row"
                      style={{ gap: "0.4rem", fontSize: "0.72rem" }}
                      title={field.help}
                    >
                      <input
                        type="checkbox"
                        style={{ width: "auto" }}
                        checked={(selectedBlock.fields ?? []).includes(field.key)}
                        onChange={(event) => {
                          const held = selectedBlock.fields ?? [];
                          updateBlock(selectedBlock.id, {
                            fields: event.target.checked
                              ? [...held, field.key]
                              : held.filter((key) => key !== field.key),
                          });
                        }}
                      />
                      {field.label}
                      <em style={{ color: TYPE_COLOR[field.type], fontSize: "0.62rem" }}>
                        {TYPE_LABEL[field.type]}
                      </em>
                    </label>
                  ))}
                </div>
              )}

              {/* What is wrong with this block, at the bottom where you look after reading
                  what it expects. The block stays on the canvas; only running is refused. */}
              {selectedIssues.length > 0 && (
                <div style={{ marginTop: "0.6rem", borderTop: "1px solid #3a1a1a", paddingTop: "0.4rem" }}>
                  {selectedIssues.map((issue, index) => (
                    <p
                      key={index}
                      style={{ color: "var(--danger)", fontSize: "0.7rem", margin: "0.15rem 0" }}
                    >
                      ERROR: {issue.message}
                    </p>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* The whole-program range only makes sense when nothing is selected. Showing it
              beside a selected block made it read as that block's output, which is how a
              Path block ended up described as "produces -0.140 to -0.140". */}
          {selectedBlock ? null : (
            <>
          <hr style={{ borderColor: "var(--line-strong)", margin: "0.75rem 0" }} />

          <div style={{ fontSize: "0.7rem" }}>
            <div className="muted">Program output</div>
            <p style={{ margin: "0.2rem 0" }}>
              A reward is normally between <strong>{EXPECTED_REWARD_RANGE.low}</strong> and{" "}
              <strong>{EXPECTED_REWARD_RANGE.high}</strong>. Larger values still train, but
              one term dominates and the rest stop mattering.
            </p>
            {range ? (
              <p style={{ margin: "0.3rem 0" }}>
                This program produces{" "}
                <strong>
                  {range.low.toFixed(3)} to {range.high.toFixed(3)}
                </strong>{" "}
                on a {board.width}×{board.height} board.
                {range.high > 10 || range.low < -10 ? (
                  <span style={{ color: "#f0b429", display: "block" }}>
                    Far outside the usual range. Consider dividing by a constant.
                  </span>
                ) : null}
              </p>
            ) : (
              <p className="muted">Connect a Reward block to preview the value.</p>
            )}

            {fatal.length > 0 ? (
              <p style={{ color: "var(--danger)", margin: "0.4rem 0 0", fontSize: "0.7rem" }}>
                {fatal.length} block{fatal.length === 1 ? "" : "s"} cannot run yet. Saving is
                unaffected; training will not start until they are fixed.
              </p>
            ) : null}
          </div>
            </>
          )}
          </>
        }
      />
    </div>
  );
}
