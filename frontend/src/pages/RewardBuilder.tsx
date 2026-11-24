import { useCallback, useEffect, useMemo, useState } from "react";
import { useParams } from "react-router-dom";
import {
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MiniMap,
  Position,
  ReactFlow,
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
  inputsOf,
  outputsOf,
  validateProgram,
} from "../reward/blocks";
import { evaluate } from "../reward/evaluate";
import { createSolo } from "../game/spawn";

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
};

const TYPE_LABEL: Record<ValueType, string> = {
  number: "num",
  position: "pos",
  bool: "bool",
  areaList: "areas",
};

interface BlockData extends Record<string, unknown> {
  block: BlockInstance;
}

/* Current wiring, read while rendering rather than copied into every node. Copying it into
   node data meant a state write on every connection change, which re-ran the effect that
   wrote it: an infinite render loop. */
let liveEdges: ProgramEdge[] = [];

function BlockNode({ data, selected }: NodeProps) {
  const block = (data as BlockData).block;
  const spec = BLOCK_BY_KIND.get(block.kind);
  const inputs = inputsOf(block, liveEdges);
  const outputs = outputsOf(block);
  const isReward = block.kind === "reward";

  return (
    <div
      className={`graph-node reward-node${isReward ? " is-reward" : ""}`}
      style={{ borderColor: selected ? "var(--accent)" : undefined }}
    >
      <div className="graph-node__kind">
        {block.kind === "read"
          ? SUBJECTS.find((s) => s.key === block.config.subject)?.label ?? "read"
          : spec?.label ?? block.kind}
      </div>
      <div className="graph-node__title">{spec?.label ?? block.kind}</div>

      <div className="reward-node__ports">
        <div className="reward-node__col">
          {inputs.map((port) => (
            <div className="reward-port reward-port--in" key={port.name}>
              <Handle
                type="target"
                position={Position.Left}
                id={port.name}
                style={{ background: TYPE_COLOR[port.type] }}
              />
              <span>{port.label ?? port.name}</span>
              <em style={{ color: TYPE_COLOR[port.type] }}>{TYPE_LABEL[port.type]}</em>
            </div>
          ))}
        </div>
        <div className="reward-node__col">
          {outputs.map((port) => (
            <div className="reward-port reward-port--out" key={port.name}>
              <em style={{ color: TYPE_COLOR[port.type] }}>{TYPE_LABEL[port.type]}</em>
              <span>{port.label ?? port.name}</span>
              <Handle
                type="source"
                position={Position.Right}
                id={port.name}
                style={{ background: TYPE_COLOR[port.type] }}
              />
            </div>
          ))}
        </div>
      </div>
    </div>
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
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [board, setBoard] = useState({ width: 20, height: 20 });
  const [range, setRange] = useState<{ low: number; high: number } | null>(null);
  const [modelId, setModelId] = useState<number | null>(id ? Number(id) : null);

  const load = useCallback(
    async (targetId: number) => {
      try {
        const [spec, response] = await Promise.all([
          api.spec().catch(() => null),
          fetch(`/api/models/${targetId}/reward-program`).catch(() => null),
        ]);
        if (spec) setBoard(spec.board);

        const body = response && response.ok ? await response.json() : null;
        const loaded: RewardProgram | null = body?.program ?? null;
        const next = loaded ?? PRESETS.default.build();
        setProgram(next);
        setNodes(toNodes(next));
        setEdges(toEdges(next));
      } catch {
        setError("Could not load this model's reward program.");
      }
    },
    [setNodes, setEdges],
  );

  useEffect(() => {
    if (modelId != null && Number.isFinite(modelId)) void load(modelId);
  }, [modelId, load]);

  // The layout lands after mount, so React Flow's one-shot fitView on mount is against
  // empty geometry and leaves the canvas blank. Refit once nodes exist.
  const nodeCount = nodes.length;
  useEffect(() => {
    if (!nodeCount) return;
    const timer = setTimeout(() => {
      void fitView({ padding: 0.12, minZoom: 0.25, maxZoom: 1 });
    }, 120);
    return () => clearTimeout(timer);
  }, [nodeCount, fitView]);

  const current = useMemo(() => fromGraph(nodes, edges, program), [nodes, edges, program]);
  liveEdges = current.edges;

  const issues = useMemo(() => validateProgram(current), [current]);
  const fatal = issues.filter((issue) => issue.fatal);

  /* Sample the program on a real arena so the user sees the number they are producing,
     and can tell when they are writing 1000 where -1..1 is expected. */
  useEffect(() => {
    try {
      const arena = createSolo(board.width, board.height, 12345);
      const samples: number[] = [];
      for (let ticks = 0; ticks <= 40; ticks += 8) {
        samples.push(evaluate(current, { arena, index: 0, ticksSinceFood: ticks }).reward);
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

  function addBlock(kind: string) {
    const spec = BLOCK_BY_KIND.get(kind);
    if (!spec) return;
    if (spec.terminal && nodes.some((node) => (node.data as BlockData).block.kind === kind)) {
      setError("Only one Reward block is allowed.");
      return;
    }
    const config: Record<string, unknown> = {};
    for (const setting of spec.settings ?? []) config[setting.key] = setting.default;
    const blockId = nextId();
    setNodes((existing) => [
      ...existing,
      {
        id: blockId,
        type: "block",
        position: { x: 260, y: 80 + existing.length * 30 },
        data: {
          block: {
            id: blockId,
            kind,
            config,
            fields: kind === "read" ? ["head"] : undefined,
          },
        } as BlockData,
      },
    ]);
    setSelected(blockId);
  }

  function updateBlock(blockId: string, patch: Partial<BlockInstance>) {
    setNodes((existing) =>
      existing.map((node) =>
        node.id === blockId
          ? {
              ...node,
              data: { block: { ...(node.data as BlockData).block, ...patch } } as BlockData,
            }
          : node,
      ),
    );
  }

  function removeBlock(blockId: string) {
    setNodes((existing) => existing.filter((node) => node.id !== blockId));
    setEdges((existing) =>
      existing.filter((edge) => edge.source !== blockId && edge.target !== blockId),
    );
    setSelected(null);
  }

  async function save(visibility: "private" | "public") {
    setSaving(true);
    setError(null);
    try {
      if (fatal.length) throw new Error(fatal[0].message);
      const body = { ...current, visibility };
      const response = await fetch(`/api/models/${modelId}/reward-program`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ program: body }),
      });
      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(detail.error ?? `save failed (${response.status})`);
      }
      setProgram(body);
      setStatus(`saved as ${visibility}`);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setSaving(false);
    }
  }

  function loadPreset(key: string) {
    const preset = PRESETS[key];
    if (!preset) return;
    const built = preset.build();
    setProgram(built);
    setNodes(toNodes(built));
    setEdges(toEdges(built));
    setStatus(`loaded the ${preset.label} preset`);
    setTimeout(() => void fitView({ padding: 0.12, minZoom: 0.25 }), 120);
  }

  const selectedNode = nodes.find((node) => node.id === selected) ?? null;
  const selectedBlock = selectedNode ? (selectedNode.data as BlockData).block : null;
  const selectedSpec = selectedBlock ? BLOCK_BY_KIND.get(selectedBlock.kind) : null;

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>Reward program</h1>
          <p className="muted" style={{ margin: 0 }}>
            Build the number the model is trained against. Positive rewards the move,
            negative punishes it. Ports are typed, so only matching values connect.
          </p>
        </div>
        <div className="row">
          {modelId != null && (
            <label className="field" style={{ margin: 0 }}>
              Model
              <input
                type="number"
                style={{ width: "5rem" }}
                value={modelId}
                onChange={(event) => setModelId(Number(event.target.value))}
              />
            </label>
          )}
          <button onClick={() => loadPreset("default")}>Default</button>
          <button onClick={() => loadPreset("early")}>Early game</button>
          <button className="primary" disabled={saving} onClick={() => void save("private")}>
            Save private
          </button>
          <button disabled={saving} onClick={() => void save("public")}>
            Save public
          </button>
        </div>
      </div>

      {error && <div className="error" style={{ marginTop: "0.5rem" }}>{error}</div>}
      {status && !error && (
        <div className="muted" style={{ fontSize: "0.75rem", marginTop: "0.4rem" }}>
          {status}
        </div>
      )}

      <div className="graph-shell">
        <aside className="panel">
          {["source", "math", "logic", "geometry", "board", "output"].map((category) => (
            <div key={category}>
              <div className="muted" style={{ fontSize: "0.65rem", marginTop: "0.5rem" }}>
                {category}
              </div>
              {BLOCKS.filter((block) => block.category === category).map((block) => (
                <button
                  key={block.kind}
                  style={{ display: "block", width: "100%", marginBottom: 2 }}
                  onClick={() => addBlock(block.kind)}
                  title={block.description}
                >
                  {block.label}
                </button>
              ))}
            </div>
          ))}
        </aside>

        <div className="graph-canvas">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            onNodeClick={(_, node) => setSelected(node.id)}
            onPaneClick={() => setSelected(null)}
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

              {(selectedSpec.settings ?? []).map((setting) => (
                <label className="field" key={setting.key} style={{ marginBottom: "0.5rem" }}>
                  {setting.label}
                  {setting.type === "select" ? (
                    <select
                      value={String(selectedBlock.config[setting.key] ?? setting.default)}
                      onChange={(event) =>
                        updateBlock(selectedBlock.id, {
                          config: { ...selectedBlock.config, [setting.key]: event.target.value },
                        })
                      }
                    >
                      {setting.options?.map((option) => (
                        <option key={option.value} value={option.value}>
                          {option.label}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type="number"
                      step="any"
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
            </div>
          )}

          <hr style={{ borderColor: "var(--line-strong)", margin: "0.75rem 0" }} />

          <div style={{ fontSize: "0.7rem" }}>
            <div className="muted">Expected output</div>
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

            {fatal.length > 0 && (
              <div style={{ color: "#ff8b8b", marginTop: "0.4rem" }}>
                {fatal.length} problem{fatal.length === 1 ? "" : "s"}:
                <ul style={{ margin: "0.2rem 0 0 1rem", padding: 0 }}>
                  {fatal.slice(0, 4).map((issue, index) => (
                    <li key={index}>{issue.message}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
