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
import { evaluate, NORMAL_RANGE } from "../reward/evaluate";
import { createSolo } from "../game/spawn";

/* Reward-program editor.

   A typed dataflow canvas, like the model graph but for the number the model is trained
   against. Every port carries a type, so a position cannot be wired into a multiplier and
   silently read as zero. */

const TYPE_COLOR: Record<ValueType, string> = {
  number: "#6ea8fe",
  position: "#f0b429",
  bool: "#63d471",
  areaList: "#c084fc",
};

const TYPE_LABEL: Record<ValueType, string> = {
  number: "number",
  position: "position",
  bool: "true/false",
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
  const edges = liveEdges;
  const spec = BLOCK_BY_KIND.get(block.kind);
  const inputs = inputsOf(block, edges);
  const outputs = outputsOf(block);
  const isReward = block.kind === "reward";

  return (
    <div
      className="reward-node"
      style={{
        border: `1px solid ${selected ? "var(--accent)" : "var(--line-strong)"}`,
        borderColor: isReward ? "#63d471" : undefined,
      }}
    >
      <div className="reward-node__title">
        {spec?.label ?? block.kind}
        {block.kind === "read" && (
          <span className="reward-node__subject">
            {SUBJECTS.find((s) => s.key === block.config.subject)?.label ?? ""}
          </span>
        )}
      </div>

      <div className="reward-node__ports">
        <div>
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
        <div>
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
    position: { x: block.x ?? 60 + (index % 4) * 260, y: block.y ?? 60 + Math.floor(index / 4) * 180 },
    data: { block } as BlockData,
  }));
}

function toEdges(program: RewardProgram): Edge[] {
  return program.edges.map((edge, index) => ({
    id: `e${index}-${edge.from}-${edge.to}-${edge.toPort}`,
    source: edge.from,
    sourceHandle: edge.fromPort,
    target: edge.to,
    targetHandle: edge.toPort,
  }));
}

function fromGraph(
  nodes: Node[],
  edges: Edge[],
  base: RewardProgram,
): RewardProgram {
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
  const modelId = Number(id);
  const { fitView } = useReactFlow();

  const [program, setProgram] = useState<RewardProgram>(() => PRESETS.default.build());
  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [board, setBoard] = useState({ width: 20, height: 20 });
  const [series, setSeries] = useState<{ low: number; high: number; count: number } | null>(
    null,
  );

  // Load the saved program, falling back to the default preset.
  useEffect(() => {
    api
      .spec()
      .then((spec) => setBoard(spec.board))
      .catch(() => undefined);
    fetch(`/api/models/${modelId}/reward-program`)
      .then(async (response) => {
        if (!response.ok) return null;
        return response.json();
      })
      .then((body) => {
        const loaded: RewardProgram | null = body?.program ?? null;
        if (loaded) {
          setProgram(loaded);
          setNodes(toNodes(loaded));
          setEdges(toEdges(loaded));
          requestAnimationFrame(() => fitView({ padding: 0.2 }));
        } else {
          const preset = PRESETS.default.build();
          setProgram(preset);
          setNodes(toNodes(preset));
          setEdges(toEdges(preset));
        }
      })
      .catch(() => undefined);
  }, [modelId, setNodes, setEdges, fitView]);

  const current = useMemo(
    () => fromGraph(nodes, edges, program),
    [nodes, edges, program],
  );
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
        samples.push(
          evaluate(current, { arena, index: 0, ticksSinceFood: ticks }).reward,
        );
      }
      const finite = samples.filter((value) => Number.isFinite(value));
      setSeries(
        finite.length
          ? { low: Math.min(...finite), high: Math.max(...finite), count: finite.length }
          : null,
      );
    } catch {
      setSeries(null);
    }
  }, [current, board.width, board.height]);

  const onConnect = useCallback(
    (connection: Connection) => {
      const source = nodes.find((node) => node.id === connection.source);
      const target = nodes.find((node) => node.id === connection.target);
      if (!source || !target) return;

      const sourceData = source.data as BlockData;
      const targetData = target.data as BlockData;

      // One wire per input: connecting again replaces the previous edge.
      const out = outputsOf(sourceData.block).find(
        (port) => port.name === connection.sourceHandle,
      );
      const inp = inputsOf(targetData.block, current.edges).find(
        (port) => port.name === connection.targetHandle,
      );
      if (!out || !inp) return;

      if (out.type !== inp.type) {
        setError(
          `That input expects ${TYPE_LABEL[inp.type]} but the output gives ` +
            `${TYPE_LABEL[out.type]}.`,
        );
        return;
      }
      setError(null);

      setEdges((existing) =>
        addEdge(
          { ...connection, id: `${connection.source}:${connection.sourceHandle}->${connection.target}:${connection.targetHandle}` },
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
    const block: BlockInstance = {
      id: nextId(),
      kind,
      config,
      fields: kind === "read" ? ["head"] : undefined,
      x: 80 + (nodes.length % 3) * 40,
      y: 80 + nodes.length * 30,
    };
    setNodes((existing) => [...existing, ...toNodes({ ...program, blocks: [block] })]);
    setSelected(block.id);
  }

  function updateBlock(blockId: string, patch: Partial<BlockInstance>) {
    setNodes((existing) =>
      existing.map((node) =>
        node.id === blockId
          ? { ...node, data: { ...(node.data as BlockData), block: { ...(node.data as BlockData).block, ...patch } } as BlockData }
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
    requestAnimationFrame(() => fitView({ padding: 0.2 }));
  }

  const selectedBlock =
    nodes.find((node) => node.id === selected) != null
      ? ((nodes.find((node) => node.id === selected)!.data as BlockData).block)
      : null;
  const selectedSpec = selectedBlock ? BLOCK_BY_KIND.get(selectedBlock.kind) : null;

  return (
    <div className="reward-builder">
      <div className="row row--between" style={{ marginBottom: "0.75rem" }}>
        <div>
          <h1>Reward program</h1>
          <p className="muted" style={{ margin: 0 }}>
            Build the number the model is trained against. Positive rewards the move,
            negative punishes it.
          </p>
        </div>
        <div className="row">
          <button onClick={() => loadPreset("default")}>Default preset</button>
          <button onClick={() => loadPreset("early")}>Early-game preset</button>
          <button className="primary" disabled={saving} onClick={() => void save("private")}>
            Save private
          </button>
          <button disabled={saving} onClick={() => void save("public")}>
            Save public
          </button>
        </div>
      </div>

      {error && <div className="error">{error}</div>}
      {status && !error && (
        <div className="panel" style={{ padding: "0.4rem 0.75rem", marginBottom: "0.5rem" }}>
          {status}
        </div>
      )}

      <div className="reward-layout">
        <aside className="panel reward-palette">
          {["source", "math", "logic", "geometry", "board", "output"].map((category) => (
            <div key={category}>
              <div className="muted" style={{ fontSize: "0.65rem", marginTop: "0.5rem" }}>
                {category}
              </div>
              {BLOCKS.filter((block) => block.category === category).map((block) => (
                <button
                  key={block.kind}
                  className="small"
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
            fitViewOptions={{ padding: 0.2, minZoom: 0.3 }}
            minZoom={0.3}
            maxZoom={1.4}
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
              Select a block to configure it. Ports are typed: only matching values connect.
            </p>
          ) : (
            <div>
              <p className="muted" style={{ fontSize: "0.7rem" }}>
                {selectedSpec.label}
              </p>
              <p style={{ fontSize: "0.75rem" }}>{selectedSpec.description}</p>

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
                      style={{ gap: "0.4rem", fontSize: "0.75rem" }}
                      title={field.help}
                    >
                      <input
                        type="checkbox"
                        style={{ width: "auto" }}
                        checked={(selectedBlock.fields ?? []).includes(field.key)}
                        onChange={(event) => {
                          const current = selectedBlock.fields ?? [];
                          const next = event.target.checked
                            ? [...current, field.key]
                            : current.filter((key) => key !== field.key);
                          updateBlock(selectedBlock.id, { fields: next });
                        }}
                      />
                      {field.label}
                      <em style={{ color: TYPE_COLOR[field.type], fontSize: "0.65rem" }}>
                        {TYPE_LABEL[field.type]}
                      </em>
                    </label>
                  ))}
                </div>
              )}
            </div>
          )}

          <hr style={{ borderColor: "var(--line-strong)", margin: "0.75rem 0" }} />

          <div style={{ fontSize: "0.72rem" }}>
            <div className="muted">Expected output</div>
            <p style={{ margin: "0.2rem 0" }}>
              A reward is normally between{" "}
              <strong>{EXPECTED_REWARD_RANGE.low}</strong> and{" "}
              <strong>{EXPECTED_REWARD_RANGE.high}</strong>. Much larger values still train,
              but one term will dominate and the rest stop mattering.
            </p>

            {series ? (
              <p style={{ margin: "0.3rem 0" }}>
                This program produces{" "}
                <strong>
                  {series.low.toFixed(3)} to {series.high.toFixed(3)}
                </strong>{" "}
                on a {board.width}×{board.height} board.
                {series.high > NORMAL_RANGE.high * 10 || series.low < NORMAL_RANGE.low * 10 ? (
                  <span style={{ color: "#f0b429", display: "block" }}>
                    That is far outside the usual range. Consider dividing by a constant.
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
