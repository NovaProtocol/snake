export interface User {
  id: number;
  username: string;
  role: "user" | "admin";
}

export interface Version {
  version: number;
  status: string;
  error: string | null;
  /** Set when a queued publish failed in the worker after the compile succeeded. */
  publish_error?: string | null;
  metrics: Record<string, unknown>;
  board: { width: number; height: number };
  promoted_at: string | null;
}

export interface ModelSummary {
  id: number;
  name: string;
  slug: string;
  owner_id: number;
  is_public: boolean;
  live: Version | null;
  training: Version | null;
}

export interface TensorSpec {
  board: { width: number; height: number };
  inputs: Record<string, { shape: number[]; kind: string; order?: string[] }>;
  output: { shape: number[]; order: string[] };
  decay_every: number;
  match_step_cap: number;
}

export interface TrainingJob {
  id: number;
  model_id: number;
  mode: string;
  status: string;
  episodes: number;
  episodes_done: number;
  metrics: Record<string, unknown>;
  opponent_kind: string | null;
  opponent_model_id: number | null;
  error: string | null;
}

export interface MatchSummary {
  id: number;
  status: string;
  board: { width: number; height: number };
  model_a_id: number;
  model_b_id: number;
  seed: number;
  decay_every: number;
  aggregate: Record<string, unknown>;
  error: string | null;
}

export interface Timing {
  samples: number;
  median_ms: number | null;
  p95_ms: number | null;
  min_ms: number | null;
  ticks_per_second: number | null;
}

export interface Evaluation {
  mode: "solo" | "versus";
  runs: number;
  board: { width: number; height: number };
  success_rate?: number;
  successes?: number;
  timeouts?: number;
  avg_actions?: number;
  best_actions?: number;
  avg_actions_per_cell?: number;
  avg_length?: number;
  best_length?: number;
  avg_food?: number;
  avg_ticks?: number;
  fill_pct?: number;
  max_score?: number;
  wins?: number;
  losses?: number;
  draws?: number;
  win_rate?: number;
  avg_score?: number;
  avg_opponent_score?: number;
  timing?: Timing;
}

export interface LeaderboardRow {
  model_id: number;
  name: string;
  slug: string;
  version: number;
  board: { width: number; height: number };
  promoted_at: string | null;
  mode: string;
  success_rate: number | null;
  avg_actions: number | null;
  best_actions: number | null;
  avg_length: number | null;
  fill_pct: number | null;
  win_rate: number | null;
  median_ms: number | null;
  ticks_per_second: number | null;
}

export interface Rewards {
  food: number;
  death: number;
  step: number;
  space: number;
  win: number;
  tail: number;
  max_steps_without_food: number;
}

export interface GraphDefinition {
  version: number;
  board_w?: number;
  board_h?: number;
  nodes: Array<{
    id: string;
    kind: string;
    input?: string;
    config?: Record<string, unknown>;
    /** Where the user put it. Absent on an older definition or a fresh build. */
    position?: { x: number; y: number };
  }>;
  edges: Array<{ from: string; to: string; slot?: number }>;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, {
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
      ...(init.headers ?? {}),
    },
    ...init,
  });
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      detail = typeof body.error === "string" ? body.error : JSON.stringify(body.error ?? body);
    } catch {
      /* keep the status text */
    }
    throw new Error(detail);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  // auth
  register: (username: string, password: string) =>
    request<User>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    }),
  login: (username: string, password: string) =>
    request<User>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    }),
  logout: () => request<{ ok: boolean }>("/api/auth/logout", { method: "POST" }),
  me: () => request<User>("/api/auth/me"),

  // models
  models: () => request<{ data: ModelSummary[] }>("/api/models"),
  model: (id: number) => request<ModelSummary>(`/api/models/${id}`),
  createModel: (name: string, preset: string) =>
    request<ModelSummary>("/api/models", {
      method: "POST",
      body: JSON.stringify({ name, preset }),
    }),
  deleteModel: (id: number) =>
    request<void>(`/api/models/${id}`, { method: "DELETE" }),
  graph: (id: number) =>
    request<{ definition: GraphDefinition; board: { width: number; height: number }; graph_hash: string }>(
      `/api/models/${id}/graph`,
    ),
  saveGraph: (id: number, definition: GraphDefinition) =>
    request<{ graph_hash: string; board: { width: number; height: number }; errors: unknown[] }>(
      `/api/models/${id}/graph`,
      { method: "PUT", body: JSON.stringify({ definition }) },
    ),
  validateGraph: (id: number, definition: GraphDefinition) =>
    request<{
      ok: boolean;
      error: { node_id: string | null; message: string } | null;
      shapes: Record<string, string>;
      warnings?: Array<{ node_id: string; message: string }>;
    }>(`/api/models/${id}/graph/validate`, {
      method: "POST",
      body: JSON.stringify({ definition }),
    }),
  compile: (id: number) =>
    request<{ ok: boolean; status: string }>(`/api/models/${id}/compile`, {
      method: "POST",
    }),
  publishGraph: (id: number) =>
    request<{ ok: boolean; published_at: string }>(`/api/models/${id}/graph/publish`, {
      method: "POST",
    }),
  publish: (id: number) =>
    request<{ ok: boolean; version: number; evaluation: Record<string, unknown> }>(
      `/api/models/${id}/publish`,
      {
        method: "POST",
      },
    ),
  promote: (id: number) =>
    request<{ ok: boolean; version: number }>(`/api/models/${id}/promote`, {
      method: "POST",
    }),
  rewards: (id: number) => request<Rewards>(`/api/models/${id}/rewards`),
  saveRewards: (id: number, rewards: Rewards) =>
    request<{ ok: boolean }>(`/api/models/${id}/rewards`, {
      method: "PUT",
      body: JSON.stringify(rewards),
    }),
  tensorSpec: (id: number) => request<TensorSpec>(`/api/models/${id}/tensor-spec`),
  evaluate: (
    id: number,
    kind: "training" | "live",
    opponentModelId?: number | null,
  ) => {
    const params = new URLSearchParams({ kind });
    if (opponentModelId) params.set("opponent_model_id", String(opponentModelId));
    return request<Evaluation>(`/api/models/${id}/evaluate?${params}`, {
      method: "POST",
    });
  },
  leaderboard: (sort = "actions", board?: number) => {
    const params = new URLSearchParams({ sort });
    if (board) params.set("board", String(board));
    return request<{
      data: LeaderboardRow[];
      meta: {
        count: number;
        sort: string;
        board: number | null;
        boards: number[];
        stale: number;
        unmeasured: number;
      };
    }>(`/api/public/leaderboard?${params}`);
  },

  // training
  // Only history is readable now: training runs in the browser, so there is no job to
  // start, control or follow.
  jobs: () => request<{ data: TrainingJob[] }>("/api/training/jobs"),
  job: (id: number) => request<TrainingJob>(`/api/training/jobs/${id}`),
  trainingHistory: (modelId: number) =>
    request<{
      model_id: number;
      metrics: Record<string, unknown>;
      series: { solo: unknown[]; versus: unknown[] };
    }>(`/api/training/models/${modelId}/history`),

  // matches
  matches: () => request<{ data: MatchSummary[] }>("/api/matches"),
  match: (id: number) =>
    request<{
      id: number;
      status: string;
      board: { width: number; height: number };
      seed: number;
      decay_every: number;
      model_a_id: number;
      model_b_id: number;
      rounds: Array<Record<string, unknown>>;
      aggregate: Record<string, unknown>;
      error: string | null;
    }>(`/api/matches/${id}`),
  createMatch: (payload: {
    model_a_id: number;
    model_b_id: number;
    seed?: number;
    decay_every?: number;
  }) =>
    request<{ id: number; status: string }>("/api/matches", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  tournaments: () => request<{ data: Array<Record<string, unknown>> }>("/api/tournaments"),
  tournament: (id: number) =>
    request<{
      id: number;
      name: string;
      status: string;
      entries: Array<Record<string, unknown>>;
      standings: Array<{ model_id: number; wins: number; score: number; matches: number }>;
    }>(`/api/tournaments/${id}`),
  createTournament: (name: string, model_ids: number[], seed = 1337) =>
    request<{ id: number; pairs: number }>("/api/tournaments", {
      method: "POST",
      body: JSON.stringify({ name, model_ids, seed }),
    }),

  // public
  publicModels: () =>
    request<{
      data: Array<{
        id: number;
        name: string;
        slug: string;
        version: number;
        board: { width: number; height: number };
        metrics: Record<string, unknown>;
        model_url: string;
      }>;
    }>("/api/public/models"),
  spec: () => request<TensorSpec>("/api/public/spec"),

  // admin
  adminSettings: () =>
    request<{
      board: { width: number; height: number };
      decay_every: number;
      match_step_cap: number;
      max_board: number;
    }>("/api/admin/settings"),
  saveAdminSettings: (payload: Record<string, number>) =>
    request<{ board: { width: number; height: number }; invalidated: number; recompile_required: boolean }>(
      "/api/admin/settings",
      { method: "PATCH", body: JSON.stringify(payload) },
    ),
  adminUsers: () =>
    request<{
      data: Array<{
        id: number;
        username: string;
        role: string;
        is_active: boolean;
        models: number;
      }>;
    }>("/api/admin/users"),
  patchUser: (id: number, payload: { is_active?: boolean; role?: string }) =>
    request<{ ok: boolean }>(`/api/admin/users/${id}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  adminStatus: () =>
    request<{
      users: number;
      models: number;
      jobs: Record<string, number>;
      matches: Record<string, number>;
      inference_sessions: number;
      data_dir: string;
    }>("/api/admin/status"),
};
