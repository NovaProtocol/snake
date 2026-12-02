from __future__ import annotations

import datetime as dt

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(16), default="user")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    date_created: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    models: Mapped[list["Model"]] = relationship(back_populates="owner")


class Model(Base):
    __tablename__ = "models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(96))
    slug: Mapped[str] = mapped_column(String(96), index=True)
    is_public: Mapped[bool] = mapped_column(Boolean, default=True)
    date_created: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    owner: Mapped[User] = relationship(back_populates="models")
    graph: Mapped["ModelGraph | None"] = relationship(
        back_populates="model", uselist=False, cascade="all, delete-orphan"
    )
    rewards: Mapped["RewardConfig | None"] = relationship(
        back_populates="model", uselist=False, cascade="all, delete-orphan"
    )
    logs: Mapped[list["ModelLog"]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )
    versions: Mapped[list["ModelVersion"]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )
    states: Mapped[list["ModelState"]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )


class ModelGraph(Base):
    __tablename__ = "model_graphs"
    __table_args__ = (UniqueConstraint("model_id", name="uq_graph_model"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("models.id"), nullable=False, index=True
    )
    # The graph being edited and trained. Private to the owner.
    definition: Mapped[dict] = mapped_column(JSON, default=dict)
    # The graph the world sees, copied over only from the model page. Empty means nothing
    # has been published yet, and public play falls back to `definition`.
    public_definition: Mapped[dict] = mapped_column(JSON, default=dict)
    graph_hash: Mapped[str] = mapped_column(String(64), default="")
    board_w: Mapped[int] = mapped_column(Integer, default=20)
    board_h: Mapped[int] = mapped_column(Integer, default=20)
    date_modified: Mapped[dt.datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow
    )

    model: Mapped[Model] = relationship(back_populates="graph")


class ModelState(Base):
    """One network: a graph and the weights that belong to it.

    A model owns exactly two - `private`, which training writes, and `public`, which only a
    publish writes. They are separate networks on purpose: their graphs may differ, their
    weights may differ, and no code compares them. Before this, one model had two graphs and a
    single weight file, and every reader guessed which pair it was looking at; a graph edit left
    the editor and the trainer disagreeing, and the preview played noise.

    Weights and the ONNX artifact are stored here rather than only on disk so the web process -
    which deliberately ships no torch - can serve them, and so a state is one row that is
    written or read whole. Base64 float32 because it is the one encoding both images read
    cheaply: `atob` plus a Float32Array in the browser, `base64.b64decode` here.
    """

    __tablename__ = "model_states"
    __table_args__ = (UniqueConstraint("model_id", "kind", name="uq_state_kind"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("models.id"), nullable=False, index=True
    )
    # "private" (training) or "public" (published). This flag is the whole distinction.
    kind: Mapped[str] = mapped_column(String(16), default="private")
    definition: Mapped[dict] = mapped_column(JSON, default=dict)
    graph_hash: Mapped[str] = mapped_column(String(64), default="")
    board_w: Mapped[int] = mapped_column(Integer, default=20)
    board_h: Mapped[int] = mapped_column(Integer, default=20)
    # {"tensors": {name: {"shape": [...], "b64": "..."}}}. Shaped the same as the JSON mirror
    # the browser used to read, so nothing downstream needs a new decoder.
    weights: Mapped[dict] = mapped_column(JSON, default=dict)
    # The compiled artifact for inference, base64 of the file bytes. Text rather than a blob
    # on purpose: `aiomysql` 0.3 passes a `bytes` parameter through `pymysql`'s
    # `escape_bytes_prefixed`, which that library turned into a placeholder string, so any
    # bytes bind raises `TypeError: 'str' object is not callable` at the driver. A blob column
    # cannot be written at all until that is fixed upstream; base64 cannot be avoided and
    # costs a third more storage. LONGTEXT because MySQL's TEXT stops at 64 KB and these
    # artifacts are 400-700 KB.
    onnx: Mapped[str | None] = mapped_column(
        Text().with_variant(LONGTEXT, "mysql"), nullable=True
    )
    params: Mapped[int] = mapped_column(Integer, default=0)
    episodes: Mapped[int] = mapped_column(Integer, default=0)
    batches: Mapped[int] = mapped_column(Integer, default=0)
    date_modified: Mapped[dt.datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow
    )

    model: Mapped[Model] = relationship(back_populates="states")


class RewardConfig(Base):
    __tablename__ = "reward_configs"
    __table_args__ = (UniqueConstraint("model_id", name="uq_reward_model"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("models.id"), nullable=False, index=True
    )
    food: Mapped[float] = mapped_column(default=10.0)
    death: Mapped[float] = mapped_column(default=-10.0)
    step: Mapped[float] = mapped_column(default=-0.01)
    space: Mapped[float] = mapped_column(default=0.1)
    win: Mapped[float] = mapped_column(default=50.0)
    tail: Mapped[float] = mapped_column(default=-0.5)
    max_steps_without_food: Mapped[int] = mapped_column(Integer, default=0)
    date_modified: Mapped[dt.datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow
    )

    model: Mapped[Model] = relationship(back_populates="rewards")


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("model_id", "kind", name="uq_version_kind"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("models.id"), nullable=False, index=True
    )
    kind: Mapped[str] = mapped_column(String(16), default="training")
    version: Mapped[int] = mapped_column(Integer, default=0)
    graph_hash: Mapped[str] = mapped_column(String(64), default="")
    board_w: Mapped[int] = mapped_column(Integer, default=20)
    board_h: Mapped[int] = mapped_column(Integer, default=20)
    onnx_path: Mapped[str | None] = mapped_column(String(255))
    state_path: Mapped[str | None] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(24), default="pending")
    error: Mapped[str | None] = mapped_column(Text)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    promoted_at: Mapped[dt.datetime | None] = mapped_column(DateTime)
    date_created: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    date_modified: Mapped[dt.datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow
    )

    model: Mapped[Model] = relationship(back_populates="versions")


class RewardProgramRow(Base):
    """A reward program: the block graph that produces the training reward.

    Stored as JSON because the shape is defined by the client's block catalogue, and the
    server only needs to store and hand it back. Two columns rather than one blob so a
    program can be listed and copied without parsing.
    """

    __tablename__ = "reward_programs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # Nullable, and no longer meaningful. A program is a standalone library entry: it is not
    # attached to a model, and no model owns one. The column survives only because older rows
    # carry a value and dropping a column means a migration; nothing reads it to decide what a
    # model may do. Treat `model_id IS NULL` as the normal state for anything new.
    model_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("models.id", ondelete="SET NULL"), nullable=True, index=True
    )
    owner_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(96), default="Untitled")
    visibility: Mapped[str] = mapped_column(String(16), default="private")
    description: Mapped[str] = mapped_column(Text, default="")
    blocks: Mapped[list] = mapped_column(JSON, default=list)
    edges: Mapped[list] = mapped_column(JSON, default=list)
    # Free-form labels the owner chooses ("early-game", "versus", "maze"). Stored as JSON
    # because the set is open and never queried by a single tag server-side.
    tags: Mapped[list] = mapped_column(JSON, default=list)
    date_created: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    date_modified: Mapped[dt.datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow
    )


class RewardProgramMark(Base):
    """One user's opinion of one program: a vote and a favourite flag.

    Separate from the program row so votes are cheap to count and a program can be listed
    with its totals without loading every voter.
    """

    __tablename__ = "reward_program_marks"
    __table_args__ = (
        UniqueConstraint("program_id", "user_id", name="uq_mark_program_user"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    program_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("reward_programs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # -1 downvote, 0 no vote, 1 upvote.
    vote: Mapped[int] = mapped_column(Integer, default=0)
    favourite: Mapped[bool] = mapped_column(Boolean, default=False)
    date_modified: Mapped[dt.datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow
    )


class RewardPlan(Base):
    """A schedule of programs across a training run.

    Training can switch programs part-way: fifty episodes of one program to learn approach,
    then the rest under a survival program. The plan is stored on the model so the browser
    can read it before starting and the same schedule is reproducible.
    """

    __tablename__ = "reward_plans"
    __table_args__ = (UniqueConstraint("model_id", name="uq_reward_plan_model"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # [{"program_id": 3, "episodes": 50}, {"program_id": null, "episodes": 0}]
    # A null program means the built-in reward terms. Episodes 0 means "the rest".
    segments: Mapped[list] = mapped_column(JSON, default=list)
    date_modified: Mapped[dt.datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow
    )


class ModelLog(Base):
    """Every line the trainer wrote for a model, kept across jobs.

    The job's own console lives in its `metrics` JSON, is bounded to 200 lines, and dies with
    the job - so a model's history was, in practice, whatever its last job happened to say.
    This is the record that survives: a new job appends to it rather than replacing it.

    Cleared when the weights are reset, because at that point the history describes weights
    that no longer exist, and a log that claims a model reached length 40 while its weights
    are fresh is worse than no log.
    """

    __tablename__ = "model_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # The job that wrote the line. Kept as a plain integer: a log line is a record of what
    # happened, and it must not disappear because the job row was cleaned up.
    job_id: Mapped[int | None] = mapped_column(Integer, index=True)
    at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    # "trainer" for what the run did, "job" for queue and lifecycle events.
    source: Mapped[str] = mapped_column(String(16), default="trainer")
    line: Mapped[str] = mapped_column(Text)

    model: Mapped["Model"] = relationship(back_populates="logs")


class BenchmarkRequest(Base):
    """A one-off measurement of a graph, run where torch is.

    Deliberately separate from `TrainingJob`: a benchmark must not take a queue slot, must not
    touch the model's stored weights, and must never be resumable. It exists to answer "how
    long would this take" before anyone spends twenty batches finding out.
    """

    __tablename__ = "benchmark_requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(Integer, ForeignKey("models.id"), nullable=False, index=True)
    owner_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    definition: Mapped[dict] = mapped_column(JSON, default=dict)
    program: Mapped[dict] = mapped_column(JSON, default=dict)
    board_w: Mapped[int] = mapped_column(Integer, default=20)
    board_h: Mapped[int] = mapped_column(Integer, default=20)
    ticks: Mapped[int] = mapped_column(Integer, default=5)
    # The wiring this measured. A benchmark is only valid for the graph it timed, so a graph
    # edited after measuring must be measured again before it can be trained - otherwise the
    # estimate describes something that no longer exists.
    graph_hash: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default="queued")
    # `result` holds the measured numbers; `error` holds why it could not be measured. A
    # failed benchmark must never look like a fast one.
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    date_created: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.utcnow)
    date_finished: Mapped[dt.datetime | None] = mapped_column(DateTime)


class TrainingJob(Base):
    __tablename__ = "training_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("models.id"), nullable=False, index=True
    )
    owner_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=False, index=True
    )
    mode: Mapped[str] = mapped_column(String(16), default="solo")
    # Which learner runs this job: `policy` (per-tick REINFORCE), `ppo` (rollout + GAE) or
    # `dqn` (Double DQN). Stored on the job so a run is reproducible after the default changes.
    trainer: Mapped[str] = mapped_column(String(16), default="policy")
    opponent_kind: Mapped[str | None] = mapped_column(String(16))
    opponent_model_id: Mapped[int | None] = mapped_column(Integer)
    episodes: Mapped[int] = mapped_column(Integer, default=100)
    episodes_done: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(16), default="queued")
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    # The reward program, already compiled to opcodes by the browser. Stored rather than
    # referenced so a job keeps the objective it was queued with even if the program is
    # edited while it waits.
    program: Mapped[dict] = mapped_column(JSON, default=dict)
    # Batches, not episodes: one batch is a fixed number of ticks across every arena.
    batches: Mapped[int] = mapped_column(Integer, default=0)
    batches_done: Mapped[int] = mapped_column(Integer, default=0)
    batch_size: Mapped[int] = mapped_column(Integer, default=1024)
    # Stored on the job rather than read from the trainer's defaults, so a run keeps the
    # settings it was queued with even if the defaults are retuned while it waits, and so the
    # page can report what a finished run actually used.
    learning_rate: Mapped[float] = mapped_column(Float, default=0.003)
    step_every: Mapped[int] = mapped_column(Integer, default=128)
    # How many networks play this run. 1 is a single lineage; above that the arenas are split
    # between them and the worse half is replaced by the better half each generation.
    population: Mapped[int] = mapped_column(Integer, default=1)
    # Queue ordering. A job is queued, then running, then finished; `cancel_requested` lets a
    # user leave the line without needing the worker's permission.
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    # A hard stop, distinct from `cancel_requested`. A cancel keeps whatever the run has
    # learned; a force stop discards the batch in progress and keeps only what was saved
    # before it started. Both detach a queued job from the line immediately.
    force_stop: Mapped[bool] = mapped_column(Boolean, default=False)
    # Written every few seconds by the worker that holds the run. Reclaiming a job used to
    # rely on the last console line, which only appears when a batch finishes - and a batch is
    # longer than the reclaim window, so live jobs were being stolen as if they were dead.
    heartbeat_at: Mapped[dt.datetime | None] = mapped_column(DateTime)
    queue_seq: Mapped[int] = mapped_column(Integer, default=0, index=True)
    date_created: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    date_started: Mapped[dt.datetime | None] = mapped_column(DateTime)
    date_finished: Mapped[dt.datetime | None] = mapped_column(DateTime)


class Match(Base):
    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(String(16), default="queued")
    board_w: Mapped[int] = mapped_column(Integer, default=20)
    board_h: Mapped[int] = mapped_column(Integer, default=20)
    decay_every: Mapped[int] = mapped_column(Integer, default=50)
    seed: Mapped[int] = mapped_column(Integer, default=1337)
    model_a_id: Mapped[int] = mapped_column(Integer, index=True)
    model_b_id: Mapped[int] = mapped_column(Integer, index=True)
    rounds: Mapped[list] = mapped_column(JSON, default=list)
    aggregate: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    created_by: Mapped[int | None] = mapped_column(Integer)
    date_created: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    date_finished: Mapped[dt.datetime | None] = mapped_column(DateTime)


class Tournament(Base):
    __tablename__ = "tournaments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(96))
    status: Mapped[str] = mapped_column(String(16), default="queued")
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    created_by: Mapped[int | None] = mapped_column(Integer)
    date_created: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    date_finished: Mapped[dt.datetime | None] = mapped_column(DateTime)


class TournamentEntry(Base):
    __tablename__ = "tournament_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tournament_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("tournaments.id"), nullable=False, index=True
    )
    model_a_id: Mapped[int] = mapped_column(Integer)
    model_b_id: Mapped[int] = mapped_column(Integer)
    match_id: Mapped[int | None] = mapped_column(Integer)
    result: Mapped[dict] = mapped_column(JSON, default=dict)


class GlobalSetting(Base):
    __tablename__ = "global_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON, default=dict)
