"""Cross-board play, model versioning, and graph hints."""

from __future__ import annotations

import json

import pytest

from shared.engine.frame import WALL, fit, pad_plane
from shared.engine.observe import build_inputs
from shared.engine.spawn import create_solo
from shared.graph import default_graph
from shared.graph.shapes import graph_warnings


def test_bigger_model_sees_a_smaller_arena_padded_as_walls():
    arena = create_solo(10, 10, 7, step_cap=20)
    inputs = build_inputs(arena, 0, 20, 20)
    values, shape = inputs["board.self"]
    assert shape == [1, 20, 20]
    assert len(values) == 400
    walls = sum(1 for value in values if value == WALL)
    assert walls == 400 - 100
    # Arena content stays at the same coordinates.
    head_x, head_y = arena.snakes[0].head
    assert values[head_y * 20 + head_x] > 0


def test_same_size_needs_no_padding():
    arena = create_solo(20, 20, 7, step_cap=20)
    plain = build_inputs(arena, 0)["board.self"]
    framed = build_inputs(arena, 0, 20, 20)["board.self"]
    assert plain == framed


def test_model_smaller_than_the_arena_is_refused():
    arena = create_solo(20, 20, 7, step_cap=20)
    with pytest.raises(ValueError) as info:
        build_inputs(arena, 0, 10, 10)
    assert "cannot see" in str(info.value)


def test_pad_plane_keeps_rows_aligned():
    arena = create_solo(4, 3, 1, step_cap=5)
    frame = fit(arena, 6, 5)
    values = list(range(12))
    padded = pad_plane(values, arena, frame)
    assert len(padded) == 30
    # Row 0 of the arena lands in the first four cells of row 0.
    assert padded[0:4] == [0, 1, 2, 3]
    assert padded[4:6] == [WALL, WALL]
    # Row 1 starts at frame width, not arena width.
    assert padded[6:10] == [4, 5, 6, 7]


def test_concat_on_board_layers_at_a_wrong_axis_warns():
    definition = json.loads(json.dumps(default_graph()))
    assert graph_warnings(definition) == []
    for node in definition["nodes"]:
        if node["id"] == "stack":
            node["config"]["axis"] = 1
    warnings = graph_warnings(definition)
    assert len(warnings) == 1
    assert warnings[0]["node_id"] == "stack"
    assert "axis 0" in warnings[0]["message"]


def test_concat_of_a_grid_and_a_vector_explains_itself():
    from shared.graph.shapes import GraphShapeError, shape_graph

    definition = {
        "version": 1,
        "nodes": [
            {"id": "self", "kind": "input", "input": "board.self"},
            {"id": "extras", "kind": "input", "input": "extras"},
            {"id": "mix", "kind": "concat", "config": {"axis": -1}},
            {"id": "out", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "self", "to": "mix"},
            {"from": "extras", "to": "mix"},
            {"from": "mix", "to": "out"},
        ],
    }
    with pytest.raises(GraphShapeError) as info:
        shape_graph(definition, 20, 20)
    assert "flatten" in info.value.message.lower()


def test_editing_a_graph_keeps_the_models_own_board(user, client, admin):
    """A model keeps its compiled board when its graph is edited.

    The admin board is deliberately moved to a different size first, so a handler that
    stamped the arena size onto the model would be caught.
    """
    created = client.post("/api/models", json={"name": "Keep", "preset": "two_branch"})
    model_id = created.json()["id"]
    before = created.json()["training"]["board"]
    assert before == {"width": 20, "height": 20}

    try:
        # Admin shrinks the arena; the existing model must not follow.
        client.patch("/api/admin/settings", json={"board_width": 10, "board_height": 10})

        graph = client.get(f"/api/models/{model_id}/graph").json()["definition"]
        graph["nodes"].append({"id": "extra", "kind": "relu", "config": {}})
        graph["edges"] = [
            e for e in graph["edges"] if not (e["from"] == "head" and e["to"] == "scores")
        ]
        graph["edges"] += [
            {"from": "head", "to": "extra"},
            {"from": "extra", "to": "scores"},
        ]
        client.put(f"/api/models/{model_id}/graph", json={"definition": graph})

        stored = client.get(f"/api/models/{model_id}/graph").json()["board"]
        assert stored == before, "editing the graph resized the model to the arena"
    finally:
        client.patch("/api/admin/settings", json={"board_width": 20, "board_height": 20})


def test_partial_shapes_survive_a_dangling_node():
    """One unwired node must not blank the whole canvas."""
    import json

    from shared.graph import default_graph
    from shared.graph.shapes import shape_graph_partial

    good = default_graph()
    shapes, failure = shape_graph_partial(good, 20, 20)
    assert failure is None
    assert len(shapes) == len(good["nodes"])

    with_dangling = json.loads(json.dumps(good))
    with_dangling["nodes"].append({"id": "dropped", "kind": "relu", "config": {}})
    shapes, failure = shape_graph_partial(with_dangling, 20, 20)

    assert failure is not None
    assert failure.node_id == "dropped"
    # Every node that was fine before is still shaped.
    for node in good["nodes"]:
        assert node["id"] in shapes, node["id"]


def test_partial_shapes_report_a_bad_terminal_node():
    import json

    from shared.graph import default_graph
    from shared.graph.shapes import shape_graph_partial

    bad = json.loads(json.dumps(default_graph()))
    for node in bad["nodes"]:
        if node["id"] == "head":
            node["config"]["units"] = 7
    shapes, failure = shape_graph_partial(bad, 20, 20)
    assert failure is not None
    assert failure.node_id == "scores"


def test_evaluation_reports_solo_numbers(user, client):
    """Benchmarking a compiled model returns usable metrics and stores them."""
    import asyncio

    from shared.db import session_factory
    from shared.models import Model
    from trainer.worker import compile_training_version

    created = client.post("/api/models", json={"name": "Bench", "preset": "simple_hidden"})
    model_id = created.json()["id"]

    async def _compile():
        async with session_factory()() as db:
            await compile_training_version(db, await db.get(Model, model_id))

    asyncio.run(_compile())

    response = client.post(f"/api/models/{model_id}/evaluate?kind=training")
    assert response.status_code == 200, response.text
    report = response.json()

    assert report["mode"] == "solo"
    assert report["runs"] == 20
    assert 0.0 <= report["success_rate"] <= 1.0
    assert report["avg_length"] >= 3
    assert report["max_score"] == 400
    # The report is persisted on the version, so the page can show it without re-running.
    stored = client.get(f"/api/models/{model_id}").json()["training"]["metrics"]["evaluation"]
    assert stored["runs"] == 20


def test_evaluation_refuses_an_uncompiled_model(user, client):
    created = client.post("/api/models", json={"name": "NoCompile", "preset": "two_branch"})
    model_id = created.json()["id"]
    response = client.post(f"/api/models/{model_id}/evaluate?kind=training")
    assert response.status_code == 409


def test_evaluation_rejects_an_unknown_kind(user, client):
    created = client.post("/api/models", json={"name": "Kind", "preset": "two_branch"})
    model_id = created.json()["id"]
    assert client.post(f"/api/models/{model_id}/evaluate?kind=both").status_code == 400


def test_benchmark_uses_fixed_seeds_and_reports_actions_and_timing(user, client):
    """The report must carry the two headline numbers and a timing probe."""
    import asyncio

    from shared.db import session_factory
    from shared.models import Model
    from trainer.worker import compile_training_version

    created = client.post("/api/models", json={"name": "Bench2", "preset": "simple_hidden"})
    model_id = created.json()["id"]

    async def _compile():
        async with session_factory()() as db:
            await compile_training_version(db, await db.get(Model, model_id))

    asyncio.run(_compile())

    report = client.post(f"/api/models/{model_id}/evaluate?kind=training").json()
    assert report["runs"] == 20, "the seed set must be fixed, not caller-supplied"
    assert "avg_actions" in report and "avg_actions_per_cell" in report
    timing = report["timing"]
    assert timing["samples"] > 0
    assert timing["median_ms"] and timing["median_ms"] > 0
    assert timing["ticks_per_second"] and timing["ticks_per_second"] > 0
    assert timing["p95_ms"] >= timing["median_ms"]


def test_promotion_benchmarks_before_going_live(user, client):
    """Promote must run the session itself, so the public version is never unmeasured."""
    import asyncio

    from shared.db import session_factory
    from shared.models import Model
    from trainer.worker import compile_training_version

    created = client.post("/api/models", json={"name": "Gate", "preset": "simple_hidden"})
    model_id = created.json()["id"]

    async def _compile():
        async with session_factory()() as db:
            await compile_training_version(db, await db.get(Model, model_id))

    asyncio.run(_compile())

    promoted = client.post(f"/api/models/{model_id}/promote")
    assert promoted.status_code == 200, promoted.text
    report = promoted.json()["evaluation"]
    assert report["runs"] == 20
    assert report["avg_actions"] is not None

    live = client.get(f"/api/models/{model_id}").json()["live"]
    assert live["metrics"]["evaluation"]["runs"] == 20


def test_leaderboard_ranks_and_skips_unbenchmarked(user, client, admin):
    """Only models with a stored benchmark appear, and the order follows the metric."""
    response = client.get("/api/public/leaderboard?sort=actions")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["meta"]["sort"] == "actions"
    for row in body["data"]:
        assert row["avg_actions"] is not None
        assert row["board"]["width"] == row["board"]["height"]

    # Unknown sort falls back rather than erroring.
    fallback = client.get("/api/public/leaderboard?sort=nonsense").json()
    assert fallback["meta"]["sort"] == "actions"


def test_leaderboard_is_scoped_to_one_board(user, client, admin):
    """A cross-size table is meaningless, so ranking happens within one size.

    Two models are promoted at different sizes first, so the filter is actually exercised:
    with it removed, the 20x20 query leaks the 8x8 model.
    """
    import asyncio

    from shared.db import session_factory
    from shared.models import Model, ModelVersion, utcnow
    from trainer.worker import compile_training_version

    async def _promote(size: int, name: str) -> int:
        from shared.graph import simple_hidden

        async with session_factory()() as db:
            model = Model(owner_id=1, name=name, slug=f"{name}-{size}".lower())
            db.add(model)
            await db.flush()
            from shared.models import ModelGraph, RewardConfig

            db.add(
                ModelGraph(
                    model_id=model.id,
                    definition=simple_hidden(size, size),
                    graph_hash=f"h{size}",
                    board_w=size,
                    board_h=size,
                )
            )
            db.add(RewardConfig(model_id=model.id))
            version = ModelVersion(
                model_id=model.id,
                kind="training",
                version=1,
                graph_hash=f"h{size}",
                board_w=size,
                board_h=size,
                status="pending",
            )
            db.add(version)
            await db.commit()
            await compile_training_version(db, model)
            return model.id

    small = asyncio.run(_promote(8, "Small8"))
    large = asyncio.run(_promote(20, "Big20"))

    for model_id in (small, large):
        assert client.post(f"/api/models/{model_id}/promote").status_code == 200

    twenty = client.get("/api/public/leaderboard?sort=ticks&board=20").json()
    ids = {row["model_id"] for row in twenty["data"]}
    assert large in ids
    assert small not in ids, "the 8x8 model leaked into the 20x20 board"
    for row in twenty["data"]:
        assert row["board"]["width"] == 20

    eight = client.get("/api/public/leaderboard?sort=ticks&board=8").json()
    assert {row["model_id"] for row in eight["data"]} >= {small}

    # Whatever exists is advertised, so the dropdown can offer real options.
    assert {8, 20} <= set(eight["meta"]["boards"])


def test_leaderboard_lists_the_sizes_that_exist(user, client, admin):
    body = client.get("/api/public/leaderboard").json()
    # Whatever has been promoted in this run, the advertised sizes match the rows.
    seen = {row["board"]["width"] for row in body["data"]}
    for size in seen:
        assert size in body["meta"]["boards"]
    for size in body["meta"]["boards"]:
        assert size == int(size) and size > 0


def test_reachable_cells_detects_a_boxed_head():
    """A head with no exit has almost no room; an open board is nearly full."""
    from shared.engine.spawn import create_solo

    open_arena = create_solo(20, 20, 7, step_cap=10)
    # The head sits at (10,10); nothing surrounds it.
    assert open_arena.reachable_cells(0) >= 397

    boxed = create_solo(20, 20, 7, step_cap=10)
    boxed.snakes[0].cells = [
        (5, 5),                                           # head
        (4, 4), (5, 4), (6, 4), (6, 5), (6, 6), (5, 6), (4, 6), (4, 5),  # ring
        (3, 5), (3, 4), (3, 3),                           # tail trails away
    ]
    assert boxed.reachable_cells(0) == 1
    assert boxed.legal_directions(0) == []


def test_tail_reachable_is_false_when_sealed():
    """Losing the tail path is the enclosure warning the reward charges for."""
    from shared.engine.spawn import create_solo

    straight = create_solo(20, 20, 7, step_cap=10)
    straight.snakes[0].cells = [(2, 2), (3, 2), (4, 2), (5, 2), (6, 2)]
    assert straight.tail_reachable(0) is True

    sealed = create_solo(20, 20, 7, step_cap=10)
    sealed.snakes[0].cells = [
        (5, 5),
        (4, 4), (5, 4), (6, 4), (6, 5), (6, 6), (5, 6), (4, 6), (4, 5),
        (3, 5), (3, 4), (3, 3),
    ]
    assert sealed.tail_reachable(0) is False


def test_tail_cost_is_charged_when_the_path_closes():
    from shared.rewards import Rewards, step_reward

    rewards = Rewards()
    open_tick = step_reward(
        rewards, ate=False, died=False, won=False, reachable_ratio=0.9, tail_open=True
    )
    closed_tick = step_reward(
        rewards, ate=False, died=False, won=False, reachable_ratio=0.9, tail_open=False
    )
    assert closed_tick < open_tick
    assert open_tick - closed_tick == abs(rewards.tail)
    assert rewards.tail < 0


def test_free_space_budget_ends_a_stalled_episode():
    """The budget is free cells, not a fixed cap, so it shrinks as the board fills."""
    from trainer.runner import TrainConfig, Trainer
    from shared.graph import PRESETS
    from shared.rewards import Rewards

    config = TrainConfig(
        width=12, height=12, episodes=1, seed=5, step_cap=10**9,
        rewards=Rewards(), use_free_space_budget=True,
    )
    trainer = Trainer({**PRESETS["training"], "board_w": 12, "board_h": 12}, config)
    stats = trainer.run_episode()

    # The allowance is free cells since the last meal, so an episode cannot exceed
    # (meals + 1) x board area. It must stay far below a fixed 1,500-tick cap.
    ceiling = (stats.food + 1) * 12 * 12 + 2
    assert stats.ticks <= ceiling, f"ran {stats.ticks} ticks, ceiling {ceiling}"
    assert stats.ticks < 1500
    assert stats.starved or stats.died or stats.won
