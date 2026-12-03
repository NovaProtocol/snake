"""A graph the server would not train must not be storable.

The browser shows a live cost estimate and refuses to save an unaffordable graph, but that is a
courtesy, not a control: `PUT /api/models/{id}/graph` is a public endpoint and anyone can send a
hostile definition without ever loading the page.

The attack is not memory, it is time. A graph costing an hour per batch does not crash the
worker - it occupies the only queue slot and starves every other user, which is exactly what a
save-time limit has to prevent. The parameter ceiling catches it before shaping, because a single
Dense of 500,000 units passes the shape pass and costs 600M parameters.
"""

from __future__ import annotations

import pytest

from shared.graph.cost import (
    MAX_MACS,
    MAX_NODES,
    TRAINING_MEMORY_LIMIT_MB,
    GraphTooExpensive,
    check_graph,
    estimate_graph,
)
from shared.graph.schema import PRESETS, sprint_preset


def _hostile_units(units: int) -> dict:
    graph = sprint_preset()
    for node in graph["nodes"]:
        if node["id"] == "board":
            node["config"] = {"units": units}
    return graph


def test_every_preset_is_cheap_enough_to_save():
    """The built-in presets must pass their own guard, or the product is unusable."""
    for name, preset in PRESETS.items():
        cost = check_graph(preset, 20, 20)
        assert cost.macs < MAX_MACS, name
        assert cost.memory_mb < TRAINING_MEMORY_LIMIT_MB, name


def test_the_estimate_matches_the_parameters_actually_built():
    """A cost model that disagrees with the module is a cost model nobody can trust.

    It drifted once: a conv's fan-in was taken from the node's own output shape, so a 3-channel
    board was charged as if its input matched its filter count. Comparing against the real
    parameter count is what catches that class of error.
    """
    torch = pytest.importorskip("torch")

    from trainer.to_torch import build

    for name, preset in PRESETS.items():
        estimated = estimate_graph(preset, 20, 20).params
        module, _, _ = build(preset, 20, 20)
        actual = sum(p.numel() for p in module.parameters())
        assert estimated == actual, f"{name}: estimated {estimated:,}, built {actual:,}"


def test_a_huge_dense_layer_is_refused():
    """Not for its parameter count: for the time and memory a batch would cost."""
    with pytest.raises(GraphTooExpensive) as caught:
        check_graph(_hostile_units(500_000), 20, 20)
    reason = caught.value.reason.lower()
    assert "limit" in reason and ("multiply-adds" in reason or "mb" in reason), reason


def test_a_layer_whose_own_weights_cannot_fit_is_refused_before_shaping():
    """The floor is parameters alone, so an absurd config is refused without walking the graph.

    It has to be genuinely absurd now: the floor only sees a layer's own units, so it catches a
    width whose weights alone exceed the memory limit (about 43M parameters), not a merely wide
    layer, which the shaped estimate refuses on cost.
    """
    with pytest.raises(GraphTooExpensive) as caught:
        check_graph(_hostile_units(50_000_000), 20, 20)
    assert caught.value.cost is None, "the cheap path should refuse before costing anything"
    assert "mb" in caught.value.reason.lower()


def test_a_graph_at_the_limit_still_passes():
    """The guard must not refuse a graph merely because it is large.

    There is no parameter cap any more: a graph is refused for the memory it would use and the
    time a batch would take, both of which are measured estimates. 600 units is large for this
    board and still a graph anyone could train.
    """
    cost = check_graph(_hostile_units(600), 20, 20)
    assert cost.macs < MAX_MACS


def test_the_api_refuses_to_store_a_hostile_graph(client, admin):
    """The endpoint itself is the control. A browser-only check would be bypassed.

    The arithmetic cap is checked on the way in, before any measurement is considered: a graph
    this size must not even reach the trainer, or the check would itself be the thing that
    occupies the worker.
    """
    created = client.post("/api/models", json={"name": "Hostile", "preset": "sprint"})
    assert created.status_code == 201, created.text
    model_id = created.json()["id"]

    response = client.post(
        f"/api/models/{model_id}/benchmark",
        json={"definition": _hostile_units(500_000)},
    )
    assert response.status_code in (409, 422), response.text

    # And the stored graph is untouched, so a refused request cannot leave a half-written model.
    stored = client.get(f"/api/models/{model_id}/graph").json()
    units = next(
        node["config"]["units"] for node in stored["definition"]["nodes"] if node["id"] == "board"
    )
    assert units == 128, "the refused save must not have been written"


def test_a_saved_graph_reports_its_cost(client, admin):
    """The arithmetic cost still guards the save, alongside the measured gate."""
    from tests.test_benchmark_gate import _record

    created = client.post("/api/models", json={"name": "Fine", "preset": "sprint"})
    model_id = created.json()["id"]

    graph = client.get(f"/api/models/{model_id}/graph").json()
    # The measured gate runs first, so a passing measurement has to exist for the save to get
    # as far as the arithmetic check this test is about.
    _record(model_id, graph["definition"], within_limit=True)

    response = client.put(f"/api/models/{model_id}/graph", json={"definition": graph["definition"]})
    assert response.status_code == 200, response.text
    cost = response.json()["cost"]
    # The sprint preset reads 14 extras now (the ten plus the four danger bits), so the first
    # dense in the extras branch is 14 wide instead of 10: +4 x 32 = +128.
    assert cost["params"] == 175_332
    assert cost["memory_mb"] < TRAINING_MEMORY_LIMIT_MB


def test_disconnected_blocks_are_not_charged_for(client):
    """A block that reaches no output is never evaluated, so refusing over it would be wrong."""
    graph = sprint_preset()
    graph["nodes"].append(
        {"id": "orphan", "kind": "linear", "config": {"units": 2_000}, "position": {"x": 0, "y": 0}}
    )
    # A Dense needs a flat input, so it hangs off the flattened board rather than a plane.
    graph["edges"].append({"from": "flat", "to": "orphan", "slot": 0})

    with_orphan = estimate_graph(graph, 20, 20).params
    without = estimate_graph(sprint_preset(), 20, 20).params
    assert with_orphan == without


def test_a_graph_with_too_many_blocks_is_refused():
    """Block count is its own cost: many small nodes spend CPU to shape and to execute.

    Without a cap, a graph can stay under every per-layer limit and still be unbounded work by
    sheer count - so the count is checked first, before anything proportional is allocated.
    """
    graph = sprint_preset()
    for index in range(MAX_NODES + 5):
        graph["nodes"].append({"id": f"extra{index}", "kind": "relu", "config": {}})

    with pytest.raises(GraphTooExpensive) as caught:
        check_graph(graph, 20, 20)
    assert "blocks" in caught.value.reason.lower()


def test_an_unwired_block_does_not_block_the_save(client):
    """Dropping a block and saving before wiring it is normal, not an error.

    A strict shape pass refuses a node with no input, which would make a half-built graph
    unsaveable - so the cost check shapes partially and charges only what reaches the output.
    """
    graph = sprint_preset()
    graph["nodes"].append({"id": "loose", "kind": "relu", "config": {}})

    cost = check_graph(graph, 20, 20)
    assert cost.params == 175_332, "an unwired block must not change the cost"


def test_the_gate_leaves_room_for_measurement_noise():
    """Repeated runs of one graph vary, so the gate cannot sit on the bare limit.

    The champion measured 340, 368 and 395 s on the same box. Judged against 500 s exactly,
    the same graph would pass and fail on successive attempts - and a save refused for no
    visible reason is worse than a strict limit.
    """
    from trainer.bench import GATE_MARGIN, MAX_SECONDS_PER_BATCH

    assert GATE_MARGIN < 1.0
    assert MAX_SECONDS_PER_BATCH * GATE_MARGIN >= 400, "the margin must not be crippling"
