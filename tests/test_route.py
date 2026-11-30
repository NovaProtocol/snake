"""Snake history and the route reward.

The route program exists to fix a specific defect: a shortest path from the head walks around
the snake's own body, so the move the snake just made can look like a detour. Asking the board
as it stood one tick ago, and starting from the head as it stood then, removes the artefact.
These tests pin that behaviour rather than the numbers.
"""

from __future__ import annotations

from shared.engine.arena import HISTORY
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo
from trainer.program import ProgramRunner, history_frame, path_route


def _frame(arena, ticks_ago: int):
    """The recorded frame, asserted present: every test here records before it asks."""
    frame = history_frame(arena, ticks_ago)
    assert frame is not None
    return frame


def _food(arena) -> tuple[int, int]:
    assert arena.food is not None
    return arena.food


def _runner(ops: list[dict], reward: str) -> ProgramRunner:
    return ProgramRunner({"version": 1, "ops": ops, "reward": reward, "kills": []})


def _eval(runner: ProgramRunner, arena, ate: bool = False) -> dict:
    context = {
        "arena": arena,
        "index": 0,
        "ate": ate,
        "died": False,
        "won": False,
        "last_ate_tick": 0,
        "cache": {},
    }
    values: dict = {}
    for op in runner.ops:
        values[op["out"]] = runner._apply(op, values, context)
    return values


def test_history_holds_the_board_before_each_move():
    arena = create_solo(12, 12, 5)
    heads = []
    for _ in range(3):
        heads.append(arena.snakes[0].head)
        resolve_tick(arena, [arena.snakes[0].direction])

    # One frame per resolved tick, and `[-1]` is the position the head left, not where it went.
    assert len(arena.history) == 3
    for ago, expected in enumerate(reversed(heads), start=1):
        assert _frame(arena, ago).cells[0][0] == expected


def test_history_is_capped_and_keeps_the_newest():
    arena = create_solo(40, 40, 5)
    for _ in range(HISTORY + 10):
        resolve_tick(arena, [(1, 0)])
    assert len(arena.history) == HISTORY
    assert _frame(arena, 1).tick == arena.ticks - 1
    # Asking further back than the buffer holds answers with the oldest frame, not nothing.
    assert _frame(arena, 10_000).tick == arena.ticks - HISTORY


def test_history_records_the_food_of_that_tick():
    arena = create_solo(12, 12, 5)
    before = arena.food
    resolve_tick(arena, [arena.snakes[0].direction])
    assert _frame(arena, 1).food == before


def test_path_next_is_the_first_step_of_the_route():
    arena = create_solo(12, 12, 5)
    head = arena.snakes[0].head
    route = path_route(arena, 0, head, _food(arena))
    assert route is not None and route[0] == head and route[-1] == arena.food
    runner = _runner(
        [
            {"out": "h", "kind": "read", "args": [], "config": {"subject": "mine", "field": "head"}},
            {"out": "f", "kind": "read", "args": [], "config": {"subject": "board", "field": "food"}},
            {"out": "p", "kind": "path", "args": ["h", "f"], "config": {"port": "next"}},
            {"out": "d", "kind": "path", "args": ["h", "f"], "config": {"port": "distance"}},
        ],
        "d",
    )
    values = _eval(runner, arena)
    assert values["p"] == route[1]
    assert values["d"] == len(route) - 1


def test_a_route_from_the_old_head_is_not_blocked_by_the_head():
    """The defect this exists for: from the live head, its own neck can seal the only route."""
    arena = create_solo(12, 12, 5)
    for _ in range(30):
        resolve_tick(arena, [arena.snakes[0].direction])
        if arena.snakes[0].length >= 6:
            break
    old_head = _frame(arena, 1).cells[0][0]
    food = _food(arena)

    live = path_route(arena, 0, arena.snakes[0].head, food)
    on_old_board = path_route(arena, 0, old_head, food, _frame(arena, 1))
    assert on_old_board is not None
    # The old board is at least as walkable as the live one: nothing was added to it.
    if live is not None:
        assert len(on_old_board) <= len(live) + 1


def test_the_route_program_pays_for_following_and_charges_for_leaving():
    arena = create_solo(14, 14, 11)
    # The compiled Route program's shape, reduced to the terms under test: the two routes,
    # the head-versus-next comparison, and the enclosure penalty that must outrank it.
    ops = [
        {"out": "hist:head", "kind": "read", "args": [], "config": {"subject": "history", "field": "head", "ticksAgo": 1}},
        {"out": "hist:food", "kind": "read", "args": [], "config": {"subject": "history", "field": "food", "ticksAgo": 1}},
        {"out": "me:head", "kind": "read", "args": [], "config": {"subject": "mine", "field": "head"}},
        {"out": "now", "kind": "path", "args": ["me:head", "hist:food"], "config": {"port": "distance", "frame": "history", "ticksAgo": 1}},
        {"out": "before", "kind": "path", "args": ["hist:head", "hist:food"], "config": {"port": "distance", "frame": "history", "ticksAgo": 1}},
        {"out": "next", "kind": "path", "args": ["hist:head", "hist:food"], "config": {"port": "next", "frame": "history", "ticksAgo": 1}},
        {"out": "gained", "kind": "subtract", "args": ["before", "now"], "config": {}},
        {"out": "onNext", "kind": "samePosition", "args": ["me:head", "next"], "config": {}},
        {"out": "pay", "kind": "constant", "args": [], "config": {"value": 0.1}},
        {"out": "fine", "kind": "constant", "args": [], "config": {"value": -0.1}},
        {"out": "routeTerm", "kind": "if", "args": ["onNext", "pay", "fine"], "config": {}},
        {"out": "areas", "kind": "read", "args": [], "config": {"subject": "board", "field": "areas"}},
        {"out": "count", "kind": "countAreas", "args": ["areas"], "config": {}},
        {"out": "one", "kind": "constant", "args": [], "config": {"value": 1}},
        {"out": "cut", "kind": "subtract", "args": ["count", "one"], "config": {}},
        {"out": "cutWeight", "kind": "constant", "args": [], "config": {"value": -1.5}},
        {"out": "cutPay", "kind": "multiply", "args": ["cut", "cutWeight"], "config": {}},
        {"out": "sum", "kind": "add", "args": ["routeTerm", "cutPay"], "config": {}},
    ]
    runner = _runner(ops, "sum")

    # Walk the shortest route so every move follows it.
    following: list[float] = []
    for _ in range(5):
        route = path_route(arena, 0, arena.snakes[0].head, _food(arena))
        head = arena.snakes[0].head
        assert route is not None and len(route) > 1
        direction = (route[1][0] - head[0], route[1][1] - head[1])
        resolve_tick(arena, [direction])
        values = _eval(runner, arena)
        assert values["onNext"] is True, "a move on the route must count as on the route"
        assert values["before"] - values["now"] == 1, "one step along the route is one step"
        following.append(values["sum"])
        assert values["cutPay"] == 0, "no space was sealed, so the enclosure term is silent"

    assert all(abs(value - 0.1) < 1e-9 for value in following), following

    # Now the opposite: turn away from the route.
    route = path_route(arena, 0, arena.snakes[0].head, _food(arena))
    assert route is not None and len(route) > 1
    head = arena.snakes[0].head
    step = (route[1][0] - head[0], route[1][1] - head[1])
    away = (step[1], -step[0])
    resolve_tick(arena, [away])
    values = _eval(runner, arena)
    assert values["onNext"] is False
    assert values["routeTerm"] < 0


def test_the_route_charge_is_smaller_than_the_enclosure_charge():
    """The ordering the owner asked for, read off the shipped program rather than restated."""
    from apps.starter_programs import STARTER_PROGRAMS

    route = next(entry for entry in STARTER_PROGRAMS if entry[0] == "Route")
    blocks = {block["id"]: block for block in route[2]}
    route_charge = blocks["routeFine"]["config"]["value"]
    enclosure_charge = blocks["cutWeight"]["config"]["value"]
    food_pay = blocks["ateVal"]["config"]["value"]
    assert abs(route_charge) < abs(enclosure_charge), (
        f"leaving the route ({route_charge}) must cost less than sealing space ({enclosure_charge})"
    )
    assert abs(route_charge) < food_pay, (
        f"a detour ({route_charge}) must not outbid food ({food_pay})"
    )

    # The endgame variant keeps the same ordering while making food worth more late.
    endgame = next(entry for entry in STARTER_PROGRAMS if entry[0] == "Route endgame")
    end = {block["id"]: block for block in endgame[2]}
    assert abs(end["routeFine"]["config"]["value"]) < abs(end["cutWeight"]["config"]["value"])
