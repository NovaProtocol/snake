from __future__ import annotations

from shared.engine.arena import DOWN, LEFT, RIGHT, UP
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo, create_versus


def test_solo_starts_with_three_cells():
    arena = create_solo(20, 20, 1337)
    assert arena.snakes[0].length == 3
    assert arena.food is not None


def test_solo_scores_by_length():
    arena = create_solo(20, 20, 1337)
    resolve_tick(arena, [RIGHT])
    assert arena.snakes[0].score == float(arena.snakes[0].length)


def test_reverse_direction_is_ignored():
    arena = create_solo(20, 20, 1337)
    head = arena.snakes[0].head
    assert arena.snakes[0].direction == UP
    # The snake faces up, so a downward request is a reversal: it keeps heading up.
    resolve_tick(arena, [(0, 1)])
    assert arena.snakes[0].head == (head[0], head[1] - 1)
    assert arena.snakes[0].direction == UP


def test_wall_collision_kills():
    arena = create_solo(20, 20, 1337)
    for _ in range(40):
        resolve_tick(arena, [UP])
        if arena.done:
            break
    assert arena.done
    assert arena.result == "dead"
    assert arena.snakes[0].death_reason == "wall"


def test_versus_slots_are_mirrored():
    arena = create_versus(20, 20, 1337, decay_every=100)
    first, second = arena.snakes
    assert first.head != second.head
    assert first.direction == UP
    assert second.direction == DOWN


def test_round_two_swaps_slots_and_keeps_the_seed():
    one = create_versus(20, 20, 4242, decay_every=100)
    two = create_versus(20, 20, 4242, decay_every=100, swap=True)
    assert two.snakes[0].cells == one.snakes[1].cells
    assert two.snakes[1].cells == one.snakes[0].cells
    assert two.food == one.food


def test_parallel_straight_moves_do_not_collide():
    arena = create_versus(20, 20, 1337, decay_every=100)
    for _ in range(5):
        resolve_tick(arena, [arena.snakes[0].direction, arena.snakes[1].direction])
    assert all(snake.alive for snake in arena.snakes)


def test_head_on_kills_both():
    arena = create_versus(20, 20, 1337, decay_every=100)
    # Heads adjacent and facing each other, so both target the same cell.
    arena.snakes[0].cells = [(5, 6), (4, 6), (3, 6)]
    arena.snakes[0].direction = UP
    arena.snakes[1].cells = [(5, 4), (6, 4), (7, 4)]
    arena.snakes[1].direction = DOWN
    event = resolve_tick(arena, [UP, DOWN])
    assert event["done"] is True
    assert arena.result == "draw"
    assert all(not snake.alive for snake in arena.snakes)
    assert {snake.death_reason for snake in arena.snakes} == {"head-on"}


def test_swap_positions_kill_both():
    arena = create_versus(20, 20, 1337, decay_every=100)
    arena.snakes[0].cells = [(5, 5), (4, 5), (3, 5)]
    arena.snakes[0].direction = RIGHT
    arena.snakes[1].cells = [(6, 5), (7, 5), (8, 5)]
    arena.snakes[1].direction = LEFT
    resolve_tick(arena, [RIGHT, LEFT])
    assert arena.result == "draw"
    assert {snake.death_reason for snake in arena.snakes} == {"swap"}


def test_following_your_own_tail_is_legal():
    arena = create_solo(20, 20, 1337)
    # A 2x2 loop: the head may enter the cell the tail is vacating.
    arena.snakes[0].cells = [(5, 5), (6, 5), (6, 6), (5, 6)]
    arena.snakes[0].direction = UP
    head_before = arena.snakes[0].head
    resolve_tick(arena, [LEFT])
    assert arena.snakes[0].alive
    assert arena.snakes[0].head != head_before


def test_decay_eliminates_at_zero():
    arena = create_versus(20, 20, 99, decay_every=4, step_cap=500)
    ticks = 0
    while not arena.done and ticks < 20:
        resolve_tick(arena, [arena.snakes[0].direction, arena.snakes[1].direction])
        ticks += 1
    assert arena.done
    assert "decay" in {snake.death_reason for snake in arena.snakes}


def test_eating_food_extends_the_budget():
    arena = create_versus(20, 20, 99, decay_every=50, step_cap=500)
    snake = arena.snakes[0]
    head = snake.head
    arena.food = (head[0], head[1] - 1)
    resolve_tick(arena, [snake.direction, arena.snakes[1].direction])
    assert snake.food_eaten == 1
    assert snake.score == 50 * 2 - 1


def test_observation_never_leaks_a_pending_move():
    arena = create_versus(20, 20, 1337, decay_every=100)
    arena.snakes[1].direction = DOWN
    view = arena.observation(0)
    assert "direction" in view["self"]
    assert "direction" not in view["enemy"]


def test_legal_directions_never_reverse():
    arena = create_versus(20, 20, 1337, decay_every=100)
    for index in (0, 1):
        reverse = (-arena.snakes[index].direction[0], -arena.snakes[index].direction[1])
        assert reverse not in arena.legal_directions(index)


def test_choosable_directions_include_fatal_moves():
    """A model must be able to choose a move that kills it.

    Filtering walls and bodies out of the candidate set made an evaluated snake
    immortal: it circled forever because the killing move was never offered, while
    training had taught it that bodies are bad. The engine enforces death; the model
    chooses from every non-reverse direction.
    """
    arena = create_solo(10, 10, 42, step_cap=10_000)
    snake = arena.snakes[0]

    # Put the head in a corner facing the wall so one direction is fatal.
    snake.cells = [(0, 5), (1, 5), (2, 5)]
    snake.direction = (-1, 0)

    choosable = arena.choosable_directions(0)
    # Reversal is still excluded: that is the rules of the game, not a safety filter.
    assert (1, 0) not in choosable
    # Three remain, and one of them walks off the board.
    assert len(choosable) == 3
    assert any(
        not arena.in_bounds((snake.head[0] + d[0], snake.head[1] + d[1])) for d in choosable
    ), "a fatal move must be offered, or the model can never die"

    # The survival-only list still excludes it, and is what spawning uses.
    assert len(arena.legal_directions(0)) < len(choosable)


def test_choose_direction_can_walk_into_a_wall():
    """The greedy chooser must offer fatal moves, not just survive.

    This is the path the server uses for evaluation and benchmark play. It filtered
    walls and bodies out, so a snake whose highest score pointed at a wall simply
    picked something else and never died, no matter what it had learned.
    """
    from shared.engine.observe import choose_direction

    arena = create_solo(10, 10, 7, step_cap=10_000)
    snake = arena.snakes[0]
    snake.cells = [(0, 5), (1, 5), (2, 5)]
    snake.direction = (-1, 0)

    # UP and DOWN are the only moves that survive. Give LEFT (index 2) the highest score.
    # UP=0, DOWN=1, LEFT=2, RIGHT=3 in the engine's output order.
    chosen = choose_direction(arena, 0, [0.0, 0.0, 9.0, 0.0])
    assert chosen == (-1, 0), (
        "the highest-scoring move is off the board and must be chosen anyway; "
        f"got {chosen}"
    )
