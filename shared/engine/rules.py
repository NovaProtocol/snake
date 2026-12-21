"""Tick resolution - the single source of truth shared by client and server.

Both engines call `resolve_tick` with the pre-tick arena and the direction each snake
chose from that same snapshot. Nothing here reads a pending move, so a model cannot
infer its opponent's choice before the tick commits.
"""

from __future__ import annotations

from shared.engine.arena import Arena


def resolve_tick(arena: Arena, directions: list[tuple[int, int]]) -> dict:
    """Apply one tick for every living snake and return a serialisable event."""
    if arena.done:
        return {"tick": arena.ticks, "done": True, "result": arena.result}

    # Before anything moves, so a program can ask what the board looked like one tick ago.
    arena.record_history()

    events: list[dict] = []
    pre = arena.occupied()
    heads: dict[tuple[int, int], list[int]] = {}
    moves: list[tuple[int, tuple[int, int], tuple[int, int], bool]] = []

    # Read once: the count the board is meant to hold, so eating one refills it rather than
    # thinning the board out a little more each time.
    food_count = len(arena.foods)
    on_board = set(arena.foods)

    for index, snake in enumerate(arena.snakes):
        if not snake.alive:
            events.append({"snake": index, "type": "inactive"})
            continue
        direction = directions[index]
        if direction == (-snake.direction[0], -snake.direction[1]):
            direction = snake.direction
        head = snake.head
        target = (head[0] + direction[0], head[1] + direction[1])
        will_eat = target in on_board
        moves.append((index, target, direction, will_eat))
        heads.setdefault(target, []).append(index)

    # A head-on collision kills every snake whose head lands on the same cell.
    dies: set[int] = set()
    reasons: dict[int, str] = {}

    for index, target, _, _ in moves:
        if not arena.in_bounds(target):
            dies.add(index)
            reasons[index] = "wall"
        elif len(heads[target]) > 1:
            dies.add(index)
            reasons[index] = "head-on"

    # Swap collisions: A moves into B's old head while B moves into A's. Checked before
    # body collisions so the reported reason names the real cause.
    for index, target, _, _ in moves:
        if index in dies:
            continue
        for other_index, other_target, _, _ in moves:
            if other_index == index:
                continue
            if target == arena.snakes[other_index].head and other_target == arena.snakes[index].head:
                dies.add(index)
                reasons[index] = "swap"

    for index, target, _, _ in moves:
        if index in dies:
            continue
        for other_index in pre.get(target, []):
            # A snake must collide with its own body too. Skipping the self-holder let a
            # snake crawl into its own neck and survive, which is not how snake works.
            other = arena.snakes[other_index]
            # The other tail vacates only if that snake survives this tick.
            if target == other.tail and other_index not in dies and len(other.cells) > 1:
                continue
            dies.add(index)
            reasons[index] = "self" if other_index == index else "body"
            break

    eaten_any = False
    for index, target, direction, will_eat in moves:
        snake = arena.snakes[index]
        if index in dies:
            snake.alive = False
            snake.death_reason = reasons.get(index, "collision")
            events.append(
                {"snake": index, "type": "death", "reason": snake.death_reason}
            )
            continue

        snake.cells.insert(0, target)
        snake.direction = direction
        if will_eat:
            snake.food_eaten += 1
            eaten_any = True
            # The tick the food was eaten on: `arena.ticks` is still pre-increment here.
            while len(arena.last_ate) <= index:
                arena.last_ate.append(0)
            arena.last_ate[index] = arena.ticks + 1
            if target in on_board:
                arena.foods.remove(target)
                on_board.discard(target)
            events.append({"snake": index, "type": "eat", "cell": list(target)})
        else:
            snake.cells.pop()

    if eaten_any:
        arena.refill_food(food_count)

    arena.ticks += 1

    if arena.decay_every > 0:
        for index, snake in enumerate(arena.snakes):
            if not snake.alive:
                continue
            # Score is a survival budget, not a running total: it starts with one full
            # grace period, each food buys another, and it drains 1 point per
            # `decay_every` ticks. Reaching 0 ends the round, so circling cannot stall
            # a match indefinitely.
            snake.score = (
                arena.decay_every * (1 + snake.food_eaten) - arena.ticks
            )
            if snake.score <= 0:
                snake.alive = False
                snake.eliminated = True
                snake.death_reason = "decay"
                events.append({"snake": index, "type": "eliminated"})
    else:
        # Solo has no decay: the score is simply the length reached.
        for snake in arena.snakes:
            if snake.alive:
                snake.score = float(snake.length)

    _settle(arena)
    return {
        "tick": arena.ticks,
        "events": events,
        "done": arena.done,
        "result": arena.result,
        "food": list(arena.food) if arena.food else None,
        "snakes": [
            {
                "cells": [list(cell) for cell in snake.cells],
                "length": snake.length,
                "score": round(snake.score, 4),
                "alive": snake.alive,
                "food_eaten": snake.food_eaten,
                "death_reason": snake.death_reason,
            }
            for snake in arena.snakes
        ],
    }


def _settle(arena: Arena) -> None:
    alive = [snake for snake in arena.snakes if snake.alive]
    if len(arena.snakes) == 1:
        if not alive:
            arena.done = True
            arena.result = "dead"
        elif arena.snakes[0].length >= arena.cells:
            arena.done = True
            arena.result = "full"
        elif arena.ticks >= arena.step_cap:
            arena.done = True
            arena.result = "stepcap"
        return

    if not alive:
        arena.done = True
        arena.result = "draw"
    elif len(alive) == 1:
        arena.done = True
        arena.result = f"snake{arena.snakes.index(alive[0])}-wins"
    elif arena.ticks >= arena.step_cap:
        arena.done = True
        arena.result = "stepcap"
