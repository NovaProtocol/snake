from __future__ import annotations

import math
from collections import deque

DIRECTIONS: tuple[tuple[str, int, int], ...] = (
    ("up", 0, -1),
    ("right", 1, 0),
    ("down", 0, 1),
    ("left", -1, 0),
)
INITIAL_LENGTH = 3
FEATURE_SPEC = "snake-rel-v1"
FEATURE_DIM = 24


class Mulberry32:
    """The browser's seeded generator, reproduced bit for bit."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def __call__(self) -> float:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        value = self.state
        value = ((value ^ (value >> 15)) * (value | 1)) & 0xFFFFFFFF
        mixed = (value + (((value ^ (value >> 7)) * (value | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        value = (value ^ mixed) & 0xFFFFFFFF
        return ((value ^ (value >> 14)) & 0xFFFFFFFF) / 4294967296.0


def direction_index(direction: tuple[int, int]) -> int:
    for index, (_, x, y) in enumerate(DIRECTIONS):
        if (x, y) == direction:
            return index
    raise ValueError("unknown direction")


def rotate_left(direction: tuple[int, int]) -> tuple[int, int]:
    return direction[1], -direction[0]


def rotate_right(direction: tuple[int, int]) -> tuple[int, int]:
    return -direction[1], direction[0]


class SnakeGame:
    """Same rules as static/js/snake/game.js."""

    def __init__(self, width: int, height: int, seed: int = 1337) -> None:
        if width < 5 or height < 5:
            raise ValueError("board must be at least 5x5")
        self.width = width
        self.height = height
        self.cells = width * height
        self.max_score = self.cells
        self.max_steps = 50 * self.cells
        self.base_seed = seed & 0xFFFFFFFF
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        self.seed = (self.base_seed if seed is None else seed) & 0xFFFFFFFF
        self.steps = 0
        self.food_index = 0
        self.dead = False
        self.won = False
        self.stalled = False
        self.done = False
        self.food_sequence: list[tuple[int, int] | None] = []

        head_x = self.width // 2
        head_y = self.height // 2
        self.snake: list[tuple[int, int]] = [
            (head_x, head_y),
            (head_x - 1, head_y),
            (head_x - 2, head_y),
        ]
        self.direction: tuple[int, int] = (1, 0)
        self.food = self.spawn_food()

    def occupancy(self, snake: list[tuple[int, int]] | None = None) -> bytearray:
        body = self.snake if snake is None else snake
        grid = bytearray(self.cells)
        for x, y in body:
            grid[y * self.width + x] = 1
        return grid

    def is_blocked(self, x: int, y: int, grid: bytearray) -> bool:
        if x < 0 or y < 0 or x >= self.width or y >= self.height:
            return True
        return grid[y * self.width + x] == 1

    def free_cells(self, snake: list[tuple[int, int]] | None = None) -> int:
        body = self.snake if snake is None else snake
        return self.cells - len(body)

    def next_state(
        self, direction: tuple[int, int]
    ) -> tuple[list[tuple[int, int]], tuple[int, int], bool] | None:
        head_x, head_y = self.snake[0]
        x = head_x + direction[0]
        y = head_y + direction[1]
        if x < 0 or y < 0 or x >= self.width or y >= self.height:
            return None

        ate = self.food is not None and (x, y) == self.food
        grid = self.occupancy()
        tail = self.snake[-1]
        if not ate:
            grid[tail[1] * self.width + tail[0]] = 0
        if grid[y * self.width + x] == 1:
            return None

        snake = [(x, y), *self.snake]
        if not ate:
            snake.pop()
        return snake, (x, y), ate

    def legal_directions(self) -> list[tuple[int, int]]:
        legal = []
        for _, x, y in DIRECTIONS:
            direction = (x, y)
            if direction == (-self.direction[0], -self.direction[1]):
                continue
            if self.next_state(direction) is not None:
                legal.append(direction)
        return legal

    def step(self, direction: tuple[int, int]) -> bool:
        if self.done:
            return False
        state = self.next_state(direction)
        if state is None:
            self.dead = True
            self.done = True
            return False

        snake, _, ate = state
        self.snake = snake
        self.direction = direction
        self.steps += 1

        if ate:
            self.food_index += 1
            if len(self.snake) >= self.cells:
                self.won = True
                self.done = True
                self.food = None
            else:
                self.food = self.spawn_food()
        elif self.steps >= self.max_steps:
            self.stalled = True
            self.done = True
        return True

    def spawn_food(self) -> tuple[int, int] | None:
        attempts = self.cells * 4
        for attempt in range(attempts):
            mixed = (
                self.seed
                ^ (((self.food_index + 1) * 0x9E3779B9) & 0xFFFFFFFF)
                ^ (((attempt + 1) * 0x85EBCA6B) & 0xFFFFFFFF)
            ) & 0xFFFFFFFF
            random = Mulberry32(mixed)
            x = int(random() * self.width)
            y = int(random() * self.height)
            if (x, y) not in self.snake:
                self.food_sequence.append((x, y))
                return x, y

        for y in range(self.height):
            for x in range(self.width):
                if (x, y) not in self.snake:
                    self.food_sequence.append((x, y))
                    return x, y
        self.food_sequence.append(None)
        return None

    def bfs(
        self,
        start: tuple[int, int],
        target: tuple[int, int] | None,
        snake: list[tuple[int, int]] | None = None,
    ) -> int | None:
        if target is None:
            return None
        if start == target:
            return 0
        grid = self.occupancy(snake)
        visited = bytearray(self.cells)
        start_key = start[1] * self.width + start[0]
        visited[start_key] = 1
        queue: deque[tuple[int, int, int]] = deque([(start[0], start[1], 0)])

        while queue:
            x, y, distance = queue.popleft()
            for _, dx, dy in DIRECTIONS:
                nx = x + dx
                ny = y + dy
                if nx < 0 or ny < 0 or nx >= self.width or ny >= self.height:
                    continue
                if (nx, ny) == target:
                    return distance + 1
                key = ny * self.width + nx
                if visited[key] or grid[key]:
                    continue
                visited[key] = 1
                queue.append((nx, ny, distance + 1))
        return None

    def flood_fill(
        self,
        start: tuple[int, int],
        snake: list[tuple[int, int]] | None = None,
    ) -> int:
        grid = self.occupancy(snake)
        if self.is_blocked(start[0], start[1], grid):
            return 0
        visited = bytearray(self.cells)
        start_key = start[1] * self.width + start[0]
        visited[start_key] = 1
        queue: deque[tuple[int, int]] = deque([start])
        count = 0

        while queue:
            x, y = queue.popleft()
            count += 1
            for _, dx, dy in DIRECTIONS:
                nx = x + dx
                ny = y + dy
                if self.is_blocked(nx, ny, grid):
                    continue
                key = ny * self.width + nx
                if visited[key]:
                    continue
                visited[key] = 1
                queue.append((nx, ny))
        return count


def wall_distance(game: SnakeGame, head: tuple[int, int], direction: tuple[int, int]) -> int:
    steps = 0
    x, y = head
    while 0 <= x < game.width and 0 <= y < game.height:
        steps += 1
        x += direction[0]
        y += direction[1]
    return steps


def extract_features(game: SnakeGame, direction: tuple[int, int]) -> list[float]:
    state = game.next_state(direction)
    if state is None:
        raise ValueError("features requested for an illegal direction")
    snake, head, _ = state
    width, height, cells = game.width, game.height, game.cells
    grid = game.occupancy(snake)
    values: list[float] = []

    candidate_index = direction_index(direction)
    values.extend(1.0 if i == candidate_index else 0.0 for i in range(4))
    current_index = direction_index(game.direction)
    values.extend(1.0 if i == current_index else 0.0 for i in range(4))

    values.append(wall_distance(game, game.snake[0], direction) / max(width, height))

    left = rotate_left(direction)
    right = rotate_right(direction)
    for nx, ny in (
        (head[0] + direction[0], head[1] + direction[1]),
        (head[0] + left[0], head[1] + left[1]),
        (head[0] + right[0], head[1] + right[1]),
    ):
        values.append(1.0 if game.is_blocked(nx, ny, grid) else 0.0)

    values.append(game.flood_fill(head, snake) / cells)

    food_distance = game.bfs(head, game.food, snake) if game.food else 0
    values.append(1.0 if food_distance is None else food_distance / cells)

    food_x, food_y = game.food if game.food else head
    manhattan = abs(food_x - head[0]) + abs(food_y - head[1])
    values.append(manhattan / (width + height))
    values.append((food_x - head[0]) / width)
    values.append((food_y - head[1]) / height)

    values.append(len(snake) / cells)
    values.append(game.free_cells(snake) / cells)
    values.append(head[0] / (width - 1))
    values.append(head[1] / (height - 1))

    tail = snake[-1]
    tail_distance = abs(tail[0] - head[0]) + abs(tail[1] - head[1])
    values.append(tail_distance / (width + height))

    previous_tail = game.snake[-1]
    values.append(1.0 if head == previous_tail else 0.0)

    values.append(1.0 / math.sqrt(cells))
    return values


def teacher_direction(game: SnakeGame) -> tuple[int, int] | None:
    """Pick a move that keeps space and closes on food when it is safe."""
    options: list[tuple[tuple[int, int], int | None, int, int, bool]] = []
    for direction in game.legal_directions():
        snake, head, _ = game.next_state(direction)  # type: ignore[misc]
        space = game.flood_fill(head, snake)
        food_distance = game.bfs(head, game.food, snake) if game.food else 0
        tail = snake[-1]
        tail_distance = abs(tail[0] - head[0]) + abs(tail[1] - head[1])
        safe = space >= len(snake) + 2
        options.append((direction, food_distance, space, tail_distance, safe))

    if not options:
        return None

    def key(item: tuple[tuple[int, int], int | None, int, int, bool]) -> tuple[int, int, int, int]:
        direction, food_distance, space, tail_distance, safe = item
        if food_distance is not None and safe:
            return (0, food_distance, -space, tail_distance)
        if safe:
            return (1, -space, tail_distance)
        return (2, -space, -tail_distance)

    return min(options, key=key)[0]
