import { mulberry32 } from "./rng.js";

export const DIRECTIONS = Object.freeze([
  Object.freeze({ name: "up", x: 0, y: -1 }),
  Object.freeze({ name: "right", x: 1, y: 0 }),
  Object.freeze({ name: "down", x: 0, y: 1 }),
  Object.freeze({ name: "left", x: -1, y: 0 }),
]);

const INITIAL_LENGTH = 3;

export function directionIndex(direction) {
  return DIRECTIONS.findIndex(
    (item) => item.x === direction.x && item.y === direction.y,
  );
}

export class SnakeGame {
  constructor(width, height, seed = 1337) {
    if (!Number.isInteger(width) || !Number.isInteger(height)) {
      throw new Error("board dimensions must be integers");
    }
    if (width < 5 || height < 5) {
      throw new Error("board must be at least 5x5");
    }
    this.width = width;
    this.height = height;
    this.cells = width * height;
    this.maxScore = this.cells;
    this.maxSteps = 50 * this.cells;
    this.baseSeed = seed >>> 0;
    this.reset(seed);
  }

  reset(seed = this.baseSeed) {
    this.seed = seed >>> 0;
    this.steps = 0;
    this.foodIndex = 0;
    this.dead = false;
    this.won = false;
    this.stalled = false;
    this.done = false;
    this.foodSequence = [];

    const headX = Math.floor(this.width / 2);
    const headY = Math.floor(this.height / 2);
    this.snake = [
      { x: headX, y: headY },
      { x: headX - 1, y: headY },
      { x: headX - 2, y: headY },
    ];
    this.direction = { x: 1, y: 0 };
    this.food = this.spawnFood();
  }

  occupancy(snake = this.snake) {
    const grid = new Uint8Array(this.cells);
    for (const cell of snake) {
      grid[cell.y * this.width + cell.x] = 1;
    }
    return grid;
  }

  isBlocked(x, y, grid) {
    if (x < 0 || y < 0 || x >= this.width || y >= this.height) return true;
    return grid[y * this.width + x] === 1;
  }

  freeCells(snake = this.snake) {
    return this.cells - snake.length;
  }

  nextState(direction) {
    const head = this.snake[0];
    const x = head.x + direction.x;
    const y = head.y + direction.y;
    if (x < 0 || y < 0 || x >= this.width || y >= this.height) return null;

    const ate = this.food !== null && x === this.food.x && y === this.food.y;
    const grid = this.occupancy();
    const tail = this.snake[this.snake.length - 1];
    if (!ate) grid[tail.y * this.width + tail.x] = 0;
    if (grid[y * this.width + x] === 1) return null;

    const snake = [{ x, y }, ...this.snake];
    if (!ate) snake.pop();
    return { snake, head: { x, y }, ate };
  }

  legalDirections() {
    const legal = [];
    for (const direction of DIRECTIONS) {
      if (
        direction.x === -this.direction.x &&
        direction.y === -this.direction.y
      ) {
        continue;
      }
      if (this.nextState(direction)) legal.push(direction);
    }
    return legal;
  }

  step(direction) {
    if (this.done) return false;
    const next = this.nextState(direction);
    if (!next) {
      this.dead = true;
      this.done = true;
      return false;
    }

    this.snake = next.snake;
    this.direction = { x: direction.x, y: direction.y };
    this.steps += 1;

    if (next.ate) {
      this.foodIndex += 1;
      if (this.snake.length >= this.cells) {
        this.won = true;
        this.done = true;
        this.food = null;
      } else {
        this.food = this.spawnFood();
      }
    } else if (this.steps >= this.maxSteps) {
      this.stalled = true;
      this.done = true;
    }
    return true;
  }

  spawnFood() {
    const attempts = this.cells * 4;
    for (let attempt = 0; attempt < attempts; attempt += 1) {
      const mixed =
        (this.seed ^
          Math.imul(this.foodIndex + 1, 0x9e3779b9) ^
          Math.imul(attempt + 1, 0x85ebca6b)) >>>
        0;
      const random = mulberry32(mixed);
      const x = Math.floor(random() * this.width);
      const y = Math.floor(random() * this.height);
      if (!this.occupiesCell(x, y)) {
        this.foodSequence.push({ x, y });
        return { x, y };
      }
    }

    for (let y = 0; y < this.height; y += 1) {
      for (let x = 0; x < this.width; x += 1) {
        if (!this.occupiesCell(x, y)) {
          this.foodSequence.push({ x, y });
          return { x, y };
        }
      }
    }
    this.foodSequence.push(null);
    return null;
  }

  occupiesCell(x, y) {
    return this.snake.some((cell) => cell.x === x && cell.y === y);
  }

  bfs(start, target, snake = this.snake) {
    if (!target) return null;
    if (start.x === target.x && start.y === target.y) return 0;
    const grid = this.occupancy(snake);
    const visited = new Uint8Array(this.cells);
    const queue = new Int32Array(this.cells);
    let head = 0;
    let tail = 0;
    queue[tail] = start.y * this.width + start.x;
    tail += 1;
    visited[start.y * this.width + start.x] = 1;
    let distance = 0;

    while (head < tail) {
      const levelEnd = tail;
      distance += 1;
      while (head < levelEnd) {
        const index = queue[head];
        head += 1;
        const x = index % this.width;
        const y = (index - x) / this.width;
        for (const direction of DIRECTIONS) {
          const nx = x + direction.x;
          const ny = y + direction.y;
          if (nx < 0 || ny < 0 || nx >= this.width || ny >= this.height) {
            continue;
          }
          if (nx === target.x && ny === target.y) return distance;
          const key = ny * this.width + nx;
          if (visited[key] === 1 || grid[key] === 1) continue;
          visited[key] = 1;
          queue[tail] = key;
          tail += 1;
        }
      }
    }
    return null;
  }

  floodFill(start, snake = this.snake) {
    const grid = this.occupancy(snake);
    if (this.isBlocked(start.x, start.y, grid)) return 0;
    const visited = new Uint8Array(this.cells);
    const queue = new Int32Array(this.cells);
    let head = 0;
    let tail = 0;
    const startKey = start.y * this.width + start.x;
    visited[startKey] = 1;
    queue[tail] = startKey;
    tail += 1;
    let count = 0;

    while (head < tail) {
      const index = queue[head];
      head += 1;
      count += 1;
      const x = index % this.width;
      const y = (index - x) / this.width;
      for (const direction of DIRECTIONS) {
        const nx = x + direction.x;
        const ny = y + direction.y;
        if (this.isBlocked(nx, ny, grid)) continue;
        const key = ny * this.width + nx;
        if (visited[key] === 1) continue;
        visited[key] = 1;
        queue[tail] = key;
        tail += 1;
      }
    }
    return count;
  }
}
