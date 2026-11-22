import { directionIndex } from "./game.js";

export const FEATURE_SPEC = "snake-rel-v1";
export const FEATURE_DIM = 24;

function rotateLeft(direction) {
  return { x: direction.y, y: -direction.x };
}

function rotateRight(direction) {
  return { x: -direction.y, y: direction.x };
}

function wallDistance(game, head, direction) {
  let steps = 0;
  let x = head.x;
  let y = head.y;
  while (x >= 0 && y >= 0 && x < game.width && y < game.height) {
    steps += 1;
    x += direction.x;
    y += direction.y;
  }
  return steps;
}

// Feature contract shared with training/snake_env.py. The order is fixed:
// 0-3 candidate one-hot, 4-7 current one-hot, 8 wall distance,
// 9-11 blocked straight/left/right after the move, 12 reachable space,
// 13 BFS food distance, 14 Manhattan food distance, 15-16 food delta,
// 17 length ratio, 18 free ratio, 19-20 head position,
// 21 tail distance, 22 candidate-is-tail, 23 board scale.
export function extractFeatures(game, direction) {
  const next = game.nextState(direction);
  if (!next) {
    throw new Error("features requested for an illegal direction");
  }

  const { width, height, cells } = game;
  const head = next.head;
  const grid = game.occupancy(next.snake);
  const values = new Float32Array(FEATURE_DIM);
  let index = 0;

  const candidateIndex = directionIndex(direction);
  for (let i = 0; i < 4; i += 1) values[index++] = i === candidateIndex ? 1 : 0;

  const currentIndex = directionIndex(game.direction);
  for (let i = 0; i < 4; i += 1) values[index++] = i === currentIndex ? 1 : 0;

  values[index++] = wallDistance(game, game.snake[0], direction) / Math.max(width, height);

  const left = rotateLeft(direction);
  const right = rotateRight(direction);
  const checks = [
    { x: head.x + direction.x, y: head.y + direction.y },
    { x: head.x + left.x, y: head.y + left.y },
    { x: head.x + right.x, y: head.y + right.y },
  ];
  for (const cell of checks) {
    values[index++] = game.isBlocked(cell.x, cell.y, grid) ? 1 : 0;
  }

  values[index++] = game.floodFill(head, next.snake) / cells;

  const foodDistance = game.food ? game.bfs(head, game.food, next.snake) : 0;
  values[index++] = foodDistance === null ? 1 : foodDistance / cells;

  const foodX = game.food ? game.food.x : head.x;
  const foodY = game.food ? game.food.y : head.y;
  const manhattan = Math.abs(foodX - head.x) + Math.abs(foodY - head.y);
  values[index++] = manhattan / (width + height);
  values[index++] = (foodX - head.x) / width;
  values[index++] = (foodY - head.y) / height;

  values[index++] = next.snake.length / cells;
  values[index++] = game.freeCells(next.snake) / cells;
  values[index++] = head.x / (width - 1);
  values[index++] = head.y / (height - 1);

  const tail = next.snake[next.snake.length - 1];
  const tailDistance = Math.abs(tail.x - head.x) + Math.abs(tail.y - head.y);
  values[index++] = tailDistance / (width + height);

  const previousTail = game.snake[game.snake.length - 1];
  values[index++] =
    head.x === previousTail.x && head.y === previousTail.y ? 1 : 0;

  values[index++] = 1 / Math.sqrt(cells);

  return values;
}
