import { useEffect, useRef } from "react";
import type { ArenaState } from "../game/engine";

const COLORS = {
  board: "#0b0b0b",
  grid: "#1d1d1d",
  food: "#ff5252",
  snakes: ["#f2f2f0", "#ffd23f"],
  heads: ["#7dff8a", "#ff9d3f"],
};

export function Board({
  arena,
  size = 420,
  label,
}: {
  arena: ArenaState | null;
  size?: number;
  label?: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const element = canvas.current;
    if (!element) return;
    const context = element.getContext("2d");
    if (!context) return;

    const width = arena?.width ?? 20;
    const height = arena?.height ?? 20;
    const longest = Math.max(width, height);
    const cell = Math.max(3, Math.floor(size / longest));

    element.width = width * cell;
    element.height = height * cell;

    context.fillStyle = COLORS.board;
    context.fillRect(0, 0, element.width, element.height);

    context.strokeStyle = COLORS.grid;
    context.lineWidth = 1;
    for (let x = 1; x < width; x += 1) {
      context.beginPath();
      context.moveTo(x * cell, 0);
      context.lineTo(x * cell, element.height);
      context.stroke();
    }
    for (let y = 1; y < height; y += 1) {
      context.beginPath();
      context.moveTo(0, y * cell);
      context.lineTo(element.width, y * cell);
      context.stroke();
    }

    if (!arena) return;

    arena.snakes.forEach((snake, index) => {
      const body = COLORS.snakes[index % COLORS.snakes.length];
      const head = COLORS.heads[index % COLORS.heads.length];
      const colour = snake.alive ? body : "#4a2020";
      snake.cells.forEach(([x, y], position) => {
        context.fillStyle = position === 0 ? (snake.alive ? head : colour) : colour;
        context.fillRect(x * cell + 1, y * cell + 1, cell - 2, cell - 2);
      });
    });

    if (arena.food) {
      const [fx, fy] = arena.food;
      context.fillStyle = COLORS.food;
      context.fillRect(fx * cell + 2, fy * cell + 2, cell - 4, cell - 4);
    }
  }, [arena, size]);

  return (
    <canvas
      ref={canvas}
      className="board-canvas"
      role="img"
      aria-label={label ?? "snake board"}
    />
  );
}
