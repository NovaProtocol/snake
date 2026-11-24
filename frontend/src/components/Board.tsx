import { useEffect, useRef } from "react";
import type { ArenaState } from "../game/engine";

const COLORS = {
  board: "#0b0b0b",
  grid: "#1d1d1d",
  food: "#ff5252",
  dead: "#4a2020",
};

/* The body runs from 255 at the head to 100 at the tail. It never reaches 0, so even the
   last block stays visible against the board: the tail is dim, not black. */
const HEAD_VALUE = 255;
const TAIL_VALUE = 100;

function fade(index: number, length: number): number {
  if (length <= 1) return HEAD_VALUE;
  const t = index / (length - 1);
  return Math.round(HEAD_VALUE - (HEAD_VALUE - TAIL_VALUE) * t);
}

/** Grey for the player, the same ramp plus a warm tint for the opponent.
 *
 *  Pure grey for both would make a versus board impossible to read, so the second snake
 *  keeps a hue while sharing the brightness ramp. Everything else is exactly the ramp. */
function bodyColour(value: number, snakeIndex: number, alive: boolean): string {
  if (!alive) return COLORS.dead;
  if (snakeIndex === 0) return `rgb(${value},${value},${value})`;
  return `rgb(${value},${Math.round(value * 0.82)},${Math.round(value * 0.28)})`;
}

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

    arena.snakes.forEach((snake, snakeIndex) => {
      const length = snake.cells.length;
      if (!length) return;

      /* The line first, so the blocks sit on top of it. It runs through the centre of every
         cell and shows through the 2px gap between blocks, which reads as one continuous
         body rather than a row of loose squares. */
      if (length > 1) {
        context.lineCap = "round";
        context.lineJoin = "round";
        context.lineWidth = Math.max(2, cell * 0.55);
        for (let i = 1; i < length; i += 1) {
          const [ax, ay] = snake.cells[i - 1];
          const [bx, by] = snake.cells[i];
          const value = fade(i, length);
          context.strokeStyle = bodyColour(value, snakeIndex, snake.alive);
          context.beginPath();
          context.moveTo(ax * cell + cell / 2, ay * cell + cell / 2);
          context.lineTo(bx * cell + cell / 2, by * cell + cell / 2);
          context.stroke();
        }
      }

      // The blocks themselves, each at its own point on the ramp.
      snake.cells.forEach(([x, y], position) => {
        context.fillStyle = bodyColour(fade(position, length), snakeIndex, snake.alive);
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
