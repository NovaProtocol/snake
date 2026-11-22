const COLORS = {
  board: "#0b0b0b",
  grid: "#242424",
  body: "#f8f8f2",
  head: "#ffd23f",
  food: "#ff5252",
  dead: "#7a1f1f",
};

export function drawBoard(canvas, game) {
  if (!game) {
    const context = canvas.getContext("2d");
    context.fillStyle = COLORS.board;
    context.fillRect(0, 0, canvas.width, canvas.height);
    return;
  }

  const longest = Math.max(game.width, game.height);
  const cell = Math.max(3, Math.floor(360 / longest));
  canvas.width = game.width * cell;
  canvas.height = game.height * cell;
  canvas.style.aspectRatio = `${game.width} / ${game.height}`;

  const context = canvas.getContext("2d");
  context.fillStyle = COLORS.board;
  context.fillRect(0, 0, canvas.width, canvas.height);

  context.strokeStyle = COLORS.grid;
  context.lineWidth = 1;
  for (let x = 1; x < game.width; x += 1) {
    context.beginPath();
    context.moveTo(x * cell, 0);
    context.lineTo(x * cell, canvas.height);
    context.stroke();
  }
  for (let y = 1; y < game.height; y += 1) {
    context.beginPath();
    context.moveTo(0, y * cell);
    context.lineTo(canvas.width, y * cell);
    context.stroke();
  }

  for (let index = game.snake.length - 1; index >= 0; index -= 1) {
    const segment = game.snake[index];
    context.fillStyle = index === 0 ? COLORS.head : COLORS.body;
    context.fillRect(
      segment.x * cell + 1,
      segment.y * cell + 1,
      cell - 2,
      cell - 2,
    );
  }

  if (game.food) {
    context.fillStyle = COLORS.food;
    context.fillRect(
      game.food.x * cell + 2,
      game.food.y * cell + 2,
      cell - 4,
      cell - 4,
    );
  }

  if (game.dead) {
    context.fillStyle = "rgba(122, 31, 31, 0.28)";
    context.fillRect(0, 0, canvas.width, canvas.height);
  }
}
