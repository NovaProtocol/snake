"""Cross-board play by padding.

A model is compiled for one board size. To let it play a smaller arena, the arena is
presented inside a `model_w x model_h` frame anchored at the top-left, and every cell the
model's own board does not cover is filled with `WALL` on every board plane. The model then
sees the layout it was trained for, with the extra area reading as solid obstacles.

The snake is still driven by the real arena, so a wall in the padded view costs a move
without costing the game: the engine decides collisions, and the padding only shapes what
the network observes.
"""

from __future__ import annotations

from dataclasses import dataclass

from shared.engine.arena import Arena

# Padded cells read as this value. It is above a snake segment's normalised weight (which
# is at most 1.0) so a wall is distinguishable from any body cell.
WALL = 1.5


@dataclass(frozen=True)
class Frame:
    """The model's viewport: its own compiled board, overlaid on the live arena."""

    width: int
    height: int

    @property
    def cells(self) -> int:
        return self.width * self.height

    def padded(self) -> bool:
        return False


def fit(arena: Arena, frame_width: int, frame_height: int) -> Frame:
    """Choose the viewport for a model compiled at `frame_width x frame_height`.

    The frame is the larger of the model's board and the arena. A model compiled for a
    *smaller* board than the arena cannot see the extra area at all, so callers should
    reject that pairing rather than silently cropping the world.
    """
    if frame_width < arena.width or frame_height < arena.height:
        raise ValueError(
            f"this model was compiled for {frame_width}x{frame_height} and cannot see a "
            f"{arena.width}x{arena.height} arena; recompile it at the larger size"
        )
    return Frame(width=frame_width, height=frame_height)


def pad_plane(values: list[float], arena: Arena, frame: Frame) -> list[float]:
    """Reshape an arena-sized plane into the frame, filling uncovered cells with walls."""
    if frame.width == arena.width and frame.height == arena.height:
        return values
    out = [WALL] * frame.cells
    for y in range(arena.height):
        row = y * arena.width
        target = y * frame.width
        out[target : target + arena.width] = values[row : row + arena.width]
    return out
