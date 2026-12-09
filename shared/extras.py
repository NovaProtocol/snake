"""The extras fields: what a flat `extras` input can carry, in one canonical order.

Two things decide whether this file is right, and neither is cosmetic.

**Order must not depend on clicks.** The extras vector feeds a dense layer position by
position, so index 3 has its own weights. If ticking `tail_dx` then `fatal_up` produced a
different vector than ticking them the other way round, two graphs that look identical would
be different networks, and a saved model could disagree with the editor about what was
trained. `order_fields` sorts by catalogue position, always, and the editor writes the set,
never a sequence.

**The catalogue is the only place ids are written down.** `shape_graph` sizes the input from
it, the ledger of shapes flows into ONNX, the browser builds its vector from it, and the
editor renders its checkboxes from it. A second copy of "the ten extras" is how the old width
of 10 ended up hardcoded in six files.

A field id is permanent once shipped: a stored graph names fields by id, so renaming one
silently changes what an existing model reads. Add, do not rename.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ExtrasField:
    """One number the observation can produce."""

    id: str
    label: str
    group: str
    kind: str
    help: str


DANGER = "Danger"
NAVIGATION = "Navigation"
LOOP = "Loop"
STATUS = "Status"

# Canonical order. New fields go at the end of their group; never between two shipped ones,
# because the position is the answer to "which weight belongs to this value".
EXTRAS_FIELDS: tuple[ExtrasField, ...] = (
    ExtrasField(
        id="fatal_up",
        label="Fatal: up",
        group=DANGER,
        kind="bool",
        help=(
            "1 when the move up would end the episode: the cell is outside the board, my body, "
            "or the enemy's. A reverse is always 1 even though the move is never offered. My "
            "own tail is 0 - it moves away this tick."
        ),
    ),
    ExtrasField(
        id="fatal_down",
        label="Fatal: down",
        group=DANGER,
        kind="bool",
        help="Same as Fatal: up, for the move down.",
    ),
    ExtrasField(
        id="fatal_left",
        label="Fatal: left",
        group=DANGER,
        kind="bool",
        help="Same as Fatal: up, for the move left.",
    ),
    ExtrasField(
        id="fatal_right",
        label="Fatal: right",
        group=DANGER,
        kind="bool",
        help="Same as Fatal: up, for the move right.",
    ),
    ExtrasField(
        id="free_neighbours",
        label="Free moves ÷ 3",
        group=DANGER,
        kind="number",
        help="How many of the three offered moves are not fatal, divided by three.",
    ),
    ExtrasField(
        id="tail_dx",
        label="Tail offset x",
        group=NAVIGATION,
        kind="number",
        help=(
            "From my head to my own tail, -1..1 across the board. Following the tail is the "
            "move that is always available, so knowing where it is helps when space closes."
        ),
    ),
    ExtrasField(
        id="tail_dy",
        label="Tail offset y",
        group=NAVIGATION,
        kind="number",
        help="From my head to my own tail, -1..1 down the board.",
    ),
    ExtrasField(
        id="enemy_dx",
        label="Enemy offset x",
        group=NAVIGATION,
        kind="number",
        help=(
            "From my head to the enemy's head, -1..1 across the board. 0 when there is no "
            "enemy or it is dead. Without this a versus model knows how big the enemy is but "
            "not where it is."
        ),
    ),
    ExtrasField(
        id="enemy_dy",
        label="Enemy offset y",
        group=NAVIGATION,
        kind="number",
        help="From my head to the enemy's head, -1..1 down the board.",
    ),
    ExtrasField(
        id="ticks_since_food",
        label="Ticks since food ÷ cap",
        group=STATUS,
        kind="number",
        help="Ticks since the last food eaten, divided by the step cap. Hunger, which total "
        "ticks does not express.",
    ),
    ExtrasField(
        id="facing_up",
        label="Facing up",
        group=STATUS,
        kind="bool",
        help="1 when my last move was up.",
    ),
    ExtrasField(
        id="facing_right",
        label="Facing right",
        group=STATUS,
        kind="bool",
        help="1 when my last move was right.",
    ),
    ExtrasField(
        id="facing_down",
        label="Facing down",
        group=STATUS,
        kind="bool",
        help="1 when my last move was down.",
    ),
    ExtrasField(
        id="facing_left",
        label="Facing left",
        group=STATUS,
        kind="bool",
        help="1 when my last move was left.",
    ),
    ExtrasField(
        id="self_length_ratio",
        label="My length ÷ area",
        group=STATUS,
        kind="number",
        help="My cells divided by the board's cells.",
    ),
    ExtrasField(
        id="enemy_length_ratio",
        label="Enemy length ÷ area",
        group=STATUS,
        kind="number",
        help="The enemy's cells divided by the board's cells. 0 with no enemy.",
    ),
    ExtrasField(
        id="food_dx",
        label="Nearest food offset x",
        group=NAVIGATION,
        kind="number",
        help=(
            "From my head to the nearest food, -1..1 across the board. Nearest is Manhattan "
            "distance, ties broken by position, so every engine picks the same cell. The "
            "`food` plane carries every food; these two numbers are the cheap summary."
        ),
    ),
    ExtrasField(
        id="food_dy",
        label="Nearest food offset y",
        group=NAVIGATION,
        kind="number",
        help=(
            "From my head to the nearest food, -1..1 down the board. A food that is nearer "
            "to the enemy is still in the `food` plane, so a model that needs a reachable "
            "target reads that instead."
        ),
    ),
    ExtrasField(
        id="tick_ratio",
        label="Tick ÷ step limit",
        group=STATUS,
        kind="number",
        help="Ticks played this episode divided by the step cap.",
    ),
    ExtrasField(
        id="score_ratio",
        label="Score ÷ area",
        group=STATUS,
        kind="number",
        help="My score divided by the board's cells.",
    ),
    # The four cells ahead, as "how recently was this my own body". The same fact `board.trail`
    # draws across the whole board, sampled at the only four cells a move can enter: four
    # numbers instead of four hundred, for a graph that wants the cheap version. Appended at
    # the end so no shipped field moves position - the position is the answer to "which weight
    # belongs to this value".
    ExtrasField(
        id="revisit_up",
        label="Visited: up",
        group=LOOP,
        kind="number",
        help=(
            "How recently my own body was on the cell above my head: 1 is the tail cell that "
            "just moved off it, fading with age, and 0 when it was never mine, is occupied "
            "now, or is off the board. Where `Fatal: up` says the move ends the episode, this "
            "says it would be circling. The `trail` plane carries the same numbers."
        ),
    ),
    ExtrasField(
        id="revisit_down",
        label="Visited: down",
        group=LOOP,
        kind="number",
        help="As `Visited: up`, for the cell below my head.",
    ),
    ExtrasField(
        id="revisit_left",
        label="Visited: left",
        group=LOOP,
        kind="number",
        help="As `Visited: up`, for the cell left of my head.",
    ),
    ExtrasField(
        id="revisit_right",
        label="Visited: right",
        group=LOOP,
        kind="number",
        help="As `Visited: up`, for the cell right of my head.",
    ),
)

EXTRAS_INDEX: dict[str, int] = {field.id: at for at, field in enumerate(EXTRAS_FIELDS)}
# Group order for display, matching the catalogue order the fields live in.
EXTRAS_GROUPS: tuple[str, ...] = (DANGER, NAVIGATION, STATUS, LOOP)

# The ten every model had before fields were selectable. A stored graph that names no fields
# means exactly these, in this relative order, so an old model compiles to the same width and
# the same values it always did.
LEGACY_EXTRAS: tuple[str, ...] = (
    "facing_up",
    "facing_right",
    "facing_down",
    "facing_left",
    "self_length_ratio",
    "enemy_length_ratio",
    "food_dx",
    "food_dy",
    "tick_ratio",
    "score_ratio",
)

# What a new model starts with: the ten every model had, plus the four that say which moves
# end the episode. `free_neighbours` is left out because it is a summary of those four and
# costs a run a variable to test; tick it in the editor when you want it.
DEFAULT_EXTRAS: tuple[str, ...] = tuple(
    field.id
    for field in EXTRAS_FIELDS
    if field.id in LEGACY_EXTRAS or field.id in ("fatal_up", "fatal_down", "fatal_left", "fatal_right")
)


class UnknownField(ValueError):
    """A graph named a field that does not exist."""


def order_fields(fields: Sequence[str] | None) -> tuple[str, ...]:
    """The given ids in canonical order, without duplicates.

    This is the function that makes click order irrelevant, so every consumer must use it
    rather than sorting by the list it was handed.
    """
    if fields is None:
        return LEGACY_EXTRAS
    seen: set[str] = set()
    for field in fields:
        if field not in EXTRAS_INDEX:
            raise UnknownField(f"unknown extras field {field!r}")
        seen.add(field)
    return tuple(field.id for field in EXTRAS_FIELDS if field.id in seen)


def catalogue() -> list[dict[str, str]]:
    """The field list for the editor: everything the input can be asked for."""
    return [
        {
            "id": field.id,
            "label": field.label,
            "group": field.group,
            "kind": field.kind,
            "help": field.help,
        }
        for field in EXTRAS_FIELDS
    ]
