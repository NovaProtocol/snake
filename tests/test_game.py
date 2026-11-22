from __future__ import annotations

from snake_env import Mulberry32, SnakeGame, extract_features, teacher_direction

RNG_VALUES = [
    0.184411832597,
    0.189989251317,
    0.810471992241,
    0.643748822156,
    0.430774615612,
]
FEATURES_RIGHT = [
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.5,
    0.0,
    0.0,
    0.0,
    0.0,
    0.03,
    0.15,
    0.1,
    -0.2,
    0.05,
    0.95,
    0.666667,
    0.555556,
    0.2,
    0.0,
    0.1,
]


def test_mulberry32_matches_the_browser():
    random = Mulberry32(1337)
    assert [round(random(), 12) for _ in range(5)] == RNG_VALUES


def test_initial_food_is_seeded():
    game = SnakeGame(10, 10, 1337)
    assert game.food == (8, 9)


def test_food_advances_after_eating():
    game = SnakeGame(10, 10, 1337)
    head_x, head_y = game.snake[0]
    game.food = (head_x + 1, head_y)
    assert game.step((1, 0)) is True
    assert game.food == (4, 7)
    assert game.food_sequence == [(8, 9), (4, 7)]


def test_reset_reproduces_the_same_food():
    game = SnakeGame(7, 5, 99)
    first = game.food
    game.reset(99)
    assert game.food == first == (3, 0)


def test_legal_directions_never_reverse():
    game = SnakeGame(10, 10, 1337)
    reverse = (-game.direction[0], -game.direction[1])
    legal = game.legal_directions()
    assert legal
    assert reverse not in legal
    assert all(game.next_state(direction) is not None for direction in legal)


def test_eating_grows_the_snake():
    game = SnakeGame(10, 10, 1)
    head_x, head_y = game.snake[0]
    game.food = (head_x + 1, head_y)
    game.step((1, 0))
    assert len(game.snake) == 4
    assert game.steps == 1
    assert game.won is False


def test_max_score_is_the_board_area():
    assert SnakeGame(5, 5, 1).max_score == 25
    assert SnakeGame(10, 10, 1).max_score == 100


def test_feature_vector_matches_the_browser():
    game = SnakeGame(10, 10, 1337)
    game.snake = [(5, 5), (4, 5), (3, 5), (3, 4), (3, 3)]
    game.direction = (1, 0)
    game.food = (7, 3)
    game.steps = 17
    features = [round(value, 6) for value in extract_features(game, (1, 0))]
    assert len(features) == 24
    assert features == FEATURES_RIGHT


def test_teacher_returns_a_legal_move():
    game = SnakeGame(10, 10, 1337)
    direction = teacher_direction(game)
    assert direction in game.legal_directions()
