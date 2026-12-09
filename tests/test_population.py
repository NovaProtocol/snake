"""The population: culling by food, copying rather than averaging, and the rate rule.

Two claims are worth a test rather than a comment. First, a loser is replaced by a *copy* of a
winner - if the code ever averages the two, the test fails on the tensors. Second, the size of
a step is bounded by the rate divided by the batch, so a bigger batch buys a wider gradient and
not a longer jump.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from shared.engine.spawn import create_solo
from shared.graph import simple_hidden
from trainer.batched import BatchedTrainer, BatchStats
from trainer.population import PopulationTrainer
from trainer.to_torch import build

PROGRAM = {
    "version": 1,
    "ops": [
        {"out": "ate", "kind": "read", "args": [], "config": {"subject": "game", "field": "ate"}},
        {"out": "one", "kind": "constant", "args": [], "config": {"value": 1}},
        {"out": "zero", "kind": "constant", "args": [], "config": {"value": 0}},
        {"out": "atePay", "kind": "if", "args": ["ate", "one", "zero"], "config": {}},
        {"out": "sum", "kind": "add", "args": ["atePay"], "config": {}},
    ],
    "reward": "sum",
    "kills": [],
}


def _population(size: int = 4, batch: int = 32) -> PopulationTrainer:
    torch.manual_seed(0)
    module, _, _ = build(simple_hidden(10, 10), 10, 10)
    return PopulationTrainer(
        module,
        program=PROGRAM,
        width=10,
        height=10,
        batch=batch,
        population=size,
        learning_rate=1e-3,
        seed=7,
    )


def _stats(food: int, mean_length: float) -> BatchStats:
    return BatchStats(
        episodes=8,
        ticks=1,
        lengths=[int(mean_length)] * 8,
        food=food,
        rewards=0.0,
        complete=True,
    )


def test_the_batch_is_split_between_the_networks():
    trainer = _population(size=4, batch=64)
    assert trainer.share == 16
    # The arenas are shared out, not multiplied: a population costs the same memory.
    assert trainer.batch == 64
    assert len(trainer.trainers) == 4


def test_a_loser_is_replaced_by_a_copy_not_by_an_average():
    trainer = _population(size=4, batch=32)
    # Give the networks visibly different weights so a copy is distinguishable from a blend.
    for index, module in enumerate(trainer.modules):
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.add_(float(index))

    # Slot 0 ate least, slot 3 ate most. A cull scores the whole generation, so it is handed
    # one batch per network as the generation.
    trainer._generation_food = [[1], [4], [2], [7]]
    replaced = trainer._cull()

    winners = {3, 1}
    losers = {0, 2}
    assert {loser for _, loser in replaced} == losers
    for donor, loser in replaced:
        assert donor in winners
        for a, b in zip(
            trainer.modules[loser].state_dict().values(),
            trainer.modules[donor].state_dict().values(), strict=False,
        ):
            assert torch.equal(a, b), "a replacement must be the winner's weights, value for value"
        # The optimiser's moments belonged to the policy that just got thrown away.
        assert trainer.trainers[loser].optimiser.state == {}


def test_selection_is_by_food_not_by_length():
    trainer = _population(size=4, batch=32)
    # The two longest snakes ate least. Selecting on length would keep them.
    trainer._generation_food = [[9], [1], [8], [2]]
    replaced = trainer._cull()
    assert {loser for _, loser in replaced} == {1, 3}


def test_the_best_network_is_saved_not_the_last():
    trainer = _population(size=4, batch=32)
    trainer.scores = [[1, 1], [9, 9], [2, 2], [3, 3]]
    trainer.generations = 2
    best = trainer.module
    assert best is trainer.modules[1]
    assert trainer.module is not trainer.modules[3]


def test_a_generation_plays_the_same_boards_for_every_network():
    """Every network must face identical boards, or the cull compares luck with luck."""
    trainer = _population(size=2, batch=16)
    trainer.train_batch(max_ticks=6)
    assert len(trainer.last_seeds) == trainer.share
    for seed in trainer.last_seeds:
        # The seed is the whole board: same seed, same food, same start.
        assert create_solo(10, 10, seed).food == create_solo(10, 10, seed).food
    # And every trainer was reset from that same list.
    for other in trainer.trainers:
        assert other.arenas[0].seed == trainer.last_seeds[0]


def test_one_network_is_the_single_trainer():
    torch.manual_seed(0)
    module, _, _ = build(simple_hidden(10, 10), 10, 10)
    single = BatchedTrainer(module, program=PROGRAM, width=10, height=10, batch=32)
    population = PopulationTrainer(
        module, program=PROGRAM, width=10, height=10, batch=32, population=1
    )
    assert population.share == 32
    assert population.trainers[0].learning_rate == single.learning_rate


@pytest.mark.parametrize(
    ("batches", "steps", "expected"),
    [
        (20, 500, 2.0e-4),
        (20, 200, 5.0e-4),
        (10, 200, 1.0e-3),
        (200, 500, 2.0e-5),
        (2, 100, 1.0e-3),
    ],
)
def test_the_rate_bounds_the_run_s_total_displacement(batches, steps, expected):
    """Adam moves a weight by about the rate per step, so the rate is budget / steps."""
    assert BatchedTrainer.rate_for_run(batches, steps) == pytest.approx(expected, rel=1e-6)


def test_setting_the_rate_retunes_the_optimiser_in_place():
    torch.manual_seed(0)
    module, _, _ = build(simple_hidden(8, 8), 8, 8)
    trainer = BatchedTrainer(module, program=PROGRAM, width=8, height=8, batch=32)
    assert trainer.learning_rate == pytest.approx(BatchedTrainer.DEFAULT_LEARNING_RATE)
    trainer.set_rate(2e-4)
    assert trainer.learning_rate == pytest.approx(2e-4)
    assert trainer.optimiser.param_groups[0]["lr"] == pytest.approx(2e-4)


def test_the_job_publishes_the_population_s_best_network():
    """A population trains copies, so the module that was built is never updated.

    Saving it published the initial weights and threw a run's learning away - every population
    job wrote back exactly the weights it started with. The job reads `trainer.module`, which
    must be the best-scoring copy and must change as generations produce a better one.
    """
    source = (Path(__file__).resolve().parents[1] / "trainer" / "jobs.py").read_text()
    assert "trainer.module" in source, "the job must save the trained network, not the built one"
    assert "save_state(\n                module," not in source

    trainer = _population(size=4, batch=32)
    first = trainer.module
    trainer.scores = [[1], [9], [2], [3]]
    trainer.generations = 1
    assert trainer.module is trainer.modules[1]
    assert trainer.module is not first


def test_the_rate_decays_through_a_run_and_never_climbs():
    """Planning against the batches left was backwards: the rate rose as a run finished.

    Job 94 went 9.71e-4 -> 1.00e-3 between its first two batches on a length-11 policy, and
    lost it. The schedule is planned against the whole run and halved by the end.
    """
    rates = [BatchedTrainer.rate_for_job(20, 100, progress) for progress in (0, 0.25, 0.5, 0.75, 1.0)]
    assert rates == sorted(rates, reverse=True), rates
    assert rates[0] == pytest.approx(1.0e-3)
    assert rates[-1] == pytest.approx(5.0e-4)


def test_the_resume_cap_holds_only_the_first_batch():
    """A resumed run is protected from the shock, not from learning.

    The cap used to apply to every batch of a resumed run, and job 97 shows what that costs:
    pinned at 2.5e-4 for 438 steps, it moved its weights by 0.11 of a 2.0 budget across nine
    batches and the curve could not move at all. A cap that shields a converged policy and a
    cap that starves a mediocre one are the same line of code, so it gets one batch.
    """
    first = BatchedTrainer.rate_for_job(20, 100, 0.0, restored=8, batch_index=0)
    assert first <= BatchedTrainer.RESUME_MAX_RATE + 1e-12
    for progress, index in ((0.05, 1), (0.5, 10), (0.95, 19)):
        rate = BatchedTrainer.rate_for_job(20, 100, progress, restored=8, batch_index=index)
        assert rate > BatchedTrainer.RESUME_MAX_RATE, (progress, index, rate)
    # And a fresh run is not capped by it at all.
    assert BatchedTrainer.rate_for_job(4, 100, 0.0, restored=0) > BatchedTrainer.RESUME_MAX_RATE


def test_the_progress_callback_binds_its_dict_instead_of_closing_over_the_name():
    """The trainer calls `on_progress` from a worker thread while the job coroutine runs.

    A name closed over is a name another line can rebind; a loop-local `live` in the publish
    block did that and failed job 95 on its first batch with "'NoneType' object has no
    attribute 'update'". Binding the dict as a default argument removes the possibility.
    """
    source = (Path(__file__).resolve().parents[1] / "trainer" / "jobs.py").read_text()
    assert "on_progress=lambda snapshot, _live=live: _live.update(snapshot)" in source
    # And nothing else may bind that name.
    bindings = [
        line.strip()
        for line in source.splitlines()
        if line.strip().startswith("live =") or line.strip().startswith("live:")
    ]
    assert bindings == ["live: dict = {}"], bindings


def test_restore_puts_every_copy_back_and_resets_their_optimisers():
    """A population goes back whole, or the next generation compares a good policy with three
    collapsed ones. The first open-ended run had a best of 12.9 food a life and finished at
    0.2 with nothing restored, because the restore path never had weights to restore."""
    torch = pytest.importorskip("torch")

    from shared.graph import simple_hidden
    from trainer.population import PopulationTrainer
    from trainer.to_torch import build

    program = {
        "version": 1,
        "ops": [
            {"out": "ate", "kind": "read", "args": [], "config": {"subject": "game", "field": "ate"}},
            {"out": "one", "kind": "constant", "args": [], "config": {"value": 1}},
            {"out": "zero", "kind": "constant", "args": [], "config": {"value": 0}},
            {"out": "pay", "kind": "if", "args": ["ate", "one", "zero"], "config": {}},
        ],
        "reward": "pay",
    }

    torch.manual_seed(0)
    module, _ids, _names = build(simple_hidden(10, 10), 10, 10)
    trainer = PopulationTrainer(
        module, program=program, width=10, height=10, batch=8, population=4, cull_every=4
    )
    saved = {name: value.detach().clone() for name, value in trainer.modules[0].state_dict().items()}

    # Send every copy somewhere else, then put them back.
    for own in trainer.modules:
        for parameter in own.parameters():
            with torch.no_grad():
                parameter.add_(1.0)
    trainer.restore(saved)

    for own in trainer.modules:
        for name, value in own.state_dict().items():
            assert torch.equal(value, saved[name]), f"{name} was not restored"
    for own in trainer.trainers:
        assert own.optimiser.state_dict()["state"] == {}, "a reset optimiser has no moments"
