"""A warm start belongs to a fresh model only.

Measured defect: model 36 was published at length 40. The campaign ran it again, the warm start
fired anyway and refitted a fresh clone over the trained network, and the run was published at
length 20. The fit is for a network that cannot play yet; on one that can, it is a reset.
"""

from __future__ import annotations

from trainer.jobs import state_continues, warm_start_rounds


def test_a_fresh_ppo_job_imitates_for_the_rounds_it_asked_for():
    assert warm_start_rounds(20, "ppo", 0) == 20


def test_a_restored_model_is_not_warm_started_again():
    assert warm_start_rounds(20, "ppo", 14) == 0


def test_only_ppo_can_be_warm_started():
    # The fit drives the PPO rollout buffer's own policy head; the other learners have no
    # equivalent, and a job that silently ran a different configuration is worse than a skip.
    assert warm_start_rounds(20, "policy", 0) == 0
    assert warm_start_rounds(20, "dqn", 0) == 0


def test_no_rounds_asked_for_means_none():
    assert warm_start_rounds(0, "ppo", 0) == 0


def test_a_state_from_another_graph_is_not_a_continuation():
    # Model 38 after its graph was replaced: one tensor happened to match shape, and the run
    # called itself a continuation - skipped the warm start and started at the resume cap.
    trained = {"batches": 20, "episodes": 4000}
    assert state_continues({"restored": 1, "resized": 2, "missing": 8, "unexpected": 3, **trained}) == 0
    assert state_continues({"restored": 6, "resized": 0, "missing": 4, "unexpected": 0, **trained}) == 0


def test_freshly_initialised_weights_are_not_a_continuation():
    # A compile always saves weights, so a model whose weights were just reset still has a full
    # set of matching tensors. Only the state's own record says a run produced them.
    assert state_continues({"restored": 6, "resized": 0, "missing": 0, "unexpected": 0}) == 0
    assert warm_start_rounds(20, "ppo", state_continues(
        {"restored": 6, "resized": 0, "missing": 0, "unexpected": 0, "batches": 0})) == 20
    assert state_continues(
        {"restored": 6, "resized": 0, "missing": 0, "unexpected": 0, "episodes": 900}) == 6


def test_a_full_match_from_a_training_run_is_a_continuation():
    trained = {"restored": 10, "resized": 0, "missing": 0, "unexpected": 0, "batches": 20}
    assert state_continues(trained) == 10
    assert warm_start_rounds(20, "ppo", state_continues(trained)) == 0
    stale = {"restored": 1, "resized": 2, "missing": 8, "unexpected": 3, "batches": 20}
    assert warm_start_rounds(20, "ppo", state_continues(stale)) == 20
