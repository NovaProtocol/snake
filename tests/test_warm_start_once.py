"""A warm start belongs to a fresh model only.

Measured defect: model 36 was published at length 40. The campaign ran it again, the warm start
fired anyway and refitted a fresh clone over the trained network, and the run was published at
length 20. The fit is for a network that cannot play yet; on one that can, it is a reset.
"""

from __future__ import annotations

from trainer.jobs import warm_start_rounds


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
