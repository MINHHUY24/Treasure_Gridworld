"""Kiểm thử bổ sung cho bản tinh giản; không cần khởi động Streamlit."""
import numpy as np
import pytest
from treasure_gridworld.agents import action_values, value_iteration, q_learning, random_policy
from treasure_gridworld.evaluate import rollout, evaluate
from treasure_gridworld.world import generate_world


def test_bellman_first_backup():
    # TEST_01: Left tại (1,5): .8*10 + .1*(-50) + .1*(-.1) = 2.99.
    w = generate_world(seed=42, step_reward=-.1, trap_reward=-50)
    scores = action_values(w, (1,5), {s:0. for s in w.states}, .9)
    assert scores[3] == pytest.approx(2.99)


def test_demo_seed_replays_original():
    w = generate_world(seed=42, step_reward=-.1, trap_reward=-50)
    vi = value_iteration(w, .9)
    ql = q_learning(w, alpha=.2, gamma=.9, epsilon=.25, episodes=1500, max_steps=120, seed=1042)
    assert len(vi.residuals) == 154
    for policy in (vi.policy, ql.policy):
        result = rollout(w, policy, 2042, .9, 120)
        assert result.success and len(result.steps) == 10
        assert result.total_reward == pytest.approx(9.1)
    assert len(ql.episode_returns) == len(ql.episode_steps) == 1500
    assert ql.policy_stability[-1][1] == pytest.approx(27/28)


def test_vi_policy_stability_and_bellman_consistency():
    w = generate_world(seed=42)
    vi = value_iteration(w)
    assert len(vi.policy_stability) == len(vi.residuals)
    assert all(0 <= x <= 1 for _, x in vi.policy_stability)
    for s, a in vi.policy.items():
        scores = action_values(w, s, vi.values, .9)
        assert a == np.argmax(scores)
        assert vi.values[s] == pytest.approx(np.max(scores), abs=1e-8)


def test_policy_outcomes_partition():
    w = generate_world(seed=42)
    result = evaluate(w, random_policy(w, 742), list(range(20)), max_steps=10)
    assert result['success_rate']+result['trap_rate']+result['timeout_rate'] == pytest.approx(1)
