"""Kiểm tra luật MDP, thuật toán, seed và khả năng vẽ hình."""
import math
from random import Random

from treasure_gridworld.world import GridWorld, generate_world
from treasure_gridworld.agents import (
    q_learning, value_iteration)
from treasure_gridworld.evaluate import evaluate


def _corridor():
    clear = {(2, c) for c in range(1, 5)}
    walls = frozenset((r, c) for r in range(6) for c in range(6)
                      if (r, c) not in clear)
    return GridWorld(6, (2, 1), (2, 4), walls, frozenset(), .8,
                     step_reward=-.05, treasure_reward=10.)


def test_map_seed_and_safe_reachability():
    assert generate_world(seed=44) == generate_world(seed=44)
    for seed in range(10):
        w = generate_world(size=6, seed=seed, wall_density=.20, trap_count=3)
        assert w.start not in w.walls and w.start not in w.traps
        assert w.treasure not in w.traps and w.treasure not in w.walls


def test_transition_probabilities_sum_to_one():
    w = generate_world(seed=12)
    for s in w.states:
        for action in range(4):
            outcomes = w.transitions(s, action)
            assert math.isclose(sum(o.probability for o in outcomes), 1., abs_tol=1e-9)
            assert all(w.is_valid(o.next_state) for o in outcomes)
            assert all(o.terminated == w.is_terminal(o.next_state) for o in outcomes)


def test_collision_wall_and_terminal():
    w = _corridor()
    assert w.destination(w.start, 0) == w.start
    outcomes = w.transitions(w.treasure, 0)
    assert len(outcomes) == 1
    assert outcomes[0].reward == 0 and outcomes[0].terminated


def test_value_iteration_moves_toward_goal():
    w = _corridor()
    out = value_iteration(w, gamma=.9)
    assert out.converged and out.residuals[-1] < 1e-8
    assert out.policy[(2, 1)] == 1  # Phải
    assert out.values[(2, 3)] > out.values[(2, 1)] > 0


def test_q_learning_reproducible():
    w = _corridor()
    first = q_learning(w, alpha=.2, gamma=.9, epsilon=.3, episodes=500, seed=17)
    second = q_learning(w, alpha=.2, gamma=.9, epsilon=.3, episodes=500, seed=17)
    assert first.policy == second.policy
    assert first.episode_returns == second.episode_returns
    assert first.policy[(2, 1)] == 1


def test_q_learning_and_vi_reach_goal_in_corridor():
    w = _corridor()
    vi = value_iteration(w, gamma=.9)
    ql = q_learning(w, alpha=.2, gamma=.9, epsilon=.25,
                    episodes=1100, seed=6)
    seeds = list(range(100))
    assert evaluate(w, vi.policy, seeds)['success_rate'] > .95
    assert evaluate(w, ql.policy, seeds)['success_rate'] > .95


def test_model_free_step_reproducible():
    w = generate_world(seed=3)
    a = Random(19)
    b = Random(19)
    assert [w.step(w.start, 0, a) for _ in range(100)] == [
        w.step(w.start, 0, b) for _ in range(100)]


def test_plots_render(tmp_path):
    from treasure_gridworld.game_ui import draw_board
    from treasure_gridworld.visualization import draw_values
    w = generate_world(size=6, seed=42)
    vi = value_iteration(w)
    for name, fig in [('board', draw_board(w, w.start, [w.start])),
                      ('policy', draw_values(w, vi.values, vi.policy))]:
        target = tmp_path / f'{name}.png'
        fig.savefig(target, dpi=90)
        assert target.is_file() and target.stat().st_size > 1000
        import matplotlib.pyplot as plt
        plt.close(fig)


