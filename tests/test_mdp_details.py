"""Kiểm tra chi tiết xác suất, phần thưởng, bẫy, hội tụ và epsilon decay."""
import pandas as pd
import pytest

from treasure_gridworld.agents import q_learning, value_iteration
from treasure_gridworld.evaluate import StepRecord, movement_details, rollout
from treasure_gridworld.world import GridWorld, _reachable_path, generate_world


@pytest.mark.parametrize('epsilon,decay', [(0., False), (0., True), (.1, True), (.25, True), (1., True), (.01, True)])
def test_epsilon_decay_never_increases_initial_rate(epsilon, decay):
    result = q_learning(generate_world(seed=42), epsilon=epsilon, decay=decay,
                        episodes=700, max_steps=1, seed=9)
    history = result.epsilon_history
    assert history[0] == epsilon
    assert all(0 <= value <= epsilon for value in history)
    assert all(a >= b for a, b in zip(history, history[1:]))
    assert history[-1] == pytest.approx(max(min(.02, epsilon), epsilon * .996**699) if decay else epsilon)


@pytest.mark.parametrize('size', range(6, 13))
def test_generated_world_configurations(size):
    for seed in (0, 1, 42, 100):
        for density in (0., .12, .30):
            w = generate_world(size=size, seed=seed, wall_density=density, trap_count=3)
            assert w == generate_world(size=size, seed=seed, wall_density=density, trap_count=3)
            assert len(w.walls) == round((size * size - 2) * density)
            assert len(w.traps) == 3
            assert not w.walls.intersection(w.traps | {w.start, w.treasure})
            assert not w.traps.intersection({w.start, w.treasure})
            assert all(0 <= r < size and 0 <= c < size for r, c in w.walls | w.traps)
            assert _reachable_path(size, w.start, w.treasure, w.walls | w.traps)


@pytest.mark.parametrize('p', [.5, .8, 1.])
def test_probability_and_collision(p):
    w = GridWorld(6, (3, 3), (0, 0), frozenset(), frozenset({(5, 5)}), p)
    outcomes = {o.next_state: o.probability for o in w.transitions((3, 3), 0)}
    assert outcomes.get((2, 3), 0) == pytest.approx(p)
    assert outcomes.get((3, 2), 0) == pytest.approx((1-p)/2)
    assert outcomes.get((3, 4), 0) == pytest.approx((1-p)/2)
    assert sum(outcomes.values()) == pytest.approx(1)
    edge = w.transitions((0, 5), 0)
    assert sum(o.probability for o in edge) == pytest.approx(1)
    assert all(w.is_valid(o.next_state) for o in edge)


def test_reward_termination_and_movement_details():
    w = GridWorld(6, (2, 1), (2, 3), frozenset({(1, 1)}), frozenset({(3, 1)}), 1., -.4, 7., -6.)
    assert w.transitions((2, 1), 0)[0].reward == -.4
    trap = w.transitions((2, 1), 2)[0]
    assert trap.reward == -6 and trap.terminated
    goal = w.transitions((2, 2), 1)[0]
    assert goal.reward == 7 and goal.terminated
    result = rollout(w, {(2, 1): 1, (2, 2): 1}, 0)
    assert result.success and result.total_reward == pytest.approx(6.6)
    assert result.total_reward == pytest.approx(sum(step.reward for step in result.steps))
    v = value_iteration(w, gamma=.9)
    assert v.values[w.start] == pytest.approx(5.9)
    assert v.values[w.treasure] == 0 and v.values[(3, 1)] == 0
    assert movement_details(w, StepRecord(1, (2, 1), 0, (2, 1), -.4, -.4, False)) == (None, 'stationary', 1.)
    noisy = GridWorld(6, (3, 3), (0, 0), frozenset(), frozenset(), .8)
    actual, kind, prob = movement_details(noisy, StepRecord(1, (1, 5), 3, (2, 5), -.04, -.04, False))
    assert (actual, kind) == (2, 'slip')
    assert prob == pytest.approx(.1)
    _, kind, prob = movement_details(noisy, StepRecord(1, (0, 5), 0, (0, 5), -.04, -.04, False))
    assert kind == 'stationary' and prob == pytest.approx(.9)


