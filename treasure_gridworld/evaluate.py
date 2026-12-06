"""MÔ PHỎNG & ĐÁNH GIÁ: chạy policy đã có, không huấn luyện lại AI."""
from __future__ import annotations

from dataclasses import dataclass
from random import Random
from statistics import mean, pstdev
from .agents import Policy
from .world import ACTIONS, GridWorld, State


@dataclass(frozen=True)
class StepRecord:
    index: int
    before: State
    action: int         # Hướng Agent dự định chọn từ policy.
    after: State        # Vị trí thực tế sau khi môi trường lấy mẫu nhiễu.
    reward: float
    total_reward: float
    terminated: bool


@dataclass
class EpisodeResult:
    steps: list[StepRecord]
    total_reward: float
    discounted_return: float
    final_state: State
    success: bool
    hit_trap: bool


def movement_details(world: GridWorld, record: StepRecord) -> tuple[int | None, str, float]:
    """Phân biệt đi đúng, trượt và đứng yên; tính P của ô đến thực tế."""
    delta = (record.after[0] - record.before[0], record.after[1] - record.before[1])
    actual = ACTIONS.index(delta) if delta in ACTIONS else None
    kind = 'stationary' if actual is None else ('intended' if actual == record.action else 'slip')
    # Nếu đứng yên do nhiều hướng bị chặn, không thể suy ra hướng đã lấy mẫu.
    probability = sum(o.probability for o in world.transitions(record.before, record.action)
                      if o.next_state == record.after)
    return actual, kind, probability


def rollout(world: GridWorld, policy: Policy, seed: int, gamma: float = 0.9,
            max_steps: int = 150) -> EpisodeResult:
    """Chạy một episode từ Start; lưu từng bước để phát lại trên giao diện."""
    rng = Random(seed)
    state = world.start
    records: list[StepRecord] = []
    total, discount_total = 0.0, 0.0
    for t in range(max_steps):
        if world.is_terminal(state):
            break
        action = policy[state]  # Tra policy đã học/tính, không khám phá và không cập nhật Q.
        next_state, reward, done = world.step(state, action, rng)
        total += reward                         # Return = r1 + r2 + ...
        discount_total += (gamma ** t) * reward  # G = r1 + gamma*r2 + ...
        records.append(StepRecord(t + 1, state, action, next_state, reward, total, done))
        state = next_state
        if done:
            break
    return EpisodeResult(records, total, discount_total, state,
                         state == world.treasure, state in world.traps)


def evaluate(world: GridWorld, policy: Policy, seeds: list[int], gamma: float = 0.9,
             max_steps: int = 150) -> dict[str, float]:
    """Chạy nhiều episode độc lập; các thuật toán dùng chung danh sách seed."""
    if not seeds:
        raise ValueError('Cần ít nhất một seed đánh giá.')
    outcomes = [rollout(world, policy, seed=s, gamma=gamma, max_steps=max_steps)
                for s in seeds]
    returns = [e.total_reward for e in outcomes]
    discounted = [e.discounted_return for e in outcomes]
    return {
        'mean_return': mean(returns),
        'std_return': pstdev(returns),  # Độ lệch chuẩn quần thể của return các lượt đánh giá.
        'mean_discounted_return': mean(discounted),
        'success_rate': mean([float(o.success) for o in outcomes]),
        'trap_rate': mean([float(o.hit_trap) for o in outcomes]),
        'mean_steps': mean([len(o.steps) for o in outcomes]),
        'timeout_rate': mean([float(not o.success and not o.hit_trap) for o in outcomes]),
    }
