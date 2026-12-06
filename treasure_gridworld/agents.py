"""AI CỐT LÕI: Value Iteration, Q-Learning và hai baseline.

Đọc theo thứ tự: action_values -> value_iteration -> q_learning -> baseline.
NumPy chỉ dùng cho mảng số, max, argmax. Hai thuật toán do dự án tự cài đặt.
"""
from __future__ import annotations

from dataclasses import dataclass
from random import Random
import numpy as np

from .world import GridWorld, State

Policy = dict[State, int]  # π(s): mỗi ô không kết thúc ứng với một action ID.


@dataclass
class ValueIterationResult:
    values: dict[State, float]    # V(s) cho heatmap.
    policy: Policy              # π(s) cho mũi tên.
    residuals: list[float]       # Sai lệch V giữa các vòng lặp.
    converged: bool              # Đã đạt tolerance hay chưa.
    policy_stability: list[tuple[int, float]]  # (vòng lặp, tỷ lệ policy giữ nguyên).


@dataclass
class QLearningResult:
    q_values: dict[State, np.ndarray]  # Q-table: 4 giá trị Q cho mỗi ô.
    policy: Policy
    episode_returns: list[float]       # Tổng thưởng chưa chiết khấu từng episode.
    episode_steps: list[int]
    episode_success: list[int]         # 1 = đến kho báu; 0 = không đến được.
    policy_stability: list[tuple[int, float]]
    epsilon_history: list[float]


# ================= 1. VALUE ITERATION (MODEL-BASED) =================


def action_values(world: GridWorld, state: State,
                  values: dict[State, float], gamma: float) -> np.ndarray:
    """Q_V(s,a) = sum P(s'|s,a) * [r + gamma * V(s')]."""
    scores = []
    for action in range(4):
        # Bellman: tính kỳ vọng cho TẤT CẢ kết quả của hành động a.
        contributions = []
        for outcome in world.transitions(state, action):
            # Terminal nhận thưởng một lần, sau đó không có giá trị tương lai.
            future_value = 0 if outcome.terminated else gamma * values[outcome.next_state]
            contributions.append(outcome.probability * (outcome.reward + future_value))
        scores.append(sum(contributions))  # Cộng kỳ vọng, giữ cách sum của bản gốc.
    return np.array(scores, dtype=float)  # [Q_Up, Q_Right, Q_Down, Q_Left]


def policy_agreement(current: Policy, previous: Policy) -> float:
    """Tỷ lệ ô có cùng action giữa hai policy; không chứng minh tối ưu."""
    matches = sum(current[s] == previous[s] for s in current)
    return matches / max(1, len(current))


def value_iteration(world: GridWorld, gamma: float = 0.9,
                    tolerance: float = 1e-8, max_iterations: int = 2000) -> ValueIterationResult:
    """Lặp Bellman optimality đến khi V thay đổi rất nhỏ."""
    if not 0 <= gamma < 1:
        raise ValueError('Gamma phải thuộc [0,1).')
    if tolerance <= 0 or max_iterations <= 0:
        raise ValueError('Tolerance và max_iterations phải dương.')

    # Bước 1: V0(s) = 0 với mọi trạng thái, kể cả terminal.
    values = {s: 0.0 for s in world.states}
    states = [s for s in world.states if not world.is_terminal(s)]
    residuals: list[float] = []
    stability: list[tuple[int, float]] = []
    converged = False

    # Tính Q_V cho V0. Dùng lại kết quả ở vòng sau để tránh tính hai lần.
    scores = {s: action_values(world, s, values, gamma) for s in states}
    policy = {s: int(np.argmax(scores[s])) for s in states}
    for iteration in range(1, max_iterations + 1):
        # Bước 2: V_new(s) = max_a Q_V(s,a).
        # Cập nhật đồng bộ: toàn bộ scores đều tính từ V cũ.
        updated = dict(values)
        for s in states:
            updated[s] = float(np.max(scores[s]))

        # Bước 3: delta = max_s |V_new(s) - V_old(s)|.
        delta = max(abs(updated[s] - values[s]) for s in world.states)
        residuals.append(delta)
        values = updated

        # Bước 4: π(s) = argmax_a Q_V(s,a), tính từ V mới.
        # max lấy giá trị; argmax lấy chỉ số action có giá trị lớn nhất.
        scores = {s: action_values(world, s, values, gamma) for s in states}
        new_policy = {s: int(np.argmax(scores[s])) for s in states}
        stability.append((iteration, policy_agreement(new_policy, policy)))
        policy = new_policy

        # Bước 5: dừng khi sai lệch nhỏ hơn tolerance (hoặc hết vòng lặp).
        if delta < tolerance:
            converged = True
            break
    return ValueIterationResult(values, policy, residuals, converged, stability)


# ================= 2. Q-LEARNING (MODEL-FREE) =================


def policy_from_q(world: GridWorld, q_values: dict[State, np.ndarray]) -> Policy:
    # Sau huấn luyện, luôn khai thác Q lớn nhất; không còn epsilon-greedy.
    return {s: int(np.argmax(q_values[s])) for s in world.states
            if not world.is_terminal(s)}


def q_learning(world: GridWorld, alpha: float = 0.20, gamma: float = 0.90,
               epsilon: float = 0.25, episodes: int = 1500, max_steps: int = 150,
               seed: int = 42, decay: bool = True,
               stability_interval: int = 50) -> QLearningResult:
    """Q-learning dạng bảng. Không dùng P/R trực tiếp để tính Q."""
    if not 0 < alpha <= 1 or not 0 <= gamma < 1 or not 0 <= epsilon <= 1:
        raise ValueError('Alpha, gamma hoặc epsilon không hợp lệ.')
    if episodes <= 0 or max_steps <= 0 or stability_interval <= 0:
        raise ValueError('Episodes, max_steps và stability_interval phải dương.')
    rng = Random(seed)

    # Bước 1: Q(s,a) = 0 ban đầu. Mỗi ô có 4 giá trị Q.
    q = {s: np.zeros(4, dtype=float) for s in world.states}
    episode_returns, episode_steps, episode_success = [], [], []
    stability: list[tuple[int, float]] = []
    epsilon_history: list[float] = []
    previous_policy: Policy | None = None

    # Vòng ngoài: một episode là một lượt chơi từ Start đến khi kết thúc.
    for ep in range(episodes):
        # Epsilon decay: giảm dần khám phá, mức sàn không vượt epsilon ban đầu.
        eps = max(min(.02, epsilon), epsilon * (.996 ** ep)) if decay else epsilon
        epsilon_history.append(eps)
        state = world.start
        total = 0.0
        success = False

        # Vòng trong: các bước di chuyển của episode hiện tại.
        for n_steps in range(1, max_steps + 1):
            # Bước 2: epsilon-greedy.
            if rng.random() < eps:
                action = rng.randrange(4)  # Exploration: thử hành động ngẫu nhiên.
            else:
                # Exploitation: chọn Q lớn nhất; nếu hòa thì chọn ngẫu nhiên.
                best = np.flatnonzero(q[state] >= np.max(q[state]) - 1e-12)
                action = int(best[rng.randrange(len(best))])

            # Bước 3: môi trường trả về một trải nghiệm (s', r, done).
            # Agent không cần đọc bảng P hay biết trước reward của các ô.
            next_state, reward, terminated = world.step(state, action, rng)

            # Bước 4: công thức Q-Learning.
            # Target = r + gamma * max_a' Q(s',a'); nếu terminal thì Target = r.
            target = reward if terminated else reward + gamma * float(np.max(q[next_state]))
            # TD error = Target - Q cũ. Alpha quyết định tốc độ cập nhật.
            error = target - q[state][action]
            q[state][action] += alpha * error  # Q mới = Q cũ + alpha * error.

            total += reward  # Return chưa chiết khấu của episode.
            state = next_state
            if terminated:
                success = state == world.treasure
                break  # Vào kho báu hoặc bẫy: không học bước tiếp theo.
            # Đạt max_steps thì vòng lặp tự dừng (truncation, không phải terminal MDP).

        # Bước 5: lưu dữ liệu thực tế để vẽ biểu đồ học theo episode.
        episode_returns.append(total)
        episode_steps.append(n_steps)
        episode_success.append(int(success))

        # So sánh policy mỗi 50 episode (và episode cuối) để đo độ ổn định.
        if (ep + 1) % stability_interval == 0 or ep + 1 == episodes:
            current_policy = policy_from_q(world, q)
            if previous_policy is not None:
                stability.append((ep + 1, policy_agreement(current_policy, previous_policy)))
            previous_policy = current_policy

    # Bước 6: lấy policy tham lam theo Q-table sau khi huấn luyện xong.
    return QLearningResult(q, policy_from_q(world, q), episode_returns,
                           episode_steps, episode_success, stability, epsilon_history)


# ================= 3. BASELINE (PHƯƠNG PHÁP ĐỐI CHỨNG) =================


def manhattan_greedy_policy(world: GridWorld) -> Policy:
    """Chọn ô kề hợp lệ có khoảng cách Manhattan đến kho báu nhỏ nhất."""
    policy: Policy = {}
    for s in world.states:
        if world.is_terminal(s):
            continue
        valid = [(a, world.destination(s, a)) for a in range(4)
                 if world.destination(s, a) != s]
        # Ưu tiên không bước trực tiếp vào bẫy; không xét nguy cơ trượt.
        safe = [(a, nxt) for a, nxt in valid if nxt not in world.traps]
        choices = safe or valid or [(0, s)]
        # Manhattan = |row - goal_row| + |col - goal_col|.
        # Nếu bằng nhau, ưu tiên action ID nhỏ hơn như bản gốc.
        policy[s] = min(choices,
                        key=lambda pair: (abs(pair[1][0] - world.treasure[0])
                                          + abs(pair[1][1] - world.treasure[1]), pair[0]))[0]
    return policy


def random_policy(world: GridWorld, seed: int = 0) -> Policy:
    """Random cố định: gán mỗi ô một action ngẫu nhiên, không học."""
    rng = Random(seed)
    return {s: rng.randrange(4) for s in world.states if not world.is_terminal(s)}
