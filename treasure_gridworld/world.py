"""MÔI TRƯỜNG MDP: S, A, P, R. Gamma nằm trong agents.py.

File này định nghĩa luật chơi, không quyết định Agent nên đi hướng nào.
Tọa độ (row, column) bắt đầu từ 0; thưởng nhận khi đi vào ô tiếp theo.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from random import Random

# S (State): một trạng thái là tọa độ hàng, cột.
State = tuple[int, int]

# A (Action): ID 0, 1, 2, 3 theo thứ tự lên, phải, xuống, trái.
# Mỗi cặp (dr, dc) là lượng thay đổi hàng và cột khi di chuyển.
ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
ACTION_NAMES = ('Up', 'Right', 'Down', 'Left')
ACTION_ARROWS = ('↑', '→', '↓', '←')


@dataclass(frozen=True)
class Outcome:
    """Một kết quả có thể xảy ra khi thực hiện hành động a ở trạng thái s."""
    probability: float  # P(s'|s,a): xác suất xảy ra kết quả này.
    next_state: State    # s': ô tiếp theo.
    reward: float        # r: phần thưởng ngay sau bước đi.
    terminated: bool     # True nếu lượt chơi kết thúc.


@dataclass(frozen=True)
class GridWorld:
    """Bản đồ bất biến trong một lần huấn luyện hoặc đánh giá."""
    size: int
    start: State
    treasure: State
    walls: frozenset[State]
    traps: frozenset[State]
    success_probability: float = 0.8
    step_reward: float = -0.04
    treasure_reward: float = 10.0
    trap_reward: float = -10.0

    def __post_init__(self):
        # Kiểm tra dữ liệu đầu vào để không sinh ra bản đồ sai yêu cầu.
        if not 6 <= self.size <= 12:
            raise ValueError('Kích thước lưới phải từ 6 đến 12.')
        if not 0.0 <= self.success_probability <= 1.0:
            raise ValueError('Xác suất đi đúng phải nằm trong [0, 1].')
        key_positions = {self.start, self.treasure}
        if self.start == self.treasure or key_positions & (self.walls | self.traps):
            raise ValueError('Start và kho báu phải khác nhau, không nằm trên tường/bẫy.')
        if self.walls & self.traps:
            raise ValueError('Tường và bẫy không được trùng nhau.')
        for state in key_positions | self.walls | self.traps:
            if not (0 <= state[0] < self.size and 0 <= state[1] < self.size):
                raise ValueError(f'Ô {state} nằm ngoài bản đồ.')

    @property
    def states(self) -> tuple[State, ...]:
        # S: tất cả các ô hợp lệ, gồm cả ô kết thúc, nhưng không gồm tường.
        return tuple((r, c) for r in range(self.size) for c in range(self.size)
                     if (r, c) not in self.walls)

    @property
    def terminal_states(self) -> frozenset[State]:
        # Kho báu hoặc bẫy: vào một trong các ô này thì kết thúc episode.
        return self.traps | frozenset([self.treasure])

    def is_terminal(self, state: State) -> bool:
        return state in self.terminal_states

    def is_valid(self, state: State) -> bool:
        # Ô hợp lệ phải ở trong lưới và không phải tường.
        r, c = state
        return 0 <= r < self.size and 0 <= c < self.size and state not in self.walls

    def destination(self, state: State, action: int) -> State:
        """Tính ô đến nếu đi theo một hướng cụ thể (chưa xét nhiễu)."""
        dr, dc = ACTIONS[action]
        future = (state[0] + dr, state[1] + dc)
        # Đụng tường hoặc ra ngoài lưới: đứng yên tại ô hiện tại.
        return future if self.is_valid(future) else state

    def reward_at(self, state: State) -> float:
        """R(s,a,s'): thưởng phụ thuộc ô đến s', không phải ô xuất phát."""
        if state == self.treasure:
            return self.treasure_reward
        if state in self.traps:
            return self.trap_reward
        return self.step_reward

    def transitions(self, state: State, action: int) -> tuple[Outcome, ...]:
        """P(s'|s,a): liệt kê tất cả kết quả. Value Iteration dùng hàm này."""
        if action not in range(4) or not self.is_valid(state):
            raise ValueError('State hoặc Action không hợp lệ.')
        if self.is_terminal(state):
            # Đã kết thúc: ở nguyên ô, không nhận thêm phần thưởng.
            return (Outcome(1.0, state, 0.0, True),)

        p = self.success_probability
        # VD chọn Right (1): Right=p, Up=(1-p)/2, Down=(1-p)/2.
        # % 4 giúp chỉ số quay vòng từ 3 về 0 và từ -1 về 3.
        directions = ((action, p), ((action - 1) % 4, (1 - p) / 2),
                      ((action + 1) % 4, (1 - p) / 2))
        probs: dict[State, float] = {}
        for direction, chance in directions:
            next_state = self.destination(state, direction)
            # Nhiều hướng có thể cùng đụng tường và đứng yên -> cộng xác suất.
            probs[next_state] = probs.get(next_state, 0.0) + chance

        # Mỗi kết quả gồm (xác suất, ô đến, thưởng, đã kết thúc chưa).
        return tuple(Outcome(prob, nxt, self.reward_at(nxt), self.is_terminal(nxt))
                     for nxt, prob in probs.items() if prob > 0)

    def step(self, state: State, action: int, rng: Random) -> tuple[State, float, bool]:
        """Lấy mẫu MỘT kết quả thực tế; Q-Learning chỉ gọi giao diện này."""
        outcomes = self.transitions(state, action)
        u = rng.random()  # Số ngẫu nhiên trong [0,1); seed giúp tái lập.
        cumulative = 0.0
        for outcome in outcomes:
            # Ví dụ các khoảng [0,.8), [.8,.9), [.9,1).
            cumulative += outcome.probability
            if u < cumulative + 1e-12:
                return outcome.next_state, outcome.reward, outcome.terminated
        # Dự phòng sai số số thực ở ranh giới cuối.
        last = outcomes[-1]
        return last.next_state, last.reward, last.terminated


def _reachable_path(size: int, start: State, goal: State,
                    walls: frozenset[State]) -> tuple[State, ...]:
    """BFS chỉ dùng kiểm tra bản đồ có đường đi, KHÔNG điều khiển Agent."""
    todo = deque([start])  # FIFO: vào trước, ra trước.
    parents: dict[State, State | None] = {start: None}
    while todo:
        current = todo.popleft()
        if current == goal:
            # Tìm thấy đích: truy ngược node cha để lấy một đường đi.
            path: list[State] = []
            while current is not None:
                path.append(current)
                current = parents[current]
            return tuple(reversed(path))
        for dr, dc in ACTIONS:
            n = (current[0] + dr, current[1] + dc)
            if (0 <= n[0] < size and 0 <= n[1] < size
                    and n not in walls and n not in parents):
                parents[n] = current
                todo.append(n)
    return ()  # Không tìm được đường nối Start và kho báu.


def generate_world(size: int = 6, seed: int = 42, wall_density: float = 0.12,
                   trap_count: int = 3, success_probability: float = 0.8,
                   step_reward: float = -0.04, treasure_reward: float = 10.0,
                   trap_reward: float = -10.0) -> GridWorld:
    """Tạo bản đồ ngẫu nhiên tái lập được và bảo đảm có ít nhất một đường an toàn."""
    if not 6 <= size <= 12:
        raise ValueError('Kích thước lưới phải từ 6 đến 12.')
    if not 0 <= wall_density <= .35 or not 0 <= trap_count <= size * size - 2:
        raise ValueError('Mật độ tường hoặc số bẫy không hợp lệ.')
    random = Random(seed)  # Cùng thông số và seed -> cùng bản đồ.
    start, goal = (size - 2, 1), (1, size - 2)
    candidates = [(r, c) for r in range(size) for c in range(size)
                  if (r, c) not in {start, goal}]
    n_walls = round(len(candidates) * wall_density)
    for _ in range(200):
        walls = frozenset(random.sample(candidates, n_walls))
        route = _reachable_path(size, start, goal, walls)
        if route:
            # Không đặt bẫy trên đường an toàn đã kiểm tra.
            safe_trap_candidates = [s for s in candidates if s not in walls and s not in route]
            if len(safe_trap_candidates) >= trap_count:
                traps = frozenset(random.sample(safe_trap_candidates, trap_count))
                return GridWorld(size=size, start=start, treasure=goal, walls=walls,
                                 traps=traps, success_probability=success_probability,
                                 step_reward=step_reward, treasure_reward=treasure_reward,
                                 trap_reward=trap_reward)
    raise RuntimeError('Không tạo được bản đồ có đường đi. Hãy giảm số tường/bẫy.')
