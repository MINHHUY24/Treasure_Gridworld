"""ĐIỂM BẮT ĐẦU: giao diện Streamlit. Chạy: python -m streamlit run app.py.

app.py chỉ nhận tham số, gọi world.py / agents.py / evaluate.py rồi hiển thị.
Không chứa công thức cập nhật AI. Các file vẽ: game_ui.py và visualization.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from treasure_gridworld.world import ACTION_NAMES, ACTION_ARROWS, generate_world
from treasure_gridworld.agents import (
    action_values,
    value_iteration,
    q_learning,
    manhattan_greedy_policy,
    random_policy,
)
from treasure_gridworld.evaluate import evaluate, movement_details, rollout
from treasure_gridworld.game_ui import draw_board
from treasure_gridworld.visualization import draw_values, draw_residuals
from treasure_gridworld.ui_style import (
    load_style,
    hero,
    section,
    board_legend,
    decision_card,
)

RESULTS = Path(__file__).resolve().parent / "results"
METHODS = ("Value Iteration", "Q-Learning", "Greedy baseline", "Random baseline")
METHOD_LABELS = {
    "Value Iteration": "Value Iteration — Thuật toán lặp giá trị",
    "Q-Learning": "Q-Learning — Thuật toán học Q",
    "Greedy baseline": "Greedy Baseline — Phương pháp tham lam cơ sở",
    "Random baseline": "Random Baseline — Phương pháp ngẫu nhiên cơ sở",
}
# Cấu hình demo của giao diện. Không trộn với cấu hình batch trong results/.
DEFAULT = dict(
    size=6,
    seed=42,
    wall_density=0.12,
    trap_count=3,
    success_probability=0.8,
    treasure_reward=10.0,
    trap_reward=-50.0,
    step_reward=-1.0,
    alpha=0.2,
    gamma=0.9,
    epsilon=0.25,
    episodes=1500,
    max_steps=120,
    decay=True,
)
WORLD_KEYS = (
    "size",
    "seed",
    "wall_density",
    "trap_count",
    "success_probability",
    "treasure_reward",
    "trap_reward",
    "step_reward",
)


def make_world(config):
    # Chỉ đưa tham số môi trường vào generate_world(); gamma là của thuật toán.
    return generate_world(**{key: config[key] for key in WORLD_KEYS})


def train(world, config):
    """Nút Train AI gọi hàm này; thuật toán thật nằm trong agents.py."""
    vi = value_iteration(world, gamma=config["gamma"])
    ql = q_learning(
        world,
        alpha=config["alpha"],
        gamma=config["gamma"],
        epsilon=config["epsilon"],
        episodes=config["episodes"],
        max_steps=config["max_steps"],
        seed=config["seed"] + 1000,
        decay=config["decay"],
    )
    policies = {
        METHODS[0]: vi.policy,
        METHODS[1]: ql.policy,
        METHODS[2]: manhattan_greedy_policy(world),
        METHODS[3]: random_policy(world, seed=config["seed"] + 700),
    }
    return {"vi": vi, "ql": ql, "policies": policies}


def show_plot(fig):
    st.pyplot(fig)
    plt.close(fig)  # Không giữ hàng loạt figure trong RAM khi rerun.


def reset_outputs():
    # Không hiển thị kết quả cũ khi bản đồ/tham số đã đổi.
    for key in ("trained", "play", "play_step", "comparison"):
        st.session_state.pop(key, None)


def change_step(offset):
    # Callback chạy trước khi giao diện được vẽ lại.
    current = st.session_state.play_step
    length = len(st.session_state.play["result"].steps)
    st.session_state.play_step = max(0, min(length, current + offset))


def comparison_table(world, config, trained, count):
    # Cùng một danh sách evaluation seed cho cả bốn phương pháp.
    seeds = [100000 + config["seed"] * 1000 + i for i in range(count)]
    rows = []
    for method, policy in trained["policies"].items():
        metrics = evaluate(world, policy, seeds, config["gamma"], config["max_steps"])
        stability = None  # Baseline không học, không có độ ổn định qua huấn luyện.
        if method == METHODS[0]:
            stability = trained["vi"].policy_stability[-1][1]
        elif method == METHODS[1] and trained["ql"].policy_stability:
            stability = trained["ql"].policy_stability[-1][1]
        rows.append(
            {
                "Thuật toán": method,
                "Return TB": metrics["mean_return"],
                "Discounted return TB": metrics["mean_discounted_return"],
                "Đến đích (%)": metrics["success_rate"] * 100,
                "Rơi bẫy (%)": metrics["trap_rate"] * 100,
                "Hết bước (%)": metrics["timeout_rate"] * 100,
                "Số bước TB": metrics["mean_steps"],
                "Ổn định policy (%)": None if stability is None else 100 * stability,
            }
        )
    return pd.DataFrame(rows)


st.set_page_config(page_title="Treasure Gridworld", page_icon="🧭", layout="wide")
load_style()
# Session state giữ dữ liệu giữa các lần bấm nút, không cần database.
if "world" not in st.session_state:
    st.session_state.world = make_world(DEFAULT)
    st.session_state.config = DEFAULT.copy()

with st.sidebar:
    st.markdown("### ⚙ Cấu hình")
    st.caption("Chỉnh thông số rồi áp dụng bằng một trong hai nút bên dưới.")
    # Form có hai hành động nên Enter không có một nút gửi rõ ràng. Tắt gửi bằng
    # Enter cũng loại bỏ dòng hướng dẫn mặc định che number_input ở sidebar hẹp.
    with st.form("configuration", enter_to_submit=False):
        # Nút ở đầu form để luôn dễ tìm. Khi bấm, toàn bộ tham số trong form được gửi.
        b1, b2 = st.columns(2)
        create = b1.form_submit_button("Tạo bản đồ", use_container_width=True)
        train_clicked = b2.form_submit_button(
            "Train AI", type="primary", use_container_width=True
        )
        st.markdown("**01 · Môi trường**")
        size = st.slider("Kích thước N × N", 6, 12, DEFAULT["size"])
        seed = st.number_input("Map seed", 0, 999999, DEFAULT["seed"])
        wall_density = st.slider(
            "Mật độ tường", 0.03, 0.30, DEFAULT["wall_density"], 0.01
        )
        trap_count = st.slider("Số bẫy", 1, 10, DEFAULT["trap_count"])
        p = st.slider(
            "Xác suất đi đúng hướng (p)", 0.5, 1.0, DEFAULT["success_probability"], 0.05
        )
        # Thu gọn nhóm tham số dài, không loại bỏ chức năng bắt buộc.
        with st.expander("02 · Phần thưởng (Reward)", expanded=False):
            treasure_reward = st.number_input(
                "Thưởng kho báu", 0.1, 100.0, DEFAULT["treasure_reward"]
            )
            trap_reward = st.number_input(
                "Phạt bẫy", -100.0, -0.1, DEFAULT["trap_reward"]
            )
            step_reward = st.number_input(
                "Phạt mỗi bước thường",
                -2.0,
                0.0,
                DEFAULT["step_reward"],
                0.01,
                format="%.2f",
            )
        with st.expander("03 · Tham số học tăng cường", expanded=False):
            alpha = st.slider(
                "Alpha (α) — tốc độ học", 0.01, 1.0, DEFAULT["alpha"], 0.01
            )
            gamma = st.slider(
                "Gamma (γ) — chiết khấu", 0.0, 0.99, DEFAULT["gamma"], 0.01
            )
            epsilon = st.slider(
                "Epsilon (ε) — khám phá", 0.0, 1.0, DEFAULT["epsilon"], 0.01
            )
            episodes = st.number_input(
                "Số episode Q-Learning", 500, 20000, DEFAULT["episodes"], 100
            )
            max_steps = st.number_input(
                "Giới hạn bước / episode", 20, 500, DEFAULT["max_steps"], 10
            )
            decay = st.checkbox("Giảm epsilon theo episode", DEFAULT["decay"])
    if create or train_clicked:
        config = dict(
            size=size,
            seed=seed,
            wall_density=wall_density,
            trap_count=trap_count,
            success_probability=p,
            treasure_reward=treasure_reward,
            trap_reward=trap_reward,
            step_reward=step_reward,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            episodes=episodes,
            max_steps=max_steps,
            decay=decay,
        )
        try:
            world = make_world(config)
            with st.spinner("Đang tính policy và huấn luyện Q-table..."):
                trained = train(world, config) if train_clicked else None
            # Chỉ áp dụng cấu hình sau khi tạo/huấn luyện thành công.
            reset_outputs()
            st.session_state.world, st.session_state.config = world, config
            if trained is not None:
                st.session_state.trained = trained
                st.success("Đã huấn luyện xong hai thuật toán.")
        except (ValueError, RuntimeError) as exc:
            st.error(f"Không áp dụng cấu hình: {exc}")

world, config = st.session_state.world, st.session_state.config
trained = st.session_state.get("trained")
hero(world, config, trained)

# Chỉ bốn tab phục vụ trực tiếp các yêu cầu bắt buộc.
game_tab, mdp_tab, training_tab, experiment_tab = st.tabs(
    ["1. Trò chơi", "2. MDP & Value/Policy", "3. Huấn luyện", "4. Thực nghiệm"]
)

with game_tab:
    left, right = st.columns([1.18, 1], gap="medium")
    # Xử lý các điều khiển trước, rồi vẽ bản đồ với vị trí mới nhất.
    with right:
        with st.container(border=True):
            section("02", "Điều khiển mô phỏng")
            st.caption("Chạy một lượt theo policy đã học, không huấn luyện lại.")
            if trained is None:
                st.info("Bấm Train AI ở thanh bên để bắt đầu.")
            else:
                with st.form("simulation", border=False):
                    method = st.selectbox(
                        "Thuật toán",
                        METHODS,
                        format_func=METHOD_LABELS.get,
                        filter_mode=None,
                    )
                    sim_seed = st.number_input(
                        "Simulation seed",
                        min_value=0,
                        max_value=9999999,
                        value=config["seed"] + 2000,
                        key=f"sim_seed_{config['seed']}",
                    )
                    if st.form_submit_button(
                        "Tạo lượt mô phỏng", type="primary", use_container_width=True
                    ):
                        result = rollout(
                            world,
                            trained["policies"][method],
                            sim_seed,
                            config["gamma"],
                            config["max_steps"],
                        )
                        st.session_state.play = dict(
                            result=result, method=method, seed=sim_seed
                        )
                        st.session_state.play_step = 0
        play = st.session_state.get("play")
        if play:
            episode = play["result"]
            n = len(episode.steps)
            with st.container(border=True):
                section("03", "Tiến trình lượt chơi")
                st.caption(f"{METHOD_LABELS[play['method']]} · Seed {play['seed']}")
                # Các nút và slider cùng điều khiển play_step; không sửa policy.
                c1, c2, c3 = st.columns(3)
                c1.button(
                    "← Trước",
                    on_click=change_step,
                    args=(-1,),
                    disabled=st.session_state.play_step == 0,
                    use_container_width=True,
                )
                c2.button(
                    "Tiếp →",
                    on_click=change_step,
                    args=(1,),
                    disabled=st.session_state.play_step == n,
                    type="primary",
                    use_container_width=True,
                )
                c3.button(
                    "Đến cuối",
                    on_click=change_step,
                    args=(n,),
                    disabled=st.session_state.play_step == n,
                    use_container_width=True,
                )
                index = st.slider("Bước đang xem", 0, n, key="play_step") if n else 0
                current = episode.steps[index - 1].after if index else world.start
                total = episode.steps[index - 1].total_reward if index else 0.0
                st.progress(index / max(n, 1))
                m1, m2 = st.columns(2)
                m1.metric("Bước", f"{index}/{n}")
                m2.metric("Reward tích lũy", f"{total:+.2f}")
                st.caption(f"Vị trí hiện tại: {current}")
                if index:
                    record = episode.steps[index - 1]
                    actual, kind, probability = movement_details(world, record)
                    intended_label = (
                        f"{ACTION_ARROWS[record.action]} {ACTION_NAMES[record.action]}"
                    )
                    actual_label = (
                        f"{ACTION_ARROWS[actual]} {ACTION_NAMES[actual]}"
                        if actual is not None
                        else "Đứng yên"
                    )
                    decision_card(
                        intended_label, actual_label, kind, probability, record.reward
                    )
                if index == n:
                    if episode.success:
                        st.success("Đã tìm được kho báu!")
                    elif episode.hit_trap:
                        st.error("Rơi vào bẫy.")
                    else:
                        st.warning("Hết giới hạn bước.")
                    st.caption(f"Discounted return: {episode.discounted_return:.4f}")
        else:
            index, current = 0, world.start
            with st.container(border=True):
                section("03", "Tiến trình lượt chơi")
                m1, m2 = st.columns(2)
                m1.metric("Bước", "0")
                m2.metric("Reward tích lũy", "0.00")
                st.caption("Chưa tạo lượt mô phỏng. Nhân vật đang ở Start.")
    with left:
        with st.container(border=True):
            section("01", "Bản đồ kho báu")
            st.caption(
                f"{world.size} × {world.size} ô · {len(world.walls)} tường · {len(world.traps)} bẫy · Start {world.start} → Goal {world.treasure}"
            )
            path = [world.start] + (
                [s.after for s in play["result"].steps[:index]] if play else []
            )
            show_plot(draw_board(world, current, path))
            board_legend(world)

with mdp_tab:
    section("01", "MDP = (S, A, P, R, γ)")
    st.write(
        f"**S:** {len(world.states)} trạng thái hợp lệ; **A:** Up, Right, Down, Left; "
        f"**P:** {world.success_probability:.0%} đúng hướng, "
        f'{(1-world.success_probability)/2:.0%} cho mỗi hướng vuông góc; **γ:** {config["gamma"]:.2f}.'
    )
    st.write(
        "**R:** nhận thưởng khi vào ô đến; va tường/ra ngoài thì đứng yên; kho báu và bẫy kết thúc lượt."
    )
    states = [s for s in world.states if not world.is_terminal(s)]
    state_col, action_col = st.columns(2)
    selected_state = state_col.selectbox(
        "Trạng thái s", states, index=states.index(world.start), filter_mode=None
    )
    action = action_col.selectbox(
        "Hành động dự định a",
        range(4),
        format_func=lambda a: ACTION_NAMES[a],
        filter_mode=None,
    )
    # Bảng mô hình xác suất thật, không lấy mẫu một kết quả.
    outcomes = world.transitions(selected_state, action)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "s": str(selected_state),
                    "a": ACTION_NAMES[action],
                    "s'": str(o.next_state),
                    "P": o.probability,
                    "R": o.reward,
                    "Terminal": o.terminated,
                }
                for o in outcomes
            ]
        ),
        hide_index=True,
    )
    st.caption(
        f"Tổng xác suất = {sum(o.probability for o in outcomes):.2f}. Các hướng cùng ô đến được gộp xác suất."
    )
    if trained:
        method = st.radio(
            "Heatmap / Policy",
            METHODS[:2],
            horizontal=True,
            format_func=METHOD_LABELS.get,
        )
        vi, ql = trained["vi"], trained["ql"]
        if method == METHODS[0]:
            values, policy = vi.values, vi.policy
            scores = action_values(world, selected_state, values, config["gamma"])
        else:
            # Đối với Q-Learning: V(s) = max_a Q(s,a).
            values = {s: float(np.max(ql.q_values[s])) for s in world.states}
            policy, scores = ql.policy, ql.q_values[selected_state]
        left, right = st.columns([1.15, 1])
        with left:
            show_plot(draw_values(world, values, policy, selected_state))
        with right:
            st.metric(f"Value V{selected_state}", f"{values[selected_state]:.4f}")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Action": ACTION_NAMES,
                        "Q(s,a)": scores,
                        "Được chọn": [a == policy[selected_state] for a in range(4)],
                    }
                ),
                hide_index=True,
            )
            st.success(
                f"Policy: {ACTION_ARROWS[policy[selected_state]]} {ACTION_NAMES[policy[selected_state]]} (argmax)"
            )
            st.caption(
                "Terminal có V=0 vì reward nhận khi vào ô kết thúc. Heatmap không phải bản đồ reward tức thời."
            )
    else:
        st.info("Train AI để xem heatmap và policy thực tế.")

with training_tab:
    if not trained:
        st.info("Train AI để xem kết quả huấn luyện.")
    else:
        vi, ql = trained["vi"], trained["ql"]
        section("01", METHOD_LABELS[METHODS[0]])
        v1, v2, v3 = st.columns(3)
        v1.metric("Vòng lặp", len(vi.residuals))
        v2.metric("Residual cuối", f"{vi.residuals[-1]:.2e}")
        v3.metric("Trạng thái", "Hội tụ" if vi.converged else "Giới hạn")
        vleft, vright = st.columns(2)
        with vleft:
            st.caption("Sai lệch Bellman qua vòng lặp (log scale)")
            show_plot(draw_residuals(vi.residuals))
        with vright:
            st.caption("Độ ổn định policy VI qua từng vòng lặp (0–1)")
            st.line_chart(
                pd.DataFrame(
                    vi.policy_stability, columns=["Iteration", "Policy stability"]
                ).set_index("Iteration")
            )
        st.divider()
        section("02", METHOD_LABELS[METHODS[1]])
        # Moving average của 50 episode gần nhất; giữ dữ liệu từng episode.
        history = pd.DataFrame(
            {
                "Return": ql.episode_returns,
                "Steps": ql.episode_steps,
                "Success": ql.episode_success,
                "Epsilon": ql.epsilon_history,
            },
            index=pd.Index(range(1, len(ql.episode_returns) + 1), name="Episode"),
        )
        q1, q2, q3 = st.columns(3)
        q1.metric("Episode đã học", len(history))
        q2.metric("Return TB 50 lượt cuối", f"{history['Return'].tail(50).mean():.2f}")
        q3.metric("Đến đích 50 lượt cuối", f"{history['Success'].tail(50).mean():.0%}")
        qleft, qright = st.columns(2)
        with qleft:
            st.caption("Return trung bình trượt 50 episode")
            st.line_chart(
                history["Return"]
                .rolling(50, min_periods=1)
                .mean()
                .rename("Mean return (50 episodes)")
            )
            st.caption("Epsilon qua từng episode")
            st.line_chart(history["Epsilon"])
        with qright:
            st.caption("Tỷ lệ đến đích trung bình trượt 50 episode (0–1)")
            st.line_chart(
                history["Success"]
                .rolling(50, min_periods=1)
                .mean()
                .rename("Success rate (50 episodes)")
            )
            if ql.policy_stability:
                st.caption("Độ ổn định policy Q-Learning qua các checkpoint (0–1)")
                st.line_chart(
                    pd.DataFrame(
                        ql.policy_stability, columns=["Episode", "Policy stability"]
                    ).set_index("Episode")
                )
        ep = st.number_input(
            "Xem một episode huấn luyện", 1, len(history), len(history)
        )
        st.dataframe(history.loc[[ep]], hide_index=False)
        st.download_button(
            "Tải dữ liệu từng episode (CSV)",
            history.to_csv().encode("utf-8-sig"),
            "training_episodes.csv",
            "text/csv",
        )
        st.caption(
            "Policy stability: VI so sánh hai vòng kế tiếp; QL so sánh checkpoint cách 50 episode (hoặc cuối). "
            "Ổn định không đồng nghĩa tối ưu; 500 episode không bảo đảm hội tụ."
        )

with experiment_tab:
    section("01", "So sánh trên bản đồ hiện tại")
    if trained:
        count = st.number_input("Số lượt đánh giá mỗi thuật toán", 10, 300, 60, 10)
        if st.button("Đánh giá 4 thuật toán", type="primary"):
            st.session_state.comparison = comparison_table(
                world, config, trained, count
            )
            st.session_state.comparison_count = count
        if "comparison" in st.session_state:
            table = st.session_state.comparison
            display = table.replace({"Thuật toán": METHOD_LABELS})
            st.caption(
                f"Kết quả đã chạy: {st.session_state.comparison_count} lượt/phương pháp; chung danh sách seed."
            )
            st.dataframe(display.round(3), hide_index=True)
            st.bar_chart(display.set_index("Thuật toán")["Đến đích (%)"])
            st.download_button(
                "Tải kết quả hiện tại (CSV)",
                table.to_csv(index=False).encode("utf-8-sig"),
                "comparison.csv",
                "text/csv",
            )
    else:
        st.info("Train AI trước khi đánh giá bản đồ hiện tại.")
    st.divider()
    section("02", "Kết quả khảo sát 3 gamma × 3 map seed")
    st.caption(
        "Dữ liệu batch riêng trong results/, không phải kết quả từ cấu hình đang mở. "
        "Xem README và experiment_manifest.json để biết tham số."
    )
    if (RESULTS / "summary.csv").exists():
        summary = pd.read_csv(RESULTS / "summary.csv").replace({"method": METHOD_LABELS})
        display = summary[
            [
                "gamma",
                "method",
                "mean_return",
                "mean_discounted_return",
                "success_rate",
                "mean_steps",
                "final_policy_stability",
            ]
        ].copy()
        display["success_rate"] *= 100
        display["final_policy_stability"] *= 100
        display.columns = [
            "Gamma",
            "Thuật toán",
            "Return TB",
            "Discounted return TB",
            "Đến đích (%)",
            "Số bước TB",
            "Ổn định policy (%)",
        ]
        st.dataframe(display.round(3), hide_index=True)
        st.line_chart(
            summary.pivot(index="gamma", columns="method", values="success_rate") * 100
        )
        st.download_button(
            "Tải bảng thực nghiệm (CSV)",
            (RESULTS / "summary.csv").read_bytes(),
            "summary.csv",
            "text/csv",
        )
    else:
        st.info("Chạy python run_experiments.py để tạo bảng thực nghiệm.")
