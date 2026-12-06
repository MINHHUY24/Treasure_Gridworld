"""Các thành phần trang trí HTML/CSS. Không có thuật toán AI.

app.py truyền dữ liệu đã tính vào các hàm này. Màu sắc nằm trong static/style.css
và .streamlit/config.toml, nên có thể thay giao diện mà không sửa agents.py.
"""
from pathlib import Path
from html import escape

import streamlit as st

STYLE = Path(__file__).resolve().parents[1] / 'static' / 'style.css'


def load_style():
    # Đọc CSS nội bộ, không phụ thuộc Internet hoặc thư viện giao diện bổ sung.
    st.markdown('<style>' + STYLE.read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)


def hero(world, config, trained):
    status = 'AI đã huấn luyện' if trained else 'Chưa huấn luyện'
    state_class = 'ready' if trained else ''
    st.markdown(f'''<div class="tg-hero">
        <div><div class="tg-kicker">AI LAB &nbsp; / &nbsp; PROJECT 08</div>
        <div class="tg-hero-title">Treasure Gridworld</div>
        <div class="tg-hero-sub">Khám phá kho báu · MDP · Value Iteration · Q-Learning</div></div>
        <div class="tg-status {state_class}">{status}</div>
    </div>''', unsafe_allow_html=True)
    # Đây là cấu hình đã áp dụng, không phải giá trị người dùng đang sửa dở.
    st.markdown(f'''<div class="tg-config">
        <span>Bản đồ <b>{world.size} × {world.size}</b></span>
        <span>Seed <b>{config['seed']}</b></span>
        <span>Đi đúng <b>{world.success_probability:.0%}</b></span>
        <span>Gamma <b>{config['gamma']:.2f}</b></span>
        <span>Huấn luyện <b>{config['episodes']:,} episode</b></span>
        <span>Tối đa <b>{config['max_steps']} bước/lượt</b></span>
    </div>''', unsafe_allow_html=True)


def section(number, title):
    st.markdown(f'<div class="tg-section"><span class="tg-section-index">{escape(str(number))}</span>'
                f'<span class="tg-section-title">{escape(title)}</span></div>', unsafe_allow_html=True)


def board_legend(world):
    # Chú giải khớp với bảng màu của game_ui.py; reward lấy từ môi trường thật.
    st.markdown('''<div class="tg-legend">
        <span class="tg-legend-item"><i class="tg-swatch" style="background:#315c86"></i>S · Xuất phát</span>
        <span class="tg-legend-item"><i class="tg-swatch" style="background:#344358"></i>Tường</span>
        <span class="tg-legend-item"><i class="tg-swatch" style="background:#66343b"></i>Bẫy</span>
        <span class="tg-legend-item"><i class="tg-swatch" style="background:#6a502b"></i>Kho báu</span>
        <span class="tg-legend-item"><i class="tg-swatch path" style="background:#5eead4"></i>Đường đã đi</span>
    </div>''', unsafe_allow_html=True)
    st.markdown(f'''<div class="tg-reward-grid">
        <div class="tg-reward"><small>Kho báu</small><strong style="color:#f3c96c">{world.treasure_reward:+g}</strong></div>
        <div class="tg-reward"><small>Bẫy</small><strong style="color:#fca5a5">{world.trap_reward:+g}</strong></div>
        <div class="tg-reward"><small>Bước thường</small><strong style="color:#c9d6e7">{world.step_reward:+g}</strong></div>
    </div>''', unsafe_allow_html=True)


def decision_card(intended, actual, kind, probability, reward):
    # Nhãn chỉ để hiển thị. Probability đã được evaluate.py tính.
    labels = {'intended': 'Đi đúng hướng', 'slip': 'Bị trượt', 'stationary': 'Đứng yên'}
    st.markdown(f'''<div class="tg-decision">
        <div><small>Hành động dự định</small><strong>{escape(intended)}</strong></div>
        <div class="tg-decision-arrow">→</div>
        <div><small>Di chuyển thực tế</small><strong>{escape(actual)}</strong></div>
    </div><div class="tg-decision-meta">
        <span class="tg-move-kind {kind}">{labels[kind]}</span>
        <span>P(ô đến) = {probability:.0%}</span><span>Reward {reward:+.2f}</span>
    </div>''', unsafe_allow_html=True)
