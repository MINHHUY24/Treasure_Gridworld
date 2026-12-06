"""HÌNH ẢNH TRÒ CHƠI: bản đồ, ảnh nhân vật, kho báu, bẫy và đường đi.

Đây chỉ là phần vẽ. Không tìm đường, không sinh bản đồ, không cập nhật AI.
Các ảnh PNG trong static/grid-assets/ vẫn là ảnh của bản cũ.
"""
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

ASSET_DIR = Path(__file__).resolve().parents[1] / 'static' / 'grid-assets'
# Bảng màu riêng của game. Chỉ đổi các màu này nếu muốn đổi phong cách.
BG, FLOOR, FLOOR_ALT = '#122136', '#1e3043', '#223448'
WALL, TRAP, GOAL, START = '#344358', '#66343b', '#6a502b', '#315c86'
PATH_COLOR, GOLD, TEXT = '#5eead4', '#f3c96c', '#b7c9db'


@lru_cache(maxsize=3)
def load_sprite(filename):
    # Chỉ đọc hình một lần rồi tái sử dụng giữa các bước.
    return plt.imread(ASSET_DIR / filename)


def draw_sprite(ax, filename, row, col, size=.82, zorder=3):
    # Matplotlib: x = cột, y = hàng; hàng 0 ở trên.
    half = size / 2
    ax.imshow(load_sprite(filename),
              extent=(col-half, col+half, row+half, row-half), zorder=zorder)


def tile(ax, row, col, color, border='#34465a', zorder=1, inset=.065, linewidth=.85):
    """Vẽ một ô bo góc; cùng hệ tọa độ với trạng thái (row, col)."""
    shape = FancyBboxPatch((col-.5+inset, row-.5+inset), 1-2*inset, 1-2*inset,
                           boxstyle='round,pad=0,rounding_size=.09',
                           facecolor=color, edgecolor=border,
                           linewidth=linewidth, zorder=zorder)
    ax.add_patch(shape)


def draw_wall(ax, row, col):
    """Các nét gạch chỉ là trang trí cho ô tường, không thay đổi luật va chạm."""
    for y in (-.18, .14):
        ax.plot([col-.36, col+.36], [row+y, row+y], color='#53657a', lw=.85, zorder=2)
    for x, y0, y1 in ((0, -.36, -.18), (-.18, -.18, .14), (.18, -.18, .14), (0, .14, .36)):
        ax.plot([col+x, col+x], [row+y0, row+y1], color='#53657a', lw=.85, zorder=2)


def draw_board(world, current=None, path=None):
    """Vẽ world và đoạn đường đã đi. Tất cả tọa độ lấy từ dữ liệu thật."""
    fig, ax = plt.subplots(figsize=(6.7, 6.4), facecolor=BG)
    ax.set_facecolor(BG)
    visited = set(path) if path else set()
    # Bước 1: Vẽ nền các ô (tường, kho báu, bẫy, Start, ô thường).
    for row in range(world.size):
        for col in range(world.size):
            state = (row, col)
            color = FLOOR if (row+col) % 2 == 0 else FLOOR_ALT
            border = '#33465a'
            if state in world.walls:
                color, border = WALL, '#53657a'
            elif state in world.traps:
                color, border = TRAP, '#ae5b65'
            elif state == world.treasure:
                color, border = GOAL, GOLD
            elif state == world.start:
                color, border = START, '#7db8ef'
            elif state in visited:
                color, border = '#19434a', '#397e7b'
            tile(ax, row, col, color, border)
            if state in world.walls:
                draw_wall(ax, row, col)
            elif state not in world.terminal_states and state != world.start:
                ax.add_patch(Circle((col, row), .023, facecolor='#496076', edgecolor='none', zorder=2))

    # Bước 2: Đường đi thực tế (bao gồm lần trượt và quay lại ô trước).
    # Nét tối bên dưới giúp đường nổi bật và không che sprite.
    if path and len(path) > 1:
        xs, ys = [s[1] for s in path], [s[0] for s in path]
        ax.plot(xs, ys, color='#102b33', lw=5, alpha=.95, zorder=3,
                solid_capstyle='round', solid_joinstyle='round')
        ax.plot(xs, ys, color=PATH_COLOR, lw=2.4, marker='o', markersize=3.5,
                markeredgewidth=0, alpha=.96, zorder=4,
                solid_capstyle='round', solid_joinstyle='round')

    # Bước 3: Vẽ ảnh trên đường đi để không che mất kho báu hoặc bẫy.
    for row, col in world.traps:
        draw_sprite(ax, 'bear-trap.png', row, col, size=.68, zorder=5)
    r, c = world.treasure
    draw_sprite(ax, 'treasure-chest.png', r, c, size=.74, zorder=5)
    r, c = world.start
    ax.text(c-.34, r-.30, 'S', ha='left', va='center', color='#d6eaff',
            fontsize=8, weight='bold', zorder=5)

    # Bước 4: Viền sáng và ảnh nhân vật tại vị trí hiện tại.
    if current is not None:
        r, c = current
        terminal = world.is_terminal(current)
        border_color = GOLD if current == world.treasure else '#fca5a5' if current in world.traps else PATH_COLOR
        tile(ax, r, c, 'none', border_color, zorder=6, inset=.045, linewidth=2)
        # Khi đã kết thúc, dịch nhân vật về góc dưới để vẫn nhìn thấy sprite đích.
        draw_sprite(ax, 'explorer-start.png', r+(.22 if terminal else 0),
                    c+(.22 if terminal else 0), size=.47 if terminal else .84, zorder=7)

    ax.set(xlim=(-.55, world.size-.45), ylim=(world.size-.45, -.55),
           xticks=range(world.size), yticks=range(world.size), aspect='equal')
    ax.tick_params(length=0, labelsize=9, colors=TEXT, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel('Column', color=TEXT, labelpad=7, fontsize=9)
    ax.set_ylabel('Row', color=TEXT, labelpad=7, fontsize=9)
    # Chừa lề vừa đủ cho tọa độ, không tạo nền trắng thừa.
    fig.subplots_adjust(left=.085, right=.985, bottom=.085, top=.985)
    return fig
