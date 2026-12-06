"""TRỰC QUAN HÓA AI: heatmap V(s), mũi tên policy và biểu đồ hội tụ.
Các hàm chỉ nhận kết quả đã tính, không chạy hoặc cập nhật AI.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from .world import ACTION_ARROWS

BG, TEXT, GRID = '#122136', '#d0deee', '#34465a'
TEAL, GOLD, BLUE, RED = '#5eead4', '#f3c96c', '#81a9ee', '#f19a9f'


def style_axes(fig, ax):
    """Đồng bộ màu đồ thị với nền tối của trò chơi."""
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def draw_values(world, values, policy, selected_state=None):
    """Đỏ = Value âm, xanh = Value dương, xám xanh = 0; tường được đánh dấu W."""
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    style_axes(fig, ax)
    matrix = np.full((world.size, world.size), np.nan)  # NaN dành cho tường.
    for state in world.states:
        matrix[state] = values[state]
    # Hai màu phân kỳ và mốc 0 trung tính; cùng thang đối xứng quanh 0.
    cmap = LinearSegmentedColormap.from_list('treasure_values',
                                            ['#b83d4e', '#613044', '#27384d', '#1f716b', '#8ee3c1'])
    cmap.set_bad('#3a4658')
    vmax = max(1., float(np.nanmax(np.abs(matrix))))
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=-vmax, vmax=vmax)
    for row, col in world.walls:
        ax.text(col, row, 'W', ha='center', va='center', color='#c0ccdc', fontsize=8)
    for s in world.states:
        row, col = s
        symbol = 'GOAL' if s == world.treasure else 'TRAP' if s in world.traps else ACTION_ARROWS[policy[s]]
        red, green, blue, _ = cmap((values[s]+vmax)/(2*vmax))
        luminance = .2126*red + .7152*green + .0722*blue
        text_color = '#102034' if luminance > .61 else '#f4f7ff'
        # Reward ở terminal không được hiển thị thay cho V(s).
        if s in world.terminal_states:
            ax.add_patch(Rectangle((col-.48, row-.48), .96, .96, fill=False,
                                   edgecolor=GOLD if s == world.treasure else RED, linewidth=1.7))
        ax.text(col, row-.15, symbol, ha='center', va='center',
                fontsize=11 if world.size <= 8 else 8, fontweight='bold', color=text_color)
        ax.text(col, row+.23, f'{values[s]:.2f}', ha='center', va='center',
                fontsize=8 if world.size <= 8 else 6, color=text_color)
    if selected_state is not None:
        row, col = selected_state
        ax.add_patch(Rectangle((col-.47, row-.47), .94, .94, fill=False,
                               edgecolor='#d6f7ff', linewidth=2.4, zorder=5))
    ax.set(xticks=range(world.size), yticks=range(world.size), xlabel='Column', ylabel='Row')
    ax.set_xticks(np.arange(-.5, world.size, 1), minor=True)
    ax.set_yticks(np.arange(-.5, world.size, 1), minor=True)
    ax.grid(which='minor', color='#142338', linewidth=1.4)
    ax.tick_params(which='both', length=0)
    cbar = fig.colorbar(im, ax=ax, shrink=.8, pad=.035, label='State value V(s)')
    cbar.ax.tick_params(colors=TEXT, labelsize=8)
    cbar.ax.yaxis.label.set_color(TEXT)
    cbar.outline.set_edgecolor(GRID)
    fig.tight_layout(pad=1.2)
    return fig


def draw_residuals(residuals):
    """Sai lệch Bellman theo vòng lặp; log scale để thấy sai số nhỏ."""
    fig, ax = plt.subplots(figsize=(6.3, 3.1))
    style_axes(fig, ax)
    ax.semilogy(range(1, len(residuals)+1), np.maximum(residuals, 1e-16), color=TEAL, lw=2)
    ax.set(xlabel='Iteration', ylabel='Max |V_new - V_old|')
    ax.grid(color=GRID, alpha=.55)
    fig.tight_layout(pad=1.2)
    return fig
