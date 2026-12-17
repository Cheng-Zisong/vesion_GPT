"""Per-round flight comparisons and running joint convergence, including round 0."""
import json
import shutil

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

STYLE = {'font.family': ['Microsoft YaHei', 'DejaVu Sans'], 'font.size': 10,
         'axes.spines.top': False, 'axes.spines.right': False, 'axes.unicode_minus': False,
         'axes.edgecolor': '#aec1d0', 'text.color': '#142e46', 'axes.labelcolor': '#30475a',
         'xtick.color': '#485f71', 'ytick.color': '#485f71'}
BLUE, GREEN, ORANGE, GREY = '#166493', '#008274', '#c05622', '#748291'
P2_NAMES = ['height_compare', 'trajectory2d_compare', 'speed_compare', 'power_compare', 'position_deviation']
JOINT_NAMES = ['joint_J_convergence', 'joint_incumbent_convergence', 'joint_energy_convergence', 'joint_RF_convergence']


def chart(title, xlabel, ylabel, square=False):
    fig, ax = plt.subplots(figsize=(7.1, 6.7) if square else (9, 4.85))
    ax.set_title(title, loc='left', fontsize=14, fontweight='bold', pad=13)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(color='#dfe8ef', lw=.7)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, ax, dest):
    ax.legend(frameon=False, fontsize=9, loc='best')
    fig.tight_layout(pad=1.5)
    fig.savefig(dest, dpi=175)
    plt.close(fig)


def trajectory(exp, i, retained=False):
    folder = exp.p2(i)
    csv_path = folder / 'p2_final_trajectory.csv'
    if csv_path.exists() and (not retained or not (folder/'trial.npy').exists()
                              or np.array_equal(np.load(folder/'trial.npy'), np.load(folder/'U.npy'))):
        return pd.read_csv(csv_path).to_numpy()[:, 1:]
    from beams import replay
    return replay(np.load(folder/'U.npy')).boundary


def flight(exp, i):
    out = exp.p2(i)
    initial = trajectory(exp, 0)
    previous = trajectory(exp, i-1, retained=True) if i else initial
    candidate = trajectory(exp, i)
    scenario = json.loads((exp.config/'P2_effective.json').read_text(encoding='utf8'))['scenario']
    time = np.linspace(0, scenario['T'], len(initial))
    series = []
    if i:
        series.append((initial, '初始轨迹', GREY, '--'))
        if i > 1:
            series.append((previous, '本轮输入', ORANGE, '-.'))
    series.append((candidate, 'P2 候选' if i else '初始轨迹', BLUE, '-'))
    titles = ['飞行高度', '水平轨迹', '三维速度', '时隙平均推进功率', '相对初始轨迹的三维位置偏差']
    labels = ['高度 (m)', 'y (m)', '速度 (m/s)', '功率 (W)', '位置偏差 (m)']
    for idx, name in enumerate(P2_NAMES):
        fig, ax = chart(f'P2   /   第 {i:02d} 轮     {titles[idx]}',
                        'x (m)' if idx == 1 else '时间 (s)', labels[idx], idx == 1)
        for b, label, color, ls in series:
            if idx == 0:
                x, y = time, b[:, 2]
            elif idx == 1:
                x, y = b[:, 0], b[:, 1]
            elif idx == 2:
                x, y = time, np.linalg.norm(b[:, 3:6], axis=1)
            elif idx == 3:
                x, y = .5*(time[1:]+time[:-1]), np.diff(b[:, 12])/np.diff(time)
            else:
                if i and b is initial:
                    continue
                x, y = time, np.linalg.norm(b[:, :3]-initial[:, :3], axis=1)
            ax.plot(x, y, ls, color=color, lw=2 if color == BLUE else 1.4, label=label)
        if idx == 1:
            ax.set_aspect('equal')
            ax.scatter(*np.array(scenario['bs'])[:2], marker='s', color=GREEN, label='基站', zorder=5)
            for j, (x, y, _) in enumerate(scenario['targets']):
                ax.scatter(x, y, marker='^', color='#9f4f78', s=36, zorder=5)
                offset = [(-11, 13), (-11, -22), (-29, 8), (-34, 5), (7, -2)][j]
                ax.annotate(f'目标 {j+1}', (x, y), xytext=offset, textcoords='offset points',
                            fontsize=8, bbox=dict(fc='white', ec='none', alpha=.85, pad=1.5))
            ax.margins(.11)
        else:
            ax.set_xlim(0, time[-1])
        save(fig, ax, out/(name+'.png'))

def convergence(exp, history, i):
    h = history.iloc[:i+1]
    folder = exp.joint/f'iter_{i:02d}'
    folder.mkdir(exist_ok=True)
    x = h['round'].to_numpy()
    fields = [
        ('候选与保留方案', '联合目标 J', [(h.fixed, '沿用计划的 P2 候选', ORANGE, 'o'),
         (h.fresh, '重新训练的 P1 候选', GREEN, '^'), (h.J, '保留方案', BLUE, 'D')]),
        ('保留方案', '联合目标 J', [(h.J, '联合目标', BLUE, 'o')]),
        ('保留方案能耗', '能耗 (kJ)', [((h.E+h.RF+h.CPU)/1000, '无人机总能耗', ORANGE, 's'),
         (h.E/1000, '推进能耗', BLUE, 'o')]),
        ('射频发射能耗', '能耗 (J)', [(h.RF, '保留方案', GREEN, 'o')])]
    for name, (title, unit, lines) in zip(JOINT_NAMES, fields):
        fig, ax = chart(f'联合优化   /   第 00–{i:02d} 轮     {title}', '交替轮次', unit)
        for values, label, color, mark in lines:
            if values.notna().any():
                ax.plot(x, values.astype(float), marker=mark, ms=4.5, lw=1.7, color=color,
                        label=label, linestyle='-' if color == BLUE or len(lines)==1 else '--')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if i == 0:
            ax.set_xticks([0])
        dest = folder/(name+'.png')
        save(fig, ax, dest)
        shutil.copyfile(dest, exp.joint/dest.name)


@mpl.rc_context(STYLE)
def render_round(exp, history, i):
    flight(exp, i)
    convergence(exp, history, i)


def render_history(exp, refresh=False):
    history = pd.read_csv(exp.history)
    for i in range(len(history)):
        files = [exp.p2(i)/(k+'.png') for k in P2_NAMES]
        files += [exp.joint/f'iter_{i:02d}'/(k+'.png') for k in JOINT_NAMES]
        if refresh or not all(f.is_file() for f in files):
            render_round(exp, history, i)
    for name in JOINT_NAMES:
        png = name+'.png'
        shutil.copyfile(exp.joint/f'iter_{len(history)-1:02d}'/png, exp.joint/png)
